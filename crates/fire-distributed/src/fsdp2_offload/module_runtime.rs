//! FSDP2 sharded module runtime (`Fsdp2Module`, `fully_shard`) and `DTensor` placement helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use fire_nn::{LoadStateDictReport, Module};
use fire_optim::{AdamW, AdamWConfig, ParamGroup, Sgd};
use fire_tensor::{is_grad_enabled, no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use super::shard_offload::{
    flatten_pad_and_slice, pad_flat_tensor, place_shard_for_storage, tensor_physical_bytes,
    Fsdp2Config, Fsdp2ParamShard,
};
use crate::collectives::{all_reduce, broadcast, reduce_scatter_tensor};
use crate::dtensor_tp::{DTensor, DeviceMesh, Placement};
use crate::group::{DistReduceOp, ProcessGroup};

/// FSDP2 per-parameter sharded module wrapper supporting pinned CPU offloading
/// (`CPUOffloadPolicy`) and zero-byte `Device::Meta` resharding between passes.
pub struct Fsdp2Module<M: Module> {
    module: M,
    pg: Arc<ProcessGroup>,
    config: Fsdp2Config,
    shards: Vec<Fsdp2ParamShard>,
    adamw_opt: Mutex<Option<AdamW>>,
    step_count: AtomicUsize,
}

impl<M: Module> Fsdp2Module<M> {
    /// Wraps `module` with FSDP2 per-parameter sharding over `pg` using `config`.
    ///
    /// Broadcasts rank 0 parameters and named buffers across `pg`, shards every parameter evenly
    /// (zero-padded if needed) into [`Fsdp2ParamShard`]s (offloaded to pinned CPU RAM when
    /// `config.offload_policy` is active), and releases all compute-device parameter storage to
    /// zero-byte `Device::Meta`.
    pub fn new(module: M, pg: Arc<ProcessGroup>, config: Fsdp2Config) -> FireResult<Self> {
        let named_params = module.named_parameters();
        let named_buffers = module.named_buffers();

        // Deduplicate tied parameters sharing the same `storage_id()` so collectives, optimizer
        // updates, and byte accounting operate once per distinct backing parameter storage.
        let mut seen_storage: BTreeMap<u64, usize> = BTreeMap::new();
        let mut unique_params: Vec<(String, Tensor, Vec<String>)> =
            Vec::with_capacity(named_params.len());
        for (name, param) in named_params {
            if let Some(&idx) = seen_storage.get(&param.storage_id()) {
                unique_params[idx].2.push(name);
            } else {
                let idx = unique_params.len();
                seen_storage.insert(param.storage_id(), idx);
                unique_params.push((name, param, Vec::new()));
            }
        }

        if pg.world_size() > 1 {
            for (_name, param, _aliases) in &unique_params {
                broadcast(&pg, param, 0, false)?;
            }
            for (_name, buf) in &named_buffers {
                broadcast(&pg, buf, 0, false)?;
            }
        }

        let mut shards = Vec::with_capacity(unique_params.len());
        for (name, param, aliases) in unique_params {
            let mut shard = Fsdp2ParamShard::new(name, param, &pg, config.offload_policy)?;
            shard.aliases = aliases;
            shards.push(shard);
        }

        let wrapped = Self {
            module,
            pg,
            config,
            shards,
            adamw_opt: Mutex::new(None),
            step_count: AtomicUsize::new(0),
        };
        wrapped.reshard()?;
        Ok(wrapped)
    }

    /// Transfers every local shard to its compute device (`to_device_async`) and runs
    /// `all_gather_into_tensor` across ranks to materialize all full parameters on the compute
    /// device, returning handles to the materialized parameters in registration order.
    pub fn unshard(&self) -> FireResult<Vec<Tensor>> {
        let mut materialized = Vec::with_capacity(self.shards.len());
        for shard in &self.shards {
            materialized.push(shard.unshard(&self.pg)?);
        }
        Ok(materialized)
    }

    /// Releases every compute-device full parameter copy to zero-byte `Device::Meta`, keeping
    /// only each rank's local shard (in pinned CPU RAM when [`CPUOffloadPolicy`](super::CPUOffloadPolicy) is enabled).
    pub fn reshard(&self) -> FireResult<()> {
        for shard in &self.shards {
            shard.reshard()?;
        }
        Ok(())
    }

    /// Runs the forward pass on `x`, unsharding parameters first if currently sharded.
    ///
    /// When `config.reshard_after_forward` is `true` and autograd recording is disabled
    /// (`no_grad` / inference), parameters are resharded back to `Device::Meta` immediately after
    /// forward completes. During gradient-enabled training, full parameters stay materialized
    /// until `backward()` finishes and are released in [`Self::post_backward_reduce_scatter`] (or
    /// an explicit [`Self::reshard`] call).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let was_unsharded = self.is_unsharded();
        if !was_unsharded {
            self.unshard()?;
        }
        let out = match self.module.forward(x) {
            Ok(out) => out,
            Err(err) => {
                if !was_unsharded {
                    let _ = self.reshard();
                }
                return Err(err);
            }
        };
        if self.config.reshard_after_forward && !is_grad_enabled() {
            self.reshard()?;
        }
        Ok(out)
    }

    /// Reduces and scatters full parameter gradients across ranks via
    /// `reduce_scatter_tensor(..., DistReduceOp::Avg, false)`, stores each rank's local gradient
    /// shard (offloaded to pinned CPU RAM when [`CPUOffloadPolicy`](super::CPUOffloadPolicy) is active), clears all full
    /// `.grad` slots on the wrapped module, and reshards parameters to zero-byte `Device::Meta`
    /// when `config.reshard_after_forward` is `true`.
    pub fn post_backward_reduce_scatter(&self) -> FireResult<()> {
        let ws = self.pg.world_size();
        if !self.shards.is_empty() {
            // Snapshot every parameter's gradient before clearing any `.grad()` slot so tied
            // parameters exposed under multiple keys all observe the accumulated gradient.
            let grad_snapshots: Vec<Option<Tensor>> =
                self.shards.iter().map(|s| s.param.grad()).collect();

            // Agree across ranks which parameters have gradients so ranks with `None` never
            // deadlock on `reduce_scatter_tensor`.
            let local_mask: Vec<u8> = grad_snapshots
                .iter()
                .map(|g| u8::from(g.is_some()))
                .collect();
            let global_mask = if ws > 1 {
                let mask_tensor =
                    Tensor::from_bytes(&local_mask, &[local_mask.len()], DType::U8, Device::Cpu)?;
                all_reduce(&self.pg, &mask_tensor, DistReduceOp::Max, false)?;
                mask_tensor.to_bytes()?
            } else {
                local_mask
            };

            for (idx, (grad_opt, shard)) in grad_snapshots.iter().zip(&self.shards).enumerate() {
                if global_mask[idx] == 0 {
                    shard.set_local_grad_shard(None)?;
                    continue;
                }
                if shard.numel == 0 {
                    let empty = Tensor::zeros(&[0], shard.dtype, shard.compute_device)?;
                    let offloaded = place_shard_for_storage(empty, shard.offload_policy)?;
                    shard.set_local_grad_shard(Some(offloaded))?;
                    continue;
                }

                let reduced_shard = no_grad(|| -> FireResult<Tensor> {
                    let grad_flat = match grad_opt {
                        Some(g) => {
                            let cast = if g.dtype() == shard.dtype {
                                g.detach()
                            } else {
                                g.detach().to_dtype(shard.dtype)?
                            };
                            let on_dev = if cast.device() == shard.compute_device {
                                cast
                            } else {
                                cast.to_device(shard.compute_device)?
                            };
                            on_dev.contiguous()?.reshape(&[shard.numel])?
                        }
                        None => Tensor::zeros(&[shard.numel], shard.dtype, shard.compute_device)?,
                    };
                    let padded = pad_flat_tensor(
                        &grad_flat,
                        shard.numel,
                        shard.padded_numel,
                        shard.dtype,
                        shard.compute_device,
                    )?;
                    let out_shard =
                        Tensor::zeros(&[shard.shard_len], shard.dtype, shard.compute_device)?;
                    reduce_scatter_tensor(&self.pg, &out_shard, &padded, DistReduceOp::Avg, false)?;
                    Ok(out_shard)
                })?;

                let stored_grad = place_shard_for_storage(reduced_shard, shard.offload_policy)?;
                shard.set_local_grad_shard(Some(stored_grad))?;
            }

            drop(grad_snapshots);
            self.module.zero_grad();
            for shard in &self.shards {
                shard.param.zero_grad();
            }
        }

        if self.config.reshard_after_forward {
            self.reshard()?;
        }
        Ok(())
    }

    /// Updates ONLY this rank's local parameter shards via SGD using `local_grad_shard`, running
    /// directly on the local shard storage device (e.g., pinned CPU RAM when offloaded).
    pub fn step_sgd(&self, lr: f32, weight_decay: f32) -> FireResult<()> {
        let local_params = self.sharded_params();
        let group = ParamGroup::new(local_params.clone(), f64::from(lr))
            .with_weight_decay(f64::from(weight_decay))
            .with_momentum(0.0)
            .with_nesterov(false);
        let mut sgd = Sgd::from_groups(vec![group])?;

        self.attach_local_grad_shards(&local_params);
        let step_res = sgd.step();
        clear_shard_grad_slots(&local_params);
        step_res?;

        self.step_count.fetch_add(1, Ordering::AcqRel);
        if self.is_unsharded() {
            if self.config.reshard_after_forward {
                self.reshard()?;
            } else {
                self.unshard()?;
            }
        }
        Ok(())
    }

    /// Updates ONLY this rank's local parameter shards via decoupled AdamW, keeping optimizer
    /// states (`m`, `v`) strictly sharded at `1 / W` on the shard storage device (CPU RAM when
    /// [`CPUOffloadPolicy`](super::CPUOffloadPolicy) is active).
    pub fn step_adamw(&self, cfg: AdamWConfig) -> FireResult<()> {
        let lr = f64::from(cfg.lr);
        let wd = f64::from(cfg.weight_decay);
        let b1 = f64::from(cfg.beta1);
        let b2 = f64::from(cfg.beta2);
        let eps = f64::from(cfg.eps);

        let local_params = self.sharded_params();
        let mut opt_guard = self.adamw_opt.lock().map_err(|_| {
            FireError::BackendError("Fsdp2Module AdamW optimizer mutex poisoned".into())
        })?;
        if let Some(ref mut opt) = *opt_guard {
            for group in opt.param_groups_mut() {
                group.lr = lr;
                group.weight_decay = wd;
                group.beta1 = b1;
                group.beta2 = b2;
                group.eps = eps;
            }
        } else {
            let group = ParamGroup::new(local_params.clone(), lr)
                .with_weight_decay(wd)
                .with_betas(b1, b2)
                .with_eps(eps);
            *opt_guard = Some(AdamW::from_groups(vec![group])?);
        }

        self.attach_local_grad_shards(&local_params);
        let step_res = match opt_guard.as_mut() {
            Some(opt) => opt.step(),
            None => Err(FireError::BackendError(
                "Fsdp2Module AdamW optimizer missing after initialization".into(),
            )),
        };
        clear_shard_grad_slots(&local_params);
        drop(opt_guard);
        step_res?;

        self.step_count.fetch_add(1, Ordering::AcqRel);
        if self.is_unsharded() {
            if self.config.reshard_after_forward {
                self.reshard()?;
            } else {
                self.unshard()?;
            }
        }
        Ok(())
    }

    /// Clears gradients on both the wrapped module and every [`Fsdp2ParamShard`].
    pub fn zero_grad(&self) {
        self.module.zero_grad();
        for shard in &self.shards {
            let _ = shard.set_local_grad_shard(None);
        }
    }

    /// Device holding this rank's persistent local parameter shards (`Device::Cpu` when
    /// [`CPUOffloadPolicy`](super::CPUOffloadPolicy) is active).
    pub fn local_shard_device(&self) -> Device {
        if let Some(first) = self.shards.first() {
            first.local_shard_device()
        } else {
            Device::Cpu
        }
    }

    /// Returns `true` if all persistent local parameter shards reside in page-locked (pinned) CPU
    /// memory.
    pub fn local_shard_is_pinned(&self) -> bool {
        if self.shards.is_empty() {
            return self.config.offload_policy.is_some_and(|p| p.pin_memory);
        }
        self.shards
            .iter()
            .all(Fsdp2ParamShard::local_shard_is_pinned)
    }

    /// Slice of per-parameter [`Fsdp2ParamShard`] entries in registration order.
    #[inline]
    pub fn shards(&self) -> &[Fsdp2ParamShard] {
        &self.shards
    }

    /// Returns this rank's local flat parameter shards (`[shard_len]` each).
    pub fn sharded_params(&self) -> Vec<Tensor> {
        self.shards
            .iter()
            .map(Fsdp2ParamShard::local_param_shard)
            .collect()
    }

    /// Returns this rank's local flat reduced gradient shards (`Option<[shard_len]>` each).
    pub fn sharded_grads(&self) -> Vec<Option<Tensor>> {
        self.shards
            .iter()
            .map(Fsdp2ParamShard::local_grad_shard)
            .collect()
    }

    /// All-gathers every local gradient shard across ranks and reshapes back to each parameter's
    /// original shape.
    pub fn full_grad_dict(&self) -> FireResult<BTreeMap<String, Option<Tensor>>> {
        let mut out = BTreeMap::new();
        for shard in &self.shards {
            let full_g = shard.gather_full_grad(&self.pg)?;
            for alias in &shard.aliases {
                out.insert(alias.clone(), full_g.clone());
            }
            out.insert(shard.name.clone(), full_g);
        }
        Ok(out)
    }

    /// All-gathers every parameter shard across ranks into a full unsharded state dictionary
    /// (including detached named buffers).
    pub fn full_state_dict(&self) -> FireResult<BTreeMap<String, Tensor>> {
        let mut state = BTreeMap::new();
        for shard in &self.shards {
            let full = shard.gather_full_param(&self.pg)?;
            for alias in &shard.aliases {
                state.insert(alias.clone(), full.clone());
            }
            state.insert(shard.name.clone(), full);
        }
        for (name, buf) in self.module.named_buffers() {
            let detached = no_grad(|| buf.detach().clone_tensor())?;
            state.insert(name, detached);
        }
        Ok(state)
    }

    /// Returns `true` if full compute-device parameters are currently materialized.
    pub fn is_unsharded(&self) -> bool {
        !self.shards.is_empty() && self.shards.iter().all(Fsdp2ParamShard::is_unsharded)
    }

    /// Total logical unsharded parameter bytes across all registered parameters.
    pub fn full_param_bytes(&self) -> usize {
        self.shards
            .iter()
            .map(Fsdp2ParamShard::full_param_bytes)
            .sum()
    }

    /// Actual live non-`Meta` physical bytes currently allocated on `self.module.parameters()`
    /// (deduplicating tied parameters by `storage_id`).
    pub fn live_module_param_bytes(&self) -> usize {
        let mut seen = BTreeSet::new();
        let mut total = 0usize;
        for p in self.module.parameters() {
            if p.device() != Device::Meta && seen.insert(p.storage_id()) {
                total = total.saturating_add(tensor_physical_bytes(&p));
            }
        }
        total
    }

    /// Physical bytes occupied by this rank's persistent local parameter shards plus any
    /// currently materialized compute-device parameters.
    pub fn sharded_param_bytes(&self) -> usize {
        let local: usize = self
            .shards
            .iter()
            .map(Fsdp2ParamShard::local_shard_bytes)
            .sum();
        local.saturating_add(self.live_module_param_bytes())
    }

    /// Physical bytes occupied by this rank's local reduced gradient shards.
    pub fn sharded_grad_bytes(&self) -> usize {
        self.shards
            .iter()
            .filter_map(Fsdp2ParamShard::local_grad_shard)
            .map(|g| tensor_physical_bytes(&g))
            .sum()
    }

    /// Number of completed optimizer steps.
    #[inline]
    pub fn step_count(&self) -> usize {
        self.step_count.load(Ordering::Acquire)
    }

    /// Immutable reference to the wrapped module.
    #[inline]
    pub fn module(&self) -> &M {
        &self.module
    }

    /// Mutable reference to the wrapped module.
    #[inline]
    pub fn module_mut(&mut self) -> &mut M {
        &mut self.module
    }

    /// Reference to the backing [`ProcessGroup`].
    #[inline]
    pub fn pg(&self) -> &Arc<ProcessGroup> {
        &self.pg
    }

    /// Active [`Fsdp2Config`].
    #[inline]
    pub fn config(&self) -> Fsdp2Config {
        self.config
    }

    fn attach_local_grad_shards(&self, local_params: &[Tensor]) {
        for (p, shard) in local_params.iter().zip(&self.shards) {
            p.set_grad(shard.local_grad_shard());
        }
    }
}

impl<M: Module> Module for Fsdp2Module<M> {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Fsdp2Module::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.sharded_params()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.shards
            .iter()
            .map(|s| (s.name.clone(), s.local_param_shard()))
            .collect()
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.module.named_buffers()
    }

    fn buffers(&self) -> Vec<Tensor> {
        self.module.buffers()
    }

    fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        let was_unsharded = self.is_unsharded();
        if !was_unsharded {
            self.unshard()?;
        }
        let report = match self.module.load_state_dict(state, strict) {
            Ok(report) => report,
            Err(err) => {
                if !was_unsharded {
                    let _ = self.reshard();
                }
                return Err(err);
            }
        };
        // Refresh local shards in-place from the newly loaded parameters when possible,
        // preserving tensor identity and pinned host memory for internal/external optimizers.
        let rank = self.pg.rank();
        let mut replaced_any = false;
        let refresh_res: FireResult<()> = (|| {
            for shard in &self.shards {
                let raw = flatten_pad_and_slice(
                    &shard.param,
                    shard.numel,
                    shard.shard_len,
                    shard.padded_numel,
                    shard.dtype,
                    shard.compute_device,
                    rank,
                )?;
                let stored = place_shard_for_storage(raw, shard.offload_policy)?;
                let mut st = shard.lock_state()?;
                let can_copy_in_place = st.local_param_shard.shape() == stored.shape()
                    && st.local_param_shard.dtype() == stored.dtype()
                    && st.local_param_shard.device() == stored.device()
                    && !st.local_param_shard.is_read_only();
                if can_copy_in_place {
                    no_grad(|| st.local_param_shard.copy_(&stored))?;
                } else {
                    st.local_param_shard = stored;
                    replaced_any = true;
                }
                st.local_grad_shard = None;
            }
            Ok(())
        })();
        if replaced_any {
            let mut opt_guard = self.adamw_opt.lock().map_err(|_| {
                FireError::BackendError("Fsdp2Module AdamW optimizer mutex poisoned".into())
            })?;
            *opt_guard = None;
        }
        if let Err(err) = refresh_res {
            if !was_unsharded || self.config.reshard_after_forward {
                let _ = self.reshard();
            }
            return Err(err);
        }
        if !was_unsharded || self.config.reshard_after_forward {
            self.reshard()?;
        }
        Ok(report)
    }

    fn train(&mut self, mode: bool) {
        self.module.train(mode);
    }

    fn eval(&mut self) {
        self.module.eval();
    }

    fn is_training(&self) -> bool {
        self.module.is_training()
    }

    fn zero_grad(&self) {
        Fsdp2Module::zero_grad(self);
    }
}

impl<M: Module + fmt::Debug> fmt::Debug for Fsdp2Module<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Fsdp2Module")
            .field("module", &self.module)
            .field("pg", &self.pg)
            .field("config", &self.config)
            .field("num_shards", &self.shards.len())
            .field("local_shard_device", &self.local_shard_device())
            .field("local_shard_is_pinned", &self.local_shard_is_pinned())
            .field("is_unsharded", &self.is_unsharded())
            .field("step_count", &self.step_count())
            .finish()
    }
}

/// Applies FSDP2 per-parameter sharding to `module` over `pg` with `config`
/// (matching PyTorch `torch.distributed.fsdp.fully_shard`).
pub fn fully_shard<M: Module>(
    module: M,
    pg: Arc<ProcessGroup>,
    config: Fsdp2Config,
) -> FireResult<Fsdp2Module<M>> {
    Fsdp2Module::new(module, pg, config)
}

/// Distributes a full tensor across `mesh` according to `placements` (`Shard` or `Replicate`)
/// along each mesh dimension, returning a [`DTensor`] that roundtrips via [`DTensor::full_tensor`].
pub fn distribute_tensor(
    tensor: &Tensor,
    mesh: &DeviceMesh,
    placements: &[Placement],
) -> FireResult<DTensor> {
    DTensor::distribute_tensor(tensor, mesh.clone(), placements.to_vec())
}

/// Distributes a list of named module parameters onto [`DTensor`]s across `mesh` by querying
/// `policy(param_name, param_tensor)` for each parameter's placements.
pub fn distribute_module_params(
    params: &[(String, Tensor)],
    mesh: &DeviceMesh,
    policy: &dyn Fn(&str, &Tensor) -> Vec<Placement>,
) -> FireResult<Vec<(String, DTensor)>> {
    let mut distributed = Vec::with_capacity(params.len());
    for (name, param) in params {
        let placements = policy(name, param);
        let dt = distribute_tensor(param, mesh, &placements)?;
        distributed.push((name.clone(), dt));
    }
    Ok(distributed)
}

/// Convenience wrapper applying [`distribute_module_params`] directly to `module.named_parameters()`.
pub fn distribute_module<M: Module>(
    module: &M,
    mesh: &DeviceMesh,
    policy: &dyn Fn(&str, &Tensor) -> Vec<Placement>,
) -> FireResult<Vec<(String, DTensor)>> {
    let named = module.named_parameters();
    distribute_module_params(&named, mesh, policy)
}

fn clear_shard_grad_slots(local_params: &[Tensor]) {
    for p in local_params {
        p.zero_grad();
    }
}
