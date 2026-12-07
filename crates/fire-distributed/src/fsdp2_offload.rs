//! FSDP2 per-parameter sharding (`fully_shard`, `Fsdp2Module`, `Fsdp2ParamShard`) with
//! pinned host-RAM CPU offloading (`CPUOffloadPolicy`), plus `DTensor` placement helpers
//! (`distribute_tensor`, `distribute_module_params`, `distribute_module`).
//!
//! Unlike FSDP1's monolithic flat buffer, FSDP2 tracks each registered parameter independently
//! via [`Fsdp2ParamShard`]:
//! - Parameters are broadcast from rank 0 on initialization, evenly partitioned (zero-padded
//!   when `numel % world_size != 0`) into `[ceil(numel / world_size)]` local shards, and
//!   immediately released to zero-byte `Device::Meta` on the wrapped module.
//! - When [`CPUOffloadPolicy`] is enabled, persistent parameter shards and reduced gradient
//!   shards live on `Device::Cpu` (page-locked via [`Tensor::pin_memory`] when
//!   `pin_memory == true`) while the compute-device parameter holds zero bytes between passes.
//! - [`Fsdp2Module::unshard`] transfers each local shard to its compute device via
//!   [`Tensor::to_device_async`] and runs `all_gather_into_tensor` across ranks to materialize
//!   full parameters in place.
//! - [`Fsdp2Module::post_backward_reduce_scatter`] runs `reduce_scatter_tensor(..., Avg)` across
//!   ranks, offloads the resulting gradient shards according to [`CPUOffloadPolicy`], clears full
//!   gradients, and automatically reshards when `reshard_after_forward == true`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use fire_nn::{LoadStateDictReport, Module};
use fire_optim::{AdamW, AdamWConfig, ParamGroup, Sgd};
use fire_tensor::{is_grad_enabled, no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::collectives::{all_gather_into_tensor, all_reduce, broadcast, reduce_scatter_tensor};
use crate::dtensor_tp::{DTensor, DeviceMesh, Placement};
use crate::group::{DistReduceOp, ProcessGroup};

/// Policy controlling host-CPU offloading of sharded FSDP2 parameters and gradients
/// (matching PyTorch `torch.distributed.fsdp.CPUOffloadPolicy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CPUOffloadPolicy {
    /// Allocates offloaded CPU parameter and gradient shards in page-locked (pinned) host memory
    /// when `true`, enabling asynchronous host-device transfers.
    pub pin_memory: bool,
}

impl Default for CPUOffloadPolicy {
    fn default() -> Self {
        Self { pin_memory: true }
    }
}

/// Configuration for FSDP2 per-parameter sharding ([`Fsdp2Module`] / [`fully_shard`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Fsdp2Config {
    /// Optional host-CPU offload policy for persistent parameter and gradient shards.
    pub offload_policy: Option<CPUOffloadPolicy>,
    /// When `true`, automatically releases full compute-device parameters back to zero-byte
    /// `Device::Meta` after `no_grad` forward passes, `post_backward_reduce_scatter`, and
    /// optimizer steps. When `false`, full parameters stay materialized and are refreshed via
    /// `unshard()` after every `step_sgd` / `step_adamw` update.
    pub reshard_after_forward: bool,
}

impl Default for Fsdp2Config {
    fn default() -> Self {
        Self {
            offload_policy: None,
            reshard_after_forward: true,
        }
    }
}

#[derive(Debug)]
struct ParamShardState {
    local_param_shard: Tensor,
    local_grad_shard: Option<Tensor>,
    is_unsharded: bool,
}

/// Per-parameter FSDP2 shard managing one registered parameter tensor's lifecycle between
/// zero-byte `Device::Meta`, compute-device full materialization, and (optionally pinned CPU)
/// `1 / W` persistent storage.
pub struct Fsdp2ParamShard {
    name: String,
    aliases: Vec<String>,
    param: Tensor,
    shape: Shape,
    numel: usize,
    shard_len: usize,
    padded_numel: usize,
    dtype: DType,
    compute_device: Device,
    offload_policy: Option<CPUOffloadPolicy>,
    state: Mutex<ParamShardState>,
}

impl Fsdp2ParamShard {
    /// Creates a new per-parameter shard for `(name, param)` on `pg`.
    pub fn new(
        name: String,
        param: Tensor,
        pg: &Arc<ProcessGroup>,
        offload_policy: Option<CPUOffloadPolicy>,
    ) -> FireResult<Self> {
        let ws = pg.world_size();
        let rank = pg.rank();
        let numel = param.numel();
        let shard_len = if numel == 0 { 0 } else { numel.div_ceil(ws) };
        let padded_numel = shard_len.checked_mul(ws).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "FSDP2 padded parameter length overflow for '{name}'"
            ))
        })?;
        let shape = param.shape().clone();
        let dtype = param.dtype();
        let compute_device = param.device();

        let raw_shard = flatten_pad_and_slice(
            &param,
            numel,
            shard_len,
            padded_numel,
            dtype,
            compute_device,
            rank,
        )?;
        let local_param_shard = place_shard_for_storage(raw_shard, offload_policy)?;

        Ok(Self {
            name,
            aliases: Vec::new(),
            param,
            shape,
            numel,
            shard_len,
            padded_numel,
            dtype,
            compute_device,
            offload_policy,
            state: Mutex::new(ParamShardState {
                local_param_shard,
                local_grad_shard: None,
                is_unsharded: true,
            }),
        })
    }

    /// Transfers this rank's local shard to `compute_device` (via `to_device_async`) and runs
    /// `all_gather_into_tensor` across `pg` to materialize the full parameter in place.
    pub fn unshard(&self, pg: &Arc<ProcessGroup>) -> FireResult<Tensor> {
        if self.compute_device == Device::Meta {
            let mut st = self.lock_state()?;
            st.is_unsharded = true;
            return Ok(self.param.clone());
        }

        let local_shard = {
            let st = self.lock_state()?;
            st.local_param_shard.clone()
        };

        let compute_shard =
            transfer_shard_to_compute(&local_shard, self.compute_device, self.offload_policy)?;
        let full = all_gather_shard_to_shape(
            pg,
            &compute_shard,
            &self.shape,
            self.numel,
            self.padded_numel,
            self.dtype,
            self.compute_device,
        )?;
        no_grad(|| self.param.materialize_from_(&full))?;

        let mut st = self.lock_state()?;
        st.is_unsharded = true;
        Ok(self.param.clone())
    }

    /// Releases the full compute-device parameter back to zero-byte `Device::Meta`, keeping only
    /// the local shard (in pinned CPU RAM when `CPUOffloadPolicy` is active).
    pub fn reshard(&self) -> FireResult<()> {
        no_grad(|| -> FireResult<()> {
            self.param.zero_grad();
            if self.param.device() != Device::Meta && !self.param.is_read_only() {
                self.param.release_to_meta_()?;
            }
            Ok(())
        })?;
        let mut st = self.lock_state()?;
        st.is_unsharded = false;
        Ok(())
    }

    /// All-gathers the local parameter shard across `pg` into a fresh full-shape detached tensor
    /// without mutating `self.param`.
    pub fn gather_full_param(&self, pg: &Arc<ProcessGroup>) -> FireResult<Tensor> {
        if self.compute_device == Device::Meta {
            return Tensor::zeros(self.shape.dims(), self.dtype, Device::Meta);
        }
        let local_shard = self.local_param_shard();
        let compute_shard =
            transfer_shard_to_compute(&local_shard, self.compute_device, self.offload_policy)?;
        all_gather_shard_to_shape(
            pg,
            &compute_shard,
            &self.shape,
            self.numel,
            self.padded_numel,
            self.dtype,
            self.compute_device,
        )
    }

    /// All-gathers the local gradient shard across `pg` into a fresh full-shape tensor if present.
    pub fn gather_full_grad(&self, pg: &Arc<ProcessGroup>) -> FireResult<Option<Tensor>> {
        let Some(local_grad) = self.local_grad_shard() else {
            return Ok(None);
        };
        if self.compute_device == Device::Meta {
            return Ok(Some(Tensor::zeros(
                self.shape.dims(),
                self.dtype,
                Device::Meta,
            )?));
        }
        let compute_grad =
            transfer_shard_to_compute(&local_grad, self.compute_device, self.offload_policy)?;
        all_gather_shard_to_shape(
            pg,
            &compute_grad,
            &self.shape,
            self.numel,
            self.padded_numel,
            self.dtype,
            self.compute_device,
        )
        .map(Some)
    }

    /// Registered parameter name.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Additional tied parameter names sharing the same backing storage as this shard.
    #[inline]
    pub fn aliases(&self) -> &[String] {
        &self.aliases
    }

    /// Original unsharded parameter shape.
    #[inline]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Number of logical elements in the unsharded parameter.
    #[inline]
    pub fn numel(&self) -> usize {
        self.numel
    }

    /// Number of elements in this rank's padded flat shard (`ceil(numel / world_size)`).
    #[inline]
    pub fn shard_len(&self) -> usize {
        self.shard_len
    }

    /// Total padded elements across all ranks (`shard_len * world_size`).
    #[inline]
    pub fn padded_numel(&self) -> usize {
        self.padded_numel
    }

    /// Parameter data type.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Target compute device where full parameters are materialized during forward/backward.
    #[inline]
    pub fn compute_device(&self) -> Device {
        self.compute_device
    }

    /// Active CPU offload policy for this shard.
    #[inline]
    pub fn offload_policy(&self) -> Option<CPUOffloadPolicy> {
        self.offload_policy
    }

    /// Handle to the wrapped module's parameter tensor.
    #[inline]
    pub fn param(&self) -> &Tensor {
        &self.param
    }

    /// Returns a handle to this rank's persistent local flat parameter shard (`[shard_len]`).
    pub fn local_param_shard(&self) -> Tensor {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .local_param_shard
            .clone()
    }

    /// Returns this rank's reduced local flat gradient shard (`[shard_len]`), if populated.
    pub fn local_grad_shard(&self) -> Option<Tensor> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .local_grad_shard
            .clone()
    }

    /// Device holding this rank's persistent local parameter shard (`Device::Cpu` when offloaded).
    pub fn local_shard_device(&self) -> Device {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .local_param_shard
            .device()
    }

    /// Returns `true` if this rank's persistent local parameter shard resides in pinned CPU RAM.
    pub fn local_shard_is_pinned(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .local_param_shard
            .is_pinned()
    }

    /// Device holding this rank's local gradient shard, if populated.
    pub fn local_grad_shard_device(&self) -> Option<Device> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .local_grad_shard
            .as_ref()
            .map(Tensor::device)
    }

    /// Returns whether this rank's local gradient shard resides in pinned CPU RAM, if populated.
    pub fn local_grad_shard_is_pinned(&self) -> Option<bool> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .local_grad_shard
            .as_ref()
            .map(Tensor::is_pinned)
    }

    /// Returns `true` if the full compute-device parameter is currently materialized.
    pub fn is_unsharded(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_unsharded
    }

    /// Unsharded logical parameter byte size (`0` if `compute_device == Device::Meta`).
    pub fn full_param_bytes(&self) -> usize {
        if self.compute_device == Device::Meta {
            0
        } else {
            self.numel.saturating_mul(self.dtype.byte_size())
        }
    }

    /// Physical bytes occupied by this rank's persistent local parameter shard.
    pub fn local_shard_bytes(&self) -> usize {
        tensor_physical_bytes(&self.local_param_shard())
    }

    /// Physical bytes currently occupied by the compute-device parameter (`0` when resharded to `Meta`).
    pub fn live_compute_param_bytes(&self) -> usize {
        tensor_physical_bytes(&self.param)
    }

    fn set_local_grad_shard(&self, grad_shard: Option<Tensor>) -> FireResult<()> {
        let mut st = self.lock_state()?;
        st.local_grad_shard = grad_shard;
        Ok(())
    }

    fn lock_state(&self) -> FireResult<std::sync::MutexGuard<'_, ParamShardState>> {
        self.state.lock().map_err(|_| {
            FireError::BackendError(format!("Fsdp2ParamShard '{}' mutex poisoned", self.name))
        })
    }
}

impl fmt::Debug for Fsdp2ParamShard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Fsdp2ParamShard")
            .field("name", &self.name)
            .field("shape", &self.shape)
            .field("shard_len", &self.shard_len)
            .field("dtype", &self.dtype)
            .field("compute_device", &self.compute_device)
            .field("offload_policy", &self.offload_policy)
            .field("local_shard_device", &self.local_shard_device())
            .field("local_shard_is_pinned", &self.local_shard_is_pinned())
            .field("is_unsharded", &self.is_unsharded())
            .finish()
    }
}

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
    /// only each rank's local shard (in pinned CPU RAM when [`CPUOffloadPolicy`] is enabled).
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
    /// shard (offloaded to pinned CPU RAM when [`CPUOffloadPolicy`] is active), clears all full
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
    /// [`CPUOffloadPolicy`] is active).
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
    /// [`CPUOffloadPolicy`] is active).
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

// =============================================================================
// DTensor Distribution APIs (`distribute_tensor`, `distribute_module_params`)
// =============================================================================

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

// =============================================================================
// Internal Sharding, Padding, Offload, and Collective Helpers
// =============================================================================

#[inline]
fn tensor_physical_bytes(t: &Tensor) -> usize {
    if t.device() == Device::Meta {
        0
    } else {
        t.numel().saturating_mul(t.dtype().byte_size())
    }
}

fn clear_shard_grad_slots(local_params: &[Tensor]) {
    for p in local_params {
        p.zero_grad();
    }
}

fn pad_flat_tensor(
    flat: &Tensor,
    numel: usize,
    padded_numel: usize,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    if padded_numel == numel {
        return Ok(flat.clone());
    }
    let pad_len = padded_numel - numel;
    let zeros = Tensor::zeros(&[pad_len], dtype, device)?;
    Tensor::cat(&[flat, &zeros], 0)
}

#[allow(clippy::too_many_arguments)]
fn flatten_pad_and_slice(
    tensor: &Tensor,
    numel: usize,
    shard_len: usize,
    padded_numel: usize,
    dtype: DType,
    device: Device,
    rank: usize,
) -> FireResult<Tensor> {
    if numel == 0 {
        return Tensor::zeros(&[0], dtype, device);
    }
    no_grad(|| {
        let flat = tensor.contiguous()?.reshape(&[numel])?;
        let padded = pad_flat_tensor(&flat, numel, padded_numel, dtype, device)?;
        let start = rank.checked_mul(shard_len).ok_or_else(|| {
            FireError::InvalidArgument("FSDP2 shard offset overflowed usize".into())
        })?;
        padded.narrow(0, start, shard_len)?.clone_tensor()
    })
}

fn place_shard_for_storage(
    shard: Tensor,
    offload_policy: Option<CPUOffloadPolicy>,
) -> FireResult<Tensor> {
    let Some(policy) = offload_policy else {
        return Ok(shard);
    };
    if shard.device() == Device::Meta {
        return Ok(shard);
    }
    no_grad(|| {
        let on_cpu = if shard.device() == Device::Cpu {
            shard
        } else {
            shard.to_device_async(Device::Cpu, policy.pin_memory)?
        };
        if policy.pin_memory {
            on_cpu.pin_memory()
        } else {
            Ok(on_cpu)
        }
    })
}

fn transfer_shard_to_compute(
    local_shard: &Tensor,
    compute_device: Device,
    offload_policy: Option<CPUOffloadPolicy>,
) -> FireResult<Tensor> {
    if local_shard.device() == compute_device {
        return Ok(local_shard.clone());
    }
    let non_blocking = offload_policy.is_some_and(|p| p.pin_memory) && local_shard.is_pinned();
    no_grad(|| local_shard.to_device_async(compute_device, non_blocking))
}

fn all_gather_shard_to_shape(
    pg: &Arc<ProcessGroup>,
    compute_shard: &Tensor,
    shape: &Shape,
    numel: usize,
    padded_numel: usize,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    if numel == 0 {
        return Tensor::zeros(shape.dims(), dtype, device);
    }
    no_grad(|| {
        let gathered = Tensor::zeros(&[padded_numel], dtype, device)?;
        all_gather_into_tensor(pg, &gathered, compute_shard, false)?;
        let unpadded = if padded_numel == numel {
            gathered
        } else {
            gathered.narrow(0, 0, numel)?.clone_tensor()?
        };
        unpadded.reshape(shape.dims())
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use fire_nn::{Linear, Module};
    use fire_optim::{AdamW, AdamWConfig};
    use fire_tensor::{no_grad, Tensor};
    use fire_types::{Device, FireError, FireResult};

    use super::*;
    use crate::group::DistBackend;

    fn make_groups(backend: DistBackend, world_size: usize) -> FireResult<Vec<Arc<ProcessGroup>>> {
        match backend {
            DistBackend::InProc => ProcessGroup::init_inproc(world_size),
            DistBackend::Tcp => ProcessGroup::init_tcp_ephemeral(world_size),
        }
    }

    fn run_ranks<T, F>(groups: Vec<Arc<ProcessGroup>>, f: F) -> Vec<T>
    where
        T: Send + 'static,
        F: Fn(Arc<ProcessGroup>) -> T + Send + Sync + 'static,
    {
        let f = Arc::new(f);
        let handles: Vec<_> = groups
            .into_iter()
            .map(|pg| {
                let f = Arc::clone(&f);
                thread::spawn(move || f(pg))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("rank thread panicked"))
            .collect()
    }

    fn assert_close(label: &str, actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "{label}[{i}]: actual={a}, expected={e}, diff={} (tol={tol})",
                (a - e).abs()
            );
        }
    }

    struct TwoLayerMlp {
        fc1: Linear,
        fc2: Linear,
    }

    impl TwoLayerMlp {
        fn new(w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor) -> FireResult<Self> {
            Ok(Self {
                fc1: Linear::from_tensors(w1, Some(b1))?,
                fc2: Linear::from_tensors(w2, Some(b2))?,
            })
        }
    }

    impl Module for TwoLayerMlp {
        fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
            let h = self.fc1.forward(x)?.relu()?;
            self.fc2.forward(&h)
        }

        fn parameters(&self) -> Vec<Tensor> {
            let mut p = self.fc1.parameters();
            p.extend(self.fc2.parameters());
            p
        }

        fn named_parameters(&self) -> Vec<(String, Tensor)> {
            vec![
                ("fc1.weight".into(), self.fc1.weight().clone()),
                (
                    "fc1.bias".into(),
                    self.fc1.bias().expect("fc1.bias").clone(),
                ),
                ("fc2.weight".into(), self.fc2.weight().clone()),
                (
                    "fc2.bias".into(),
                    self.fc2.bias().expect("fc2.bias").clone(),
                ),
            ]
        }
    }

    fn mse_loss(pred: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        let diff = pred.sub(target)?;
        diff.mul(&diff)?.mean_dims(&[], false)
    }

    #[test]
    fn fsdp2_cpu_offload_pinned_matches_single_rank_grads_and_adamw() -> FireResult<()> {
        // Odd hidden size (5) exercises uneven zero-padded sharding across 2 ranks.
        let w1_i = Tensor::deterministic_sin(&[5, 4], 1500.0, 0.5, Device::Cpu)?;
        let b1_i = Tensor::deterministic_sin(&[5], 1501.0, 0.2, Device::Cpu)?;
        let w2_i = Tensor::deterministic_sin(&[3, 5], 1502.0, 0.5, Device::Cpu)?;
        let b2_i = Tensor::deterministic_sin(&[3], 1503.0, 0.2, Device::Cpu)?;

        let x0 = Tensor::deterministic_sin(&[2, 4], 1504.0, 0.8, Device::Cpu)?;
        let x1 = Tensor::deterministic_sin(&[2, 4], 1505.0, 0.8, Device::Cpu)?;
        let y0 = Tensor::deterministic_sin(&[2, 3], 1506.0, 0.6, Device::Cpu)?;
        let y1 = Tensor::deterministic_sin(&[2, 3], 1507.0, 0.6, Device::Cpu)?;

        let adam_cfg = AdamWConfig {
            lr: 0.04,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        };

        // Single-rank reference: capture exact step-0 gradients AND post-2-step AdamW weights.
        let ref_model = TwoLayerMlp::new(
            w1_i.clone_tensor()?.with_requires_grad(true),
            b1_i.clone_tensor()?.with_requires_grad(true),
            w2_i.clone_tensor()?.with_requires_grad(true),
            b2_i.clone_tensor()?.with_requires_grad(true),
        )?;
        let mut ref_opt = AdamW::new(ref_model.parameters(), adam_cfg);
        let inv_ws = Tensor::full(&[], 0.5, Device::Cpu)?;

        ref_opt.zero_grad();
        let l0 = mse_loss(&ref_model.forward(&x0)?, &y0)?.mul(&inv_ws)?;
        let l1 = mse_loss(&ref_model.forward(&x1)?, &y1)?.mul(&inv_ws)?;
        l0.add(&l1)?.backward()?;
        let ref_gw1 = ref_model.fc1.weight().grad().expect("gw1").to_f32_vec()?;
        let ref_gb1 = ref_model
            .fc1
            .bias()
            .expect("b1")
            .grad()
            .expect("gb1")
            .to_f32_vec()?;
        let ref_gw2 = ref_model.fc2.weight().grad().expect("gw2").to_f32_vec()?;
        let ref_gb2 = ref_model
            .fc2
            .bias()
            .expect("b2")
            .grad()
            .expect("gb2")
            .to_f32_vec()?;
        ref_opt.step()?;

        // Second step.
        ref_opt.zero_grad();
        let l0_2 = mse_loss(&ref_model.forward(&x0)?, &y0)?.mul(&inv_ws)?;
        let l1_2 = mse_loss(&ref_model.forward(&x1)?, &y1)?.mul(&inv_ws)?;
        l0_2.add(&l1_2)?.backward()?;
        ref_opt.step()?;

        let ref_w1_final = ref_model.fc1.weight().to_f32_vec()?;
        let ref_b1_final = ref_model.fc1.bias().expect("b1").to_f32_vec()?;
        let ref_w2_final = ref_model.fc2.weight().to_f32_vec()?;
        let ref_b2_final = ref_model.fc2.bias().expect("b2").to_f32_vec()?;

        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 2)?;
            let xs = Arc::new(vec![x0.clone_tensor()?, x1.clone_tensor()?]);
            let ys = Arc::new(vec![y0.clone_tensor()?, y1.clone_tensor()?]);
            let w1_c = w1_i.clone_tensor()?;
            let b1_c = b1_i.clone_tensor()?;
            let w2_c = w2_i.clone_tensor()?;
            let b2_c = b2_i.clone_tensor()?;

            let results = run_ranks(groups, move |pg| {
                let r = pg.rank();
                let model = if r == 0 {
                    TwoLayerMlp::new(
                        w1_c.clone_tensor().unwrap().with_requires_grad(true),
                        b1_c.clone_tensor().unwrap().with_requires_grad(true),
                        w2_c.clone_tensor().unwrap().with_requires_grad(true),
                        b2_c.clone_tensor().unwrap().with_requires_grad(true),
                    )
                    .unwrap()
                } else {
                    // Distinct weights on rank 1 confirm rank-0 broadcast on construction.
                    TwoLayerMlp::new(
                        Tensor::full(&[5, 4], -3.0, Device::Cpu)
                            .unwrap()
                            .with_requires_grad(true),
                        Tensor::full(&[5], 2.0, Device::Cpu)
                            .unwrap()
                            .with_requires_grad(true),
                        Tensor::full(&[3, 5], 4.0, Device::Cpu)
                            .unwrap()
                            .with_requires_grad(true),
                        Tensor::full(&[3], -1.0, Device::Cpu)
                            .unwrap()
                            .with_requires_grad(true),
                    )
                    .unwrap()
                };

                let cfg = Fsdp2Config {
                    offload_policy: Some(CPUOffloadPolicy::default()),
                    reshard_after_forward: true,
                };
                assert!(cfg.offload_policy.expect("policy").pin_memory);

                let fsdp2 = fully_shard(model, pg, cfg).unwrap();

                // Verify initial pinned CPU shard storage & 0-byte Meta release on wrapped module.
                assert_eq!(fsdp2.local_shard_device(), Device::Cpu);
                assert!(fsdp2.local_shard_is_pinned());
                assert!(!fsdp2.is_unsharded());
                assert_eq!(fsdp2.live_module_param_bytes(), 0);
                for p in fsdp2.module().parameters() {
                    assert_eq!(p.device(), Device::Meta);
                }

                // Step 0: forward -> backward -> post_backward_reduce_scatter.
                let pred = fsdp2.forward(&xs[r]).unwrap();
                assert!(fsdp2.is_unsharded());
                for p in fsdp2.module().parameters() {
                    assert_eq!(p.device(), Device::Cpu);
                }
                let loss = mse_loss(&pred, &ys[r]).unwrap();
                loss.backward().unwrap();
                fsdp2.post_backward_reduce_scatter().unwrap();

                // After post_backward_reduce_scatter: module params are back on 0-byte Meta,
                // full grads are cleared, and sharded grads live in pinned CPU RAM.
                assert!(!fsdp2.is_unsharded());
                assert_eq!(fsdp2.live_module_param_bytes(), 0);
                for p in fsdp2.module().parameters() {
                    assert_eq!(p.device(), Device::Meta);
                    assert!(p.grad().is_none());
                }
                for shard in fsdp2.shards() {
                    assert_eq!(shard.local_shard_device(), Device::Cpu);
                    assert!(shard.local_shard_is_pinned());
                    assert_eq!(shard.local_grad_shard_device(), Some(Device::Cpu));
                    assert_eq!(shard.local_grad_shard_is_pinned(), Some(true));
                }

                // Gather full step-0 gradients for exact single-rank comparison.
                let full_grads = fsdp2.full_grad_dict().unwrap();
                let gw1 = full_grads["fc1.weight"]
                    .as_ref()
                    .unwrap()
                    .to_f32_vec()
                    .unwrap();
                let gb1 = full_grads["fc1.bias"]
                    .as_ref()
                    .unwrap()
                    .to_f32_vec()
                    .unwrap();
                let gw2 = full_grads["fc2.weight"]
                    .as_ref()
                    .unwrap()
                    .to_f32_vec()
                    .unwrap();
                let gb2 = full_grads["fc2.bias"]
                    .as_ref()
                    .unwrap()
                    .to_f32_vec()
                    .unwrap();

                // Step 0 AdamW on pinned CPU shards.
                fsdp2.step_adamw(adam_cfg).unwrap();
                assert!(fsdp2.local_shard_is_pinned());

                // Step 1: explicit unshard -> forward -> backward -> reduce_scatter -> AdamW.
                let unsharded = fsdp2.unshard().unwrap();
                assert_eq!(unsharded.len(), 4);
                assert!(fsdp2.is_unsharded());
                let pred2 = fsdp2.module().forward(&xs[r]).unwrap();
                mse_loss(&pred2, &ys[r]).unwrap().backward().unwrap();
                fsdp2.post_backward_reduce_scatter().unwrap();
                fsdp2.step_adamw(adam_cfg).unwrap();
                assert_eq!(fsdp2.step_count(), 2);

                // Eval forward under no_grad auto-reshards immediately after forward.
                let _eval_out = no_grad(|| fsdp2.forward(&xs[r])).unwrap();
                assert!(!fsdp2.is_unsharded());
                assert_eq!(fsdp2.live_module_param_bytes(), 0);

                let sd = fsdp2.full_state_dict().unwrap();
                (
                    gw1,
                    gb1,
                    gw2,
                    gb2,
                    sd["fc1.weight"].to_f32_vec().unwrap(),
                    sd["fc1.bias"].to_f32_vec().unwrap(),
                    sd["fc2.weight"].to_f32_vec().unwrap(),
                    sd["fc2.bias"].to_f32_vec().unwrap(),
                )
            });

            // Both ranks agree bit-identically and match single-rank reference.
            assert_eq!(results[0], results[1]);
            assert_close(&format!("{backend:?} gw1"), &results[0].0, &ref_gw1, 1e-5);
            assert_close(&format!("{backend:?} gb1"), &results[0].1, &ref_gb1, 1e-5);
            assert_close(&format!("{backend:?} gw2"), &results[0].2, &ref_gw2, 1e-5);
            assert_close(&format!("{backend:?} gb2"), &results[0].3, &ref_gb2, 1e-5);
            assert_close(
                &format!("{backend:?} w1"),
                &results[0].4,
                &ref_w1_final,
                1e-5,
            );
            assert_close(
                &format!("{backend:?} b1"),
                &results[0].5,
                &ref_b1_final,
                1e-5,
            );
            assert_close(
                &format!("{backend:?} w2"),
                &results[0].6,
                &ref_w2_final,
                1e-5,
            );
            assert_close(
                &format!("{backend:?} b2"),
                &results[0].7,
                &ref_b2_final,
                1e-5,
            );
        }
        Ok(())
    }

    #[test]
    fn fsdp2_unpinned_and_explicit_reshard_controls() -> FireResult<()> {
        let groups = ProcessGroup::init_inproc(2)?;
        let res = run_ranks(groups, |pg| {
            let lin = Linear::new(4, 6, true, 77, Device::Cpu).unwrap();
            let cfg = Fsdp2Config {
                offload_policy: Some(CPUOffloadPolicy { pin_memory: false }),
                reshard_after_forward: false,
            };
            let fsdp2 = fully_shard(lin, pg, cfg).unwrap();
            assert_eq!(fsdp2.local_shard_device(), Device::Cpu);
            assert!(!fsdp2.local_shard_is_pinned());
            assert!(!fsdp2.is_unsharded());

            let x = Tensor::deterministic_sin(&[2, 4], 1520.0, 0.5, Device::Cpu).unwrap();
            let y = fsdp2.forward(&x).unwrap();
            y.mul(&y)
                .unwrap()
                .mean_dims(&[], false)
                .unwrap()
                .backward()
                .unwrap();
            fsdp2.post_backward_reduce_scatter().unwrap();
            // reshard_after_forward == false leaves full params materialized until reshard().
            assert!(fsdp2.is_unsharded());
            fsdp2.reshard().unwrap();
            assert!(!fsdp2.is_unsharded());
            assert_eq!(fsdp2.live_module_param_bytes(), 0);
            // Calling reshard() again is idempotent.
            fsdp2.reshard().unwrap();
            fsdp2.full_state_dict().unwrap()["weight"]
                .to_f32_vec()
                .unwrap()
        });
        assert_eq!(res[0], res[1]);
        Ok(())
    }

    #[test]
    fn distribute_tensor_and_distribute_module_params_roundtrip_1d_and_2d() -> FireResult<()> {
        // 1D mesh (world_size = 2): Shard(0), Shard(1), and Replicate.
        let w1 = Tensor::deterministic_sin(&[4, 6], 1550.0, 0.9, Device::Cpu)?;
        let b1 = Tensor::deterministic_sin(&[4], 1551.0, 0.4, Device::Cpu)?;
        let w2 = Tensor::deterministic_sin(&[6, 4], 1552.0, 0.9, Device::Cpu)?;

        let groups_1d = ProcessGroup::init_inproc(2)?;
        let w1_c = w1.clone_tensor()?;
        let b1_c = b1.clone_tensor()?;
        let w2_c = w2.clone_tensor()?;
        let out_1d = run_ranks(groups_1d, move |pg| {
            let mesh = DeviceMesh::new_1d(pg);

            // Direct distribute_tensor roundtrip along dim 1.
            let dt = distribute_tensor(&w1_c, &mesh, &[Placement::Shard(1)]).unwrap();
            assert_eq!(dt.to_local().dims(), &[4, 3]);
            assert_eq!(dt.global_shape().dims(), &[4, 6]);
            let dt_full = dt.full_tensor().unwrap().to_f32_vec().unwrap();

            // distribute_module_params with name-based placement policy.
            let params = vec![
                ("fc1.weight".to_string(), w1_c.clone_tensor().unwrap()),
                ("fc1.bias".to_string(), b1_c.clone_tensor().unwrap()),
                ("fc2.weight".to_string(), w2_c.clone_tensor().unwrap()),
            ];
            let distributed = distribute_module_params(&params, &mesh, &|name, t| {
                if name.ends_with(".bias") || t.rank() < 2 {
                    vec![Placement::Replicate]
                } else if name.starts_with("fc1.") {
                    vec![Placement::Shard(0)]
                } else {
                    vec![Placement::Shard(1)]
                }
            })
            .unwrap();

            assert_eq!(distributed.len(), 3);
            assert_eq!(distributed[0].0, "fc1.weight");
            assert_eq!(distributed[0].1.to_local().dims(), &[2, 6]);
            assert_eq!(distributed[1].0, "fc1.bias");
            assert_eq!(distributed[1].1.to_local().dims(), &[4]);
            assert_eq!(distributed[2].0, "fc2.weight");
            assert_eq!(distributed[2].1.to_local().dims(), &[6, 2]);

            let full_w1 = distributed[0]
                .1
                .full_tensor()
                .unwrap()
                .to_f32_vec()
                .unwrap();
            let full_b1 = distributed[1]
                .1
                .full_tensor()
                .unwrap()
                .to_f32_vec()
                .unwrap();
            let full_w2 = distributed[2]
                .1
                .full_tensor()
                .unwrap()
                .to_f32_vec()
                .unwrap();

            // Also verify distribute_module convenience wrapper.
            let lin = Linear::from_tensors(
                w1_c.clone_tensor().unwrap(),
                Some(b1_c.clone_tensor().unwrap()),
            )
            .unwrap();
            let mod_dts = distribute_module(&lin, &mesh, &|name, _| {
                if name == "weight" {
                    vec![Placement::Shard(0)]
                } else {
                    vec![Placement::Replicate]
                }
            })
            .unwrap();
            assert_eq!(mod_dts.len(), 2);
            assert_eq!(mod_dts[0].1.to_local().dims(), &[2, 6]);

            // Reject invalid placements length.
            assert!(matches!(
                distribute_tensor(&w1_c, &mesh, &[Placement::Replicate, Placement::Replicate]),
                Err(FireError::InvalidArgument(_))
            ));

            (dt_full, full_w1, full_b1, full_w2)
        });

        let exp_w1 = w1.to_f32_vec()?;
        let exp_b1 = b1.to_f32_vec()?;
        let exp_w2 = w2.to_f32_vec()?;
        for (dt_f, fw1, fb1, fw2) in &out_1d {
            assert_close("1d dt", dt_f, &exp_w1, 1e-6);
            assert_close("1d fw1", fw1, &exp_w1, 1e-6);
            assert_close("1d fb1", fb1, &exp_b1, 1e-6);
            assert_close("1d fw2", fw2, &exp_w2, 1e-6);
        }

        // 2D mesh [dp=2, tp=2]: FSDP-dim Shard(0) + TP-dim Shard(1) roundtrip!
        let w2d = Tensor::deterministic_sin(&[4, 6], 1560.0, 0.8, Device::Cpu)?;
        let meshes = DeviceMesh::init_inproc_2d(2, 2)?;
        let w2d_c = w2d.clone_tensor()?;
        let handles: Vec<_> = meshes
            .into_iter()
            .map(|mesh| {
                let t = w2d_c.clone_tensor().unwrap();
                thread::spawn(move || {
                    let dt =
                        distribute_tensor(&t, &mesh, &[Placement::Shard(0), Placement::Shard(1)])
                            .unwrap();
                    assert_eq!(dt.to_local().dims(), &[2, 3]);
                    assert_eq!(dt.global_shape().dims(), &[4, 6]);
                    dt.full_tensor().unwrap().to_f32_vec().unwrap()
                })
            })
            .collect();
        let exp_w2d = w2d.to_f32_vec()?;
        for h in handles {
            let got = h.join().expect("2d mesh thread panicked");
            assert_close("2d mesh roundtrip", &got, &exp_w2d, 1e-6);
        }
        Ok(())
    }

    #[test]
    fn fsdp2_cpu_offload_frozen_param_and_sgd_step_match_single_rank() -> FireResult<()> {
        let w1_i = Tensor::deterministic_sin(&[4, 3], 1570.0, 0.5, Device::Cpu)?;
        let b1_i = Tensor::deterministic_sin(&[4], 1571.0, 0.2, Device::Cpu)?;
        let w2_i = Tensor::deterministic_sin(&[2, 4], 1572.0, 0.5, Device::Cpu)?;
        let b2_i = Tensor::deterministic_sin(&[2], 1573.0, 0.2, Device::Cpu)?;
        let x0 = Tensor::deterministic_sin(&[2, 3], 1574.0, 0.8, Device::Cpu)?;
        let x1 = Tensor::deterministic_sin(&[2, 3], 1575.0, 0.8, Device::Cpu)?;
        let y0 = Tensor::deterministic_sin(&[2, 2], 1576.0, 0.6, Device::Cpu)?;
        let y1 = Tensor::deterministic_sin(&[2, 2], 1577.0, 0.6, Device::Cpu)?;

        let lr = 0.05_f32;
        let wd = 0.01_f32;

        // Reference with frozen `fc2.bias`.
        let ref_m = TwoLayerMlp::new(
            w1_i.clone_tensor()?.with_requires_grad(true),
            b1_i.clone_tensor()?.with_requires_grad(true),
            w2_i.clone_tensor()?.with_requires_grad(true),
            b2_i.clone_tensor()?.with_requires_grad(false),
        )?;
        let mut ref_sgd = Sgd::new(ref_m.parameters(), lr, 0.0, wd);
        let half = Tensor::full(&[], 0.5, Device::Cpu)?;
        let l0 = mse_loss(&ref_m.forward(&x0)?, &y0)?.mul(&half)?;
        let l1 = mse_loss(&ref_m.forward(&x1)?, &y1)?.mul(&half)?;
        l0.add(&l1)?.backward()?;
        ref_sgd.step()?;
        let ref_w1 = ref_m.fc1.weight().to_f32_vec()?;
        let ref_b2 = ref_m.fc2.bias().expect("b2").to_f32_vec()?;

        let groups = ProcessGroup::init_inproc(2)?;
        let xs = Arc::new(vec![x0, x1]);
        let ys = Arc::new(vec![y0, y1]);
        let res = run_ranks(groups, move |pg| {
            let r = pg.rank();
            let model = TwoLayerMlp::new(
                w1_i.clone_tensor().unwrap().with_requires_grad(true),
                b1_i.clone_tensor().unwrap().with_requires_grad(true),
                w2_i.clone_tensor().unwrap().with_requires_grad(true),
                b2_i.clone_tensor().unwrap().with_requires_grad(false),
            )
            .unwrap();
            let fsdp2 = fully_shard(
                model,
                pg,
                Fsdp2Config {
                    offload_policy: Some(CPUOffloadPolicy { pin_memory: true }),
                    reshard_after_forward: true,
                },
            )
            .unwrap();
            let out = fsdp2.forward(&xs[r]).unwrap();
            mse_loss(&out, &ys[r]).unwrap().backward().unwrap();
            fsdp2.post_backward_reduce_scatter().unwrap();
            assert!(fsdp2.shards()[3].local_grad_shard().is_none());
            fsdp2.step_sgd(lr, wd).unwrap();
            assert!(fsdp2.local_shard_is_pinned());
            let sd = fsdp2.full_state_dict().unwrap();
            (
                sd["fc1.weight"].to_f32_vec().unwrap(),
                sd["fc2.bias"].to_f32_vec().unwrap(),
            )
        });
        assert_eq!(res[0], res[1]);
        assert_close("sgd w1", &res[0].0, &ref_w1, 1e-5);
        assert_close("sgd frozen b2", &res[0].1, &ref_b2, 1e-6);
        Ok(())
    }

    #[test]
    fn fsdp2_reshard_after_forward_false_updates_materialized_weights_across_steps(
    ) -> FireResult<()> {
        let w1_i = Tensor::deterministic_sin(&[4, 3], 1580.0, 0.5, Device::Cpu)?;
        let b1_i = Tensor::deterministic_sin(&[4], 1581.0, 0.2, Device::Cpu)?;
        let w2_i = Tensor::deterministic_sin(&[2, 4], 1582.0, 0.5, Device::Cpu)?;
        let b2_i = Tensor::deterministic_sin(&[2], 1583.0, 0.2, Device::Cpu)?;
        let x0 = Tensor::deterministic_sin(&[2, 3], 1584.0, 0.8, Device::Cpu)?;
        let x1 = Tensor::deterministic_sin(&[2, 3], 1585.0, 0.8, Device::Cpu)?;
        let y0 = Tensor::deterministic_sin(&[2, 2], 1586.0, 0.6, Device::Cpu)?;
        let y1 = Tensor::deterministic_sin(&[2, 2], 1587.0, 0.6, Device::Cpu)?;

        let adam_cfg = AdamWConfig {
            lr: 0.05,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        };
        let half = Tensor::full(&[], 0.5, Device::Cpu)?;

        for use_adamw in [false, true] {
            let ref_m = TwoLayerMlp::new(
                w1_i.clone_tensor()?.with_requires_grad(true),
                b1_i.clone_tensor()?.with_requires_grad(true),
                w2_i.clone_tensor()?.with_requires_grad(true),
                b2_i.clone_tensor()?.with_requires_grad(true),
            )?;
            let mut ref_adam = AdamW::new(ref_m.parameters(), adam_cfg);
            let mut ref_sgd = Sgd::new(ref_m.parameters(), 0.08, 0.0, 0.01);

            for _ in 0..3 {
                ref_m.zero_grad();
                let l0 = mse_loss(&ref_m.forward(&x0)?, &y0)?.mul(&half)?;
                let l1 = mse_loss(&ref_m.forward(&x1)?, &y1)?.mul(&half)?;
                l0.add(&l1)?.backward()?;
                if use_adamw {
                    ref_adam.step()?;
                } else {
                    ref_sgd.step()?;
                }
            }
            let ref_w1 = ref_m.fc1.weight().to_f32_vec()?;
            let ref_w2 = ref_m.fc2.weight().to_f32_vec()?;

            let groups = ProcessGroup::init_inproc(2)?;
            let xs = Arc::new(vec![x0.clone_tensor()?, x1.clone_tensor()?]);
            let ys = Arc::new(vec![y0.clone_tensor()?, y1.clone_tensor()?]);
            let w1_c = w1_i.clone_tensor()?;
            let b1_c = b1_i.clone_tensor()?;
            let w2_c = w2_i.clone_tensor()?;
            let b2_c = b2_i.clone_tensor()?;

            let res = run_ranks(groups, move |pg| {
                let r = pg.rank();
                let model = TwoLayerMlp::new(
                    w1_c.clone_tensor().unwrap().with_requires_grad(true),
                    b1_c.clone_tensor().unwrap().with_requires_grad(true),
                    w2_c.clone_tensor().unwrap().with_requires_grad(true),
                    b2_c.clone_tensor().unwrap().with_requires_grad(true),
                )
                .unwrap();
                let fsdp2 = fully_shard(
                    model,
                    pg,
                    Fsdp2Config {
                        offload_policy: Some(CPUOffloadPolicy::default()),
                        reshard_after_forward: false,
                    },
                )
                .unwrap();

                let mut prev_w1 = w1_c.to_f32_vec().unwrap();
                for step in 0..3 {
                    let out = fsdp2.forward(&xs[r]).unwrap();
                    assert!(fsdp2.is_unsharded());
                    mse_loss(&out, &ys[r]).unwrap().backward().unwrap();
                    fsdp2.post_backward_reduce_scatter().unwrap();
                    assert!(fsdp2.is_unsharded());
                    if use_adamw {
                        fsdp2.step_adamw(adam_cfg).unwrap();
                    } else {
                        fsdp2.step_sgd(0.08, 0.01).unwrap();
                    }
                    // Weights stay materialized AND are refreshed (not stuck at stale W_0).
                    assert!(fsdp2.is_unsharded());
                    let cur_w1 = fsdp2.module().fc1.weight().to_f32_vec().unwrap();
                    assert_ne!(
                        cur_w1, prev_w1,
                        "step {step} must refresh materialized weights when reshard_after_forward=false"
                    );
                    prev_w1 = cur_w1;
                }
                (
                    fsdp2.module().fc1.weight().to_f32_vec().unwrap(),
                    fsdp2.module().fc2.weight().to_f32_vec().unwrap(),
                )
            });

            assert_eq!(res[0], res[1]);
            assert_close(
                if use_adamw {
                    "raf_false adamw w1"
                } else {
                    "raf_false sgd w1"
                },
                &res[0].0,
                &ref_w1,
                1e-5,
            );
            assert_close(
                if use_adamw {
                    "raf_false adamw w2"
                } else {
                    "raf_false sgd w2"
                },
                &res[0].1,
                &ref_w2,
                1e-5,
            );
        }
        Ok(())
    }

    #[test]
    fn fsdp2_load_state_dict_preserves_shard_identity_and_adamw_state() -> FireResult<()> {
        let w_init = Tensor::deterministic_sin(&[4, 3], 1590.0, 0.4, Device::Cpu)?;
        let b_init = Tensor::deterministic_sin(&[4], 1591.0, 0.2, Device::Cpu)?;
        let w_loaded = Tensor::deterministic_sin(&[4, 3], 1592.0, 0.7, Device::Cpu)?;
        let b_loaded = Tensor::deterministic_sin(&[4], 1593.0, 0.3, Device::Cpu)?;
        let x0 = Tensor::deterministic_sin(&[2, 3], 1594.0, 0.6, Device::Cpu)?;
        let x1 = Tensor::deterministic_sin(&[2, 3], 1595.0, 0.6, Device::Cpu)?;
        let y0 = Tensor::deterministic_sin(&[2, 4], 1596.0, 0.5, Device::Cpu)?;
        let y1 = Tensor::deterministic_sin(&[2, 4], 1597.0, 0.5, Device::Cpu)?;

        let adam_cfg = AdamWConfig {
            lr: 0.05,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        };
        let half = Tensor::full(&[], 0.5, Device::Cpu)?;

        // Single-rank reference: step 0 -> load_state_dict in place -> step 1 with same AdamW.
        let mut ref_lin = Linear::from_tensors(
            w_init.clone_tensor()?.with_requires_grad(true),
            Some(b_init.clone_tensor()?.with_requires_grad(true)),
        )?;
        let mut ref_opt = AdamW::new(ref_lin.parameters(), adam_cfg);
        ref_opt.zero_grad();
        let l0 = mse_loss(&ref_lin.forward(&x0)?, &y0)?.mul(&half)?;
        let l1 = mse_loss(&ref_lin.forward(&x1)?, &y1)?.mul(&half)?;
        l0.add(&l1)?.backward()?;
        ref_opt.step()?;

        let mut loaded_sd = BTreeMap::new();
        loaded_sd.insert("weight".to_string(), w_loaded.clone_tensor()?);
        loaded_sd.insert("bias".to_string(), b_loaded.clone_tensor()?);
        ref_lin.load_state_dict(&loaded_sd, true)?;

        ref_opt.zero_grad();
        let l0_2 = mse_loss(&ref_lin.forward(&x0)?, &y0)?.mul(&half)?;
        let l1_2 = mse_loss(&ref_lin.forward(&x1)?, &y1)?.mul(&half)?;
        l0_2.add(&l1_2)?.backward()?;
        ref_opt.step()?;
        let ref_w_after = ref_lin.weight().to_f32_vec()?;
        let ref_b_after = ref_lin.bias().expect("bias").to_f32_vec()?;

        let groups = ProcessGroup::init_inproc(2)?;
        let xs = Arc::new(vec![x0, x1]);
        let ys = Arc::new(vec![y0, y1]);
        let res = run_ranks(groups, move |pg| {
            let r = pg.rank();
            let lin = Linear::from_tensors(
                w_init.clone_tensor().unwrap().with_requires_grad(true),
                Some(b_init.clone_tensor().unwrap().with_requires_grad(true)),
            )
            .unwrap();
            let mut fsdp2 = fully_shard(
                lin,
                pg,
                Fsdp2Config {
                    offload_policy: Some(CPUOffloadPolicy { pin_memory: true }),
                    reshard_after_forward: true,
                },
            )
            .unwrap();

            // Step 0 initializes `self.adamw_opt` bound to the local shard tensors.
            let out0 = fsdp2.forward(&xs[r]).unwrap();
            mse_loss(&out0, &ys[r]).unwrap().backward().unwrap();
            fsdp2.post_backward_reduce_scatter().unwrap();
            fsdp2.step_adamw(adam_cfg).unwrap();

            let ids_before: Vec<(u64, u64)> = fsdp2
                .sharded_params()
                .iter()
                .map(|t| (t.id(), t.storage_id()))
                .collect();

            // Strict load_state_dict error must reshard back to Meta when previously sharded.
            let bad_sd: BTreeMap<String, Tensor> = BTreeMap::new();
            assert!(fsdp2.load_state_dict(&bad_sd, true).is_err());
            assert!(!fsdp2.is_unsharded());
            assert_eq!(fsdp2.live_module_param_bytes(), 0);

            // Valid load_state_dict must copy in-place, preserving shard identity & pinned memory.
            let mut sd = BTreeMap::new();
            sd.insert("weight".to_string(), w_loaded.clone_tensor().unwrap());
            sd.insert("bias".to_string(), b_loaded.clone_tensor().unwrap());
            fsdp2.load_state_dict(&sd, true).unwrap();
            assert!(!fsdp2.is_unsharded());
            assert!(fsdp2.local_shard_is_pinned());

            let ids_after: Vec<(u64, u64)> = fsdp2
                .sharded_params()
                .iter()
                .map(|t| (t.id(), t.storage_id()))
                .collect();
            assert_eq!(
                ids_before, ids_after,
                "load_state_dict must preserve local_param_shard tensor & storage identity"
            );

            // Step 1 AdamW must update the newly loaded shards (not detached pre-load tensors).
            let out1 = fsdp2.forward(&xs[r]).unwrap();
            mse_loss(&out1, &ys[r]).unwrap().backward().unwrap();
            fsdp2.post_backward_reduce_scatter().unwrap();
            fsdp2.step_adamw(adam_cfg).unwrap();

            let final_sd = fsdp2.full_state_dict().unwrap();
            (
                final_sd["weight"].to_f32_vec().unwrap(),
                final_sd["bias"].to_f32_vec().unwrap(),
            )
        });

        assert_eq!(res[0], res[1]);
        assert_close(
            "load_state_dict adamw weight",
            &res[0].0,
            &ref_w_after,
            1e-5,
        );
        assert_close("load_state_dict adamw bias", &res[0].1, &ref_b_after, 1e-5);
        Ok(())
    }

    #[test]
    fn distribute_tensor_2d_duplicate_shard_dim_roundtrips_in_exact_order() -> FireResult<()> {
        let vals: Vec<f32> = (0..24).map(|v| v as f32).collect();
        let full = Tensor::from_f32(&vals, &[8, 3], Device::Cpu)?;
        let meshes = DeviceMesh::init_inproc_2d(2, 2)?;
        let handles: Vec<_> = meshes
            .into_iter()
            .map(|mesh| {
                let t = full.clone_tensor().unwrap();
                thread::spawn(move || {
                    let dt =
                        distribute_tensor(&t, &mesh, &[Placement::Shard(0), Placement::Shard(0)])
                            .unwrap();
                    assert_eq!(dt.to_local().dims(), &[2, 3]);
                    assert_eq!(dt.global_shape().dims(), &[8, 3]);
                    dt.full_tensor().unwrap().to_f32_vec().unwrap()
                })
            })
            .collect();
        for h in handles {
            let got = h.join().expect("2d duplicate-shard thread panicked");
            assert_eq!(got, vals);
        }
        Ok(())
    }

    #[test]
    fn fsdp2_forward_error_reshards_when_previously_sharded() -> FireResult<()> {
        let pg = ProcessGroup::init_inproc(1)?.remove(0);
        let lin = Linear::new(4, 3, true, 99, Device::Cpu)?;
        let fsdp2 = fully_shard(
            lin,
            pg,
            Fsdp2Config {
                offload_policy: Some(CPUOffloadPolicy::default()),
                reshard_after_forward: true,
            },
        )?;
        assert!(!fsdp2.is_unsharded());
        assert_eq!(fsdp2.live_module_param_bytes(), 0);

        // Wrong feature width (5 != 4) fails inside `self.module.forward`.
        let bad_x = Tensor::zeros(&[2, 5], DType::F32, Device::Cpu)?;
        assert!(fsdp2.forward(&bad_x).is_err());
        assert!(
            !fsdp2.is_unsharded(),
            "forward error must reshard when module was previously sharded"
        );
        assert_eq!(fsdp2.live_module_param_bytes(), 0);

        // If caller explicitly unsharded beforehand, forward error leaves unsharded state intact.
        fsdp2.unshard()?;
        assert!(fsdp2.is_unsharded());
        assert!(fsdp2.forward(&bad_x).is_err());
        assert!(fsdp2.is_unsharded());
        fsdp2.reshard()?;
        Ok(())
    }

    #[test]
    fn fsdp2_deduplicates_tied_parameters_by_storage_id() -> FireResult<()> {
        struct TiedLinear {
            w: Tensor,
        }

        impl Module for TiedLinear {
            fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
                let h = x.matmul(&self.w.transpose(0, 1)?)?;
                h.matmul(&self.w)
            }

            fn parameters(&self) -> Vec<Tensor> {
                vec![self.w.clone(), self.w.clone()]
            }

            fn named_parameters(&self) -> Vec<(String, Tensor)> {
                vec![
                    ("embed.weight".into(), self.w.clone()),
                    ("lm_head.weight".into(), self.w.clone()),
                ]
            }
        }

        let w_init = Tensor::deterministic_sin(&[4, 4], 1600.0, 0.4, Device::Cpu)?;
        let x0 = Tensor::deterministic_sin(&[2, 4], 1601.0, 0.7, Device::Cpu)?;
        let x1 = Tensor::deterministic_sin(&[2, 4], 1602.0, 0.7, Device::Cpu)?;
        let y0 = Tensor::deterministic_sin(&[2, 4], 1603.0, 0.5, Device::Cpu)?;
        let y1 = Tensor::deterministic_sin(&[2, 4], 1604.0, 0.5, Device::Cpu)?;
        let half = Tensor::full(&[], 0.5, Device::Cpu)?;

        // Single-rank reference (unique parameter updated once).
        let w_ref = w_init.clone_tensor()?.with_requires_grad(true);
        let ref_m = TiedLinear { w: w_ref.clone() };
        let mut ref_sgd = Sgd::new(vec![w_ref.clone()], 0.05, 0.0, 0.0);
        let l0 = mse_loss(&ref_m.forward(&x0)?, &y0)?.mul(&half)?;
        let l1 = mse_loss(&ref_m.forward(&x1)?, &y1)?.mul(&half)?;
        l0.add(&l1)?.backward()?;
        ref_sgd.step()?;
        let ref_w = w_ref.to_f32_vec()?;

        let groups = ProcessGroup::init_inproc(2)?;
        let xs = Arc::new(vec![x0, x1]);
        let ys = Arc::new(vec![y0, y1]);
        let res = run_ranks(groups, move |pg| {
            let r = pg.rank();
            let m = TiedLinear {
                w: w_init.clone_tensor().unwrap().with_requires_grad(true),
            };
            let fsdp2 = fully_shard(m, pg, Fsdp2Config::default()).unwrap();
            assert_eq!(fsdp2.shards().len(), 1);
            assert_eq!(fsdp2.shards()[0].name(), "embed.weight");
            assert_eq!(fsdp2.shards()[0].aliases(), &["lm_head.weight".to_string()]);
            assert_eq!(fsdp2.full_param_bytes(), 16 * 4);
            assert_eq!(fsdp2.sharded_param_bytes(), 8 * 4);

            let out = fsdp2.forward(&xs[r]).unwrap();
            mse_loss(&out, &ys[r]).unwrap().backward().unwrap();
            fsdp2.post_backward_reduce_scatter().unwrap();

            let grads = fsdp2.full_grad_dict().unwrap();
            assert!(grads["embed.weight"].is_some());
            assert!(grads["lm_head.weight"].is_some());

            fsdp2.step_sgd(0.05, 0.0).unwrap();
            let sd = fsdp2.full_state_dict().unwrap();
            let ew = sd["embed.weight"].to_f32_vec().unwrap();
            let lw = sd["lm_head.weight"].to_f32_vec().unwrap();
            assert_eq!(ew, lw);
            ew
        });
        assert_eq!(res[0], res[1]);
        assert_close("tied weight sgd", &res[0], &ref_w, 1e-5);
        Ok(())
    }
}
