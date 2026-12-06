//! Fully Sharded Data Parallel (`FSDP` ZeRO-3 `FullShard` & ZeRO-2 `ShardGradOp`).
//!
//! Partitions each parameter tensor flattened and zero-padded into `world_size` equal flat shards
//! of length `ceil(numel / world_size)`.
//!
//! - [`ShardingStrategy::FullShard`] (ZeRO-3): stores only the rank's `1 / W` parameter shard,
//!   reduced gradient shard, and optimizer moment shards persistently, unsharding parameters via
//!   `all_gather_into_tensor` during [`FullyShardedDataParallel::forward`] and releasing full
//!   parameter/gradient storage immediately in
//!   [`FullyShardedDataParallel::post_backward_and_reshard`].
//! - [`ShardingStrategy::ShardGradOp`] (ZeRO-2): keeps parameters replicated across forward and
//!   backward while sharding reduced gradients (`reduce_scatter_tensor(..., Avg)`) and optimizer
//!   states at `1 / W`, then all-gathers updated parameter shards back into the wrapped module on
//!   each optimizer step.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use fire_nn::Module;
use fire_optim::{AdamW, AdamWConfig, ParamGroup, Sgd};
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::collectives::{all_gather_into_tensor, all_reduce, broadcast, reduce_scatter_tensor};
use crate::group::{DistReduceOp, ProcessGroup};

/// Memory sharding strategy for [`FullyShardedDataParallel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShardingStrategy {
    /// ZeRO-3: shards parameters, gradients, and optimizer states across all ranks (`1 / W`).
    FullShard,
    /// ZeRO-2: keeps parameters replicated while sharding gradients and optimizer states (`1 / W`).
    ShardGradOp,
}

impl ShardingStrategy {
    /// Parses a strategy name (`"full_shard"` / `"zero3"` or `"shard_grad_op"` / `"zero2"`).
    pub fn parse(name: &str) -> FireResult<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "full_shard" | "fullshard" | "zero3" | "zero_3" => Ok(Self::FullShard),
            "shard_grad_op" | "shardgradop" | "zero2" | "zero_2" => Ok(Self::ShardGradOp),
            _ => Err(FireError::InvalidArgument(format!(
                "Unknown FSDP sharding strategy '{name}' (expected 'full_shard' or 'shard_grad_op')"
            ))),
        }
    }

    /// Canonical snake_case identifier matching the contract payload.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FullShard => "full_shard",
            Self::ShardGradOp => "shard_grad_op",
        }
    }
}

impl fmt::Display for ShardingStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ShardingStrategy {
    type Err = FireError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Configuration for [`FullyShardedDataParallel`].
#[derive(Debug, Clone)]
pub struct FsdpConfig {
    pub sharding_strategy: ShardingStrategy,
    pub lr: f32,
    pub weight_decay: f32,
}

impl Default for FsdpConfig {
    fn default() -> Self {
        Self {
            sharding_strategy: ShardingStrategy::FullShard,
            lr: 1e-3,
            weight_decay: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
struct ParamShardMeta {
    name: String,
    shape: Shape,
    numel: usize,
    shard_len: usize,
    padded_numel: usize,
    dtype: DType,
    device: Device,
}

impl ParamShardMeta {
    #[inline]
    fn full_bytes(&self) -> usize {
        if self.device == Device::Meta {
            0
        } else {
            self.numel.saturating_mul(self.dtype.byte_size())
        }
    }
}

#[inline]
fn tensor_physical_bytes(t: &Tensor) -> usize {
    if t.device() == Device::Meta {
        0
    } else {
        t.numel().saturating_mul(t.dtype().byte_size())
    }
}

/// Sums actual live non-`Meta` physical bytes across `module.parameters()`, deduplicating tied
/// parameters that share the same backing `storage_id`.
fn live_module_param_bytes<M: Module>(module: &M) -> usize {
    let mut seen_storages = BTreeSet::new();
    let mut total = 0usize;
    for p in module.parameters() {
        if p.device() != Device::Meta && seen_storages.insert(p.storage_id()) {
            total = total.saturating_add(tensor_physical_bytes(&p));
        }
    }
    total
}

/// Flattens `tensor` to `[numel]`, zero-pads to `[padded_numel]`, and extracts this rank's
/// contiguous `[shard_len]` slice under `no_grad`.
fn flatten_pad_and_slice(
    tensor: &Tensor,
    meta: &ParamShardMeta,
    rank: usize,
) -> FireResult<Tensor> {
    if meta.numel == 0 {
        return Tensor::zeros(&[0], meta.dtype, meta.device);
    }
    no_grad(|| {
        let flat = tensor.contiguous()?.reshape(&[meta.numel])?;
        let padded = pad_flat_tensor(&flat, meta)?;
        let start = rank.checked_mul(meta.shard_len).ok_or_else(|| {
            FireError::InvalidArgument("FSDP shard offset overflowed usize".into())
        })?;
        padded.narrow(0, start, meta.shard_len)?.clone_tensor()
    })
}

/// Pads a contiguous 1-D `[meta.numel]` tensor with trailing zeros to `[meta.padded_numel]`.
fn pad_flat_tensor(flat: &Tensor, meta: &ParamShardMeta) -> FireResult<Tensor> {
    if meta.padded_numel == meta.numel {
        return Ok(flat.clone());
    }
    let pad_len = meta.padded_numel - meta.numel;
    let zeros = Tensor::zeros(&[pad_len], meta.dtype, meta.device)?;
    Tensor::cat(&[flat, &zeros], 0)
}

/// All-gathers `shard [shard_len]` across `pg` and restores the original unpadded `meta.shape`.
fn all_gather_param_shard(
    pg: &Arc<ProcessGroup>,
    shard: &Tensor,
    meta: &ParamShardMeta,
) -> FireResult<Tensor> {
    if meta.numel == 0 {
        return Tensor::zeros(meta.shape.dims(), meta.dtype, meta.device);
    }
    no_grad(|| {
        let gathered = Tensor::zeros(&[meta.padded_numel], meta.dtype, meta.device)?;
        all_gather_into_tensor(pg, &gathered, shard, false)?;
        let unpadded = if meta.padded_numel == meta.numel {
            gathered
        } else {
            gathered.narrow(0, 0, meta.numel)?.clone_tensor()?
        };
        unpadded.reshape(meta.shape.dims())
    })
}

/// Fully Sharded Data Parallel wrapper supporting both ZeRO-3 (`FullShard`) and ZeRO-2
/// (`ShardGradOp`) over [`crate::DistBackend::InProc`] and [`crate::DistBackend::Tcp`].
pub struct FullyShardedDataParallel<M: Module> {
    module: M,
    pg: Arc<ProcessGroup>,
    config: FsdpConfig,
    metas: Vec<ParamShardMeta>,
    /// Permanent `1 / W` flat parameter shards owned by this rank (`[shard_len]`).
    local_param_shards: Vec<Tensor>,
    /// Sharded averaged gradients (`[shard_len]`) produced by `reduce_scatter_tensor(..., Avg)`.
    local_grad_shards: Vec<Option<Tensor>>,
    /// Lazy ZeRO-sharded AdamW optimizer storing `m` and `v` strictly over `local_param_shards`.
    adamw_opt: Option<AdamW>,
    /// Tracks which parameter indices have initialized AdamW moments (for accurate `full_memory_bytes`).
    adamw_initialized: Vec<bool>,
    /// Whether full parameters are currently materialized in `self.module` (`true` always for `ShardGradOp`).
    is_unsharded: bool,
    /// Number of completed optimizer steps.
    step_count: usize,
}

impl<M: Module> FullyShardedDataParallel<M> {
    /// Wraps `module` in FSDP over `pg` with `strategy`.
    ///
    /// Broadcasts rank 0 parameters and named buffers across all ranks, partitions every parameter
    /// into padded flat shards of length `ceil(numel / world_size)`, and in `FullShard` immediately
    /// releases full parameter storage so persistent memory is strictly `1 / W`.
    pub fn new(module: M, pg: Arc<ProcessGroup>, strategy: ShardingStrategy) -> FireResult<Self> {
        let config = FsdpConfig {
            sharding_strategy: strategy,
            ..FsdpConfig::default()
        };
        Self::from_config(module, pg, config)
    }

    /// Wraps `module` in FSDP over `pg` using an explicit [`FsdpConfig`].
    pub fn from_config(module: M, pg: Arc<ProcessGroup>, config: FsdpConfig) -> FireResult<Self> {
        let ws = pg.world_size();
        let rank = pg.rank();
        let named_params = module.named_parameters();
        let named_buffers = module.named_buffers();

        if ws > 1 {
            for (_name, param) in &named_params {
                broadcast(&pg, param, 0, false)?;
            }
            for (_name, buf) in &named_buffers {
                broadcast(&pg, buf, 0, false)?;
            }
        }

        let mut metas = Vec::with_capacity(named_params.len());
        let mut local_param_shards = Vec::with_capacity(named_params.len());

        for (name, param) in &named_params {
            let numel = param.numel();
            let shard_len = if numel == 0 { 0 } else { numel.div_ceil(ws) };
            let padded_numel = shard_len.checked_mul(ws).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "FSDP padded parameter length overflow for '{name}'"
                ))
            })?;
            let meta = ParamShardMeta {
                name: name.clone(),
                shape: param.shape().clone(),
                numel,
                shard_len,
                padded_numel,
                dtype: param.dtype(),
                device: param.device(),
            };
            let shard = flatten_pad_and_slice(param, &meta, rank)?;
            metas.push(meta);
            local_param_shards.push(shard);
        }

        let n = metas.len();
        let mut fsdp = Self {
            module,
            pg,
            config,
            metas,
            local_param_shards,
            local_grad_shards: vec![None; n],
            adamw_opt: None,
            adamw_initialized: vec![false; n],
            is_unsharded: true,
            step_count: 0,
        };

        if fsdp.config.sharding_strategy == ShardingStrategy::FullShard {
            fsdp.reshard()?;
        }
        Ok(fsdp)
    }

    /// Runs the forward pass on `x`.
    ///
    /// In [`ShardingStrategy::FullShard`], unshards all parameters via `all_gather_into_tensor`
    /// into `self.module` (preserving `requires_grad(true)`) before invoking `module.forward(x)`.
    pub fn forward(&mut self, x: &Tensor) -> FireResult<Tensor> {
        if self.config.sharding_strategy == ShardingStrategy::FullShard && !self.is_unsharded {
            self.unshard_params()?;
        }
        self.module.forward(x)
    }

    /// Reduces and scatters parameter gradients across ranks via
    /// `reduce_scatter_tensor(..., DistReduceOp::Avg, false)` into `1 / W` local gradient shards,
    /// releases full-size parameter gradients on `self.module`, and in [`ShardingStrategy::FullShard`]
    /// releases `self.module`'s parameter storage back to zero-byte `Device::Meta` placeholders.
    pub fn post_backward_and_reshard(&mut self) -> FireResult<()> {
        let named_params = self.module.named_parameters();
        if named_params.len() != self.metas.len() {
            return Err(FireError::InvalidArgument(format!(
                "FSDP parameter count changed from {} to {}",
                self.metas.len(),
                named_params.len()
            )));
        }

        let ws = self.pg.world_size();
        if !named_params.is_empty() {
            // Snapshot every parameter's gradient BEFORE clearing any `.grad()` slot so tied
            // parameters exposed under multiple keys all observe the real accumulated gradient.
            let grad_snapshots: Vec<Option<Tensor>> =
                named_params.iter().map(|(_, p)| p.grad()).collect();

            // Agree across ranks which parameters received gradients so ranks with `None` never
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

            for (idx, (grad_opt, meta)) in grad_snapshots.iter().zip(&self.metas).enumerate() {
                if global_mask[idx] == 0 {
                    self.local_grad_shards[idx] = None;
                    continue;
                }

                if meta.numel == 0 {
                    self.local_grad_shards[idx] =
                        Some(Tensor::zeros(&[0], meta.dtype, meta.device)?);
                    continue;
                }

                let local_grad_shard = no_grad(|| -> FireResult<Tensor> {
                    let grad_flat = match grad_opt {
                        Some(g) => {
                            let cast = if g.dtype() == meta.dtype {
                                g.detach()
                            } else {
                                g.detach().to_dtype(meta.dtype)?
                            };
                            cast.contiguous()?.reshape(&[meta.numel])?
                        }
                        None => Tensor::zeros(&[meta.numel], meta.dtype, meta.device)?,
                    };
                    let padded_grad = pad_flat_tensor(&grad_flat, meta)?;
                    let out_shard = Tensor::zeros(&[meta.shard_len], meta.dtype, meta.device)?;
                    reduce_scatter_tensor(
                        &self.pg,
                        &out_shard,
                        &padded_grad,
                        DistReduceOp::Avg,
                        false,
                    )?;
                    Ok(out_shard)
                })?;

                self.local_grad_shards[idx] = Some(local_grad_shard);
            }

            // Release all full-size per-rank gradient tensors only after every key (including tied
            // parameters) has consumed its snapshot.
            drop(grad_snapshots);
            for (_, param) in &named_params {
                param.zero_grad();
            }
        }

        if self.config.sharding_strategy == ShardingStrategy::FullShard {
            self.reshard()?;
        }
        Ok(())
    }

    /// Updates ONLY this rank's owned `local_param_shards` using `local_grad_shards` via SGD.
    ///
    /// - In [`ShardingStrategy::ShardGradOp`]: all-gathers updated parameter shards back into
    ///   `self.module`'s replicated parameters.
    /// - In [`ShardingStrategy::FullShard`]: keeps parameters sharded until the next [`Self::forward`]
    ///   or [`Self::full_state_dict`].
    pub fn step_sgd(&mut self, lr: f32, weight_decay: f32) -> FireResult<()> {
        let group = ParamGroup::new(self.local_param_shards.clone(), f64::from(lr))
            .with_weight_decay(f64::from(weight_decay))
            .with_momentum(0.0)
            .with_nesterov(false);
        let mut sgd = Sgd::from_groups(vec![group])?;

        self.attach_local_grad_shards();
        let step_res = sgd.step();
        self.clear_shard_grad_slots();
        step_res?;

        self.step_count += 1;
        self.post_step_sync()
    }

    /// Updates ONLY this rank's owned `local_param_shards` using `local_grad_shards` via decoupled
    /// `AdamW`, keeping `m` and `v` optimizer moment tensors strictly sharded at `1 / W`.
    ///
    /// - In [`ShardingStrategy::ShardGradOp`]: all-gathers updated parameter shards back into
    ///   `self.module`'s replicated parameters.
    /// - In [`ShardingStrategy::FullShard`]: keeps parameters sharded until the next [`Self::forward`]
    ///   or [`Self::full_state_dict`].
    pub fn step_adamw(&mut self, cfg: AdamWConfig) -> FireResult<()> {
        let lr = f64::from(cfg.lr);
        let wd = f64::from(cfg.weight_decay);
        let b1 = f64::from(cfg.beta1);
        let b2 = f64::from(cfg.beta2);
        let eps = f64::from(cfg.eps);

        if let Some(ref mut opt) = self.adamw_opt {
            for group in opt.param_groups_mut() {
                group.lr = lr;
                group.weight_decay = wd;
                group.beta1 = b1;
                group.beta2 = b2;
                group.eps = eps;
            }
        } else {
            let group = ParamGroup::new(self.local_param_shards.clone(), lr)
                .with_weight_decay(wd)
                .with_betas(b1, b2)
                .with_eps(eps);
            self.adamw_opt = Some(AdamW::from_groups(vec![group])?);
        }

        self.attach_local_grad_shards();
        let step_res = match self.adamw_opt.as_mut() {
            Some(opt) => opt.step(),
            None => Err(FireError::BackendError(
                "FSDP AdamW optimizer missing after initialization".into(),
            )),
        };
        self.clear_shard_grad_slots();
        step_res?;

        for (idx, meta) in self.metas.iter().enumerate() {
            if self.local_grad_shards[idx].is_some()
                && meta.numel > 0
                && meta.device != Device::Meta
            {
                self.adamw_initialized[idx] = true;
            }
        }

        self.step_count += 1;
        self.post_step_sync()
    }

    /// Clears gradients on both the wrapped module and this rank's sharded gradient buffers.
    pub fn zero_grad(&mut self) {
        self.module.zero_grad();
        for slot in &mut self.local_grad_shards {
            *slot = None;
        }
    }

    /// Releases full-size parameter storage inside `self.module` to zero-byte `Device::Meta`
    /// allocations in [`ShardingStrategy::FullShard`] so live parameter memory returns to `1 / W`.
    pub fn reshard(&mut self) -> FireResult<()> {
        if self.config.sharding_strategy != ShardingStrategy::FullShard {
            return Ok(());
        }
        let named_params = self.module.named_parameters();
        no_grad(|| -> FireResult<()> {
            for (_, param) in &named_params {
                param.zero_grad();
                if param.device() != Device::Meta && !param.is_read_only() {
                    param.release_to_meta_()?;
                }
            }
            Ok(())
        })?;
        self.is_unsharded = false;
        Ok(())
    }

    /// All-gathers every parameter shard across `pg` and slices back to each parameter's original
    /// shape, returning an exact bit-identical full state dictionary on every rank (including
    /// named buffers).
    pub fn full_state_dict(&self) -> FireResult<BTreeMap<String, Tensor>> {
        let mut state = BTreeMap::new();
        for (meta, shard) in self.metas.iter().zip(&self.local_param_shards) {
            let full = all_gather_param_shard(&self.pg, shard, meta)?;
            state.insert(meta.name.clone(), full);
        }
        for (name, buf) in self.module.named_buffers() {
            let detached = no_grad(|| buf.detach().clone_tensor())?;
            state.insert(name, detached);
        }
        Ok(state)
    }

    /// Returns a state dictionary containing ONLY this rank's local flat parameter shards.
    pub fn sharded_state_dict(&self) -> BTreeMap<String, Tensor> {
        let mut state = BTreeMap::new();
        for (meta, shard) in self.metas.iter().zip(&self.local_param_shards) {
            state.insert(meta.name.clone(), shard.clone());
        }
        state
    }

    /// Total physical bytes of all unsharded parameters in the wrapped model (0 for `Device::Meta`).
    pub fn full_param_bytes(&self) -> usize {
        self.metas.iter().map(ParamShardMeta::full_bytes).sum()
    }

    /// Physical bytes currently held for parameters on this rank.
    ///
    /// - In `FullShard` when resharded: strictly the sum of `local_param_shards` (`~ full / W`)
    ///   plus live non-`Meta` bytes of `self.module.parameters()` (`0` when resharded on
    ///   `Device::Meta`).
    /// - In `FullShard` while unsharded during forward/backward: `local_param_shards` + live
    ///   materialized `self.module.parameters()` (`~ full + full / W`).
    /// - In `ShardGradOp`: live non-`Meta` parameter bytes of `self.module.parameters()`.
    pub fn sharded_param_bytes(&self) -> usize {
        let module_live = live_module_param_bytes(&self.module);
        match self.config.sharding_strategy {
            ShardingStrategy::FullShard => {
                let local: usize = self
                    .local_param_shards
                    .iter()
                    .map(tensor_physical_bytes)
                    .sum();
                local.saturating_add(module_live)
            }
            ShardingStrategy::ShardGradOp => module_live,
        }
    }

    /// Physical bytes currently held by this rank's sharded gradients (`local_grad_shards`).
    pub fn sharded_grad_bytes(&self) -> usize {
        self.local_grad_shards
            .iter()
            .flatten()
            .map(tensor_physical_bytes)
            .sum()
    }

    /// Physical bytes currently held by this rank's sharded AdamW optimizer states (`m` and `v`).
    pub fn optimizer_state_bytes(&self) -> usize {
        self.adamw_opt.as_ref().map_or(0, AdamW::state_bytes)
    }

    /// Total active FSDP memory bytes on this rank (parameters + sharded gradients + sharded
    /// optimizer states).
    pub fn sharded_memory_bytes(&self) -> usize {
        self.sharded_param_bytes()
            .saturating_add(self.sharded_grad_bytes())
            .saturating_add(self.optimizer_state_bytes())
    }

    /// Equivalent unsharded (single-rank / DDP) memory bytes for the same active training state
    /// (full parameters + full gradients where present + full AdamW `m`/`v` where initialized).
    pub fn full_memory_bytes(&self) -> usize {
        let mut total = self.full_param_bytes();
        for (idx, meta) in self.metas.iter().enumerate() {
            let p_bytes = meta.full_bytes();
            if self.local_grad_shards[idx].is_some() {
                total = total.saturating_add(p_bytes);
            }
            if self.adamw_initialized[idx] {
                total = total.saturating_add(p_bytes.saturating_mul(2));
            }
        }
        total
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

    /// Alias for [`Self::pg`] matching [`crate::DistributedDataParallel::process_group`].
    #[inline]
    pub fn process_group(&self) -> &Arc<ProcessGroup> {
        &self.pg
    }

    /// Active [`ShardingStrategy`] (`FullShard` or `ShardGradOp`).
    #[inline]
    pub fn sharding_strategy(&self) -> ShardingStrategy {
        self.config.sharding_strategy
    }

    /// Active [`FsdpConfig`].
    #[inline]
    pub fn config(&self) -> &FsdpConfig {
        &self.config
    }

    /// Returns `true` if full parameters are currently materialized in `self.module`.
    #[inline]
    pub fn is_unsharded(&self) -> bool {
        self.is_unsharded
    }

    /// Number of completed optimizer steps.
    #[inline]
    pub fn step_count(&self) -> usize {
        self.step_count
    }

    fn unshard_params(&mut self) -> FireResult<()> {
        let named_params = self.module.named_parameters();
        if named_params.len() != self.metas.len() {
            return Err(FireError::InvalidArgument(format!(
                "FSDP parameter count changed from {} to {}",
                self.metas.len(),
                named_params.len()
            )));
        }

        for (idx, ((_, param), meta)) in named_params.iter().zip(&self.metas).enumerate() {
            if meta.device == Device::Meta {
                continue;
            }
            let unsharded = all_gather_param_shard(&self.pg, &self.local_param_shards[idx], meta)?;
            no_grad(|| param.materialize_from_(&unsharded))?;
        }
        self.is_unsharded = true;
        Ok(())
    }

    fn attach_local_grad_shards(&self) {
        for (shard, maybe_grad) in self.local_param_shards.iter().zip(&self.local_grad_shards) {
            shard.set_grad(maybe_grad.clone());
        }
    }

    fn clear_shard_grad_slots(&self) {
        for shard in &self.local_param_shards {
            shard.zero_grad();
        }
    }

    fn post_step_sync(&mut self) -> FireResult<()> {
        match self.config.sharding_strategy {
            ShardingStrategy::ShardGradOp => {
                let named_params = self.module.named_parameters();
                if named_params.len() != self.metas.len() {
                    return Err(FireError::InvalidArgument(format!(
                        "FSDP parameter count changed from {} to {}",
                        self.metas.len(),
                        named_params.len()
                    )));
                }
                for (idx, ((_, param), meta)) in named_params.iter().zip(&self.metas).enumerate() {
                    if self.local_grad_shards[idx].is_none() {
                        continue;
                    }
                    let full =
                        all_gather_param_shard(&self.pg, &self.local_param_shards[idx], meta)?;
                    no_grad(|| param.copy_(&full))?;
                }
                Ok(())
            }
            ShardingStrategy::FullShard => {
                if self.is_unsharded {
                    self.reshard()?;
                }
                Ok(())
            }
        }
    }
}

impl<M: Module + fmt::Debug> fmt::Debug for FullyShardedDataParallel<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FullyShardedDataParallel")
            .field("module", &self.module)
            .field("pg", &self.pg)
            .field("config", &self.config)
            .field("num_params", &self.metas.len())
            .field("is_unsharded", &self.is_unsharded)
            .field("step_count", &self.step_count)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use fire_nn::{Linear, Module};
    use fire_optim::{AdamW, AdamWConfig, Sgd};
    use fire_tensor::Tensor;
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
        step_buf: Tensor,
    }

    impl TwoLayerMlp {
        fn new(w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor, buf_val: f32) -> FireResult<Self> {
            Ok(Self {
                fc1: Linear::from_tensors(w1, Some(b1))?,
                fc2: Linear::from_tensors(w2, Some(b2))?,
                step_buf: Tensor::full(&[2], buf_val, Device::Cpu)?,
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

        fn named_buffers(&self) -> Vec<(String, Tensor)> {
            vec![("step_buf".into(), self.step_buf.clone())]
        }
    }

    fn mse_loss(pred: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        let diff = pred.sub(target)?;
        diff.mul(&diff)?.mean_dims(&[], false)
    }

    #[test]
    fn fsdp_adamw_full_shard_and_shard_grad_op_match_single_rank_inproc_and_tcp() -> FireResult<()>
    {
        // Odd hidden dim (5) intentionally exercises non-divisible shard padding across 2 ranks.
        let w1_init = Tensor::deterministic_sin(&[5, 4], 710.0, 0.5, Device::Cpu)?;
        let b1_init = Tensor::deterministic_sin(&[5], 711.0, 0.2, Device::Cpu)?;
        let w2_init = Tensor::deterministic_sin(&[3, 5], 712.0, 0.5, Device::Cpu)?;
        let b2_init = Tensor::deterministic_sin(&[3], 713.0, 0.2, Device::Cpu)?;

        let x0 = Tensor::deterministic_sin(&[2, 4], 714.0, 0.8, Device::Cpu)?;
        let x1 = Tensor::deterministic_sin(&[2, 4], 715.0, 0.8, Device::Cpu)?;
        let y0 = Tensor::deterministic_sin(&[2, 3], 716.0, 0.6, Device::Cpu)?;
        let y1 = Tensor::deterministic_sin(&[2, 3], 717.0, 0.6, Device::Cpu)?;

        let adam_cfg = AdamWConfig {
            lr: 0.05,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        };
        let steps = 3usize;

        // Single-rank full-batch reference training (exact match to adv_fsdp_zero3_ops oracle).
        let ref_model = TwoLayerMlp::new(
            w1_init.clone_tensor()?.with_requires_grad(true),
            b1_init.clone_tensor()?.with_requires_grad(true),
            w2_init.clone_tensor()?.with_requires_grad(true),
            b2_init.clone_tensor()?.with_requires_grad(true),
            4.25,
        )?;
        let mut ref_opt = AdamW::new(ref_model.parameters(), adam_cfg);
        let mut ref_final_loss = 0.0f32;
        let inv_ws = Tensor::full(&[], 0.5, Device::Cpu)?;
        for _ in 0..steps {
            ref_opt.zero_grad();
            let l0 = mse_loss(&ref_model.forward(&x0)?, &y0)?.mul(&inv_ws)?;
            let l1 = mse_loss(&ref_model.forward(&x1)?, &y1)?.mul(&inv_ws)?;
            let total = l0.add(&l1)?;
            total.backward()?;
            ref_opt.step()?;
            ref_final_loss = total.item_f32()?;
        }
        let ref_w1 = ref_model.fc1.weight().to_f32_vec()?;
        let ref_b1 = ref_model.fc1.bias().expect("b1").to_f32_vec()?;
        let ref_w2 = ref_model.fc2.weight().to_f32_vec()?;
        let ref_b2 = ref_model.fc2.bias().expect("b2").to_f32_vec()?;

        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            for strategy in [ShardingStrategy::FullShard, ShardingStrategy::ShardGradOp] {
                let groups = make_groups(backend, 2)?;
                let xs = Arc::new(vec![x0.clone_tensor()?, x1.clone_tensor()?]);
                let ys = Arc::new(vec![y0.clone_tensor()?, y1.clone_tensor()?]);
                let w1_r0 = w1_init.clone_tensor()?;
                let b1_r0 = b1_init.clone_tensor()?;
                let w2_r0 = w2_init.clone_tensor()?;
                let b2_r0 = b2_init.clone_tensor()?;

                let rank_results = run_ranks(groups, move |pg| {
                    let r = pg.rank();
                    // Rank 1 deliberately starts with completely different weights & buffers to
                    // verify rank-0 broadcast on construction.
                    let model = if r == 0 {
                        TwoLayerMlp::new(
                            w1_r0.clone_tensor().unwrap().with_requires_grad(true),
                            b1_r0.clone_tensor().unwrap().with_requires_grad(true),
                            w2_r0.clone_tensor().unwrap().with_requires_grad(true),
                            b2_r0.clone_tensor().unwrap().with_requires_grad(true),
                            4.25,
                        )
                        .unwrap()
                    } else {
                        TwoLayerMlp::new(
                            Tensor::full(&[5, 4], -7.0, Device::Cpu)
                                .unwrap()
                                .with_requires_grad(true),
                            Tensor::full(&[5], 3.0, Device::Cpu)
                                .unwrap()
                                .with_requires_grad(true),
                            Tensor::full(&[3, 5], 5.0, Device::Cpu)
                                .unwrap()
                                .with_requires_grad(true),
                            Tensor::full(&[3], -2.0, Device::Cpu)
                                .unwrap()
                                .with_requires_grad(true),
                            -9.0,
                        )
                        .unwrap()
                    };

                    let mut fsdp = FullyShardedDataParallel::new(model, pg, strategy).unwrap();
                    // Named buffers must be broadcast from rank 0.
                    assert_close(
                        "step_buf",
                        &fsdp.module().step_buf.to_f32_vec().unwrap(),
                        &[4.25, 4.25],
                        1e-6,
                    );
                    if strategy == ShardingStrategy::FullShard {
                        assert!(!fsdp.is_unsharded());
                        for p in fsdp.module().parameters() {
                            assert_eq!(
                                p.device(),
                                Device::Meta,
                                "resharded FullShard module param must be on Device::Meta"
                            );
                        }
                        assert_eq!(live_module_param_bytes(fsdp.module()), 0);
                        assert!(fsdp.sharded_param_bytes() < fsdp.full_param_bytes());
                        assert!(fsdp.sharded_memory_bytes() < fsdp.full_memory_bytes());
                    }

                    let mut final_loss = 0.0f32;
                    for _ in 0..steps {
                        let pred = fsdp.forward(&xs[r]).unwrap();
                        if strategy == ShardingStrategy::FullShard {
                            assert!(fsdp.is_unsharded());
                            for p in fsdp.module().parameters() {
                                assert_eq!(p.device(), Device::Cpu);
                            }
                            let expected_unsharded = fsdp
                                .sharded_state_dict()
                                .values()
                                .map(tensor_physical_bytes)
                                .sum::<usize>()
                                + fsdp.full_param_bytes();
                            assert_eq!(
                                fsdp.sharded_param_bytes(),
                                expected_unsharded,
                                "unsharded FullShard must hold strictly P + P/W (zero double-allocation)"
                            );
                        }
                        let loss = mse_loss(&pred, &ys[r]).unwrap();
                        let avg_loss = loss.detach().clone_tensor().unwrap();
                        all_reduce(fsdp.pg(), &avg_loss, DistReduceOp::Avg, false).unwrap();
                        final_loss = avg_loss.item_f32().unwrap();

                        loss.backward().unwrap();
                        fsdp.post_backward_and_reshard().unwrap();
                        assert!(fsdp.sharded_grad_bytes() < fsdp.full_param_bytes());
                        if strategy == ShardingStrategy::FullShard {
                            assert!(!fsdp.is_unsharded());
                            for p in fsdp.module().parameters() {
                                assert_eq!(p.device(), Device::Meta);
                                assert!(p.grad().is_none());
                            }
                            assert_eq!(live_module_param_bytes(fsdp.module()), 0);
                            assert!(fsdp.sharded_param_bytes() < fsdp.full_param_bytes());
                        }
                        fsdp.step_adamw(adam_cfg).unwrap();
                    }

                    assert_eq!(fsdp.step_count(), steps);
                    let sharded_mem = fsdp.sharded_memory_bytes();
                    let full_mem = fsdp.full_memory_bytes();
                    assert!(
                        sharded_mem < full_mem,
                        "{backend}/{strategy}: expected sharded_memory_bytes ({sharded_mem}) < full_memory_bytes ({full_mem})"
                    );

                    // Verify sharded_state_dict contains strictly 1/W padded local shards.
                    let sharded_sd = fsdp.sharded_state_dict();
                    assert_eq!(sharded_sd["fc1.weight"].dims(), &[10]); // ceil(20 / 2)
                    assert_eq!(sharded_sd["fc1.bias"].dims(), &[3]); // ceil(5 / 2)
                    assert_eq!(sharded_sd["fc2.weight"].dims(), &[8]); // ceil(15 / 2)
                    assert_eq!(sharded_sd["fc2.bias"].dims(), &[2]); // ceil(3 / 2)

                    let full_sd = fsdp.full_state_dict().unwrap();
                    (
                        final_loss,
                        full_sd["fc1.weight"].to_f32_vec().unwrap(),
                        full_sd["fc1.bias"].to_f32_vec().unwrap(),
                        full_sd["fc2.weight"].to_f32_vec().unwrap(),
                        full_sd["fc2.bias"].to_f32_vec().unwrap(),
                    )
                });

                // All ranks must produce bit-identical full state dicts and matching losses.
                assert_eq!(rank_results[0].1, rank_results[1].1);
                assert_eq!(rank_results[0].2, rank_results[1].2);
                assert_eq!(rank_results[0].3, rank_results[1].3);
                assert_eq!(rank_results[0].4, rank_results[1].4);

                assert!(
                    (rank_results[0].0 - ref_final_loss).abs() <= 1e-5,
                    "{backend}/{strategy}: loss {} vs ref {ref_final_loss}",
                    rank_results[0].0
                );
                assert_close(
                    &format!("{backend}/{strategy} w1"),
                    &rank_results[0].1,
                    &ref_w1,
                    1e-5,
                );
                assert_close(
                    &format!("{backend}/{strategy} b1"),
                    &rank_results[0].2,
                    &ref_b1,
                    1e-5,
                );
                assert_close(
                    &format!("{backend}/{strategy} w2"),
                    &rank_results[0].3,
                    &ref_w2,
                    1e-5,
                );
                assert_close(
                    &format!("{backend}/{strategy} b2"),
                    &rank_results[0].4,
                    &ref_b2,
                    1e-5,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn fsdp_sgd_and_frozen_param_handling_inproc_and_tcp() -> FireResult<()> {
        let w1_init = Tensor::deterministic_sin(&[6, 3], 720.0, 0.5, Device::Cpu)?;
        let b1_init = Tensor::deterministic_sin(&[6], 721.0, 0.2, Device::Cpu)?;
        let w2_init = Tensor::deterministic_sin(&[2, 6], 722.0, 0.5, Device::Cpu)?;
        let b2_init = Tensor::deterministic_sin(&[2], 723.0, 0.2, Device::Cpu)?;

        let x0 = Tensor::deterministic_sin(&[2, 3], 724.0, 0.8, Device::Cpu)?;
        let x1 = Tensor::deterministic_sin(&[2, 3], 725.0, 0.8, Device::Cpu)?;
        let y0 = Tensor::deterministic_sin(&[2, 2], 726.0, 0.6, Device::Cpu)?;
        let y1 = Tensor::deterministic_sin(&[2, 2], 727.0, 0.6, Device::Cpu)?;

        let lr = 0.08f32;
        let wd = 0.02f32;
        let steps = 2usize;

        // Single-rank reference SGD with `b2` frozen (`requires_grad = false`).
        let ref_model = TwoLayerMlp::new(
            w1_init.clone_tensor()?.with_requires_grad(true),
            b1_init.clone_tensor()?.with_requires_grad(true),
            w2_init.clone_tensor()?.with_requires_grad(true),
            b2_init.clone_tensor()?.with_requires_grad(false),
            1.0,
        )?;
        let mut ref_opt = Sgd::new(ref_model.parameters(), lr, 0.0, wd);
        let inv_ws = Tensor::full(&[], 0.5, Device::Cpu)?;
        for _ in 0..steps {
            ref_opt.zero_grad();
            let l0 = mse_loss(&ref_model.forward(&x0)?, &y0)?.mul(&inv_ws)?;
            let l1 = mse_loss(&ref_model.forward(&x1)?, &y1)?.mul(&inv_ws)?;
            l0.add(&l1)?.backward()?;
            ref_opt.step()?;
        }
        let ref_w1 = ref_model.fc1.weight().to_f32_vec()?;
        let ref_w2 = ref_model.fc2.weight().to_f32_vec()?;
        let ref_b2 = ref_model.fc2.bias().expect("b2").to_f32_vec()?;

        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            for strategy in [ShardingStrategy::FullShard, ShardingStrategy::ShardGradOp] {
                let groups = make_groups(backend, 2)?;
                let xs = Arc::new(vec![x0.clone_tensor()?, x1.clone_tensor()?]);
                let ys = Arc::new(vec![y0.clone_tensor()?, y1.clone_tensor()?]);
                let w1_c = w1_init.clone_tensor()?;
                let b1_c = b1_init.clone_tensor()?;
                let w2_c = w2_init.clone_tensor()?;
                let b2_c = b2_init.clone_tensor()?;

                let out = run_ranks(groups, move |pg| {
                    let r = pg.rank();
                    let model = TwoLayerMlp::new(
                        w1_c.clone_tensor().unwrap().with_requires_grad(true),
                        b1_c.clone_tensor().unwrap().with_requires_grad(true),
                        w2_c.clone_tensor().unwrap().with_requires_grad(true),
                        b2_c.clone_tensor().unwrap().with_requires_grad(false),
                        1.0,
                    )
                    .unwrap();
                    let mut fsdp = FullyShardedDataParallel::new(model, pg, strategy).unwrap();
                    for _ in 0..steps {
                        let pred = fsdp.forward(&xs[r]).unwrap();
                        let loss = mse_loss(&pred, &ys[r]).unwrap();
                        loss.backward().unwrap();
                        fsdp.post_backward_and_reshard().unwrap();
                        fsdp.step_sgd(lr, wd).unwrap();
                    }
                    assert!(fsdp.sharded_memory_bytes() < fsdp.full_memory_bytes());
                    let sd = fsdp.full_state_dict().unwrap();
                    (
                        sd["fc1.weight"].to_f32_vec().unwrap(),
                        sd["fc2.weight"].to_f32_vec().unwrap(),
                        sd["fc2.bias"].to_f32_vec().unwrap(),
                    )
                });

                assert_eq!(out[0], out[1]);
                assert_close(
                    &format!("sgd {backend}/{strategy} w1"),
                    &out[0].0,
                    &ref_w1,
                    1e-5,
                );
                assert_close(
                    &format!("sgd {backend}/{strategy} w2"),
                    &out[0].1,
                    &ref_w2,
                    1e-5,
                );
                assert_close(
                    &format!("sgd {backend}/{strategy} frozen b2"),
                    &out[0].2,
                    &ref_b2,
                    1e-6,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn fsdp_strategy_parsing_and_invalid_hyperparams() -> FireResult<()> {
        assert_eq!(
            ShardingStrategy::parse("full_shard")?,
            ShardingStrategy::FullShard
        );
        assert_eq!(
            ShardingStrategy::parse("shard_grad_op")?,
            ShardingStrategy::ShardGradOp
        );
        assert!(matches!(
            ShardingStrategy::parse("hybrid_invalid"),
            Err(FireError::InvalidArgument(_))
        ));

        let pg = ProcessGroup::init_inproc(1)?.remove(0);
        let lin = Linear::new(4, 3, true, 99, Device::Cpu)?;
        let mut fsdp = FullyShardedDataParallel::new(lin, pg, ShardingStrategy::FullShard)?;
        assert!(matches!(
            fsdp.step_sgd(-0.1, 0.0),
            Err(FireError::InvalidArgument(_))
        ));
        let bad_adam = AdamWConfig {
            lr: -1.0,
            ..AdamWConfig::default()
        };
        assert!(matches!(
            fsdp.step_adamw(bad_adam),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    struct TiedWeightMlp {
        shared_w: Tensor,
        bias: Tensor,
    }

    impl Module for TiedWeightMlp {
        fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
            let h = x.matmul(&self.shared_w.t()?)?.relu()?;
            h.matmul(&self.shared_w)?.add(&self.bias)
        }

        fn parameters(&self) -> Vec<Tensor> {
            vec![self.shared_w.clone(), self.bias.clone()]
        }

        fn named_parameters(&self) -> Vec<(String, Tensor)> {
            // Two distinct keys intentionally share the exact same tied `Tensor`.
            vec![
                ("in_proj.weight".into(), self.shared_w.clone()),
                ("out_proj.weight".into(), self.shared_w.clone()),
                ("bias".into(), self.bias.clone()),
            ]
        }
    }

    #[test]
    fn fsdp_tied_parameters_preserve_gradients_and_match_single_rank() -> FireResult<()> {
        let w_init = Tensor::deterministic_sin(&[4, 4], 730.0, 0.5, Device::Cpu)?;
        let b_init = Tensor::deterministic_sin(&[4], 731.0, 0.2, Device::Cpu)?;
        let x0 = Tensor::deterministic_sin(&[2, 4], 732.0, 0.8, Device::Cpu)?;
        let x1 = Tensor::deterministic_sin(&[2, 4], 733.0, 0.8, Device::Cpu)?;
        let y0 = Tensor::deterministic_sin(&[2, 4], 734.0, 0.6, Device::Cpu)?;
        let y1 = Tensor::deterministic_sin(&[2, 4], 735.0, 0.6, Device::Cpu)?;

        let adam_cfg = AdamWConfig {
            lr: 0.05,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        };
        let steps = 3usize;
        let inv_ws = Tensor::full(&[], 0.5, Device::Cpu)?;

        // Single-rank tied-weight reference (each unique parameter stepped once per step).
        let ref_model = TiedWeightMlp {
            shared_w: w_init.clone_tensor()?.with_requires_grad(true),
            bias: b_init.clone_tensor()?.with_requires_grad(true),
        };
        let mut ref_opt = AdamW::new(ref_model.parameters(), adam_cfg);
        for _ in 0..steps {
            ref_opt.zero_grad();
            let l0 = mse_loss(&ref_model.forward(&x0)?, &y0)?.mul(&inv_ws)?;
            let l1 = mse_loss(&ref_model.forward(&x1)?, &y1)?.mul(&inv_ws)?;
            l0.add(&l1)?.backward()?;
            ref_opt.step()?;
        }
        let ref_w = ref_model.shared_w.to_f32_vec()?;
        let ref_b = ref_model.bias.to_f32_vec()?;

        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            for strategy in [ShardingStrategy::FullShard, ShardingStrategy::ShardGradOp] {
                let groups = make_groups(backend, 2)?;
                let xs = Arc::new(vec![x0.clone_tensor()?, x1.clone_tensor()?]);
                let ys = Arc::new(vec![y0.clone_tensor()?, y1.clone_tensor()?]);
                let w_c = w_init.clone_tensor()?;
                let b_c = b_init.clone_tensor()?;

                let out = run_ranks(groups, move |pg| {
                    let r = pg.rank();
                    let model = TiedWeightMlp {
                        shared_w: w_c.clone_tensor().unwrap().with_requires_grad(true),
                        bias: b_c.clone_tensor().unwrap().with_requires_grad(true),
                    };
                    let mut fsdp = FullyShardedDataParallel::new(model, pg, strategy).unwrap();
                    if strategy == ShardingStrategy::FullShard {
                        assert_eq!(fsdp.module().shared_w.device(), Device::Meta);
                        assert_eq!(fsdp.module().bias.device(), Device::Meta);
                        assert!(fsdp.sharded_memory_bytes() < fsdp.full_memory_bytes());
                    }

                    for _ in 0..steps {
                        let pred = fsdp.forward(&xs[r]).unwrap();
                        let loss = mse_loss(&pred, &ys[r]).unwrap();
                        loss.backward().unwrap();
                        fsdp.post_backward_and_reshard().unwrap();
                        if strategy == ShardingStrategy::FullShard {
                            assert_eq!(fsdp.module().shared_w.device(), Device::Meta);
                            assert_eq!(fsdp.module().bias.device(), Device::Meta);
                        }
                        fsdp.step_adamw(adam_cfg).unwrap();
                    }

                    assert!(fsdp.sharded_memory_bytes() < fsdp.full_memory_bytes());
                    let sd = fsdp.full_state_dict().unwrap();
                    (
                        sd["in_proj.weight"].to_f32_vec().unwrap(),
                        sd["out_proj.weight"].to_f32_vec().unwrap(),
                        sd["bias"].to_f32_vec().unwrap(),
                    )
                });

                assert_eq!(out[0], out[1]);
                // Both tied keys must remain bit-identical and match the single-rank reference.
                assert_eq!(out[0].0, out[0].1);
                assert_close(
                    &format!("tied {backend}/{strategy} w"),
                    &out[0].0,
                    &ref_w,
                    1e-5,
                );
                assert_close(
                    &format!("tied {backend}/{strategy} b"),
                    &out[0].2,
                    &ref_b,
                    1e-5,
                );
            }
        }
        Ok(())
    }
}
