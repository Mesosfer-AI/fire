//! FSDP2 configuration, CPU offload policy, and per-parameter shard lifecycle helpers.

use std::fmt;
use std::sync::{Arc, Mutex};

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::collectives::all_gather_into_tensor;
use crate::group::ProcessGroup;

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

/// Configuration for FSDP2 per-parameter sharding ([`Fsdp2Module`](super::Fsdp2Module) / [`fully_shard`](super::fully_shard)).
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
pub(super) struct ParamShardState {
    pub(super) local_param_shard: Tensor,
    pub(super) local_grad_shard: Option<Tensor>,
    pub(super) is_unsharded: bool,
}

/// Per-parameter FSDP2 shard managing one registered parameter tensor's lifecycle between
/// zero-byte `Device::Meta`, compute-device full materialization, and (optionally pinned CPU)
/// `1 / W` persistent storage.
pub struct Fsdp2ParamShard {
    pub(super) name: String,
    pub(super) aliases: Vec<String>,
    pub(super) param: Tensor,
    shape: Shape,
    pub(super) numel: usize,
    pub(super) shard_len: usize,
    pub(super) padded_numel: usize,
    pub(super) dtype: DType,
    pub(super) compute_device: Device,
    pub(super) offload_policy: Option<CPUOffloadPolicy>,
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

    pub(super) fn set_local_grad_shard(&self, grad_shard: Option<Tensor>) -> FireResult<()> {
        let mut st = self.lock_state()?;
        st.local_grad_shard = grad_shard;
        Ok(())
    }

    pub(super) fn lock_state(&self) -> FireResult<std::sync::MutexGuard<'_, ParamShardState>> {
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

#[inline]
pub(super) fn tensor_physical_bytes(t: &Tensor) -> usize {
    if t.device() == Device::Meta {
        0
    } else {
        t.numel().saturating_mul(t.dtype().byte_size())
    }
}

pub(super) fn pad_flat_tensor(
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
pub(super) fn flatten_pad_and_slice(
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

pub(super) fn place_shard_for_storage(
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
