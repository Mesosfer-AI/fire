//! Megatron-LM tensor-parallel linear layers and sequence-parallel normalization layers.

use std::sync::Arc;

use fire_nn::Module;
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

use super::mesh_dtensor::{
    all_gather_along_dim, copy_to_tp_region, gather_from_tp_region, reduce_from_tp_region,
    scatter_to_tp_region, validate_divisible,
};
use crate::collectives::all_reduce;
use crate::group::{DistReduceOp, ProcessGroup};
use crate::pipeline_ckpt::convert_module_tensor;

/// All-gathers an optional gradient across `pg` along `dim` without deadlocking if only a subset
/// of ranks hold a gradient (`None` across all ranks returns `Ok(None)`).
fn all_gather_optional_grad(
    param: &Tensor,
    dim: usize,
    pg: &Arc<ProcessGroup>,
) -> FireResult<Option<Tensor>> {
    let ws = pg.world_size();
    let has_local = param.grad().is_some();
    let any_grad = if ws > 1 {
        let mask = Tensor::from_bytes(&[u8::from(has_local)], &[1], DType::U8, Device::Cpu)?;
        all_reduce(pg, &mask, DistReduceOp::Max, false)?;
        mask.to_bytes()?.first().copied().unwrap_or(0) != 0
    } else {
        has_local
    };
    if !any_grad {
        return Ok(None);
    }
    let g = match param.grad() {
        Some(g) => g,
        None => Tensor::zeros_like(param)?,
    };
    Ok(Some(all_gather_along_dim(&g, dim, pg)?))
}

pub(super) fn linear_matmul_nd(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> FireResult<Tensor> {
    let wt = weight.t()?;
    if x.rank() == 2 {
        let y = x.matmul(&wt)?;
        return match bias {
            Some(b) => y.add(b),
            None => Ok(y),
        };
    }
    let in_features = weight.dims()[1];
    let out_features = weight.dims()[0];
    let leading = &x.dims()[..x.rank() - 1];
    let rows: usize = leading.iter().copied().product();
    let x2d = x.reshape(&[rows, in_features])?;
    let mut y2d = x2d.matmul(&wt)?;
    if let Some(b) = bias {
        y2d = y2d.add(b)?;
    }
    let mut out_dims = Vec::with_capacity(x.rank());
    out_dims.extend_from_slice(leading);
    out_dims.push(out_features);
    y2d.reshape(&out_dims)
}

/// Column-parallel linear layer (`Megatron-LM` `ColumnParallelLinear`).
///
/// Shards `weight [out_features, in_features]` along dim 0 into `[out_features / W, in_features]`
/// and optional `bias` into `[out_features / W]`. Forward wraps `x` in [`copy_to_tp_region`]
/// (`f` operator) so backward sums partial input gradients across all TP ranks, and optionally
/// gathers the output across the trailing dimension via [`gather_from_tp_region`].
#[derive(Debug, Clone)]
pub struct ColwiseParallelLinear {
    weight: Tensor,
    bias: Option<Tensor>,
    pg: Arc<ProcessGroup>,
    in_features: usize,
    out_features: usize,
    gather_output: bool,
}

impl ColwiseParallelLinear {
    /// Creates a new `ColwiseParallelLinear` with deterministic Kaiming-style normal weights
    /// (`out_features % world_size == 0`, else `FireError::InvalidArgument`).
    pub fn new(
        in_features: usize,
        out_features: usize,
        bias: bool,
        seed: u64,
        device: Device,
        pg: Arc<ProcessGroup>,
        gather_output: bool,
    ) -> FireResult<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(FireError::InvalidArgument(format!(
                "ColwiseParallelLinear dimensions must be > 0, got in_features={in_features}, out_features={out_features}"
            )));
        }
        validate_divisible("ColwiseParallelLinear", out_features, pg.world_size(), 0)?;
        let out_local = out_features / pg.world_size();
        let rank = pg.rank();
        let weight = if device == Device::Meta {
            Tensor::zeros(&[out_local, in_features], DType::F32, Device::Meta)?
                .with_requires_grad(true)
        } else {
            let scale = 1.0 / (in_features as f32).sqrt();
            let mut rng = Generator::new(seed);
            let total = out_features.checked_mul(in_features).ok_or_else(|| {
                FireError::InvalidArgument("ColwiseParallelLinear weight size overflow".into())
            })?;
            let start = rank * out_local * in_features;
            let end = start + out_local * in_features;
            let mut local_vals = Vec::with_capacity(out_local * in_features);
            for i in 0..total {
                let v = rng.next_normal_f32() * scale;
                if i >= start && i < end {
                    local_vals.push(v);
                }
            }
            Tensor::from_f32(&local_vals, &[out_local, in_features], device)?
                .with_requires_grad(true)
        };
        let bias_tensor = if bias {
            Some(Tensor::zeros(&[out_local], DType::F32, device)?.with_requires_grad(true))
        } else {
            None
        };
        Ok(Self {
            weight,
            bias: bias_tensor,
            pg,
            in_features,
            out_features,
            gather_output,
        })
    }

    /// Shards full `weight [out_features, in_features]` (and optional `bias [out_features]`)
    /// across `pg` along dim 0, validating `out_features % world_size == 0`.
    pub fn from_full_tensors(
        weight: &Tensor,
        bias: Option<&Tensor>,
        pg: Arc<ProcessGroup>,
        gather_output: bool,
    ) -> FireResult<Self> {
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "ColwiseParallelLinear weight must be 2D [out_features, in_features], got {}",
                weight.shape()
            )));
        }
        let out_features = weight.dims()[0];
        let in_features = weight.dims()[1];
        if out_features == 0 || in_features == 0 {
            return Err(FireError::InvalidArgument(format!(
                "ColwiseParallelLinear weight dimensions must be > 0, got {}",
                weight.shape()
            )));
        }
        validate_divisible("ColwiseParallelLinear", out_features, pg.world_size(), 0)?;

        if let Some(b) = bias {
            if b.rank() != 1 || b.dims()[0] != out_features {
                return Err(FireError::ShapeMismatch(format!(
                    "ColwiseParallelLinear bias expected shape [{out_features}], got {}",
                    b.shape()
                )));
            }
            if b.device() != weight.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "ColwiseParallelLinear bias device {} differs from weight device {}",
                    b.device(),
                    weight.device()
                )));
            }
            if b.dtype() != weight.dtype() {
                return Err(FireError::DTypeMismatch(format!(
                    "ColwiseParallelLinear bias dtype {} differs from weight dtype {}",
                    b.dtype(),
                    weight.dtype()
                )));
            }
        }

        let ws = pg.world_size();
        let rank = pg.rank();
        let out_local = out_features / ws;
        let start = rank * out_local;

        let w_local = no_grad(|| weight.narrow(0, start, out_local)?.clone_tensor())?
            .with_requires_grad(weight.requires_grad());
        let b_local = match bias {
            Some(b) => Some(
                no_grad(|| b.narrow(0, start, out_local)?.clone_tensor())?
                    .with_requires_grad(b.requires_grad()),
            ),
            None => None,
        };

        Ok(Self {
            weight: w_local,
            bias: b_local,
            pg,
            in_features,
            out_features,
            gather_output,
        })
    }

    /// Constructs a `ColwiseParallelLinear` directly from already-sharded local tensors.
    pub fn from_local_tensors(
        weight: Tensor,
        bias: Option<Tensor>,
        pg: Arc<ProcessGroup>,
        gather_output: bool,
    ) -> FireResult<Self> {
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "ColwiseParallelLinear local weight must be 2D, got {}",
                weight.shape()
            )));
        }
        let out_local = weight.dims()[0];
        let in_features = weight.dims()[1];
        if out_local == 0 || in_features == 0 {
            return Err(FireError::InvalidArgument(format!(
                "ColwiseParallelLinear local weight dimensions must be > 0, got {}",
                weight.shape()
            )));
        }
        if let Some(ref b) = bias {
            if b.rank() != 1 || b.dims()[0] != out_local {
                return Err(FireError::ShapeMismatch(format!(
                    "ColwiseParallelLinear local bias expected [{out_local}], got {}",
                    b.shape()
                )));
            }
            if b.device() != weight.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "ColwiseParallelLinear bias device {} differs from weight device {}",
                    b.device(),
                    weight.device()
                )));
            }
        }
        let out_features = out_local.checked_mul(pg.world_size()).ok_or_else(|| {
            FireError::InvalidArgument("ColwiseParallelLinear out_features overflow".into())
        })?;
        Ok(Self {
            weight,
            bias,
            pg,
            in_features,
            out_features,
            gather_output,
        })
    }

    /// Runs `copy_to_tp_region(x)` -> local `x @ w_local^T + b_local` -> optional
    /// `gather_from_tp_region(..., last_dim)`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "ColwiseParallelLinear expects rank >= 2 input [..., {}], got {}",
                self.in_features,
                x.shape()
            )));
        }
        if x.dims()[x.rank() - 1] != self.in_features {
            return Err(FireError::ShapeMismatch(format!(
                "ColwiseParallelLinear input trailing dim {} does not match in_features {}",
                x.dims()[x.rank() - 1],
                self.in_features
            )));
        }
        if x.device() != self.weight.device() {
            return Err(FireError::DeviceMismatch(format!(
                "ColwiseParallelLinear input on {} does not match weight on {}",
                x.device(),
                self.weight.device()
            )));
        }

        let x_in = copy_to_tp_region(x, Arc::clone(&self.pg))?;
        let y = linear_matmul_nd(&x_in, &self.weight, self.bias.as_ref())?;
        if self.gather_output {
            let last_dim = y.rank() - 1;
            gather_from_tp_region(&y, last_dim, Arc::clone(&self.pg))
        } else {
            Ok(y)
        }
    }

    /// Local weight shard `[out_features / world_size, in_features]`.
    #[inline]
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Local optional bias shard `[out_features / world_size]`.
    #[inline]
    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    /// Global input feature size.
    #[inline]
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// Global output feature size across all TP ranks.
    #[inline]
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Rank-local output feature shard size (`out_features / world_size`).
    #[inline]
    pub fn local_out_features(&self) -> usize {
        self.weight.dims()[0]
    }

    /// Whether [`Self::forward`] all-gathers output across TP ranks.
    #[inline]
    pub fn gather_output(&self) -> bool {
        self.gather_output
    }

    /// Backing tensor-parallel [`ProcessGroup`].
    #[inline]
    pub fn pg(&self) -> &Arc<ProcessGroup> {
        &self.pg
    }

    /// All-gathers the full `[out_features, in_features]` weight across TP ranks along dim 0.
    pub fn full_weight(&self) -> FireResult<Tensor> {
        all_gather_along_dim(&self.weight, 0, &self.pg)
    }

    /// All-gathers `weight.grad()` across TP ranks along dim 0 into `[out_features, in_features]`.
    pub fn full_grad_weight(&self) -> FireResult<Option<Tensor>> {
        all_gather_optional_grad(&self.weight, 0, &self.pg)
    }

    /// All-gathers `bias.grad()` across TP ranks along dim 0 into `[out_features]`.
    pub fn full_grad_bias(&self) -> FireResult<Option<Tensor>> {
        let Some(b) = &self.bias else {
            return Ok(None);
        };
        all_gather_optional_grad(b, 0, &self.pg)
    }
}

impl Module for ColwiseParallelLinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ColwiseParallelLinear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        let mut p = vec![self.weight.clone()];
        if let Some(ref b) = self.bias {
            p.push(b.clone());
        }
        p
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![("weight".to_string(), self.weight.clone())];
        if let Some(ref b) = self.bias {
            p.push(("bias".to_string(), b.clone()));
        }
        p
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let weight = convert_module_tensor(&self.weight, device, dtype, true)?;
        let bias = match &self.bias {
            Some(b) => Some(convert_module_tensor(b, device, dtype, true)?),
            None => None,
        };
        self.weight = weight;
        self.bias = bias;
        Ok(())
    }
}

/// Row-parallel linear layer (`Megatron-LM` `RowParallelLinear`).
///
/// Shards `weight [out_features, in_features]` along dim 1 into `[out_features, in_features / W]`
/// and keeps optional `bias [out_features]` replicated, adding `bias` ONCE AFTER
/// [`reduce_from_tp_region`] so it is never multiplied by `world_size`.
#[derive(Debug, Clone)]
pub struct RowwiseParallelLinear {
    weight: Tensor,
    bias: Option<Tensor>,
    pg: Arc<ProcessGroup>,
    in_features: usize,
    out_features: usize,
    input_is_parallel: bool,
}

impl RowwiseParallelLinear {
    /// Creates a new `RowwiseParallelLinear` with deterministic Kaiming-style normal weights
    /// (`in_features % world_size == 0`, else `FireError::InvalidArgument`).
    pub fn new(
        in_features: usize,
        out_features: usize,
        bias: bool,
        seed: u64,
        device: Device,
        pg: Arc<ProcessGroup>,
        input_is_parallel: bool,
    ) -> FireResult<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(FireError::InvalidArgument(format!(
                "RowwiseParallelLinear dimensions must be > 0, got in_features={in_features}, out_features={out_features}"
            )));
        }
        validate_divisible("RowwiseParallelLinear", in_features, pg.world_size(), 1)?;
        let in_local = in_features / pg.world_size();
        let rank = pg.rank();
        let col_start = rank * in_local;
        let col_end = col_start + in_local;

        let weight = if device == Device::Meta {
            Tensor::zeros(&[out_features, in_local], DType::F32, Device::Meta)?
                .with_requires_grad(true)
        } else {
            let scale = 1.0 / (in_features as f32).sqrt();
            let mut rng = Generator::new(seed);
            let mut local_vals = Vec::with_capacity(out_features * in_local);
            for _row in 0..out_features {
                for col in 0..in_features {
                    let v = rng.next_normal_f32() * scale;
                    if col >= col_start && col < col_end {
                        local_vals.push(v);
                    }
                }
            }
            Tensor::from_f32(&local_vals, &[out_features, in_local], device)?
                .with_requires_grad(true)
        };
        let bias_tensor = if bias {
            Some(Tensor::zeros(&[out_features], DType::F32, device)?.with_requires_grad(true))
        } else {
            None
        };
        Ok(Self {
            weight,
            bias: bias_tensor,
            pg,
            in_features,
            out_features,
            input_is_parallel,
        })
    }

    /// Shards full `weight [out_features, in_features]` across `pg` along dim 1 (validating
    /// `in_features % world_size == 0`) and replicates optional `bias [out_features]`.
    pub fn from_full_tensors(
        weight: &Tensor,
        bias: Option<&Tensor>,
        pg: Arc<ProcessGroup>,
        input_is_parallel: bool,
    ) -> FireResult<Self> {
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "RowwiseParallelLinear weight must be 2D [out_features, in_features], got {}",
                weight.shape()
            )));
        }
        let out_features = weight.dims()[0];
        let in_features = weight.dims()[1];
        if out_features == 0 || in_features == 0 {
            return Err(FireError::InvalidArgument(format!(
                "RowwiseParallelLinear weight dimensions must be > 0, got {}",
                weight.shape()
            )));
        }
        validate_divisible("RowwiseParallelLinear", in_features, pg.world_size(), 1)?;

        if let Some(b) = bias {
            if b.rank() != 1 || b.dims()[0] != out_features {
                return Err(FireError::ShapeMismatch(format!(
                    "RowwiseParallelLinear bias expected shape [{out_features}], got {}",
                    b.shape()
                )));
            }
            if b.device() != weight.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "RowwiseParallelLinear bias device {} differs from weight device {}",
                    b.device(),
                    weight.device()
                )));
            }
            if b.dtype() != weight.dtype() {
                return Err(FireError::DTypeMismatch(format!(
                    "RowwiseParallelLinear bias dtype {} differs from weight dtype {}",
                    b.dtype(),
                    weight.dtype()
                )));
            }
        }

        let ws = pg.world_size();
        let rank = pg.rank();
        let in_local = in_features / ws;
        let start = rank * in_local;

        let w_local = no_grad(|| weight.narrow(1, start, in_local)?.clone_tensor())?
            .with_requires_grad(weight.requires_grad());
        let b_rep = match bias {
            Some(b) => Some(no_grad(|| b.clone_tensor())?.with_requires_grad(b.requires_grad())),
            None => None,
        };

        Ok(Self {
            weight: w_local,
            bias: b_rep,
            pg,
            in_features,
            out_features,
            input_is_parallel,
        })
    }

    /// Constructs a `RowwiseParallelLinear` directly from an already-sharded local weight and
    /// replicated optional bias.
    pub fn from_local_tensors(
        weight: Tensor,
        bias: Option<Tensor>,
        pg: Arc<ProcessGroup>,
        input_is_parallel: bool,
    ) -> FireResult<Self> {
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "RowwiseParallelLinear local weight must be 2D, got {}",
                weight.shape()
            )));
        }
        let out_features = weight.dims()[0];
        let in_local = weight.dims()[1];
        if out_features == 0 || in_local == 0 {
            return Err(FireError::InvalidArgument(format!(
                "RowwiseParallelLinear local weight dimensions must be > 0, got {}",
                weight.shape()
            )));
        }
        if let Some(ref b) = bias {
            if b.rank() != 1 || b.dims()[0] != out_features {
                return Err(FireError::ShapeMismatch(format!(
                    "RowwiseParallelLinear bias expected [{out_features}], got {}",
                    b.shape()
                )));
            }
            if b.device() != weight.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "RowwiseParallelLinear bias device {} differs from weight device {}",
                    b.device(),
                    weight.device()
                )));
            }
        }
        let in_features = in_local.checked_mul(pg.world_size()).ok_or_else(|| {
            FireError::InvalidArgument("RowwiseParallelLinear in_features overflow".into())
        })?;
        Ok(Self {
            weight,
            bias,
            pg,
            in_features,
            out_features,
            input_is_parallel,
        })
    }

    /// Runs optional [`scatter_to_tp_region`] (when `input_is_parallel == false`) -> local partial
    /// matmul `x_local @ w_local^T` -> [`reduce_from_tp_region`] (`all_reduce(Sum)`) -> replicated
    /// `bias` addition (applied once after reduction).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "RowwiseParallelLinear expects rank >= 2 input, got {}",
                x.shape()
            )));
        }
        if x.device() != self.weight.device() {
            return Err(FireError::DeviceMismatch(format!(
                "RowwiseParallelLinear input on {} does not match weight on {}",
                x.device(),
                self.weight.device()
            )));
        }

        let x_local = if self.input_is_parallel {
            x.clone()
        } else {
            let last_dim = x.rank() - 1;
            if x.dims()[last_dim] != self.in_features {
                return Err(FireError::ShapeMismatch(format!(
                    "RowwiseParallelLinear input trailing dim {} does not match in_features {}",
                    x.dims()[last_dim],
                    self.in_features
                )));
            }
            scatter_to_tp_region(x, last_dim, Arc::clone(&self.pg))?
        };

        let expected_local_in = self.weight.dims()[1];
        if x_local.dims()[x_local.rank() - 1] != expected_local_in {
            return Err(FireError::ShapeMismatch(format!(
                "RowwiseParallelLinear local input trailing dim {} does not match local in_features {expected_local_in}",
                x_local.dims()[x_local.rank() - 1]
            )));
        }

        let partial = linear_matmul_nd(&x_local, &self.weight, None)?;
        let reduced = reduce_from_tp_region(&partial, Arc::clone(&self.pg))?;
        match &self.bias {
            Some(b) => reduced.add(b),
            None => Ok(reduced),
        }
    }

    /// Local weight shard `[out_features, in_features / world_size]`.
    #[inline]
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Replicated optional bias `[out_features]`.
    #[inline]
    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    /// Global input feature size across all TP ranks.
    #[inline]
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// Rank-local input feature shard size (`in_features / world_size`).
    #[inline]
    pub fn local_in_features(&self) -> usize {
        self.weight.dims()[1]
    }

    /// Output feature size.
    #[inline]
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Whether [`Self::forward`] expects inputs already sharded along the last dimension.
    #[inline]
    pub fn input_is_parallel(&self) -> bool {
        self.input_is_parallel
    }

    /// Backing tensor-parallel [`ProcessGroup`].
    #[inline]
    pub fn pg(&self) -> &Arc<ProcessGroup> {
        &self.pg
    }

    /// All-gathers the full `[out_features, in_features]` weight across TP ranks along dim 1.
    pub fn full_weight(&self) -> FireResult<Tensor> {
        all_gather_along_dim(&self.weight, 1, &self.pg)
    }

    /// All-gathers `weight.grad()` across TP ranks along dim 1 into `[out_features, in_features]`.
    pub fn full_grad_weight(&self) -> FireResult<Option<Tensor>> {
        all_gather_optional_grad(&self.weight, 1, &self.pg)
    }
}

impl Module for RowwiseParallelLinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        RowwiseParallelLinear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        let mut p = vec![self.weight.clone()];
        if let Some(ref b) = self.bias {
            p.push(b.clone());
        }
        p
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![("weight".to_string(), self.weight.clone())];
        if let Some(ref b) = self.bias {
            p.push(("bias".to_string(), b.clone()));
        }
        p
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let weight = convert_module_tensor(&self.weight, device, dtype, true)?;
        let bias = match &self.bias {
            Some(b) => Some(convert_module_tensor(b, device, dtype, true)?),
            None => None,
        };
        self.weight = weight;
        self.bias = bias;
        Ok(())
    }
}

/// Sequence-Parallel RMSNorm operating on sequence-sharded activations `[B, T / W, D]`
/// with replicated `weight [D]`.
///
/// Wraps `weight` in [`copy_to_tp_region`] during [`Self::forward`] so `loss.backward()`
/// automatically all-reduces `weight.grad()` with [`DistReduceOp::Sum`] across all sequence
/// shards to match single-rank full-sequence gradients with zero manual sync calls.
#[derive(Debug, Clone)]
pub struct SequenceParallelRMSNorm {
    weight: Tensor,
    eps: f32,
    pg: Arc<ProcessGroup>,
}

impl SequenceParallelRMSNorm {
    /// Creates a `SequenceParallelRMSNorm` over trailing dimension `dim` with ones weight.
    pub fn new(dim: usize, eps: f32, device: Device, pg: Arc<ProcessGroup>) -> FireResult<Self> {
        if dim == 0 {
            return Err(FireError::InvalidArgument(
                "SequenceParallelRMSNorm dim must be > 0".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "SequenceParallelRMSNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        let weight = Tensor::ones(&[dim], DType::F32, device)?.with_requires_grad(true);
        Ok(Self { weight, eps, pg })
    }

    /// Constructs a `SequenceParallelRMSNorm` from an existing replicated 1D `weight [D]`.
    pub fn from_weight(weight: Tensor, eps: f32, pg: Arc<ProcessGroup>) -> FireResult<Self> {
        if weight.rank() != 1 || weight.dims()[0] == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "SequenceParallelRMSNorm weight must be non-empty 1D [D], got {}",
                weight.shape()
            )));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "SequenceParallelRMSNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        Ok(Self { weight, eps, pg })
    }

    /// Applies RMSNorm to sequence-sharded `x_shard [..., D]`, automatically summing `weight`
    /// gradients across all sequence-parallel ranks during `backward()`.
    pub fn forward(&self, x_shard: &Tensor) -> FireResult<Tensor> {
        if x_shard.rank() == 0 || x_shard.dims()[x_shard.rank() - 1] != self.weight.dims()[0] {
            return Err(FireError::ShapeMismatch(format!(
                "SequenceParallelRMSNorm expected trailing dim {}, got {}",
                self.weight.dims()[0],
                x_shard.shape()
            )));
        }
        let w_sync = copy_to_tp_region(&self.weight, Arc::clone(&self.pg))?;
        x_shard.rms_norm(&w_sync, self.eps)
    }

    /// Replicated `[D]` scale weight tensor.
    #[inline]
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Trailing feature dimension `D`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.weight.dims()[0]
    }

    /// Numerical stability epsilon.
    #[inline]
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// Backing sequence-parallel [`ProcessGroup`].
    #[inline]
    pub fn pg(&self) -> &Arc<ProcessGroup> {
        &self.pg
    }
}

impl Module for SequenceParallelRMSNorm {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        SequenceParallelRMSNorm::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("weight".to_string(), self.weight.clone())]
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight = convert_module_tensor(&self.weight, device, dtype, true)?;
        Ok(())
    }
}

/// Sequence-Parallel LayerNorm operating on sequence-sharded activations `[B, T / W, D]`
/// with replicated `weight [D]` and `bias [D]`.
///
/// Wraps both `weight` and `bias` in [`copy_to_tp_region`] during [`Self::forward`] so
/// `loss.backward()` automatically sums `grad_w` and `grad_b` across all sequence shards with
/// zero manual sync calls.
#[derive(Debug, Clone)]
pub struct SequenceParallelLayerNorm {
    weight: Tensor,
    bias: Tensor,
    eps: f32,
    pg: Arc<ProcessGroup>,
}

impl SequenceParallelLayerNorm {
    /// Creates a `SequenceParallelLayerNorm` over trailing dimension `dim` with ones weight and
    /// zeros bias.
    pub fn new(dim: usize, eps: f32, device: Device, pg: Arc<ProcessGroup>) -> FireResult<Self> {
        if dim == 0 {
            return Err(FireError::InvalidArgument(
                "SequenceParallelLayerNorm dim must be > 0".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "SequenceParallelLayerNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        let weight = Tensor::ones(&[dim], DType::F32, device)?.with_requires_grad(true);
        let bias = Tensor::zeros(&[dim], DType::F32, device)?.with_requires_grad(true);
        Ok(Self {
            weight,
            bias,
            eps,
            pg,
        })
    }

    /// Constructs a `SequenceParallelLayerNorm` from replicated 1D `weight [D]` and `bias [D]`.
    pub fn from_tensors(
        weight: Tensor,
        bias: Tensor,
        eps: f32,
        pg: Arc<ProcessGroup>,
    ) -> FireResult<Self> {
        if weight.rank() != 1 || bias.rank() != 1 || weight.dims()[0] != bias.dims()[0] {
            return Err(FireError::ShapeMismatch(format!(
                "SequenceParallelLayerNorm weight {} and bias {} must be matching 1D tensors",
                weight.shape(),
                bias.shape()
            )));
        }
        if weight.dims()[0] == 0 {
            return Err(FireError::InvalidArgument(
                "SequenceParallelLayerNorm dim must be > 0".into(),
            ));
        }
        if weight.device() != bias.device() {
            return Err(FireError::DeviceMismatch(format!(
                "SequenceParallelLayerNorm weight on {} differs from bias on {}",
                weight.device(),
                bias.device()
            )));
        }
        if weight.dtype() != bias.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "SequenceParallelLayerNorm weight dtype {} differs from bias dtype {}",
                weight.dtype(),
                bias.dtype()
            )));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "SequenceParallelLayerNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        Ok(Self {
            weight,
            bias,
            eps,
            pg,
        })
    }

    /// Applies LayerNorm to sequence-sharded `x_shard [..., D]`, automatically summing `weight`
    /// and `bias` gradients across all sequence-parallel ranks during `backward()`.
    pub fn forward(&self, x_shard: &Tensor) -> FireResult<Tensor> {
        if x_shard.rank() == 0 || x_shard.dims()[x_shard.rank() - 1] != self.weight.dims()[0] {
            return Err(FireError::ShapeMismatch(format!(
                "SequenceParallelLayerNorm expected trailing dim {}, got {}",
                self.weight.dims()[0],
                x_shard.shape()
            )));
        }
        let w_sync = copy_to_tp_region(&self.weight, Arc::clone(&self.pg))?;
        let b_sync = copy_to_tp_region(&self.bias, Arc::clone(&self.pg))?;
        x_shard.layer_norm(&w_sync, &b_sync, self.eps)
    }

    /// Replicated `[D]` scale weight tensor.
    #[inline]
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Replicated `[D]` shift bias tensor.
    #[inline]
    pub fn bias(&self) -> &Tensor {
        &self.bias
    }

    /// Trailing feature dimension `D`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.weight.dims()[0]
    }

    /// Numerical stability epsilon.
    #[inline]
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// Backing sequence-parallel [`ProcessGroup`].
    #[inline]
    pub fn pg(&self) -> &Arc<ProcessGroup> {
        &self.pg
    }
}

impl Module for SequenceParallelLayerNorm {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        SequenceParallelLayerNorm::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.bias.clone()]
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![
            ("weight".to_string(), self.weight.clone()),
            ("bias".to_string(), self.bias.clone()),
        ]
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let weight = convert_module_tensor(&self.weight, device, dtype, true)?;
        let bias = convert_module_tensor(&self.bias, device, dtype, true)?;
        self.weight = weight;
        self.bias = bias;
        Ok(())
    }
}
