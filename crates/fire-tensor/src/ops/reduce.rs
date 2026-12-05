//! Differentiable dimension reductions (`sum`, `mean`, `var`, `max`, `argmax`, `sum_dims`,
//! `mean_dims`, `var_ext`, `min_dim`, `argmin`, `vector_norm`) and `softmax`/`log_softmax`.

use std::sync::Arc;

use fire_backend::ReduceOp;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, GradNode, SavedSlot, SavedTensor};
use crate::ops::amp::autocast_fp32;
use crate::ops::{scalar_const_f64_like, validate_float_dtype};
use crate::tensor::Tensor;

fn unsqueeze_reduced(t: &Tensor, dim: usize, keepdim: bool) -> FireResult<Tensor> {
    if keepdim {
        return Ok(t.clone());
    }
    let mut dims = t.dims().to_vec();
    dims.insert(dim, 1);
    t.reshape(&dims)
}

/// Resolves multi-axis reduction dimensions (negative indices allowed, duplicates rejected).
///
/// An empty `dims` slice reduces all axes and returns `Vec::new()`.
fn resolve_reduce_dims(shape: &Shape, dims: &[isize]) -> FireResult<Vec<usize>> {
    if dims.is_empty() {
        return Ok(Vec::new());
    }
    let rank = shape.rank();
    if rank == 0 {
        if dims.len() > 1 {
            return Err(FireError::InvalidArgument(format!(
                "Duplicate reduction dimensions {dims:?} for 0-D tensor"
            )));
        }
        let _ = shape.resolve_dim_or_scalar(dims[0])?;
        return Ok(Vec::new());
    }
    let mut seen = vec![false; rank];
    let mut resolved = Vec::with_capacity(dims.len());
    for &d in dims {
        let u = shape.resolve_dim(d)?;
        if seen[u] {
            return Err(FireError::InvalidArgument(format!(
                "Duplicate reduction dimension {d} (resolved {u}) for shape {shape}"
            )));
        }
        seen[u] = true;
        resolved.push(u);
    }
    resolved.sort_unstable();
    Ok(resolved)
}

/// Reshapes a reduced tensor to `input_shape` with size `1` along each axis in `reduced_axes`.
fn reshape_to_keepdim(
    t: &Tensor,
    input_shape: &Shape,
    reduced_axes: &[usize],
) -> FireResult<Tensor> {
    let rank = input_shape.rank();
    if rank == 0 {
        return Ok(t.clone());
    }
    let mut keepdim_dims = input_shape.dims().to_vec();
    for &ax in reduced_axes {
        keepdim_dims[ax] = 1;
    }
    if t.dims() == keepdim_dims.as_slice() {
        return Ok(t.clone());
    }
    t.reshape(&keepdim_dims)
}

/// Product of sizes along all `reduced_axes` (`1` for a 0-D scalar or empty axis list).
fn reduced_count(input_shape: &Shape, reduced_axes: &[usize]) -> usize {
    if input_shape.rank() == 0 {
        return 1;
    }
    reduced_axes
        .iter()
        .map(|&ax| input_shape.dims()[ax])
        .product()
}

/// Elementwise sign (`-1`, `0`, `+1`, preserving `NaN`) across all float dtypes and devices.
fn tensor_sign(x: &Tensor) -> FireResult<Tensor> {
    let pos = x.gt_scalar(0.0)?;
    let neg = x.lt_scalar(0.0)?;
    let ones = Tensor::ones_like(x)?;
    let neg_ones = Tensor::full_like(x, -1.0)?;
    let zeros = Tensor::zeros_like(x)?;
    let signed = Tensor::where_cond(&neg, &neg_ones, &Tensor::where_cond(&pos, &ones, &zeros)?)?;
    Tensor::where_cond(&x.isnan()?, x, &signed)
}

struct SumMeanBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    dim: usize,
    keepdim: bool,
    is_mean: bool,
}

impl GradNode for SumMeanBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let expanded = unsqueeze_reduced(grad_output, self.dim, self.keepdim)?
            .expand(self.input_shape.dims())?;
        let grad_in = if self.is_mean {
            let n = self.input_shape.dims()[self.dim] as f64;
            let scale = scalar_const_f64_like(1.0 / n, &expanded)?;
            expanded.mul(&scale)?
        } else {
            expanded.contiguous()?
        };
        Ok(vec![Some(grad_in)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct VarBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    dim: usize,
    keepdim: bool,
}

impl GradNode for VarBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_x) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        let n = x.dims()[self.dim] as f64;
        let mean = x.mean_dim(self.dim as isize, true)?;
        let centered = x.sub(&mean)?;
        let g = unsqueeze_reduced(grad_output, self.dim, self.keepdim)?;
        let scale = scalar_const_f64_like(2.0 / n, x)?;
        Ok(vec![Some(g.mul(&centered)?.mul(&scale)?)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Shared index-scattering backward node for `max_dim` and `min_dim` (native dtype precision).
struct MinMaxDimBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    input_shape: Shape,
    dim: usize,
    keepdim: bool,
}

impl GradNode for MinMaxDimBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_indices) = self.state.get()?;
        let indices = saved_indices.check_and_get()?;
        if self.input_shape.rank() == 0 {
            return Ok(vec![Some(grad_output.reshape(&[])?)]);
        }
        let zeros = Tensor::zeros(
            self.input_shape.dims(),
            grad_output.dtype(),
            grad_output.device(),
        )?;
        if self.input_shape.numel() == 0 {
            return Ok(vec![Some(zeros)]);
        }
        let g = unsqueeze_reduced(grad_output, self.dim, self.keepdim)?;
        let idx = unsqueeze_reduced(indices, self.dim, self.keepdim)?;
        let dim_len = self.input_shape.dims()[self.dim];
        let mut coord_dims = vec![1usize; self.input_shape.rank()];
        coord_dims[self.dim] = dim_len;
        let coord = Tensor::arange_i64(0, dim_len as i64, 1, idx.dtype(), grad_output.device())?
            .reshape(&coord_dims)?
            .expand(self.input_shape.dims())?;
        let mask = coord.eq_tensor(&idx.expand(self.input_shape.dims())?)?;
        let gx = Tensor::where_cond(&mask, &g.expand(self.input_shape.dims())?, &zeros)?;
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct SoftmaxBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    dim: usize,
    log: bool,
}

impl GradNode for SoftmaxBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_y) = self.state.get()?;
        let y = saved_y.check_and_get()?;
        let grad_in = if self.log {
            let sum_g = grad_output.sum_dim(self.dim as isize, true)?;
            grad_output.sub(&y.exp()?.mul(&sum_g)?)?
        } else {
            let dot = grad_output.mul(y)?.sum_dim(self.dim as isize, true)?;
            y.mul(&grad_output.sub(&dot)?)?
        };
        Ok(vec![Some(grad_in)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct SumMeanDimsBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    reduced_axes: Vec<usize>,
    is_mean: bool,
}

impl GradNode for SumMeanDimsBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let reshaped = reshape_to_keepdim(grad_output, &self.input_shape, &self.reduced_axes)?;
        let expanded = reshaped.expand(self.input_shape.dims())?;
        let grad_in = if self.is_mean {
            let count = reduced_count(&self.input_shape, &self.reduced_axes);
            let scale = scalar_const_f64_like(1.0 / (count.max(1) as f64), &expanded)?;
            expanded.mul(&scale)?
        } else {
            expanded.contiguous()?
        };
        Ok(vec![Some(grad_in)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct VarExtBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    reduced_axes: Vec<usize>,
    reduce_all: bool,
    correction: usize,
}

impl GradNode for VarExtBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_x) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        if x.device() == Device::Meta || x.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros(x.dims(), x.dtype(), x.device())?)]);
        }
        let mean_dims: Vec<isize> = if self.reduce_all {
            Vec::new()
        } else {
            self.reduced_axes.iter().map(|&d| d as isize).collect()
        };
        let mean = x.mean_dims(&mean_dims, true)?;
        let g = reshape_to_keepdim(grad_output, x.shape(), &self.reduced_axes)?;
        let count = reduced_count(x.shape(), &self.reduced_axes);
        if (self.reduce_all || x.rank() == 0) && self.correction >= count {
            let eq_mean = x.eq_tensor(&mean)?;
            let nan_t = Tensor::full_like(x, f64::NAN)?;
            let inf_t = Tensor::full_like(x, f64::INFINITY)?;
            let factor = Tensor::where_cond(&eq_mean, &nan_t, &inf_t)?;
            return Ok(vec![Some(factor.mul(&g)?)]);
        }
        let centered = x.sub(&mean)?;
        let denom = (count as f64) - (self.correction as f64);
        let scale = scalar_const_f64_like(2.0 / denom, x)?;
        Ok(vec![Some(g.mul(&centered)?.mul(&scale)?)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct VectorNormBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    ord: f64,
    reduced_axes: Vec<usize>,
    reduce_all: bool,
}

impl GradNode for VectorNormBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_x, saved_norm) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        let norm = saved_norm.check_and_get()?;
        if x.device() == Device::Meta || x.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros(x.dims(), x.dtype(), x.device())?)]);
        }

        let p = self.ord;
        if p == 0.0 {
            return Ok(vec![Some(Tensor::zeros_like(x)?)]);
        }
        if p.is_nan() {
            return Ok(vec![Some(Tensor::full_like(x, f64::NAN)?)]);
        }

        let g = reshape_to_keepdim(grad_output, x.shape(), &self.reduced_axes)?;
        let n = reshape_to_keepdim(norm, x.shape(), &self.reduced_axes)?;

        let dx = if p == 2.0 {
            let norm_is_zero = n.eq_scalar(0.0)?;
            let safe_n = n.masked_fill(&norm_is_zero, 1.0)?;
            let ratio = x.div(&safe_n)?.masked_fill(&norm_is_zero, 0.0)?;
            g.mul(&ratio)?
        } else if p == 1.0 {
            g.mul(&tensor_sign(x)?)?
        } else if p.is_infinite() {
            // Exact PyTorch norm_backward for +inf (max abs) and -inf (min abs),
            // including tie-splitting across multiple achieving positions and multi-axis reductions.
            let abs_x = x.abs()?;
            let mask = abs_x.eq_tensor(&n)?.logical_or(&abs_x.isnan()?)?;
            let mask_f = mask.to_dtype(x.dtype())?;
            let reduce_arg: Vec<isize> = if self.reduce_all {
                Vec::new()
            } else {
                self.reduced_axes.iter().map(|&d| d as isize).collect()
            };
            let count = mask_f.sum_dims(&reduce_arg, true)?;
            let count_is_zero = count.eq_scalar(0.0)?;
            let safe_count = count.masked_fill(&count_is_zero, 1.0)?;
            let sgn = tensor_sign(x)?;
            sgn.mul(&g.div(&safe_count)?.mul(&mask_f)?)?
        } else if p < 1.0 {
            let x_is_zero = x.eq_scalar(0.0)?;
            let abs_safe = x.abs()?.masked_fill(&x_is_zero, 1.0)?;
            let pow_x = abs_safe.pow_scalar(p - 1.0)?.masked_fill(&x_is_zero, 0.0)?;
            let self_scaled = tensor_sign(x)?.mul(&pow_x)?;
            let norm_is_zero = n.eq_scalar(0.0)?;
            let n_safe = n.masked_fill(&norm_is_zero, 1.0)?;
            let pow_n = n_safe
                .pow_scalar(1.0 - p)?
                .masked_fill(&norm_is_zero, 0.0)?;
            self_scaled.mul(&g)?.mul(&pow_n)?
        } else if p < 2.0 {
            let self_scaled = tensor_sign(x)?.mul(&x.abs()?.pow_scalar(p - 1.0)?)?;
            let norm_is_zero = n.eq_scalar(0.0)?;
            let n_safe = n.masked_fill(&norm_is_zero, 1.0)?;
            let scale_v = g
                .div(&n_safe.pow_scalar(p - 1.0)?)?
                .masked_fill(&norm_is_zero, 0.0)?;
            self_scaled.mul(&scale_v)?
        } else {
            let self_scaled = x.mul(&x.abs()?.pow_scalar(p - 2.0)?)?;
            let norm_is_zero = n.eq_scalar(0.0)?;
            let n_safe = n.masked_fill(&norm_is_zero, 1.0)?;
            let scale_v = g
                .div(&n_safe.pow_scalar(p - 1.0)?)?
                .masked_fill(&norm_is_zero, 0.0)?;
            self_scaled.mul(&scale_v)?
        };

        Ok(vec![Some(dx)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

impl Tensor {
    /// Sums elements along `dim` (supporting negative Python-style indices).
    pub fn sum_dim(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        validate_float_dtype("sum_dim", self)?;
        let d = self.shape().resolve_dim(dim)?;
        let (out_shape, out_buf) =
            self.with_view(|vx| fire_backend::run_reduce(ReduceOp::Sum, vx, d, keepdim))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(SumMeanBackward {
                input: SavedSlot::new(self.clone()),
                input_shape: self.shape().clone(),
                dim: d,
                keepdim,
                is_mean: false,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// Computes arithmetic mean along `dim`.
    pub fn mean_dim(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        validate_float_dtype("mean_dim", self)?;
        let d = self.shape().resolve_dim(dim)?;
        let (out_shape, out_buf) =
            self.with_view(|vx| fire_backend::run_reduce(ReduceOp::Mean, vx, d, keepdim))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(SumMeanBackward {
                input: SavedSlot::new(self.clone()),
                input_shape: self.shape().clone(),
                dim: d,
                keepdim,
                is_mean: true,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// Computes population variance (`unbiased = false`) along `dim`.
    pub fn var_dim(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        validate_float_dtype("var_dim", self)?;
        let d = self.shape().resolve_dim(dim)?;
        let (out_shape, out_buf) =
            self.with_view(|vx| fire_backend::run_reduce(ReduceOp::Var, vx, d, keepdim))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(VarBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(self)?)),
                dim: d,
                keepdim,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// Computes maximum values along `dim` with NaN-propagating forward/backward parity.
    pub fn max_dim(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        validate_float_dtype("max_dim", self)?;
        let d = self.shape().resolve_dim(dim)?;
        let (out_shape, val_buf, idx_buf) =
            self.with_view(|vx| fire_backend::run_max_dim(vx, d, keepdim))?;
        let indices = Self::from_storage_buffer(idx_buf, out_shape.clone(), DType::I32);
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(MinMaxDimBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(&indices)?)),
                input_shape: self.shape().clone(),
                dim: d,
                keepdim,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            val_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// Returns indices (`DType::I32`) of maximum elements along `dim` (non-differentiable).
    pub fn argmax_dim(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        let d = self.shape().resolve_dim(dim)?;
        let (out_shape, out_buf) = self.with_view(|vx| fire_backend::run_argmax(vx, d, keepdim))?;
        Ok(Self::from_storage_buffer(out_buf, out_shape, DType::I32))
    }

    /// Numerically stable softmax along `dim`.
    pub fn softmax(&self, dim: isize) -> FireResult<Self> {
        self.softmax_impl(dim, false)
    }

    /// Numerically stable log-softmax along `dim`.
    pub fn log_softmax(&self, dim: isize) -> FireResult<Self> {
        self.softmax_impl(dim, true)
    }

    fn softmax_impl(&self, dim: isize, log: bool) -> FireResult<Self> {
        let name = if log { "log_softmax" } else { "softmax" };
        let x = autocast_fp32(self)?;
        validate_float_dtype(name, &x)?;
        let d = x.shape().resolve_dim(dim)?;
        let out_buf = x.with_view(|vx| fire_backend::run_softmax(vx, d, log))?;
        let raw_out = Self::from_storage_buffer(out_buf, x.shape().clone(), x.dtype());

        if !is_grad_enabled() || !x.requires_grad() {
            return Ok(raw_out);
        }
        let node = SoftmaxBackward {
            state: SavedSlot::new((x, SavedTensor::save(&raw_out)?)),
            dim: d,
            log,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    }

    /// Sums elements over `dims` (`dims: &[]` reduces all axes; negative dims supported).
    pub fn sum_dims(&self, dims: &[isize], keepdim: bool) -> FireResult<Self> {
        self.reduce_dims_impl(ReduceOp::Sum, dims, keepdim, "sum_dims")
    }

    /// Computes arithmetic mean over `dims` (`dims: &[]` reduces all axes; negative dims supported).
    pub fn mean_dims(&self, dims: &[isize], keepdim: bool) -> FireResult<Self> {
        self.reduce_dims_impl(ReduceOp::Mean, dims, keepdim, "mean_dims")
    }

    fn reduce_dims_impl(
        &self,
        op: ReduceOp,
        dims: &[isize],
        keepdim: bool,
        name: &str,
    ) -> FireResult<Self> {
        validate_float_dtype(name, self)?;
        let resolved = resolve_reduce_dims(self.shape(), dims)?;
        let (out_shape, out_buf) =
            self.with_view(|vx| fire_backend::run_reduce_dims(op, vx, &resolved, keepdim))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            let reduced_axes = if dims.is_empty() {
                (0..self.rank()).collect()
            } else {
                resolved
            };
            Some(Arc::new(SumMeanDimsBackward {
                input: SavedSlot::new(self.clone()),
                input_shape: self.shape().clone(),
                reduced_axes,
                is_mean: matches!(op, ReduceOp::Mean),
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// Computes variance over `dims` (`dims: &[]` reduces all axes) with Bessel `correction`.
    pub fn var_ext(&self, dims: &[isize], correction: usize, keepdim: bool) -> FireResult<Self> {
        validate_float_dtype("var_ext", self)?;
        let resolved = resolve_reduce_dims(self.shape(), dims)?;
        let (out_shape, out_buf) =
            self.with_view(|vx| fire_backend::run_var_ext(vx, &resolved, correction, keepdim))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            let reduce_all = dims.is_empty();
            let reduced_axes = if reduce_all {
                (0..self.rank()).collect()
            } else {
                resolved
            };
            Some(Arc::new(VarExtBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(self)?)),
                reduced_axes,
                reduce_all,
                correction,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// Computes minimum values and `I32` argmin indices along `dim` (differentiable wrt values).
    pub fn min_dim(&self, dim: isize, keepdim: bool) -> FireResult<(Self, Self)> {
        validate_float_dtype("min_dim", self)?;
        let d = self.shape().resolve_dim(dim)?;
        let (out_shape, val_buf, idx_buf) =
            self.with_view(|vx| fire_backend::run_min_dim(vx, d, keepdim))?;
        let indices = Self::from_storage_buffer(idx_buf, out_shape.clone(), DType::I32);
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(MinMaxDimBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(&indices)?)),
                input_shape: self.shape().clone(),
                dim: d,
                keepdim,
            }))
        } else {
            None
        };
        let values = Self::from_buffer_with_grad(val_buf, out_shape, self.dtype(), grad_fn);
        Ok((values, indices))
    }

    /// Returns indices (`DType::I32`) of minimum elements along `dim` (non-differentiable).
    pub fn argmin(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        validate_float_dtype("argmin", self)?;
        let d = self.shape().resolve_dim(dim)?;
        let (out_shape, out_buf) = self.with_view(|vx| fire_backend::run_argmin(vx, d, keepdim))?;
        Ok(Self::from_storage_buffer(out_buf, out_shape, DType::I32))
    }

    /// Computes Lp / Inf vector norm over `dims` (`dims: &[]` reduces all axes), matching
    /// `torch.linalg.vector_norm`.
    pub fn vector_norm(&self, ord: f64, dims: &[isize], keepdim: bool) -> FireResult<Self> {
        validate_float_dtype("vector_norm", self)?;
        let resolved = resolve_reduce_dims(self.shape(), dims)?;
        let (out_shape, out_buf) =
            self.with_view(|vx| fire_backend::run_lp_norm(vx, ord, &resolved, keepdim))?;
        let raw_out = Self::from_storage_buffer(out_buf, out_shape, self.dtype());
        if !is_grad_enabled() || !self.requires_grad() {
            return Ok(raw_out);
        }
        let reduce_all = dims.is_empty();
        let reduced_axes = if reduce_all {
            (0..self.rank()).collect()
        } else {
            resolved
        };
        let node = VectorNormBackward {
            state: SavedSlot::new((
                self.clone(),
                SavedTensor::save(self)?,
                SavedTensor::save(&raw_out)?,
            )),
            ord,
            reduced_axes,
            reduce_all,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    }
}
