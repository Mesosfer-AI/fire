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

/// Native OpenCL-iGPU-safe `base^exp` for non-negative `base >= 0` (zero CPU fallback).
/// At `base == 0.0`, evaluates cleanly to `zero_val` without taking `log(0)`.
fn nonneg_pow_native(base: &Tensor, exp: f64, zero_val: f64) -> FireResult<Tensor> {
    if exp == 1.0 && zero_val == 0.0 {
        return Ok(base.clone());
    }
    let is_zero = base.eq_scalar(0.0)?;
    let one = scalar_const_f64_like(1.0, base)?;
    let safe_base = Tensor::where_cond(&is_zero, &one, base)?;
    let exp_t = scalar_const_f64_like(exp, base)?;
    let powered = safe_base.log()?.mul(&exp_t)?.exp()?;
    let z_fill = scalar_const_f64_like(zero_val, base)?;
    Tensor::where_cond(&is_zero, &z_fill, &powered)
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
    saved_input_version: usize,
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
        let (x, saved_y) = self.state.get()?;
        let checked_y = saved_y.check_and_get()?;
        if is_grad_enabled() {
            if let Some(cur_ver) = x.try_storage_version() {
                if cur_ver != self.saved_input_version {
                    return Err(FireError::VersionMismatch(format!(
                        "Input tensor saved for {} higher-order backward was modified in place (saved version {}, current version {})",
                        if self.log { "log_softmax" } else { "softmax" },
                        self.saved_input_version,
                        cur_ver
                    )));
                }
            }
        }
        let y_graph;
        let y_ref = if is_grad_enabled() && x.requires_grad() {
            y_graph = checked_y.attach_grad_fn(Arc::new(SoftmaxBackward {
                state: SavedSlot::new((x.clone(), SavedTensor::save(checked_y)?)),
                saved_input_version: self.saved_input_version,
                dim: self.dim,
                log: self.log,
            }));
            &y_graph
        } else {
            checked_y
        };
        let grad_in = if self.log {
            let sum_g = grad_output.sum_dim(self.dim as isize, true)?;
            let probs = y_ref.exp()?;
            grad_output.sub(&probs.mul(&sum_g)?)?
        } else {
            let dot = grad_output.mul(y_ref)?.sum_dim(self.dim as isize, true)?;
            y_ref.mul(&grad_output.sub(&dot)?)?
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
        let count = reduced_count(x.shape(), &self.reduced_axes);
        if self.correction >= count {
            return Ok(vec![Some(Tensor::full_like(x, f64::NAN)?)]);
        }
        let mean_dims: Vec<isize> = if self.reduce_all {
            Vec::new()
        } else {
            self.reduced_axes.iter().map(|&d| d as isize).collect()
        };
        let mean = x.mean_dims(&mean_dims, true)?;
        let g = reshape_to_keepdim(grad_output, x.shape(), &self.reduced_axes)?;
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
        let (x_orig, saved_x, saved_norm) = self.state.get()?;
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
        let n = if is_grad_enabled() && x_orig.requires_grad() && p != 1.0 && !p.is_infinite() {
            let reduce_arg: Vec<isize> = if self.reduce_all {
                Vec::new()
            } else {
                self.reduced_axes.iter().map(|&d| d as isize).collect()
            };
            x.vector_norm(p, &reduce_arg, true)?
        } else {
            reshape_to_keepdim(norm, x.shape(), &self.reduced_axes)?
        };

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
        } else if p < 2.0 {
            // Covers finite p < 1.0 (negative p and 0 < p < 1) and 1.0 < p < 2.0 via native
            // log/exp powers so Device::Igpu runs with zero CPU fallback.
            let abs_x = x.abs()?;
            let pow_x = nonneg_pow_native(&abs_x, p - 1.0, 0.0)?;
            let self_scaled = tensor_sign(x)?.mul(&pow_x)?;
            let norm_is_zero = n.eq_scalar(0.0)?;
            let pow_n = nonneg_pow_native(&n, 1.0 - p, 0.0)?;
            let zero_n = scalar_const_f64_like(0.0, &n)?;
            let scale_v = Tensor::where_cond(&norm_is_zero, &zero_n, &g.mul(&pow_n)?)?;
            self_scaled.mul(&scale_v)?
        } else {
            // Smooth form for p > 2.0: x * |x|^(p - 2) * n^(1 - p) * g (zero CPU fallback on iGPU).
            let abs_x = x.abs()?;
            let pow_x = nonneg_pow_native(&abs_x, p - 2.0, 0.0)?;
            let self_scaled = x.mul(&pow_x)?;
            let norm_is_zero = n.eq_scalar(0.0)?;
            let pow_n = nonneg_pow_native(&n, 1.0 - p, 0.0)?;
            let zero_n = scalar_const_f64_like(0.0, &n)?;
            let scale_v = Tensor::where_cond(&norm_is_zero, &zero_n, &g.mul(&pow_n)?)?;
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
        if self.dtype() != DType::I16 {
            validate_float_dtype("sum_dim", self)?;
        }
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

    /// Computes maximum values along `dim` with NaN-propagating forward/backward parity
    /// across all 15 non-complex dtypes.
    pub fn max_dim(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        Ok(self.max_dim_with_indices(dim, keepdim)?.0)
    }

    /// Computes maximum values and `I64` argmax indices along `dim` (PyTorch `x.max(dim)`),
    /// differentiable wrt values.
    pub fn max_dim_with_indices(&self, dim: isize, keepdim: bool) -> FireResult<(Self, Self)> {
        if self.dtype().is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "max_dim does not support complex dtype {}",
                self.dtype()
            )));
        }
        let d = self.shape().resolve_dim(dim)?;
        let (out_shape, val_buf, idx_buf) =
            self.with_view(|vx| fire_backend::run_max_dim(vx, d, keepdim))?;
        let indices = Self::from_storage_buffer(idx_buf, out_shape.clone(), DType::I64);
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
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

    /// Computes global maximum over all elements into a 0-D scalar tensor (PyTorch `x.max()`).
    pub fn max_all(&self) -> FireResult<Self> {
        if self.dtype().is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "max does not support complex dtype {}",
                self.dtype()
            )));
        }
        if self.rank() == 0 {
            return self.clone_tensor();
        }
        self.reshape(&[self.numel()])?.max_dim(0, false)
    }

    /// Returns indices (`DType::I64`) of maximum elements along `dim` (non-differentiable).
    pub fn argmax_dim(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        let d = self.shape().resolve_dim(dim)?;
        let (out_shape, out_buf) = self.with_view(|vx| fire_backend::run_argmax(vx, d, keepdim))?;
        Ok(Self::from_storage_buffer(out_buf, out_shape, DType::I64))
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
        let saved_input_version = x.storage_version();
        let node = SoftmaxBackward {
            state: SavedSlot::new((x, SavedTensor::save(&raw_out)?)),
            saved_input_version,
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
        let i16_supported =
            self.dtype() == DType::I16 && matches!(op, ReduceOp::Sum | ReduceOp::Max);
        if !i16_supported {
            validate_float_dtype(name, self)?;
        }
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

    /// Computes minimum values and `I64` argmin indices along `dim` (differentiable wrt values)
    /// across all 15 non-complex dtypes.
    pub fn min_dim(&self, dim: isize, keepdim: bool) -> FireResult<(Self, Self)> {
        if self.dtype().is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "min_dim does not support complex dtype {}",
                self.dtype()
            )));
        }
        let d = self.shape().resolve_dim(dim)?;
        let (out_shape, val_buf, idx_buf) =
            self.with_view(|vx| fire_backend::run_min_dim(vx, d, keepdim))?;
        let indices = Self::from_storage_buffer(idx_buf, out_shape.clone(), DType::I64);
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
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

    /// Computes global minimum over all elements into a 0-D scalar tensor (PyTorch `x.min()`).
    pub fn min_all(&self) -> FireResult<Self> {
        if self.dtype().is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "min does not support complex dtype {}",
                self.dtype()
            )));
        }
        if self.rank() == 0 {
            return self.clone_tensor();
        }
        Ok(self.reshape(&[self.numel()])?.min_dim(0, false)?.0)
    }

    /// Returns indices (`DType::I64`) of minimum elements along `dim` (non-differentiable).
    pub fn argmin(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        if self.dtype() != DType::I16 {
            validate_float_dtype("argmin", self)?;
        }
        let d = self.shape().resolve_dim(dim)?;
        let (out_shape, out_buf) = self.with_view(|vx| fire_backend::run_argmin(vx, d, keepdim))?;
        Ok(Self::from_storage_buffer(out_buf, out_shape, DType::I64))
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

#[cfg(test)]
mod create_graph_tests {
    use fire_types::{Device, FireResult};

    use crate::autograd::grad_ext;
    use crate::tensor::Tensor;

    fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn reduce_sum_mean_var_softmax_second_order() -> FireResult<()> {
        // 1. y = (sum_dim(x, 1))^2.sum(): dy/dx_ij = 2 * sum_k x_ik, d/dx_ij sum(dy/dx) = 2 * N_cols
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, -1.0, 0.5, 1.5], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let s = x.sum_dim(1, false)?;
        let y = s.mul(&s)?.sum_dims(&[], false)?;
        let g1 = grad_ext(&[y], std::slice::from_ref(&x), None, false, true, false)?[0]
            .clone()
            .expect("g1");
        assert!(g1.requires_grad());
        let g2 = grad_ext(
            &[g1.sum_dims(&[], false)?],
            std::slice::from_ref(&x),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("g2");
        assert_close("sum_dim.g2", &g2.to_f32_vec()?, &[6.0; 6], 1e-5);

        // 2. mean_dims & mean_dim: y = (mean_dim(x, 1))^2.sum() => d/dx sum(dy/dx) = 2 / 3
        let xm = Tensor::from_f32(&[1.0, 2.0, 3.0, -1.0, 0.5, 1.5], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let m = xm.mean_dim(1, false)?;
        let ym = m.mul(&m)?.mean_dims(&[], false)?;
        let gm1 = grad_ext(&[ym], std::slice::from_ref(&xm), None, false, true, false)?[0]
            .clone()
            .expect("gm1");
        let gm2 = grad_ext(
            &[gm1.sum_dims(&[], false)?],
            std::slice::from_ref(&xm),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("gm2");
        // ym = 0.5 * ((mean_0)^2 + (mean_1)^2) => dy/dx_ij = (1/3)*mean_i => sum(g1) = sum(mean_i)
        // => d(sum(g1))/dx_ij = 1/3
        assert_close("mean_dim.g2", &gm2.to_f32_vec()?, &[1.0 / 3.0; 6], 1e-5);

        // 3. Softmax & log_softmax 2nd-order check against central finite differences
        let xs_vals = [0.4f32, -0.7, 1.2];
        let wg_vals = [0.3f32, -0.5, 0.8];
        let xs = Tensor::from_f32(&xs_vals, &[3], Device::Cpu)?.with_requires_grad(true);
        let wg = Tensor::from_f32(&wg_vals, &[3], Device::Cpu)?;
        let sm = xs.softmax(0)?;
        let ys = sm.mul(&sm)?.sum_dims(&[], false)?;
        let gs1 = grad_ext(&[ys], std::slice::from_ref(&xs), None, false, true, false)?[0]
            .clone()
            .expect("gs1");
        let gs2 = grad_ext(
            &[gs1.mul(&wg)?.sum_dims(&[], false)?],
            std::slice::from_ref(&xs),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("gs2")
            .to_f32_vec()?;

        let eps = 1e-3f32;
        let mut fd = vec![0.0f32; 3];
        for i in 0..3 {
            let mut xp = xs_vals;
            let mut xm_v = xs_vals;
            xp[i] += eps;
            xm_v[i] -= eps;
            let eval_g1 = |vals: &[f32]| -> FireResult<f32> {
                let t = Tensor::from_f32(vals, &[3], Device::Cpu)?.with_requires_grad(true);
                let p = t.softmax(0)?;
                let l = p.mul(&p)?.sum_dims(&[], false)?;
                let g = grad_ext(&[l], &[t], None, false, false, false)?[0]
                    .clone()
                    .expect("g");
                g.mul(&wg)?.sum_dims(&[], false)?.item_f32()
            };
            fd[i] = (eval_g1(&xp)? - eval_g1(&xm_v)?) / (2.0 * eps);
        }
        assert_close("softmax.g2_vs_fd", &gs2, &fd, 2e-3);

        // 3b. log_softmax 2nd-order check against central finite differences
        let xl = Tensor::from_f32(&xs_vals, &[3], Device::Cpu)?.with_requires_grad(true);
        let lsm = xl.log_softmax(0)?;
        let yl = lsm.mul(&lsm)?.sum_dims(&[], false)?;
        let gl1 = grad_ext(&[yl], std::slice::from_ref(&xl), None, false, true, false)?[0]
            .clone()
            .expect("gl1");
        let gl2 = grad_ext(
            &[gl1.mul(&wg)?.sum_dims(&[], false)?],
            std::slice::from_ref(&xl),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("gl2")
            .to_f32_vec()?;

        let mut fd_lsm = vec![0.0f32; 3];
        for i in 0..3 {
            let mut xp = xs_vals;
            let mut xm_v = xs_vals;
            xp[i] += eps;
            xm_v[i] -= eps;
            let eval_g1 = |vals: &[f32]| -> FireResult<f32> {
                let t = Tensor::from_f32(vals, &[3], Device::Cpu)?.with_requires_grad(true);
                let p = t.log_softmax(0)?;
                let l = p.mul(&p)?.sum_dims(&[], false)?;
                let g = grad_ext(&[l], &[t], None, false, false, false)?[0]
                    .clone()
                    .expect("g");
                g.mul(&wg)?.sum_dims(&[], false)?.item_f32()
            };
            fd_lsm[i] = (eval_g1(&xp)? - eval_g1(&xm_v)?) / (2.0 * eps);
        }
        assert_close("log_softmax.g2_vs_fd", &gl2, &fd_lsm, 2e-3);

        // 4. L2 vector_norm 2nd-order check against central finite differences
        let xn_vals = [1.2f32, -0.8, 0.5];
        let xn = Tensor::from_f32(&xn_vals, &[3], Device::Cpu)?.with_requires_grad(true);
        let yn = xn.vector_norm(2.0, &[], false)?;
        let gn1 = grad_ext(&[yn], std::slice::from_ref(&xn), None, false, true, false)?[0]
            .clone()
            .expect("gn1");
        let gn2 = grad_ext(
            &[gn1.mul(&wg)?.sum_dims(&[], false)?],
            std::slice::from_ref(&xn),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("gn2")
            .to_f32_vec()?;

        let mut fd_norm = vec![0.0f32; 3];
        for i in 0..3 {
            let mut xp = xn_vals;
            let mut xm_v = xn_vals;
            xp[i] += eps;
            xm_v[i] -= eps;
            let eval_g1 = |vals: &[f32]| -> FireResult<f32> {
                let t = Tensor::from_f32(vals, &[3], Device::Cpu)?.with_requires_grad(true);
                let l = t.vector_norm(2.0, &[], false)?;
                let g = grad_ext(&[l], &[t], None, false, false, false)?[0]
                    .clone()
                    .expect("g");
                g.mul(&wg)?.sum_dims(&[], false)?.item_f32()
            };
            fd_norm[i] = (eval_g1(&xp)? - eval_g1(&xm_v)?) / (2.0 * eps);
        }
        assert_close("vector_norm.g2_vs_fd", &gn2, &fd_norm, 2e-3);
        Ok(())
    }

    #[test]
    fn softmax_and_log_softmax_create_graph_detect_input_mutation() -> FireResult<()> {
        use fire_types::FireError;

        use crate::autograd::no_grad;

        let delta = Tensor::from_f32(&[0.1, 0.2, 0.3], &[3], Device::Cpu)?;
        for is_log in [false, true] {
            let x =
                Tensor::from_f32(&[0.5, -0.3, 1.1], &[3], Device::Cpu)?.with_requires_grad(true);
            let y = if is_log {
                x.log_softmax(0)?
            } else {
                x.softmax(0)?
            };
            let loss = y.mul(&y)?.sum_dims(&[], false)?;
            no_grad(|| x.add_scaled_(&delta, 1.0))?;
            let err = grad_ext(&[loss], &[x], None, false, true, false)
                .expect_err("expected VersionMismatch on mutated softmax input");
            assert!(matches!(err, FireError::VersionMismatch(_)));
        }
        Ok(())
    }

    #[test]
    fn var_ext_partial_reduction_count_le_correction_returns_nan_grad() -> FireResult<()> {
        // count == correction (2 == 2) and count < correction (2 < 3) on partial dim=1:
        // both rows (x != mean and x == mean) must return NaN gradients, never finite/inf.
        for correction in [2usize, 3usize] {
            let x = Tensor::from_f32(&[1.0, 3.0, 2.0, 2.0], &[2, 2], Device::Cpu)?
                .with_requires_grad(true);
            let y = x.var_ext(&[1], correction, false)?;
            assert!(y.to_f32_vec()?.iter().all(|v| v.is_nan()));
            y.sum_dims(&[], false)?.backward()?;
            let gx = x.grad().expect("var_ext grad").to_f32_vec()?;
            assert!(
                gx.iter().all(|v| v.is_nan()),
                "partial var_ext(dim=1, correction={correction}) expected all-NaN grad, got {gx:?}"
            );
        }

        // Size-1 reduced axis with correction=1 and correction=2.
        for correction in [1usize, 2usize] {
            let x = Tensor::from_f32(&[3.0, 5.0], &[2, 1], Device::Cpu)?.with_requires_grad(true);
            x.var_ext(&[1], correction, false)?
                .sum_dims(&[], false)?
                .backward()?;
            let gx = x.grad().expect("var_ext size-1 grad").to_f32_vec()?;
            assert!(
                gx.iter().all(|v| v.is_nan()),
                "size-1 partial var_ext(correction={correction}) expected all-NaN grad, got {gx:?}"
            );
        }

        // Explicit all-axes partial list (`reduce_all == false`) with count <= correction.
        let x_all =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        x_all
            .var_ext(&[0, 1], 5, false)?
            .sum_dims(&[], false)?
            .backward()?;
        let gx_all = x_all.grad().expect("explicit all-axes grad").to_f32_vec()?;
        assert!(
            gx_all.iter().all(|v| v.is_nan()),
            "explicit dims=[0,1] correction=5 expected all-NaN grad, got {gx_all:?}"
        );
        Ok(())
    }

    #[test]
    fn vector_norm_native_pow_gradcheck_and_igpu_zero_fallback() -> FireResult<()> {
        use crate::autograd::grad;
        use crate::ops::gradcheck::{gradcheck, GradcheckConfig};

        // F64 finite-difference gradcheck for all non-1/2 finite p branches.
        let x64 = Tensor::from_f64(&[1.3, -0.7, 2.1, -1.5, 0.8, 1.9], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let cfg = GradcheckConfig::default();
        for ord in [-1.0, 0.5, 1.5, 3.0] {
            gradcheck(|xs| xs[0].vector_norm(ord, &[1], false), &[&x64], cfg)?;
        }
        // Also verify zero elements do not produce NaN for ord = 1.5 and 3.0.
        let x_zero = Tensor::from_f64(&[0.0, -1.2, 2.4, 0.0, 0.0, 0.0], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        for ord in [0.5, 1.5, 3.0] {
            let y = x_zero.vector_norm(ord, &[1], false)?.sum_dims(&[], false)?;
            let gx = grad(&[&y], &[&x_zero], None, false, false)?[0]
                .as_ref()
                .expect("gx")
                .to_f64_vec()?;
            assert!(
                gx.iter().all(|v| v.is_finite()),
                "vector_norm(ord={ord}) with zeros produced non-finite grad: {gx:?}"
            );
        }

        // Live OpenCL iGPU verification: zero CPU fallback across all ord (0.5, 1.5, 3.0).
        if !fire_backend::igpu_is_available() {
            return Ok(());
        }
        let vals = [1.3f32, -0.7, 2.1, 0.0, 0.8, -1.9];
        for ord in [0.5f64, 1.5, 3.0] {
            let x_cpu = Tensor::from_f32(&vals, &[2, 3], Device::Cpu)?.with_requires_grad(true);
            let y_cpu = x_cpu.vector_norm(ord, &[1], false)?.sum_dims(&[], false)?;
            let g_cpu = grad(&[&y_cpu], &[&x_cpu], None, false, false)?[0]
                .as_ref()
                .expect("cpu grad")
                .to_f32_vec()?;

            let x_gpu = Tensor::from_f32(&vals, &[2, 3], Device::Igpu)?.with_requires_grad(true);
            let before = fire_backend::execution_stats();
            let y_gpu = x_gpu.vector_norm(ord, &[1], false)?.sum_dims(&[], false)?;
            let g_gpu = grad(&[&y_gpu], &[&x_gpu], None, false, false)?[0]
                .as_ref()
                .expect("igpu grad")
                .clone();
            let after = fire_backend::execution_stats();

            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "vector_norm(ord={ord}) backward triggered CPU fallback on Device::Igpu"
            );
            assert!(
                after.igpu_ops > before.igpu_ops,
                "vector_norm(ord={ord}) expected native iGPU execution"
            );
            assert_close(
                &format!("vector_norm_igpu_ord_{ord}"),
                &g_gpu.to_f32_vec()?,
                &g_cpu,
                1e-4,
            );
        }
        Ok(())
    }
}
