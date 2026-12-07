//! Wave 12 surface math, inverse hyperbolics (`acosh`/`arccosh`, `asinh`/`arcsinh`,
//! `atanh`/`arctanh` for real and complex dtypes), reductions (`logsumexp`, `amax`, `amin`,
//! `aminmax`, zero-safe `prod`/`prod_all`, `count_nonzero`, `argwhere`), and array helpers
//! (`fliplr`, `flipud`, `broadcast_to`, `broadcast_shapes`) matching PyTorch 2.14.1 forward,
//! reverse-mode, Wirtinger complex, and higher-order (`create_graph = true`) autograd semantics.
//!
//! All native kernels dispatch directly to `fire_backend::*` (`run_complex_inv_hyperbolic`,
//! `run_logsumexp`, `run_amax`, `run_amin`, `run_amax_amin_backward`, `run_prod`,
//! `run_prod_backward`, `run_count_nonzero`) or compose native differentiable `Tensor` ops so
//! live OpenCL iGPU execution maintains `cpu_fallback_ops == 0`.

use std::sync::Arc;

use fire_backend::UnaryOp;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::complex_fft::{
    complex, complex_abs, complex_add, complex_div, complex_mul, complex_sub, conj, imag, real,
};
use crate::ops::{scalar_const_f64_like, validate_float_dtype};
use crate::tensor::Tensor;

// ============================================================================
// Internal Helpers
// ============================================================================

/// Complex inverse hyperbolic operation selector matching `fire_backend::run_complex_inv_hyperbolic`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ComplexInvHypOp {
    Acosh,
    Asinh,
    Atanh,
}

impl ComplexInvHypOp {
    #[inline]
    const fn op_code(self) -> u32 {
        match self {
            Self::Acosh => 0,
            Self::Asinh => 1,
            Self::Atanh => 2,
        }
    }
}

/// Validates that `t` has a real numeric or `Bool` dtype (rejecting complex dtypes).
#[inline]
fn validate_real_scalar_dtype(op: &str, t: &Tensor) -> FireResult<()> {
    let dt = t.dtype();
    if dt.is_floating_point() || dt.is_integer() || dt == DType::Bool {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}(): expected real numeric or Bool dtype, got {dt}"
        )))
    }
}

/// Resolves and deduplicates reduction dimensions for `shape`, returning sorted ascending unique
/// axes. An empty `dims` slice reduces all dimensions (`0..rank`).
///
/// For 0-D scalar tensors, `dims` may be empty or a single `0` / `-1` (returning `Vec::new()`);
/// duplicate or out-of-range dimensions return `FireError::InvalidArgument`.
fn resolve_reduction_axes(shape: &Shape, dims: &[isize], op: &str) -> FireResult<Vec<usize>> {
    let rank = shape.rank();
    if rank == 0 {
        if dims.len() > 1 {
            return Err(FireError::InvalidArgument(format!(
                "{op}(): duplicate reduction dimensions {dims:?} for 0-D tensor"
            )));
        }
        if let Some(&d) = dims.first() {
            let _ = shape.resolve_dim_or_scalar(d)?;
        }
        return Ok(Vec::new());
    }
    if dims.is_empty() {
        return Ok((0..rank).collect());
    }
    let mut seen = vec![false; rank];
    let mut resolved = Vec::with_capacity(dims.len());
    for &d in dims {
        let u = shape.resolve_dim(d)?;
        if seen[u] {
            return Err(FireError::InvalidArgument(format!(
                "{op}(): duplicate reduction dimension {d} (resolved {u}) for shape {shape}"
            )));
        }
        seen[u] = true;
        resolved.push(u);
    }
    resolved.sort_unstable();
    Ok(resolved)
}

/// Computes the output shape of a single-axis reduction along `dim` (caller validates `dim < rank`).
fn reduce_axis_shape(shape: &Shape, dim: usize, keepdim: bool) -> Shape {
    let dims = shape.dims();
    let cap = if keepdim {
        dims.len()
    } else {
        dims.len().saturating_sub(1)
    };
    let mut out = Vec::with_capacity(cap);
    for (i, &sz) in dims.iter().enumerate() {
        if i == dim {
            if keepdim {
                out.push(1);
            }
        } else {
            out.push(sz);
        }
    }
    Shape::from(out)
}

/// Reshapes a reduced tensor `t` to `input_shape` with size `1` along every axis in `reduced_axes`.
fn reshape_to_keepdim(
    t: &Tensor,
    input_shape: &Shape,
    reduced_axes: &[usize],
) -> FireResult<Tensor> {
    if input_shape.rank() == 0 {
        return Ok(t.clone());
    }
    let mut keepdim_dims = input_shape.dims().to_vec();
    for &ax in reduced_axes {
        if ax < keepdim_dims.len() {
            keepdim_dims[ax] = 1;
        }
    }
    if t.dims() == keepdim_dims.as_slice() {
        return Ok(t.clone());
    }
    t.reshape(&keepdim_dims)
}

/// Creates a broadcastable complex constant `1 + 0i` matching `z`'s complex dtype and device
/// without triggering CPU fallback on OpenCL iGPU.
fn complex_one_like(z: &Tensor) -> FireResult<Tensor> {
    let real_dt = z.dtype().real_dtype();
    let shape: &[usize] = if z.rank() == 0 { &[] } else { &[1] };
    let one_re = Tensor::full_with_dtype(shape, 1.0, real_dt, z.device())?;
    let zero_im = Tensor::zeros(shape, real_dt, z.device())?;
    complex(&one_re, &zero_im)
}

/// Numerically stable, principal-branch complex square root (`Re(sqrt(w)) >= 0`, preserving
/// imaginary sign across the negative real branch cut) composed strictly from native
/// differentiable `Tensor` primitives (`cpu_fallback_ops == 0` on OpenCL iGPU, `create_graph`-safe).
fn complex_sqrt(w: &Tensor) -> FireResult<Tensor> {
    let a = real(w)?;
    let b = imag(w)?;
    let r = complex_abs(w)?;

    let half = scalar_const_f64_like(0.5, &a)?;
    let two = scalar_const_f64_like(2.0, &a)?;
    let zero = Tensor::zeros_like(&a)?;
    let one = Tensor::ones_like(&a)?;
    let neg_one = Tensor::full_like(&a, -1.0)?;

    let a_ge_zero = a.ge_scalar(0.0)?;
    let r_is_zero = r.eq_scalar(0.0)?;
    let r_nz = r_is_zero.logical_not()?;
    let active_pos = a_ge_zero.logical_and(&r_nz)?;
    let active_neg = a_ge_zero.logical_not()?.logical_and(&r_nz)?;

    // Branch 1 (`a >= 0, r > 0`): u = sqrt((r + a) / 2), v = b / (2 * u).
    // Inactive lanes substitute `1.0` before `sqrt` so 2nd-order backward never differentiates `sqrt(0)`.
    let t_pos = r.add(&a)?.mul(&half)?;
    let safe_t_pos = Tensor::where_cond(&active_pos, &t_pos, &one)?;
    let u_pos = safe_t_pos.sqrt()?;
    let v_pos = b.div(&u_pos.mul(&two)?)?;

    // Branch 2 (`a < 0, r > 0`): v = copysign(sqrt((r - a) / 2), b), u = b / (2 * v).
    let t_neg = r.sub(&a)?.mul(&half)?;
    let safe_t_neg = Tensor::where_cond(&active_neg, &t_neg, &one)?;
    let v_mag = safe_t_neg.sqrt()?;
    let b_neg = b.signbit()?;
    let b_sign = Tensor::where_cond(&b_neg, &neg_one, &one)?;
    let v_neg = v_mag.mul(&b_sign)?;
    let u_neg = b.div(&v_neg.mul(&two)?)?;

    let re_nz = Tensor::where_cond(&a_ge_zero, &u_pos, &u_neg)?;
    let im_nz = Tensor::where_cond(&a_ge_zero, &v_pos, &v_neg)?;
    let re_out = Tensor::where_cond(&r_is_zero, &zero, &re_nz)?;
    let im_out = Tensor::where_cond(&r_is_zero, &zero, &im_nz)?;
    complex(&re_out, &im_out)
}

// ============================================================================
// Autograd Backward Nodes
// ============================================================================

/// Wirtinger complex backward for holomorphic inverse hyperbolics (`acosh`, `asinh`, `atanh`):
/// `grad_z = grad_out * conj(f'(z)) = grad_out / conj(denom(z))`, supporting `create_graph = true`.
struct ComplexInvHyperbolicBackward {
    op: ComplexInvHypOp,
    state: SavedSlot<(Tensor, SavedTensor)>,
}

impl GradNode for ComplexInvHyperbolicBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(z, _)| vec![z.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (z_orig, saved_z) = self.state.get()?;
        let z_saved = saved_z.check_and_get()?;
        if z_saved.device() == Device::Meta || z_saved.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros(
                z_saved.dims(),
                z_saved.dtype(),
                z_saved.device(),
            )?)]);
        }
        let z = if is_grad_enabled() { &z_orig } else { z_saved };
        let denom = match self.op {
            ComplexInvHypOp::Acosh => {
                let z_re = real(z)?;
                let z_im = imag(z)?;
                let one_r = scalar_const_f64_like(1.0, &z_re)?;
                let z_minus_1 = complex(&z_re.sub(&one_r)?, &z_im)?;
                let z_plus_1 = complex(&z_re.add(&one_r)?, &z_im)?;
                complex_mul(&complex_sqrt(&z_minus_1)?, &complex_sqrt(&z_plus_1)?)?
            }
            ComplexInvHypOp::Asinh => {
                let one_c = complex_one_like(z)?;
                let z2_plus_1 = complex_add(&complex_mul(z, z)?, &one_c)?;
                complex_sqrt(&z2_plus_1)?
            }
            ComplexInvHypOp::Atanh => {
                let one_c = complex_one_like(z)?;
                complex_sub(&one_c, &complex_mul(z, z)?)?
            }
        };
        let grad_z = complex_div(grad_output, &conj(&denom)?)?;
        Ok(vec![Some(grad_z)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Smooth softmax-weighted backward for single- and multi-axis `logsumexp`, supporting
/// higher-order differentiation (`create_graph = true` and `F64` `gradgradcheck`).
struct LogSumExpBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    reduced_axes: Vec<usize>,
}

impl GradNode for LogSumExpBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x, saved_y) = self.state.get()?;
        let x_saved = saved_x.check_and_get()?;
        let y_saved = saved_y.check_and_get()?;
        if x_saved.device() == Device::Meta || x_saved.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros(
                x_saved.dims(),
                x_saved.dtype(),
                x_saved.device(),
            )?)]);
        }
        let g_keepdim = reshape_to_keepdim(grad_output, x_saved.shape(), &self.reduced_axes)?;
        // Under `create_graph = true`, `y_saved` is detached from `x_orig`; recomputing
        // `x_orig.logsumexp(..., true)` keeps `exp(x - lse(x))` connected to `x_orig` for 2nd-order AD.
        let (x_val, lse_keepdim) = if is_grad_enabled() && x_orig.requires_grad() {
            let dims_i: Vec<isize> = self.reduced_axes.iter().map(|&d| d as isize).collect();
            let recomputed = x_orig.logsumexp(&dims_i, true)?;
            (&x_orig, recomputed)
        } else {
            let y_kd = reshape_to_keepdim(y_saved, x_saved.shape(), &self.reduced_axes)?;
            (x_saved, y_kd)
        };
        let weights = x_val.sub(&lse_keepdim)?.exp()?;
        let grad_x = g_keepdim.mul(&weights)?;
        Ok(vec![Some(grad_x)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Tie-splitting backward for single- and multi-axis `amax` / `amin`.
///
/// Uses the native `fire_backend::run_amax_amin_backward` kernel for single-axis first-order
/// backward (`cpu_fallback_ops == 0` on OpenCL iGPU), and native differentiable `Tensor` ops
/// (`eq_tensor` + `sum_dims` tie counting) for multi-axis reductions and `create_graph = true`.
struct AmaxAminBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    reduced_axes: Vec<usize>,
    reduce_all: bool,
}

impl GradNode for AmaxAminBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x, saved_y) = self.state.get()?;
        let x_saved = saved_x.check_and_get()?;
        let y_saved = saved_y.check_and_get()?;
        if x_saved.device() == Device::Meta || x_saved.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros(
                x_saved.dims(),
                x_saved.dtype(),
                x_saved.device(),
            )?)]);
        }

        if !is_grad_enabled() && self.reduced_axes.len() == 1 {
            let dim = self.reduced_axes[0];
            let buf = Tensor::with_three_views(grad_output, x_saved, y_saved, |vg, vx, vy| {
                fire_backend::run_amax_amin_backward(vg, vx, vy, dim)
            })?;
            return Ok(vec![Some(Tensor::from_storage_buffer(
                buf,
                x_saved.shape().clone(),
                x_saved.dtype(),
            ))]);
        }

        let x_val = if is_grad_enabled() { &x_orig } else { x_saved };
        let y_kd = reshape_to_keepdim(y_saved, x_val.shape(), &self.reduced_axes)?;
        let g_kd = reshape_to_keepdim(grad_output, x_val.shape(), &self.reduced_axes)?;
        let y_exp = y_kd.expand(x_val.dims())?;

        let mask = x_val.eq_tensor(&y_exp)?.to_dtype(x_val.dtype())?;
        let norm_dims: Vec<isize> = if self.reduce_all {
            Vec::new()
        } else {
            self.reduced_axes.iter().map(|&d| d as isize).collect()
        };
        let counts = mask.sum_dims(&norm_dims, true)?;
        let grad_x = g_kd.expand(x_val.dims())?.mul(&mask)?.div(&counts)?;
        Ok(vec![Some(grad_x)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Zero-safe prefix-suffix backward for `prod` along `dim`.
///
/// Uses `fire_backend::run_prod_backward` for first-order backward (`cpu_fallback_ops == 0` on
/// OpenCL iGPU), and a division-free differentiable prefix-suffix construction via `narrow`,
/// `mul`, and `cat` under `create_graph = true` so higher-order derivatives remain exact even
/// when slices contain zero, one, or multiple zeros.
struct ProdBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    dim: usize,
}

impl GradNode for ProdBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x) = self.state.get()?;
        let x_saved = saved_x.check_and_get()?;
        if x_saved.device() == Device::Meta || x_saved.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros(
                x_saved.dims(),
                x_saved.dtype(),
                x_saved.device(),
            )?)]);
        }

        if !is_grad_enabled() {
            let buf = Tensor::with_two_views(grad_output, x_saved, |vg, vx| {
                fire_backend::run_prod_backward(vg, vx, self.dim)
            })?;
            return Ok(vec![Some(Tensor::from_storage_buffer(
                buf,
                x_saved.shape().clone(),
                x_saved.dtype(),
            ))]);
        }

        // Higher-order differentiable zero-safe exclusive prefix-suffix product (`create_graph = true`).
        let g_kd = reshape_to_keepdim(grad_output, x_orig.shape(), &[self.dim])?;
        let n = x_orig.dims()[self.dim];
        if n == 1 {
            return Ok(vec![Some(g_kd)]);
        }

        let d_i = self.dim as isize;
        let mut slice_dims = x_orig.dims().to_vec();
        slice_dims[self.dim] = 1;
        let one_slice = Tensor::ones(&slice_dims, x_orig.dtype(), x_orig.device())?;

        let mut prefixes = Vec::with_capacity(n);
        prefixes.push(one_slice.clone());
        for k in 1..n {
            let x_prev = x_orig.narrow(d_i, k - 1, 1)?;
            let next_pref = prefixes[k - 1].mul(&x_prev)?;
            prefixes.push(next_pref);
        }

        let mut suffixes_rev = Vec::with_capacity(n);
        suffixes_rev.push(one_slice);
        for step in 1..n {
            let next_idx = n - step;
            let x_next = x_orig.narrow(d_i, next_idx, 1)?;
            let next_suf = suffixes_rev[step - 1].mul(&x_next)?;
            suffixes_rev.push(next_suf);
        }
        suffixes_rev.reverse();

        let mut excl_parts = Vec::with_capacity(n);
        for (k, (pref, suf)) in prefixes.iter().zip(suffixes_rev.iter()).enumerate() {
            let part = if k == 0 {
                suf.clone()
            } else if k + 1 == n {
                pref.clone()
            } else {
                pref.mul(suf)?
            };
            excl_parts.push(part);
        }
        let excl_refs: Vec<&Tensor> = excl_parts.iter().collect();
        let excl = Tensor::cat(&excl_refs, d_i)?;
        let grad_x = g_kd.mul(&excl)?;
        Ok(vec![Some(grad_x)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

// ============================================================================
// Free Helper: `broadcast_shapes`
// ============================================================================

/// Computes the NumPy / PyTorch broadcast output shape of zero or more input shapes, returning
/// `FireError::ShapeMismatch` if any pair of aligned dimensions is incompatible.
pub fn broadcast_shapes(shapes: &[&[usize]]) -> FireResult<Vec<usize>> {
    let mut acc = Shape::scalar();
    for &dims in shapes {
        let next = Shape::try_new(dims)?;
        acc = Shape::broadcast(&acc, &next)?;
    }
    Ok(acc.dims().to_vec())
}

// ============================================================================
// Public `Tensor` Surface Math, Reduction & Array Helpers
// ============================================================================

impl Tensor {
    fn complex_inv_hyperbolic_impl(&self, op: ComplexInvHypOp) -> FireResult<Self> {
        let op_code = op.op_code();
        let out_buf = self.with_view(|vx| fire_backend::run_complex_inv_hyperbolic(op_code, vx))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(ComplexInvHyperbolicBackward {
                op,
                state: SavedSlot::new((self.clone(), SavedTensor::save(self)?)),
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            self.shape().clone(),
            self.dtype(),
            grad_fn,
        ))
    }

    /// Elementwise inverse hyperbolic cosine `acosh(self)` for real floating-point and complex
    /// (`Complex64` / `Complex128`) tensors, matching `torch.acosh`.
    pub fn acosh(&self) -> FireResult<Self> {
        if self.dtype().is_complex() {
            return self.complex_inv_hyperbolic_impl(ComplexInvHypOp::Acosh);
        }
        self.unary_op(UnaryOp::Acosh, "acosh")
    }

    /// Alias for [`Tensor::acosh`], matching `torch.arccosh`.
    pub fn arccosh(&self) -> FireResult<Self> {
        self.acosh()
    }

    /// Elementwise inverse hyperbolic sine `asinh(self)` for real floating-point and complex
    /// (`Complex64` / `Complex128`) tensors, matching `torch.asinh`.
    pub fn asinh(&self) -> FireResult<Self> {
        if self.dtype().is_complex() {
            return self.complex_inv_hyperbolic_impl(ComplexInvHypOp::Asinh);
        }
        self.unary_op(UnaryOp::Asinh, "asinh")
    }

    /// Alias for [`Tensor::asinh`], matching `torch.arcsinh`.
    pub fn arcsinh(&self) -> FireResult<Self> {
        self.asinh()
    }

    /// Elementwise inverse hyperbolic tangent `atanh(self)` for real floating-point and complex
    /// (`Complex64` / `Complex128`) tensors, matching `torch.atanh`.
    pub fn atanh(&self) -> FireResult<Self> {
        if self.dtype().is_complex() {
            return self.complex_inv_hyperbolic_impl(ComplexInvHypOp::Atanh);
        }
        self.unary_op(UnaryOp::Atanh, "atanh")
    }

    /// Alias for [`Tensor::atanh`], matching `torch.arctanh`.
    pub fn arctanh(&self) -> FireResult<Self> {
        self.atanh()
    }

    /// Numerically stable `log(sum(exp(self), dims))` over `dims` (empty `dims` reduces all axes),
    /// with differentiable softmax-weighted backward supporting `create_graph = true`, matching
    /// `torch.logsumexp`.
    pub fn logsumexp(&self, dims: &[isize], keepdim: bool) -> FireResult<Self> {
        validate_float_dtype("logsumexp", self)?;
        let reduced_axes = resolve_reduction_axes(self.shape(), dims, "logsumexp")?;
        let cur = if self.rank() == 0 {
            no_grad(|| self.clone_tensor())?
        } else if reduced_axes.iter().any(|&d| self.dims()[d] == 0) {
            let mut out_shape = self.shape().clone();
            for &d in reduced_axes.iter().rev() {
                out_shape = reduce_axis_shape(&out_shape, d, keepdim);
            }
            Tensor::full_with_dtype(
                out_shape.dims(),
                f64::NEG_INFINITY,
                self.dtype(),
                self.device(),
            )?
        } else {
            let mut cur = self.clone();
            for &d in reduced_axes.iter().rev() {
                let step_shape = reduce_axis_shape(cur.shape(), d, keepdim);
                let out_buf = cur.with_view(|vx| fire_backend::run_logsumexp(vx, d, keepdim))?;
                cur = Self::from_storage_buffer(out_buf, step_shape, self.dtype());
            }
            cur
        };

        if !is_grad_enabled() || !self.requires_grad() {
            return Ok(cur);
        }
        let node = LogSumExpBackward {
            state: SavedSlot::new((
                self.clone(),
                SavedTensor::save(self)?,
                SavedTensor::save(&cur)?,
            )),
            reduced_axes,
        };
        Ok(cur.attach_grad_fn(Arc::new(node)))
    }

    fn amax_amin_impl(&self, dims: &[isize], keepdim: bool, is_max: bool) -> FireResult<Self> {
        let op = if is_max { "amax" } else { "amin" };
        validate_real_scalar_dtype(op, self)?;
        let reduced_axes = resolve_reduction_axes(self.shape(), dims, op)?;
        let cur = if self.rank() == 0 {
            no_grad(|| self.clone_tensor())?
        } else {
            let mut cur = self.clone();
            for &d in reduced_axes.iter().rev() {
                let step_shape = reduce_axis_shape(cur.shape(), d, keepdim);
                let out_buf = cur.with_view(|vx| {
                    if is_max {
                        fire_backend::run_amax(vx, d, keepdim)
                    } else {
                        fire_backend::run_amin(vx, d, keepdim)
                    }
                })?;
                cur = Self::from_storage_buffer(out_buf, step_shape, self.dtype());
            }
            cur
        };

        if !is_grad_enabled() || !self.requires_grad() || !self.dtype().is_floating_point() {
            return Ok(cur);
        }
        let node = AmaxAminBackward {
            state: SavedSlot::new((
                self.clone(),
                SavedTensor::save(self)?,
                SavedTensor::save(&cur)?,
            )),
            reduced_axes,
            reduce_all: dims.is_empty(),
        };
        Ok(cur.attach_grad_fn(Arc::new(node)))
    }

    /// Computes the NaN-propagating maximum over `dims` (empty `dims` reduces all axes) with
    /// exact PyTorch even tie-splitting backward, matching `torch.amax`.
    pub fn amax(&self, dims: &[isize], keepdim: bool) -> FireResult<Self> {
        self.amax_amin_impl(dims, keepdim, true)
    }

    /// Computes the NaN-propagating minimum over `dims` (empty `dims` reduces all axes) with
    /// exact PyTorch even tie-splitting backward, matching `torch.amin`.
    pub fn amin(&self, dims: &[isize], keepdim: bool) -> FireResult<Self> {
        self.amax_amin_impl(dims, keepdim, false)
    }

    /// Computes both `(min, max)` simultaneously along optional `dim` (`None` reduces over all
    /// dimensions), matching `torch.aminmax`.
    pub fn aminmax(&self, dim: Option<isize>, keepdim: bool) -> FireResult<(Self, Self)> {
        match dim {
            None => Ok((self.amin(&[], keepdim)?, self.amax(&[], keepdim)?)),
            Some(d) => Ok((self.amin(&[d], keepdim)?, self.amax(&[d], keepdim)?)),
        }
    }

    /// Computes the product of all elements, returning a 0-D scalar matching `torch.prod(x)`.
    pub fn prod_all(&self) -> FireResult<Self> {
        validate_real_scalar_dtype("prod_all", self)?;
        if self.rank() == 0 {
            return self.clone_tensor();
        }
        self.reshape_signed(&[-1])?.prod(0, false)
    }

    /// Computes the product of elements along single axis `dim` with zero-safe prefix-suffix
    /// backward, matching `torch.prod(x, dim=dim, keepdim=keepdim)`.
    pub fn prod(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        validate_real_scalar_dtype("prod", self)?;
        if self.rank() == 0 {
            let _ = self.shape().resolve_dim_or_scalar(dim)?;
            return self.clone_tensor();
        }
        let d = self.shape().resolve_dim(dim)?;
        let out_shape = reduce_axis_shape(self.shape(), d, keepdim);
        let out_buf = self.with_view(|vx| fire_backend::run_prod(vx, d, keepdim))?;
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
                Some(Arc::new(ProdBackward {
                    state: SavedSlot::new((self.clone(), SavedTensor::save(self)?)),
                    dim: d,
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

    /// Counts nonzero elements globally (`dim == None`) or along `dim`, returning a `DType::I64`
    /// tensor matching `torch.count_nonzero`.
    pub fn count_nonzero(&self, dim: Option<isize>) -> FireResult<Self> {
        let resolved_dim = match dim {
            None => None,
            Some(d) => self.shape().resolve_dim_or_scalar(d)?,
        };
        let out_shape = match resolved_dim {
            None => Shape::scalar(),
            Some(d) => reduce_axis_shape(self.shape(), d, false),
        };
        let out_buf = self.with_view(|vx| fire_backend::run_count_nonzero(vx, resolved_dim))?;
        Ok(Self::from_storage_buffer(out_buf, out_shape, DType::I64))
    }

    /// Returns a 2-D `DType::I64` tensor of shape `[K, self.rank()]` containing row-major indices
    /// of all nonzero elements (for 0-D scalars: `[1, 0]` if nonzero else `[0, 0]`), matching
    /// `torch.argwhere`.
    pub fn argwhere(&self) -> FireResult<Self> {
        if self.dtype().is_complex() {
            let nz = self
                .real()?
                .ne_scalar(0.0)?
                .logical_or(&self.imag()?.ne_scalar(0.0)?)?;
            return nz.nonzero();
        }
        self.nonzero()
    }

    /// Reverses the order of elements along axis `1` (left-to-right), requiring `rank >= 2`,
    /// matching `torch.fliplr`.
    pub fn fliplr(&self) -> FireResult<Self> {
        if self.rank() < 2 {
            return Err(FireError::InvalidArgument(format!(
                "fliplr() requires a tensor with at least 2 dimensions, got shape {}",
                self.shape()
            )));
        }
        self.flip(&[1])
    }

    /// Reverses the order of elements along axis `0` (up-to-down), requiring `rank >= 1`,
    /// matching `torch.flipud`.
    pub fn flipud(&self) -> FireResult<Self> {
        if self.rank() < 1 {
            return Err(FireError::InvalidArgument(format!(
                "flipud() requires a tensor with at least 1 dimension, got shape {}",
                self.shape()
            )));
        }
        self.flip(&[0])
    }

    /// Broadcasts `self` to `shape` as a zero-copy view (without allowing `-1`), matching
    /// `torch.broadcast_to`.
    pub fn broadcast_to(&self, shape: &[usize]) -> FireResult<Self> {
        self.expand(shape)
    }

    /// Computes the NumPy / PyTorch broadcast output shape of zero or more shapes.
    pub fn broadcast_shapes(shapes: &[&[usize]]) -> FireResult<Vec<usize>> {
        broadcast_shapes(shapes)
    }
}

#[cfg(test)]
mod tests {
    use fire_types::{DType, Device, FireError, FireResult};

    use crate::autograd::grad_ext;
    use crate::tensor::Tensor;

    #[test]
    fn amax_amin_nan_slice_backward_matches_create_graph_false_and_true() -> FireResult<()> {
        for is_max in [true, false] {
            for create_graph in [false, true] {
                let x = Tensor::from_f64(&[1.0, f64::NAN, 2.0], &[3], Device::Cpu)?
                    .with_requires_grad(true);
                let y = if is_max {
                    x.amax(&[0], false)?
                } else {
                    x.amin(&[0], false)?
                };
                let g = grad_ext(&[y], &[x], None, false, create_graph, false)?[0]
                    .clone()
                    .ok_or_else(|| FireError::BackendError("missing amax/amin grad".into()))?
                    .to_f64_vec()?;
                assert_eq!(g.len(), 3);
                assert!(
                    g.iter().all(|v| v.is_nan()),
                    "is_max={is_max}, create_graph={create_graph}: expected [NaN, NaN, NaN], got {g:?}"
                );
            }

            // 2-D row reduction: NaN-contaminated row 0 -> [NaN, NaN, NaN], clean tie row 1 -> [0.0, 0.5, 0.5] (amax) or [1.0, 0.0, 0.0] (amin).
            for create_graph in [false, true] {
                let x2 =
                    Tensor::from_f64(&[1.0, f64::NAN, 2.0, 3.0, 5.0, 5.0], &[2, 3], Device::Cpu)?
                        .with_requires_grad(true);
                let y2 = if is_max {
                    x2.amax(&[1], false)?
                } else {
                    x2.amin(&[1], false)?
                };
                let go = Tensor::ones(&[2], DType::F64, Device::Cpu)?;
                let g2 = grad_ext(&[y2], &[x2], Some(&[go]), false, create_graph, false)?[0]
                    .clone()
                    .ok_or_else(|| FireError::BackendError("missing 2D amax/amin grad".into()))?
                    .to_f64_vec()?;
                assert!(g2[0].is_nan() && g2[1].is_nan() && g2[2].is_nan());
                if is_max {
                    assert!((g2[3] - 0.0).abs() < 1e-12);
                    assert!((g2[4] - 0.5).abs() < 1e-12);
                    assert!((g2[5] - 0.5).abs() < 1e-12);
                } else {
                    assert!((g2[3] - 1.0).abs() < 1e-12);
                    assert!((g2[4] - 0.0).abs() < 1e-12);
                    assert!((g2[5] - 0.0).abs() < 1e-12);
                }
            }

            // Multi-axis NaN-contaminated slice -> all NaN.
            let xm = Tensor::from_f64(&[1.0, f64::NAN, 2.0, 3.0], &[2, 2], Device::Cpu)?
                .with_requires_grad(true);
            let ym = if is_max {
                xm.amax(&[0, 1], false)?
            } else {
                xm.amin(&[0, 1], false)?
            };
            let gm = grad_ext(&[ym], &[xm], None, false, false, false)?[0]
                .clone()
                .ok_or_else(|| FireError::BackendError("missing multi-axis amax/amin grad".into()))?
                .to_f64_vec()?;
            assert!(
                gm.iter().all(|v| v.is_nan()),
                "expected all NaN, got {gm:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn complex_acosh_backward_preserves_neg_zero_imag_branch() -> FireResult<()> {
        let expected_re = -1.0_f64 / 3.0_f64.sqrt();
        for create_graph in [false, true] {
            let z_neg =
                Tensor::from_c128(&[(-2.0, -0.0)], &[1], Device::Cpu)?.with_requires_grad(true);
            let z_pos =
                Tensor::from_c128(&[(-2.0, 0.0)], &[1], Device::Cpu)?.with_requires_grad(true);

            let loss_neg = z_neg.acosh()?.real()?.sum_dims(&[], false)?;
            let loss_pos = z_pos.acosh()?.real()?.sum_dims(&[], false)?;

            let g_neg = grad_ext(&[loss_neg], &[z_neg], None, false, create_graph, false)?[0]
                .clone()
                .ok_or_else(|| FireError::BackendError("missing acosh neg-zero grad".into()))?
                .to_c128_vec()?;
            let g_pos = grad_ext(&[loss_pos], &[z_pos], None, false, create_graph, false)?[0]
                .clone()
                .ok_or_else(|| FireError::BackendError("missing acosh pos-zero grad".into()))?
                .to_c128_vec()?;

            assert!(
                (g_neg[0].0 - expected_re).abs() < 1e-12 && g_neg[0].1.abs() < 1e-12,
                "create_graph={create_graph}: z=(-2,-0) grad got {:?}, expected ({expected_re}, 0)",
                g_neg[0]
            );
            assert!(
                (g_pos[0].0 - expected_re).abs() < 1e-12 && g_pos[0].1.abs() < 1e-12,
                "create_graph={create_graph}: z=(-2,+0) grad got {:?}, expected ({expected_re}, 0)",
                g_pos[0]
            );
        }
        Ok(())
    }

    #[test]
    fn logsumexp_empty_reduction_axis_returns_neg_inf_and_zero_grad() -> FireResult<()> {
        // Single-axis empty reduction: [2, 0, 3] along dim 1 -> [2, 3] and [2, 1, 3] filled with -inf.
        let x = Tensor::zeros(&[2, 0, 3], DType::F64, Device::Cpu)?.with_requires_grad(true);
        let y = x.logsumexp(&[1], false)?;
        assert_eq!(y.dims(), &[2, 3]);
        assert!(y.requires_grad());
        assert!(y.to_f64_vec()?.iter().all(|&v| v == f64::NEG_INFINITY));
        let go = Tensor::ones(&[2, 3], DType::F64, Device::Cpu)?;
        let gx = grad_ext(
            &[y],
            std::slice::from_ref(&x),
            Some(&[go]),
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing empty logsumexp grad".into()))?;
        assert_eq!(gx.dims(), &[2, 0, 3]);

        let y_kd = x.logsumexp(&[1], true)?;
        assert_eq!(y_kd.dims(), &[2, 1, 3]);
        assert!(y_kd.requires_grad());
        assert!(y_kd.to_f64_vec()?.iter().all(|&v| v == f64::NEG_INFINITY));

        // Multi-axis empty reduction: [2, 0, 3] along dims [0, 1] -> [3] and [1, 1, 3] filled with -inf.
        let ym = x.logsumexp(&[0, 1], false)?;
        assert_eq!(ym.dims(), &[3]);
        assert!(ym.requires_grad());
        assert!(ym.to_f64_vec()?.iter().all(|&v| v == f64::NEG_INFINITY));
        let gom = Tensor::ones(&[3], DType::F64, Device::Cpu)?;
        let gxm = grad_ext(
            &[ym],
            std::slice::from_ref(&x),
            Some(&[gom]),
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| {
                FireError::BackendError("missing multi-axis empty logsumexp grad".into())
            })?;
        assert_eq!(gxm.dims(), &[2, 0, 3]);

        let ym_kd = x.logsumexp(&[0, 1], true)?;
        assert_eq!(ym_kd.dims(), &[1, 1, 3]);
        assert!(ym_kd.to_f64_vec()?.iter().all(|&v| v == f64::NEG_INFINITY));

        // Global empty reduction: [0] with dims=[] -> 0-D -inf.
        let x0 = Tensor::zeros(&[0], DType::F64, Device::Cpu)?.with_requires_grad(true);
        let y0 = x0.logsumexp(&[], false)?;
        assert_eq!(y0.dims(), &[] as &[usize]);
        assert!(y0.requires_grad());
        assert_eq!(y0.to_f64_vec()?, vec![f64::NEG_INFINITY]);
        let gx0 = grad_ext(&[y0], &[x0], None, false, false, false)?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing global empty logsumexp grad".into()))?;
        assert_eq!(gx0.dims(), &[0]);
        Ok(())
    }

    #[test]
    fn zero_d_scalar_reductions_non_aliasing_and_exact_derivatives() -> FireResult<()> {
        // Non-aliasing check for all 0-D reductions.
        let base = Tensor::from_f64(&[2.5], &[], Device::Cpu)?;
        let y_lse = base.logsumexp(&[], false)?;
        let y_amax = base.amax(&[], false)?;
        let y_amin = base.amin(&[], false)?;
        let y_pall = base.prod_all()?;
        let y_pdim = base.prod(0, false)?;
        assert_ne!(base.cpu_data_ptr()?, y_lse.cpu_data_ptr()?);
        assert_ne!(base.cpu_data_ptr()?, y_amax.cpu_data_ptr()?);
        assert_ne!(base.cpu_data_ptr()?, y_amin.cpu_data_ptr()?);
        assert_ne!(base.cpu_data_ptr()?, y_pall.cpu_data_ptr()?);
        assert_ne!(base.cpu_data_ptr()?, y_pdim.cpu_data_ptr()?);
        base.fill_(99.0)?;
        assert_eq!(y_lse.to_f64_vec()?, vec![2.5]);
        assert_eq!(y_amax.to_f64_vec()?, vec![2.5]);
        assert_eq!(y_amin.to_f64_vec()?, vec![2.5]);
        assert_eq!(y_pall.to_f64_vec()?, vec![2.5]);
        assert_eq!(y_pdim.to_f64_vec()?, vec![2.5]);

        // 0-D logsumexp(±inf) yields NaN grad; finite yields 1.0.
        for val in [f64::INFINITY, f64::NEG_INFINITY] {
            let s = Tensor::from_f64(&[val], &[], Device::Cpu)?.with_requires_grad(true);
            let out = s.logsumexp(&[], false)?;
            let gs = grad_ext(&[out], &[s], None, false, false, false)?[0]
                .clone()
                .ok_or_else(|| FireError::BackendError("missing 0-D logsumexp inf grad".into()))?
                .to_f64_vec()?;
            assert!(
                gs[0].is_nan(),
                "expected NaN grad for 0-D logsumexp({val}), got {gs:?}"
            );
        }
        let sf = Tensor::from_f64(&[2.5], &[], Device::Cpu)?.with_requires_grad(true);
        let gf = grad_ext(
            &[sf.logsumexp(&[], false)?],
            &[sf],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing 0-D logsumexp finite grad".into()))?
            .to_f64_vec()?;
        assert!((gf[0] - 1.0).abs() < 1e-12);

        // 0-D amax(NaN)/amin(NaN) yield NaN grad; finite yields 1.0.
        for is_max in [true, false] {
            let sn = Tensor::from_f64(&[f64::NAN], &[], Device::Cpu)?.with_requires_grad(true);
            let out = if is_max {
                sn.amax(&[], false)?
            } else {
                sn.amin(&[], false)?
            };
            let gn = grad_ext(&[out], &[sn], None, false, false, false)?[0]
                .clone()
                .ok_or_else(|| FireError::BackendError("missing 0-D amax/amin NaN grad".into()))?
                .to_f64_vec()?;
            assert!(
                gn[0].is_nan(),
                "expected NaN grad for 0-D is_max={is_max}, got {gn:?}"
            );

            let sfin = Tensor::from_f64(&[3.5], &[], Device::Cpu)?.with_requires_grad(true);
            let out_f = if is_max {
                sfin.amax(&[0], false)?
            } else {
                sfin.amin(&[-1], false)?
            };
            let gfin = grad_ext(&[out_f], &[sfin], None, false, false, false)?[0]
                .clone()
                .ok_or_else(|| FireError::BackendError("missing 0-D amax/amin finite grad".into()))?
                .to_f64_vec()?;
            assert!((gfin[0] - 1.0).abs() < 1e-12);
        }

        // 0-D prod_all and prod preserve grad = 1.0 and do not alias.
        let sp = Tensor::from_f64(&[4.0], &[], Device::Cpu)?.with_requires_grad(true);
        let yp = sp.prod_all()?;
        assert_ne!(sp.cpu_data_ptr()?, yp.cpu_data_ptr()?);
        let gp = grad_ext(&[yp], std::slice::from_ref(&sp), None, false, false, false)?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing 0-D prod_all grad".into()))?
            .to_f64_vec()?;
        assert!((gp[0] - 1.0).abs() < 1e-12);

        let yp0 = sp.prod(0, false)?;
        let gp0 = grad_ext(&[yp0], &[sp], None, false, false, false)?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing 0-D prod grad".into()))?
            .to_f64_vec()?;
        assert!((gp0[0] - 1.0).abs() < 1e-12);
        Ok(())
    }
}
