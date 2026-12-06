//! Differentiable `cummax`, `cummin`, `logcumsumexp`, `diff`, `trapezoid`, `cumulative_trapezoid`,
//! float manipulation (`hypot`, `copysign`, `nextafter`, `heaviside`, `frexp`, `ldexp`),
//! `gcd`/`lcm`, bitwise ops, and layout helpers (`hstack`, `vstack`, `dstack`, `column_stack`,
//! `tensor_split`, `rot90`, `broadcast_tensors`) (Group 20).

use std::sync::Arc;

use fire_backend::{CompFloatBinaryOp, CompIntBinaryOp};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::{scalar_const_f64_like, validate_float_dtype, validate_same_device};
use crate::tensor::Tensor;

// ============================================================================
// Autograd Backward Nodes
// ============================================================================

struct CumExtremumBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    dim: usize,
}

impl GradNode for CumExtremumBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_indices) = self.state.get()?;
        let indices = saved_indices.check_and_get()?;
        if is_grad_enabled() {
            if grad_output.rank() == 0 {
                return Ok(vec![Some(grad_output.clone())]);
            }
            let zeros = Tensor::zeros_like(&x_orig)?;
            let gx = zeros.scatter_add(self.dim as isize, indices, grad_output)?;
            return Ok(vec![Some(gx)]);
        }
        let buf = Tensor::with_two_views(grad_output, indices, |vg, vi| {
            fire_backend::run_cumextremum_backward(vg, vi, self.dim)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            buf,
            grad_output.shape().clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct LogCumSumExpBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    dim: usize,
}

impl GradNode for LogCumSumExpBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_x, saved_out) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        let out = saved_out.check_and_get()?;
        if is_grad_enabled() {
            if x.rank() == 0 || x.numel() == 0 {
                return Ok(vec![Some(grad_output.clone())]);
            }
            let d_i = self.dim as isize;
            let y = logcumsumexp(x, d_i)?;
            let one = scalar_const_f64_like(1.0, x)?;
            let zero = scalar_const_f64_like(0.0, x)?;
            let neg_inf = scalar_const_f64_like(f64::NEG_INFINITY, x)?;

            let pos_mask = grad_output.gt_scalar(0.0)?;
            let pos_g = Tensor::where_cond(&pos_mask, grad_output, &one)?;
            let pos_log = Tensor::where_cond(&pos_mask, &pos_g.log()?.sub(&y)?, &neg_inf)?;
            let pos_rev = logcumsumexp(&pos_log.flip(&[d_i])?, d_i)?.flip(&[d_i])?;
            let pos_has = pos_rev.gt_scalar(f64::NEG_INFINITY)?;
            let pos_rev_safe = Tensor::where_cond(&pos_has, &pos_rev, &zero)?;
            let pos_term = Tensor::where_cond(&pos_has, &x.add(&pos_rev_safe)?.exp()?, &zero)?;

            let neg_mask = grad_output.lt_scalar(0.0)?;
            let neg_g = Tensor::where_cond(&neg_mask, &grad_output.neg()?, &one)?;
            let neg_log = Tensor::where_cond(&neg_mask, &neg_g.log()?.sub(&y)?, &neg_inf)?;
            let neg_rev = logcumsumexp(&neg_log.flip(&[d_i])?, d_i)?.flip(&[d_i])?;
            let neg_has = neg_rev.gt_scalar(f64::NEG_INFINITY)?;
            let neg_rev_safe = Tensor::where_cond(&neg_has, &neg_rev, &zero)?;
            let neg_term = Tensor::where_cond(&neg_has, &x.add(&neg_rev_safe)?.exp()?, &zero)?;

            return Ok(vec![Some(pos_term.sub(&neg_term)?)]);
        }
        let buf = Tensor::with_three_views(grad_output, x, out, |vg, vx, vo| {
            fire_backend::run_logcumsumexp_backward(vg, vx, vo, self.dim)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            buf,
            x.shape().clone(),
            x.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct HypotBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor, SavedTensor)>,
}

impl GradNode for HypotBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, saved_a, saved_b, saved_out) = self.state.get()?;
        let a_saved = saved_a.check_and_get()?;
        let b_saved = saved_b.check_and_get()?;
        let out_saved = saved_out.check_and_get()?;

        let grad_mode = is_grad_enabled();
        let recomputed_out;
        let (a_val, b_val, out_val) = if grad_mode {
            recomputed_out = hypot(&a_orig, &b_orig)?;
            (&a_orig, &b_orig, &recomputed_out)
        } else {
            (a_saved, b_saved, out_saved)
        };

        // Matches PyTorch 2.14.1: `da = (a / out) * grad`, `db = (b / out) * grad`
        // (intentionally yielding `NaN` at `(0, 0)`).
        let ga = if a_orig.requires_grad() {
            let raw = a_val.div(out_val)?.mul(grad_output)?;
            Some(reduce_grad_to_shape(&raw, a_orig.shape())?)
        } else {
            None
        };
        let gb = if b_orig.requires_grad() {
            let raw = b_val.div(out_val)?.mul(grad_output)?;
            Some(reduce_grad_to_shape(&raw, b_orig.shape())?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct CopysignBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for CopysignBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, saved_a, saved_out) = self.state.get()?;
        let a_saved = saved_a.check_and_get()?;
        let out_saved = saved_out.check_and_get()?;

        let ga = if a_orig.requires_grad() {
            // Matches PyTorch `FunctionsManual.cpp:103-110`:
            // `where(a == 0, 0, out / a) * grad_output`, yielding `0.0` at `a == ±0.0` and
            // `NaN` at `a == ±inf` or `a == NaN`.
            let ratio = no_grad(|| -> FireResult<Tensor> {
                let one = scalar_const_f64_like(1.0, a_saved)?;
                let zero = scalar_const_f64_like(0.0, a_saved)?;
                let zero_a = a_saved.eq_scalar(0.0)?;
                let safe_a = Tensor::where_cond(&zero_a, &one, a_saved)?;
                Tensor::where_cond(&zero_a, &zero, &out_saved.div(&safe_a)?)
            })?;
            let raw = grad_output.mul(&ratio)?;
            Some(reduce_grad_to_shape(&raw, a_orig.shape())?)
        } else {
            None
        };
        let gb = if b_orig.requires_grad() {
            Some(Tensor::zeros_like(&b_orig)?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct LdexpBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
}

impl GradNode for LdexpBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, saved_b) = self.state.get()?;
        let b_saved = saved_b.check_and_get()?;
        let raw = ldexp(grad_output, b_saved)?;
        let ga = reduce_grad_to_shape(&raw, a_orig.shape())?;
        Ok(vec![Some(ga)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn promote_float_pair(
    op: &str,
    a: &Tensor,
    b: &Tensor,
    differentiable: bool,
) -> FireResult<(Tensor, Tensor, DType)> {
    validate_same_device(op, a, b)?;
    validate_float_dtype(op, a)?;
    validate_float_dtype(op, b)?;
    let dt = DType::promote(a.dtype(), b.dtype());
    let cast = |t: &Tensor| -> FireResult<Tensor> {
        if t.dtype() == dt {
            Ok(t.clone())
        } else if differentiable {
            t.to_dtype(dt)
        } else {
            no_grad(|| t.to_dtype(dt))
        }
    };
    Ok((cast(a)?, cast(b)?, dt))
}

fn ensure_int_binary_dtype(op: CompIntBinaryOp, dtype: DType) -> FireResult<()> {
    let ok = match op {
        CompIntBinaryOp::BitwiseAnd | CompIntBinaryOp::BitwiseOr | CompIntBinaryOp::BitwiseXor => {
            dtype.is_integer() || dtype == DType::Bool
        }
        CompIntBinaryOp::Gcd
        | CompIntBinaryOp::Lcm
        | CompIntBinaryOp::BitwiseLeftShift
        | CompIntBinaryOp::BitwiseRightShift => dtype.is_integer(),
    };
    if ok {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op:?} does not support dtype {dtype}"
        )))
    }
}

fn comp_int_binary_impl(
    op: CompIntBinaryOp,
    op_name: &str,
    a: &Tensor,
    b: &Tensor,
) -> FireResult<Tensor> {
    validate_same_device(op_name, a, b)?;
    ensure_int_binary_dtype(op, a.dtype())?;
    ensure_int_binary_dtype(op, b.dtype())?;
    let dt = DType::promote(a.dtype(), b.dtype());
    ensure_int_binary_dtype(op, dt)?;

    let a_p = if a.dtype() == dt {
        a.clone()
    } else {
        no_grad(|| a.to_dtype(dt))?
    };
    let b_p = if b.dtype() == dt {
        b.clone()
    } else {
        no_grad(|| b.to_dtype(dt))?
    };

    let (out_shape, out_buf) = Tensor::with_two_views(&a_p, &b_p, |va, vb| {
        fire_backend::run_comp_int_binary(op, va, vb)
    })?;
    Ok(Tensor::from_storage_buffer(out_buf, out_shape, dt))
}

fn comp_int_scalar_impl(
    op: CompIntBinaryOp,
    op_name: &str,
    a: &Tensor,
    scalar: i64,
    is_shift: bool,
) -> FireResult<Tensor> {
    let dt = a.dtype();
    if !(dt.is_integer() || dt == DType::Bool) {
        return Err(FireError::DTypeMismatch(format!(
            "{op_name}: unsupported dtype {dt}"
        )));
    }
    // PyTorch 2.14.1 uses category-based scalar promotion (`torch.result_type`): an integer scalar
    // promotes `Bool` to `I64` (for shifts or non-{0, 1} values), while integer tensors (`U8`,
    // `I8`, `I32`, `I64`) preserve their dtype via two's-complement wrapping cast (`full_i64`).
    let target_dt = if dt == DType::Bool && (is_shift || (scalar != 0 && scalar != 1)) {
        DType::I64
    } else {
        dt
    };
    ensure_int_binary_dtype(op, target_dt)?;
    let a_work = if dt == target_dt {
        a.clone()
    } else {
        no_grad(|| a.to_dtype(target_dt))?
    };
    let b = Tensor::full_i64(&[], scalar, target_dt, a.device())?;
    comp_int_binary_impl(op, op_name, &a_work, &b)
}

fn atleast_1d(t: &Tensor) -> FireResult<Tensor> {
    if t.rank() == 0 {
        t.unsqueeze(0)
    } else {
        Ok(t.clone())
    }
}

fn atleast_2d(t: &Tensor) -> FireResult<Tensor> {
    match t.rank() {
        0 => t.unsqueeze(0)?.unsqueeze(0),
        1 => t.unsqueeze(0),
        _ => Ok(t.clone()),
    }
}

fn atleast_3d(t: &Tensor) -> FireResult<Tensor> {
    match t.rank() {
        0 => t.unsqueeze(0)?.unsqueeze(0)?.unsqueeze(0),
        1 => t.unsqueeze(0)?.unsqueeze(2),
        2 => t.unsqueeze(2),
        _ => Ok(t.clone()),
    }
}

fn diff_step(hi: &Tensor, lo: &Tensor) -> FireResult<Tensor> {
    let dtype = hi.dtype();
    if dtype.is_floating_point() || dtype.is_complex() {
        return hi.sub(lo);
    }
    if dtype == DType::Bool {
        return bitwise_xor(hi, lo);
    }
    // Native two's-complement wrapping integer subtraction across CPU, OpenCL iGPU
    // (`cpu_fallback_ops == 0`), and Meta for `I8`/`U8`/`I32`/`I64`.
    let (out_shape, out_buf) = Tensor::with_two_views(hi, lo, fire_backend::run_int_sub_wrap)?;
    Ok(Tensor::from_storage_buffer(out_buf, out_shape, dtype))
}

/// Validates and aligns `y` and optional `x` for `trapezoid` / `cumulative_trapezoid`,
/// returning `(resolved_dim, y_float, Option<x_aligned_float>, broadcast_shape)`.
fn prepare_trapezoid_inputs(
    op: &str,
    y: &Tensor,
    x: Option<&Tensor>,
    dim: isize,
) -> FireResult<(usize, Tensor, Option<Tensor>, Shape)> {
    let d = y.shape().resolve_dim(dim)?;
    if y.dtype().is_complex() || y.dtype() == DType::Bool {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: dtype {} is not supported",
            y.dtype()
        )));
    }
    let raw_dt = match x {
        Some(xv) => {
            validate_same_device(op, y, xv)?;
            if xv.dtype().is_complex() || xv.dtype() == DType::Bool {
                return Err(FireError::DTypeMismatch(format!(
                    "{op}: dtype {} is not supported",
                    xv.dtype()
                )));
            }
            DType::promote(y.dtype(), xv.dtype())
        }
        None => y.dtype(),
    };
    let out_dt = if raw_dt.is_floating_point() {
        raw_dt
    } else {
        DType::F32
    };

    let y_cast = if y.dtype() == out_dt {
        y.clone()
    } else {
        y.to_dtype(out_dt)?
    };

    let (x_aligned, b_shape) = match x {
        Some(xv) => {
            let x_cast = if xv.dtype() == out_dt {
                xv.clone()
            } else {
                xv.to_dtype(out_dt)?
            };
            let len = y_cast.dims()[d];
            if x_cast.rank() == 1 {
                if x_cast.dims()[0] != len {
                    return Err(FireError::ShapeMismatch(format!(
                        "{op}: 1-D x length ({}) must match y size ({len}) along dim {d}",
                        x_cast.dims()[0]
                    )));
                }
                let mut view_dims = vec![1usize; y_cast.rank()];
                view_dims[d] = len;
                let reshaped = x_cast.reshape(&view_dims)?;
                let b = Shape::broadcast(y_cast.shape(), reshaped.shape())?;
                (Some(reshaped), b)
            } else if x_cast.rank() > 1 && x_cast.rank() <= y_cast.rank() {
                // Match PyTorch `Integration.cpp:103-108`: left-pad `x` with leading `1`s
                // when `1 < x.rank() < y.rank()`.
                let mut padded = x_cast;
                while padded.rank() < y_cast.rank() {
                    padded = padded.unsqueeze(0)?;
                }
                let b = Shape::broadcast(y_cast.shape(), padded.shape())?;
                let aligned = if padded.dims()[d] != b.dims()[d] {
                    padded.expand(b.dims())?
                } else {
                    padded
                };
                (Some(aligned), b)
            } else {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: x shape {} must be 1-D of size {len} or have rank in 2..={} matching y shape {}",
                    x_cast.shape(),
                    y_cast.rank(),
                    y_cast.shape()
                )));
            }
        }
        None => (None, y_cast.shape().clone()),
    };

    Ok((d, y_cast, x_aligned, b_shape))
}

fn trapezoid_areas(d: usize, y: &Tensor, x: Option<&Tensor>, dx: f64) -> FireResult<Tensor> {
    let len = y.dims()[d];
    let d_i = d as isize;
    let hi = y.narrow(d_i, 1, len - 1)?;
    let lo = y.narrow(d_i, 0, len - 1)?;
    let sum_pair = hi.add(&lo)?;
    match x {
        Some(xv) => {
            let half = scalar_const_f64_like(0.5, &sum_pair)?;
            let avg = sum_pair.mul(&half)?;
            let step = diff(xv, 1, d_i, None, None)?;
            avg.mul(&step)
        }
        None => {
            let half_dx = scalar_const_f64_like(0.5 * dx, &sum_pair)?;
            sum_pair.mul(&half_dx)
        }
    }
}

// ============================================================================
// 1. Cumulative Extrema & LogCumSumExp
// ============================================================================

fn cummax_or_cummin_impl(x: &Tensor, dim: isize, is_max: bool) -> FireResult<(Tensor, Tensor)> {
    let d = x.shape().resolve_dim_or_scalar(dim)?.unwrap_or(0);
    let (vals_buf, idx_buf) =
        x.with_view(|vx| fire_backend::run_cummax_or_cummin(vx, d, is_max))?;
    let indices = Tensor::from_storage_buffer(idx_buf, x.shape().clone(), DType::I64);
    let grad_fn: Option<Arc<dyn GradNode>> =
        if is_grad_enabled() && x.requires_grad() && x.dtype().is_floating_point() {
            Some(Arc::new(CumExtremumBackward {
                state: SavedSlot::new((x.clone(), SavedTensor::save(&indices)?)),
                dim: d,
            }))
        } else {
            None
        };
    let values = Tensor::from_buffer_with_grad(vals_buf, x.shape().clone(), x.dtype(), grad_fn);
    Ok((values, indices))
}

/// Cumulative maximum along `dim`, returning `(values, indices [DType::I64])` with PyTorch 2.14.1
/// tie-breaking (latest index wins), NaN propagation, and analytical reverse-mode autograd.
pub fn cummax(x: &Tensor, dim: isize) -> FireResult<(Tensor, Tensor)> {
    cummax_or_cummin_impl(x, dim, true)
}

/// Cumulative minimum along `dim`, returning `(values, indices [DType::I64])` with PyTorch 2.14.1
/// tie-breaking (latest index wins), NaN propagation, and analytical reverse-mode autograd.
pub fn cummin(x: &Tensor, dim: isize) -> FireResult<(Tensor, Tensor)> {
    cummax_or_cummin_impl(x, dim, false)
}

/// Numerically stable cumulative log-sum-exp along `dim` with log-safe analytical reverse-mode
/// autograd (`torch.logcumsumexp` parity).
pub fn logcumsumexp(x: &Tensor, dim: isize) -> FireResult<Tensor> {
    validate_float_dtype("logcumsumexp", x)?;
    let d = x.shape().resolve_dim_or_scalar(dim)?.unwrap_or(0);
    let out_buf = x.with_view(|vx| fire_backend::run_logcumsumexp(vx, d))?;
    let raw_out = Tensor::from_storage_buffer(out_buf, x.shape().clone(), x.dtype());
    if !is_grad_enabled() || !x.requires_grad() {
        return Ok(raw_out);
    }
    let node = LogCumSumExpBackward {
        state: SavedSlot::new((
            x.clone(),
            SavedTensor::save(x)?,
            SavedTensor::save(&raw_out)?,
        )),
        dim: d,
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
}

// ============================================================================
// 2. Discrete Calculus (`diff`, `trapezoid`, `cumulative_trapezoid`)
// ============================================================================

/// Computes the `n`-th forward finite difference along `dim` after optionally prepending
/// `prepend` and/or appending `append` along `dim`, matching `torch.diff`.
pub fn diff(
    x: &Tensor,
    n: usize,
    dim: isize,
    prepend: Option<&Tensor>,
    append: Option<&Tensor>,
) -> FireResult<Tensor> {
    let d = x.shape().resolve_dim(dim)?;
    let d_i = d as isize;

    let validate_edge = |name: &str, edge: &Tensor| -> FireResult<()> {
        validate_same_device("diff", x, edge)?;
        if edge.rank() != x.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "diff(): {name} rank ({}) must match input rank ({})",
                edge.rank(),
                x.rank()
            )));
        }
        for ax in 0..x.rank() {
            if ax != d && edge.dims()[ax] != x.dims()[ax] {
                return Err(FireError::ShapeMismatch(format!(
                    "diff(): {name} shape {} does not match input shape {} on non-diff dim {ax}",
                    edge.shape(),
                    x.shape()
                )));
            }
        }
        Ok(())
    };

    let mut target_dtype = x.dtype();
    if let Some(p) = prepend {
        validate_edge("prepend", p)?;
        target_dtype = DType::promote(target_dtype, p.dtype());
    }
    if let Some(a) = append {
        validate_edge("append", a)?;
        target_dtype = DType::promote(target_dtype, a.dtype());
    }

    if n == 0 {
        return x.clone_tensor();
    }

    let cast_part = |t: &Tensor| -> FireResult<Tensor> {
        if t.dtype() == target_dtype {
            Ok(t.clone())
        } else if target_dtype.is_floating_point() || target_dtype.is_complex() {
            t.to_dtype(target_dtype)
        } else {
            no_grad(|| t.to_dtype(target_dtype))
        }
    };

    let mut cur = if prepend.is_some() || append.is_some() {
        let mut owned = Vec::with_capacity(3);
        if let Some(p) = prepend {
            owned.push(cast_part(p)?);
        }
        owned.push(cast_part(x)?);
        if let Some(a) = append {
            owned.push(cast_part(a)?);
        }
        let refs: Vec<&Tensor> = owned.iter().collect();
        Tensor::cat(&refs, d_i)?
    } else {
        x.clone()
    };

    let len = cur.dims()[d];
    if len <= n {
        return cur.narrow(d_i, 0, 0)?.clone_tensor();
    }

    for _ in 0..n {
        let cur_len = cur.dims()[d];
        let hi = cur.narrow(d_i, 1, cur_len - 1)?;
        let lo = cur.narrow(d_i, 0, cur_len - 1)?;
        cur = diff_step(&hi, &lo)?;
    }
    Ok(cur)
}

/// Integrates `y` along `dim` using the composite trapezoidal rule with explicit sample positions
/// `x` (1-D of length `y.size(dim)` or matching `y`'s rank) or uniform spacing `dx`,
/// matching `torch.trapezoid`.
pub fn trapezoid(y: &Tensor, x: Option<&Tensor>, dx: f64, dim: isize) -> FireResult<Tensor> {
    let (d, y_cast, x_aligned, b_shape) = prepare_trapezoid_inputs("trapezoid", y, x, dim)?;
    let d_i = d as isize;
    let len = b_shape.dims()[d];
    if len <= 1 {
        let y_work = if y_cast.dims() != b_shape.dims() {
            y_cast.expand(b_shape.dims())?
        } else {
            y_cast
        };
        let mut out = if len == 1 {
            y_work.sum_dim(d_i, false)?.sub(&y_work.select(d_i, 0)?)?
        } else {
            y_work.narrow(d_i, 0, 0)?.sum_dim(d_i, false)?
        };
        if let Some(ref xv) = x_aligned {
            if is_grad_enabled() && xv.requires_grad() {
                let x_work = if xv.dims() != b_shape.dims() {
                    xv.expand(b_shape.dims())?
                } else {
                    xv.clone()
                };
                let x_zero = if len == 1 {
                    x_work.sum_dim(d_i, false)?.sub(&x_work.select(d_i, 0)?)?
                } else {
                    x_work.narrow(d_i, 0, 0)?.sum_dim(d_i, false)?
                };
                out = out.add(&x_zero)?;
            }
        }
        return Ok(out);
    }
    let y_work = if y_cast.dims()[d] != len {
        y_cast.expand(b_shape.dims())?
    } else {
        y_cast
    };
    let area = trapezoid_areas(d, &y_work, x_aligned.as_ref(), dx)?;
    area.sum_dim(d_i, false)
}

/// Computes cumulative composite trapezoidal integration of `y` along `dim` with explicit sample
/// positions `x` or uniform spacing `dx`, matching `torch.cumulative_trapezoid`.
pub fn cumulative_trapezoid(
    y: &Tensor,
    x: Option<&Tensor>,
    dx: f64,
    dim: isize,
) -> FireResult<Tensor> {
    let (d, y_cast, x_aligned, b_shape) =
        prepare_trapezoid_inputs("cumulative_trapezoid", y, x, dim)?;
    let d_i = d as isize;
    let len = b_shape.dims()[d];
    if len <= 1 {
        let y_work = if y_cast.dims() != b_shape.dims() {
            y_cast.expand(b_shape.dims())?
        } else {
            y_cast
        };
        let mut out = y_work.narrow(d_i, 0, 0)?;
        if let Some(ref xv) = x_aligned {
            if is_grad_enabled() && xv.requires_grad() {
                let x_work = if xv.dims() != b_shape.dims() {
                    xv.expand(b_shape.dims())?
                } else {
                    xv.clone()
                };
                out = out.add(&x_work.narrow(d_i, 0, 0)?)?;
            }
        }
        return Ok(out);
    }
    let y_work = if y_cast.dims()[d] != len {
        y_cast.expand(b_shape.dims())?
    } else {
        y_cast
    };
    let area = trapezoid_areas(d, &y_work, x_aligned.as_ref(), dx)?;
    area.cumsum(d_i)
}

// ============================================================================
// 3. Float Manipulation Ops (`hypot`, `copysign`, `nextafter`, `heaviside`, `frexp`, `ldexp`)
// ============================================================================

/// Elementwise broadcasted Euclidean hypotenuse `sqrt(a^2 + b^2)` without overflow/underflow,
/// with PyTorch 2.14.1 exact reverse-mode autograd (`da = (a / out) * grad`, `db = (b / out) * grad`).
pub fn hypot(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    let (a_p, b_p, out_dtype) = promote_float_pair("hypot", a, b, true)?;
    let (out_shape, out_buf) = Tensor::with_two_views(&a_p, &b_p, |va, vb| {
        fire_backend::run_comp_float_binary(CompFloatBinaryOp::Hypot, va, vb)
    })?;
    let raw_out = Tensor::from_storage_buffer(out_buf, out_shape, out_dtype);
    if !is_grad_enabled() || !(a_p.requires_grad() || b_p.requires_grad()) {
        return Ok(raw_out);
    }
    let node = HypotBackward {
        state: SavedSlot::new((
            a_p.clone(),
            b_p.clone(),
            SavedTensor::save(&a_p)?,
            SavedTensor::save(&b_p)?,
            SavedTensor::save(&raw_out)?,
        )),
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
}

/// Elementwise broadcasted `copysign(a, b)` copying the sign bit of `b` onto the magnitude of `a`,
/// with PyTorch 2.14.1 reverse-mode autograd (`db = 0`).
pub fn copysign(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    let (a_p, b_p, out_dtype) = promote_float_pair("copysign", a, b, true)?;
    let (out_shape, out_buf) = Tensor::with_two_views(&a_p, &b_p, |va, vb| {
        fire_backend::run_comp_float_binary(CompFloatBinaryOp::Copysign, va, vb)
    })?;
    let raw_out = Tensor::from_storage_buffer(out_buf, out_shape, out_dtype);
    if !is_grad_enabled() || !(a_p.requires_grad() || b_p.requires_grad()) {
        return Ok(raw_out);
    }
    let node = CopysignBackward {
        state: SavedSlot::new((
            a_p.clone(),
            b_p.clone(),
            SavedTensor::save(&a_p)?,
            SavedTensor::save(&raw_out)?,
        )),
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
}

/// Elementwise broadcasted next representable floating-point value after `a` toward `b`
/// (non-differentiable, matching `torch.nextafter`).
pub fn nextafter(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    let (a_p, b_p, out_dtype) = promote_float_pair("nextafter", a, b, false)?;
    let (out_shape, out_buf) = Tensor::with_two_views(&a_p, &b_p, |va, vb| {
        fire_backend::run_comp_float_binary(CompFloatBinaryOp::Nextafter, va, vb)
    })?;
    Ok(Tensor::from_storage_buffer(out_buf, out_shape, out_dtype))
}

/// Elementwise broadcasted Heaviside step function (`0` for `a < 0`, `values` for `a == 0`,
/// `1` for `a > 0`; non-differentiable, matching `torch.heaviside`).
pub fn heaviside(a: &Tensor, values: &Tensor) -> FireResult<Tensor> {
    let (a_p, v_p, out_dtype) = promote_float_pair("heaviside", a, values, false)?;
    let (out_shape, out_buf) = Tensor::with_two_views(&a_p, &v_p, |va, vv| {
        fire_backend::run_comp_float_binary(CompFloatBinaryOp::Heaviside, va, vv)
    })?;
    Ok(Tensor::from_storage_buffer(out_buf, out_shape, out_dtype))
}

/// Decomposes floating-point tensor `x` into `(mantissa [x.dtype], exponent [DType::I32])`
/// satisfying `x = mantissa * 2^exponent` with `0.5 <= |mantissa| < 1.0`, matching `torch.frexp`.
pub fn frexp(x: &Tensor) -> FireResult<(Tensor, Tensor)> {
    validate_float_dtype("frexp", x)?;
    let (m_buf, e_buf) = x.with_view(fire_backend::run_frexp)?;
    Ok((
        Tensor::from_storage_buffer(m_buf, x.shape().clone(), x.dtype()),
        Tensor::from_storage_buffer(e_buf, x.shape().clone(), DType::I32),
    ))
}

/// Elementwise broadcasted `ldexp(a, b) = a * 2^b` (`a` floating-point, `b` integer/bool),
/// differentiable with respect to `a` (`da = reduce_grad_to_shape(ldexp(grad, b), a.shape())`).
pub fn ldexp(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    validate_same_device("ldexp", a, b)?;
    validate_float_dtype("ldexp", a)?;
    let (out_shape, out_buf) = Tensor::with_two_views(a, b, fire_backend::run_ldexp)?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && a.requires_grad() {
        Some(Arc::new(LdexpBackward {
            state: SavedSlot::new((a.clone(), SavedTensor::save(b)?)),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        out_shape,
        a.dtype(),
        grad_fn,
    ))
}

// ============================================================================
// 4. Integer GCD/LCM & Bitwise Ops
// ============================================================================

/// Elementwise broadcasted greatest common divisor on integer tensors, matching `torch.gcd`.
pub fn gcd(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    comp_int_binary_impl(CompIntBinaryOp::Gcd, "gcd", a, b)
}

/// Elementwise broadcasted least common multiple on integer tensors, matching `torch.lcm`.
pub fn lcm(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    comp_int_binary_impl(CompIntBinaryOp::Lcm, "lcm", a, b)
}

/// Elementwise broadcasted bitwise AND on integer or `Bool` tensors, matching `torch.bitwise_and`.
pub fn bitwise_and(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    comp_int_binary_impl(CompIntBinaryOp::BitwiseAnd, "bitwise_and", a, b)
}

/// Elementwise broadcasted bitwise OR on integer or `Bool` tensors, matching `torch.bitwise_or`.
pub fn bitwise_or(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    comp_int_binary_impl(CompIntBinaryOp::BitwiseOr, "bitwise_or", a, b)
}

/// Elementwise broadcasted bitwise XOR on integer or `Bool` tensors, matching `torch.bitwise_xor`.
pub fn bitwise_xor(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    comp_int_binary_impl(CompIntBinaryOp::BitwiseXor, "bitwise_xor", a, b)
}

/// Elementwise bitwise NOT (`!b` on `Bool`, bitwise complement `!x` on integers),
/// matching `torch.bitwise_not`.
pub fn bitwise_not(a: &Tensor) -> FireResult<Tensor> {
    let out_buf = a.with_view(fire_backend::run_bitwise_not)?;
    Ok(Tensor::from_storage_buffer(
        out_buf,
        a.shape().clone(),
        a.dtype(),
    ))
}

/// Elementwise broadcasted bitwise left shift `a << b` on integer tensors,
/// matching `torch.bitwise_left_shift`.
pub fn bitwise_left_shift(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    comp_int_binary_impl(
        CompIntBinaryOp::BitwiseLeftShift,
        "bitwise_left_shift",
        a,
        b,
    )
}

/// Elementwise broadcasted bitwise right shift `a >> b` on integer tensors (arithmetic for signed,
/// logical for unsigned `U8`), matching `torch.bitwise_right_shift`.
pub fn bitwise_right_shift(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    comp_int_binary_impl(
        CompIntBinaryOp::BitwiseRightShift,
        "bitwise_right_shift",
        a,
        b,
    )
}

/// Elementwise bitwise AND of `a` with scalar integer `scalar` (encoded in `a.dtype()`).
pub fn bitwise_and_scalar(a: &Tensor, scalar: i64) -> FireResult<Tensor> {
    comp_int_scalar_impl(
        CompIntBinaryOp::BitwiseAnd,
        "bitwise_and_scalar",
        a,
        scalar,
        false,
    )
}

/// Elementwise bitwise OR of `a` with scalar integer `scalar` (encoded in `a.dtype()`).
pub fn bitwise_or_scalar(a: &Tensor, scalar: i64) -> FireResult<Tensor> {
    comp_int_scalar_impl(
        CompIntBinaryOp::BitwiseOr,
        "bitwise_or_scalar",
        a,
        scalar,
        false,
    )
}

/// Elementwise bitwise XOR of `a` with scalar integer `scalar` (encoded in `a.dtype()`).
pub fn bitwise_xor_scalar(a: &Tensor, scalar: i64) -> FireResult<Tensor> {
    comp_int_scalar_impl(
        CompIntBinaryOp::BitwiseXor,
        "bitwise_xor_scalar",
        a,
        scalar,
        false,
    )
}

/// Elementwise bitwise left shift `a << scalar` on integer tensors.
pub fn bitwise_left_shift_scalar(a: &Tensor, scalar: i64) -> FireResult<Tensor> {
    comp_int_scalar_impl(
        CompIntBinaryOp::BitwiseLeftShift,
        "bitwise_left_shift_scalar",
        a,
        scalar,
        true,
    )
}

/// Elementwise bitwise right shift `a >> scalar` on integer tensors.
pub fn bitwise_right_shift_scalar(a: &Tensor, scalar: i64) -> FireResult<Tensor> {
    comp_int_scalar_impl(
        CompIntBinaryOp::BitwiseRightShift,
        "bitwise_right_shift_scalar",
        a,
        scalar,
        true,
    )
}

// ============================================================================
// 5. Layout & Shape Composition Helpers
// ============================================================================

/// Stacks tensors horizontally: promotes 0-D tensors to 1-D, concatenates along `dim = 0` when
/// the first promoted tensor is 1-D, and concatenates along `dim = 1` otherwise (`torch.hstack`).
pub fn hstack(tensors: &[&Tensor]) -> FireResult<Tensor> {
    if tensors.is_empty() {
        return Err(FireError::InvalidArgument(
            "hstack() expects a non-empty list of tensors".into(),
        ));
    }
    let promoted: Vec<Tensor> = tensors
        .iter()
        .map(|&t| atleast_1d(t))
        .collect::<FireResult<_>>()?;
    let cat_dim = if promoted[0].rank() == 1 { 0 } else { 1 };
    let refs: Vec<&Tensor> = promoted.iter().collect();
    Tensor::cat(&refs, cat_dim)
}

/// Stacks tensors vertically (row-wise): promotes 0-D/1-D tensors to 2-D via `atleast_2d` and
/// concatenates along `dim = 0`, matching `torch.vstack`.
pub fn vstack(tensors: &[&Tensor]) -> FireResult<Tensor> {
    if tensors.is_empty() {
        return Err(FireError::InvalidArgument(
            "vstack() expects a non-empty list of tensors".into(),
        ));
    }
    let promoted: Vec<Tensor> = tensors
        .iter()
        .map(|&t| atleast_2d(t))
        .collect::<FireResult<_>>()?;
    let refs: Vec<&Tensor> = promoted.iter().collect();
    Tensor::cat(&refs, 0)
}

/// Stacks tensors depth-wise along the third axis: promotes 0-D -> `[1, 1, 1]`,
/// 1-D `[N]` -> `[1, N, 1]`, and 2-D `[M, N]` -> `[M, N, 1]` via `atleast_3d`, then
/// concatenates along `dim = 2`, matching `torch.dstack`.
pub fn dstack(tensors: &[&Tensor]) -> FireResult<Tensor> {
    if tensors.is_empty() {
        return Err(FireError::InvalidArgument(
            "dstack() expects a non-empty list of tensors".into(),
        ));
    }
    let promoted: Vec<Tensor> = tensors
        .iter()
        .map(|&t| atleast_3d(t))
        .collect::<FireResult<_>>()?;
    let refs: Vec<&Tensor> = promoted.iter().collect();
    Tensor::cat(&refs, 2)
}

/// Stacks tensors column-wise: promotes 0-D -> `[1, 1]` and 1-D `[N]` -> `[N, 1]`, leaving
/// 2-D+ tensors unchanged, then concatenates along `dim = 1`, matching `torch.column_stack`.
pub fn column_stack(tensors: &[&Tensor]) -> FireResult<Tensor> {
    if tensors.is_empty() {
        return Err(FireError::InvalidArgument(
            "column_stack() expects a non-empty list of tensors".into(),
        ));
    }
    let promoted: Vec<Tensor> = tensors
        .iter()
        .map(|&t| match t.rank() {
            0 => t.unsqueeze(0)?.unsqueeze(1),
            1 => t.unsqueeze(1),
            _ => Ok(t.clone()),
        })
        .collect::<FireResult<_>>()?;
    let refs: Vec<&Tensor> = promoted.iter().collect();
    Tensor::cat(&refs, 1)
}

/// Partition specification for [`tensor_split`], matching `torch.tensor_split`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorSplitSpec<'a> {
    /// Split into `n` sections where the first `dim_size % n` sections have size
    /// `dim_size / n + 1` and the remaining sections have size `dim_size / n`.
    Sections(usize),
    /// Split at explicit (possibly negative or out-of-range) boundary indices along `dim`,
    /// yielding `indices.len() + 1` views.
    Indices(&'a [isize]),
}

/// Splits `x` into zero-copy views along `dim` according to `spec`, matching `torch.tensor_split`.
pub fn tensor_split(x: &Tensor, spec: TensorSplitSpec<'_>, dim: isize) -> FireResult<Vec<Tensor>> {
    let d = x.shape().resolve_dim(dim)?;
    let d_i = d as isize;
    let dim_size = x.dims()[d];

    match spec {
        TensorSplitSpec::Sections(sections) => {
            if sections == 0 {
                return Err(FireError::InvalidArgument(
                    "tensor_split(): number of sections must be > 0".into(),
                ));
            }
            let min_size = dim_size / sections;
            let extra = dim_size % sections;
            let mut out = Vec::with_capacity(sections);
            let mut start = 0usize;
            for i in 0..sections {
                let len = if i < extra { min_size + 1 } else { min_size };
                let safe_start = if len == 0 { 0 } else { start };
                out.push(x.narrow(d_i, safe_start, len)?);
                start += len;
            }
            Ok(out)
        }
        TensorSplitSpec::Indices(indices) => {
            let dim_i128 = dim_size as i128;
            let mut out = Vec::with_capacity(indices.len() + 1);
            let mut start = 0usize;
            for &raw in indices {
                let mut resolved = raw as i128;
                if resolved < 0 {
                    resolved += dim_i128;
                }
                let end = resolved.clamp(0, dim_i128) as usize;
                let len = end.saturating_sub(start);
                let safe_start = if len == 0 { 0 } else { start };
                out.push(x.narrow(d_i, safe_start, len)?);
                start = end;
            }
            let tail_len = dim_size.saturating_sub(start);
            let safe_start = if tail_len == 0 { 0 } else { start };
            out.push(x.narrow(d_i, safe_start, tail_len)?);
            Ok(out)
        }
    }
}

/// Rotates `x` by `k * 90` degrees in the plane specified by two distinct axes `dims = [d0, d1]`
/// (positive `k` rotates from `d0` toward `d1`), matching `torch.rot90`.
pub fn rot90(x: &Tensor, k: i64, dims: [isize; 2]) -> FireResult<Tensor> {
    if x.rank() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "rot90() requires a tensor with at least 2 dimensions, got shape {}",
            x.shape()
        )));
    }
    let d0 = x.shape().resolve_dim(dims[0])?;
    let d1 = x.shape().resolve_dim(dims[1])?;
    if d0 == d1 {
        return Err(FireError::InvalidArgument(format!(
            "rot90(): dims ({}, {}) must be distinct",
            dims[0], dims[1]
        )));
    }
    let d0_i = d0 as isize;
    let d1_i = d1 as isize;
    match k.rem_euclid(4) {
        0 => x.clone_tensor(),
        1 => x.flip(&[d1_i])?.transpose(d0_i, d1_i),
        2 => x.flip(&[d0_i, d1_i]),
        _ => x.transpose(d0_i, d1_i)?.flip(&[d1_i]),
    }
}

/// Broadcasts all `tensors` to their common broadcast shape, returning zero-copy `expand` views
/// sharing each tensor's backing storage, matching `torch.broadcast_tensors`.
pub fn broadcast_tensors(tensors: &[&Tensor]) -> FireResult<Vec<Tensor>> {
    let Some(&first) = tensors.first() else {
        return Ok(Vec::new());
    };
    let mut target = first.shape().clone();
    for &t in &tensors[1..] {
        target = Shape::broadcast(&target, t.shape())?;
    }
    let target_dims = target.dims();
    tensors.iter().map(|&t| t.expand(target_dims)).collect()
}

// ============================================================================
// Comprehensive Unit Tests (CPU, F64 Gradcheck, Edge Cases, Meta & OpenCL iGPU Zero-Fallback)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gradcheck, GradcheckConfig};
    use fire_types::Device;

    fn test_devices() -> Vec<Device> {
        let mut devs = vec![Device::Cpu];
        if fire_backend::igpu_is_available() {
            devs.push(Device::Igpu);
        }
        devs
    }

    fn assert_close_f64(actual: &[f64], expected: &[f64], tol: f64, ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            if e.is_nan() {
                assert!(a.is_nan(), "{ctx}[{i}]: expected NaN, got {a}");
            } else if e.is_infinite() {
                assert_eq!(a, e, "{ctx}[{i}]: expected {e}, got {a}");
            } else {
                assert!(
                    (a - e).abs() <= tol,
                    "{ctx}[{i}]: expected {e}, got {a} (diff={}, tol={tol})",
                    (a - e).abs()
                );
            }
        }
    }

    #[test]
    fn test_cummax_cummin_ties_nan_and_gradcheck() -> FireResult<()> {
        // Tie-breaking (latest index wins) and NaN propagation on CPU + iGPU
        for dev in test_devices() {
            let fb0 = fire_backend::execution_stats().cpu_fallback_ops;
            let x = Tensor::from_f32(&[1.0, 3.0, 3.0, 2.0, f32::NAN, 5.0], &[2, 3], dev)?;
            let (vmax, imax) = cummax(&x, 1)?;
            assert_eq!(imax.dtype(), DType::I64);
            assert!(!imax.requires_grad());
            assert_close_f64(
                &vmax.to_f64_vec()?,
                &[1.0, 3.0, 3.0, 2.0, f64::NAN, f64::NAN],
                1e-6,
                "cummax ties+nan",
            );
            assert_eq!(imax.to_i64_vec()?, vec![0, 1, 2, 0, 1, 1]);

            let (vmin, imin) = cummin(&x, 1)?;
            assert_close_f64(
                &vmin.to_f64_vec()?,
                &[1.0, 1.0, 1.0, 2.0, f64::NAN, f64::NAN],
                1e-6,
                "cummin ties+nan",
            );
            assert_eq!(imin.to_i64_vec()?, vec![0, 0, 0, 0, 1, 1]);

            // Integer cummax/cummin and negative dim
            let xi = Tensor::from_i32(&[4, 2, 2, 5, 1, 1], &[2, 3], dev)?;
            let (v_int, i_int) = cummin(&xi, -1)?;
            assert_eq!(v_int.to_i32_vec()?, vec![4, 2, 2, 5, 1, 1]);
            assert_eq!(i_int.to_i64_vec()?, vec![0, 1, 2, 0, 1, 2]);

            // 0-D scalar cummax
            let sc = Tensor::from_f32(&[7.5], &[], dev)?;
            let (sv, si) = cummax(&sc, 0)?;
            assert_eq!(sv.dims(), &[] as &[usize]);
            assert_eq!(si.dims(), &[] as &[usize]);
            assert_eq!(si.to_i64_vec()?, vec![0]);

            // Backward on iGPU (F32)
            let xg = Tensor::from_f32(&[1.0, 4.0, 2.0, 5.0, 3.0, 6.0], &[2, 3], dev)?
                .with_requires_grad(true);
            let (gv_max, _) = cummax(&xg, 1)?;
            let loss = gv_max.sum_dims(&[], false)?;
            loss.backward()?;
            let grad_x = xg.grad().expect("cummax grad must exist");
            // Row 0: [1, 4, 4] -> indices [0, 1, 1] -> grads [1, 2, 0]
            // Row 1: [5, 5, 6] -> indices [0, 0, 2] -> grads [2, 0, 1]
            assert_close_f64(
                &grad_x.to_f64_vec()?,
                &[1.0, 2.0, 0.0, 2.0, 0.0, 1.0],
                1e-5,
                "cummax bwd",
            );

            if dev == Device::Igpu {
                let stats = fire_backend::execution_stats();
                assert!(stats.igpu_ops > 0, "expected real OpenCL iGPU execution");
                assert_eq!(
                    stats.cpu_fallback_ops, fb0,
                    "cummax/cummin fwd+bwd on iGPU must have zero CPU fallback"
                );
            }
        }

        // Strict F64 gradcheck (away from tie kinks) and non-contiguous transposed view
        let x64 = Tensor::from_f64(
            &[1.2, 3.7, 2.1, 4.9, 0.5, -1.3, 2.8, 1.9],
            &[2, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(
            |ins| Ok(cummax(&ins[0], 1)?.0),
            &[&x64],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| Ok(cummin(&ins[0], -1)?.0),
            &[&x64],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| Ok(cummax(&ins[0], 0)?.0),
            &[&x64],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| Ok(cummax(&ins[0].transpose(0, 1)?, 0)?.0),
            &[&x64],
            GradcheckConfig::default(),
        )?;
        Ok(())
    }

    #[test]
    fn test_logcumsumexp_stability_and_gradcheck() -> FireResult<()> {
        for dev in test_devices() {
            let fb0 = fire_backend::execution_stats().cpu_fallback_ops;
            // Large shifted values that would overflow naive exp()
            let x = Tensor::from_f32(&[80.0, 80.0, 81.0, -80.0, -79.0, -79.0], &[2, 3], dev)?
                .with_requires_grad(true);
            let y = logcumsumexp(&x, 1)?;
            let yv = y.to_f64_vec()?;
            let expected = [
                80.0,
                80.0 + 2.0_f64.ln(),
                80.0 + (2.0 + 1.0_f64.exp()).ln(),
                -80.0,
                -80.0 + (1.0 + 1.0_f64.exp()).ln(),
                -80.0 + (1.0 + 2.0 * 1.0_f64.exp()).ln(),
            ];
            assert_close_f64(&yv, &expected, 1e-4, "logcumsumexp shifted");

            let loss = y.sum_dims(&[], false)?;
            loss.backward()?;
            let gx = x.grad().expect("logcumsumexp grad");
            assert!(gx.to_f64_vec()?.iter().all(|v| v.is_finite()));

            if dev == Device::Igpu {
                assert_eq!(
                    fire_backend::execution_stats().cpu_fallback_ops,
                    fb0,
                    "logcumsumexp fwd+bwd on iGPU must have zero CPU fallback"
                );
            }
        }

        let x64 = Tensor::from_f64(&[-2.5, 0.3, 1.7, -0.8, 3.1, 2.2], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(
            |ins| logcumsumexp(&ins[0], 1),
            &[&x64],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| logcumsumexp(&ins[0], 0),
            &[&x64],
            GradcheckConfig::default(),
        )?;

        // 0-D scalar gradcheck
        let sc64 = Tensor::from_f64(&[2.75], &[], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |ins| logcumsumexp(&ins[0], 0),
            &[&sc64],
            GradcheckConfig::default(),
        )?;
        Ok(())
    }

    #[test]
    fn test_diff_trapezoid_cumulative_trapezoid_and_gradcheck() -> FireResult<()> {
        for dev in test_devices() {
            let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

            let x = Tensor::from_f32(&[1.0, 3.0, 6.0, 10.0], &[4], dev)?.with_requires_grad(true);
            let pre = Tensor::from_f32(&[0.0], &[1], dev)?;
            let app = Tensor::from_f32(&[15.0], &[1], dev)?;

            let d1 = diff(&x, 1, 0, None, None)?;
            assert_close_f64(&d1.to_f64_vec()?, &[2.0, 3.0, 4.0], 1e-6, "diff n=1");
            let d2 = diff(&x, 2, 0, Some(&pre), Some(&app))?;
            // [0, 1, 3, 6, 10, 15] -> d1=[1, 2, 3, 4, 5] -> d2=[1, 1, 1, 1]
            assert_close_f64(
                &d2.to_f64_vec()?,
                &[1.0, 1.0, 1.0, 1.0],
                1e-6,
                "diff n=2 pre+app",
            );
            let d0 = diff(&x, 0, -1, None, None)?;
            assert_close_f64(&d0.to_f64_vec()?, &[1.0, 3.0, 6.0, 10.0], 1e-6, "diff n=0");
            let d_empty = diff(&x, 4, 0, None, None)?;
            assert_eq!(d_empty.dims(), &[0]);

            // Bool & U8 diff (zero iGPU fallback)
            let b = Tensor::from_bool(&[true, true, false, true], &[4], dev)?;
            assert_eq!(
                diff(&b, 1, 0, None, None)?.to_bool_vec()?,
                vec![false, true, true]
            );
            let u = Tensor::from_bytes(&[10u8, 5u8, 8u8], &[3], DType::U8, dev)?;
            assert_eq!(diff(&u, 1, 0, None, None)?.to_bytes()?, vec![251u8, 3u8]);

            // trapezoid & cumulative_trapezoid with uniform dx and explicit 1D / 2D x
            let y = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], dev)?
                .with_requires_grad(true);
            let t_dx = trapezoid(&y, None, 2.0, 1)?;
            // Row 0: 0.5*(1+2)*2 + 0.5*(2+3)*2 = 3 + 5 = 8; Row 1: 9 + 11 = 20
            assert_close_f64(&t_dx.to_f64_vec()?, &[8.0, 20.0], 1e-5, "trapezoid dx");

            let xv = Tensor::from_f32(&[0.0, 1.0, 4.0], &[3], dev)?;
            let t_x = trapezoid(&y, Some(&xv), 1.0, -1)?;
            // Row 0: 1.5*1 + 2.5*3 = 9.0; Row 1: 4.5*1 + 5.5*3 = 21.0
            assert_close_f64(&t_x.to_f64_vec()?, &[9.0, 21.0], 1e-5, "trapezoid x 1D");

            let ct_x = cumulative_trapezoid(&y, Some(&xv), 1.0, 1)?;
            assert_eq!(ct_x.dims(), &[2, 2]);
            assert_close_f64(
                &ct_x.to_f64_vec()?,
                &[1.5, 9.0, 4.5, 21.0],
                1e-5,
                "cumulative_trapezoid x 1D",
            );

            // L <= 1 edge cases matching PyTorch (2D, 1D -> 0D scalar, empty axis)
            let y1 = Tensor::from_f32(&[3.0, 5.0], &[2, 1], dev)?;
            let t1 = trapezoid(&y1, None, 1.0, 1)?;
            assert_eq!(t1.dims(), &[2]);
            assert_close_f64(&t1.to_f64_vec()?, &[0.0, 0.0], 1e-6, "trapezoid L=1");
            let ct1 = cumulative_trapezoid(&y1, None, 1.0, 1)?;
            assert_eq!(ct1.dims(), &[2, 0]);

            let y_1d_one = Tensor::from_f32(&[4.2], &[1], dev)?;
            let t_sc = trapezoid(&y_1d_one, None, 1.0, 0)?;
            assert_eq!(t_sc.dims(), &[] as &[usize]);
            assert_close_f64(&t_sc.to_f64_vec()?, &[0.0], 1e-6, "trapezoid 1D L=1 scalar");
            assert_eq!(cumulative_trapezoid(&y_1d_one, None, 1.0, 0)?.dims(), &[0]);

            let y_empty_batch = Tensor::zeros(&[0, 4], DType::F32, dev)?;
            assert_eq!(trapezoid(&y_empty_batch, None, 1.0, 1)?.dims(), &[0]);
            assert_eq!(
                cumulative_trapezoid(&y_empty_batch, None, 1.0, 1)?.dims(),
                &[0, 3]
            );

            // Integer I32 diff (zero iGPU fallback)
            let xi = Tensor::from_i32(&[10, 4, 9, 1], &[4], dev)?;
            assert_eq!(diff(&xi, 1, 0, None, None)?.to_i32_vec()?, vec![-6, 5, -8]);

            // 0-D diff must error
            let sc = Tensor::from_f32(&[1.0], &[], dev)?;
            assert!(diff(&sc, 1, 0, None, None).is_err());

            // Backward pass on iGPU
            let loss = t_x.sum_dims(&[], false)?.add(&ct_x.sum_dims(&[], false)?)?;
            loss.backward()?;
            assert!(y.grad().is_some());

            if dev == Device::Igpu {
                assert_eq!(
                    fire_backend::execution_stats().cpu_fallback_ops,
                    fb0,
                    "diff/trapezoid/cumulative_trapezoid on iGPU must have zero CPU fallback"
                );
            }
        }

        // Strict F64 gradcheck for diff, trapezoid, cumulative_trapezoid (including wrt x!)
        let y64 = Tensor::from_f64(
            &[1.2, -0.5, 2.4, 3.1, 0.7, 1.9, -1.1, 0.4],
            &[2, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let p64 = Tensor::from_f64(&[0.2, -0.3], &[2, 1], Device::Cpu)?.with_requires_grad(true);
        let a64 = Tensor::from_f64(&[1.5, 2.5], &[2, 1], Device::Cpu)?.with_requires_grad(true);
        let x1d =
            Tensor::from_f64(&[0.0, 0.5, 1.7, 3.2], &[4], Device::Cpu)?.with_requires_grad(true);
        let x2d = Tensor::from_f64(
            &[0.0, 0.6, 1.5, 2.9, 0.1, 0.9, 2.2, 4.0],
            &[2, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);

        gradcheck(
            |ins| diff(&ins[0], 2, 1, Some(&ins[1]), Some(&ins[2])),
            &[&y64, &p64, &a64],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| trapezoid(&ins[0], None, 1.75, 1),
            &[&y64],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| trapezoid(&ins[0], Some(&ins[1]), 1.0, 1),
            &[&y64, &x1d],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| cumulative_trapezoid(&ins[0], Some(&ins[1]), 1.0, -1),
            &[&y64, &x2d],
            GradcheckConfig::default(),
        )?;
        Ok(())
    }

    #[test]
    fn test_float_manipulation_ops_and_gradcheck() -> FireResult<()> {
        for dev in test_devices() {
            let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

            // hypot forward + backward including (0, 0) -> NaN grad parity
            let a = Tensor::from_f32(&[3.0, 0.0, -5.0], &[3], dev)?.with_requires_grad(true);
            let b = Tensor::from_f32(&[4.0, 0.0, 12.0], &[3], dev)?.with_requires_grad(true);
            let h = hypot(&a, &b)?;
            assert_close_f64(&h.to_f64_vec()?, &[5.0, 0.0, 13.0], 1e-5, "hypot fwd");
            h.sum_dims(&[], false)?.backward()?;
            let ga = a.grad().expect("hypot da").to_f64_vec()?;
            let gb = b.grad().expect("hypot db").to_f64_vec()?;
            assert_close_f64(&ga, &[0.6, f64::NAN, -5.0 / 13.0], 1e-5, "hypot da");
            assert_close_f64(&gb, &[0.8, f64::NAN, 12.0 / 13.0], 1e-5, "hypot db");

            // copysign forward + exact backward signs & db == 0
            let ca = Tensor::from_f32(&[1.5, -2.5, -4.0, 2.0], &[4], dev)?.with_requires_grad(true);
            let cb = Tensor::from_f32(&[-1.0, 1.0, -0.5, 3.0], &[4], dev)?.with_requires_grad(true);
            let cs = copysign(&ca, &cb)?;
            assert_close_f64(
                &cs.to_f64_vec()?,
                &[-1.5, 2.5, -4.0, 2.0],
                1e-6,
                "copysign fwd",
            );
            let weights = Tensor::from_f32(&[2.0, 3.0, 5.0, 7.0], &[4], dev)?;
            cs.mul(&weights)?.sum_dims(&[], false)?.backward()?;
            assert_close_f64(
                &ca.grad().expect("copysign da").to_f64_vec()?,
                &[-2.0, -3.0, 5.0, 7.0],
                1e-6,
                "copysign da",
            );
            assert_close_f64(
                &cb.grad().expect("copysign db").to_f64_vec()?,
                &[0.0, 0.0, 0.0, 0.0],
                1e-6,
                "copysign db",
            );

            // nextafter & heaviside (non-differentiable)
            let na = nextafter(
                &Tensor::from_f32(&[1.0, 1.0, 0.0], &[3], dev)?,
                &Tensor::from_f32(&[2.0, 0.0, -1.0], &[3], dev)?,
            )?;
            let nav = na.to_f32_vec()?;
            assert_eq!(nav[0], f32::from_bits(1.0f32.to_bits() + 1));
            assert_eq!(nav[1], f32::from_bits(1.0f32.to_bits() - 1));
            assert_eq!(nav[2].to_bits(), 0x8000_0001u32);
            assert!(!na.requires_grad());

            let hv = heaviside(
                &Tensor::from_f32(&[-2.0, 0.0, 3.5], &[3], dev)?,
                &Tensor::from_f32(&[0.5], &[1], dev)?,
            )?;
            assert_close_f64(&hv.to_f64_vec()?, &[0.0, 0.5, 1.0], 1e-6, "heaviside");
            assert!(!hv.requires_grad());

            // frexp -> (mantissa, I32 exponent) & ldexp round-trip + backward
            let fx = Tensor::from_f32(&[0.0, 1.0, -6.0, 0.25], &[4], dev)?;
            let (mant, exp) = frexp(&fx)?;
            assert_eq!(mant.dtype(), DType::F32);
            assert_eq!(exp.dtype(), DType::I32);
            assert_close_f64(
                &mant.to_f64_vec()?,
                &[0.0, 0.5, -0.75, 0.5],
                1e-6,
                "frexp mant",
            );
            assert_eq!(exp.to_i32_vec()?, vec![0, 1, 3, -1]);

            let mant_g = mant.clone_tensor()?.with_requires_grad(true);
            let recon = ldexp(&mant_g, &exp)?;
            assert_close_f64(
                &recon.to_f64_vec()?,
                &[0.0, 1.0, -6.0, 0.25],
                1e-6,
                "ldexp recon",
            );
            recon.sum_dims(&[], false)?.backward()?;
            assert_close_f64(
                &mant_g.grad().expect("ldexp da").to_f64_vec()?,
                &[1.0, 2.0, 8.0, 0.5],
                1e-6,
                "ldexp da",
            );

            // Broadcasted hypot/copysign/ldexp backward on device (verifying zero iGPU fallback)
            let ba = Tensor::from_f32(&[3.0, -4.0], &[2, 1], dev)?.with_requires_grad(true);
            let bb = Tensor::from_f32(&[-4.0, 3.0, 0.0], &[1, 3], dev)?.with_requires_grad(true);
            let be = Tensor::from_i32(&[1, -1, 2], &[1, 3], dev)?;
            let bh = hypot(&ba, &bb)?;
            let bc = copysign(&ba, &bb)?;
            let bl = ldexp(&ba, &be)?;
            let combined = bh
                .sum_dims(&[], false)?
                .add(&bc.sum_dims(&[], false)?)?
                .add(&bl.sum_dims(&[], false)?)?;
            combined.backward()?;
            assert_eq!(ba.grad().expect("ba grad").dims(), &[2, 1]);
            assert_eq!(bb.grad().expect("bb grad").dims(), &[1, 3]);

            // F16 / BF16 zero-fallback check on iGPU for scan + float manipulation ops
            if dev == Device::Igpu {
                for dt in [DType::F16, DType::BF16] {
                    let x_lp = Tensor::from_f32(&[1.0, 3.0, 2.0, 4.0], &[2, 2], dev)?
                        .to_dtype(dt)?
                        .with_requires_grad(true);
                    let y_lp =
                        Tensor::from_f32(&[-2.0, 0.5, 1.5, -1.0], &[2, 2], dev)?.to_dtype(dt)?;
                    let (cmv, _) = cummax(&x_lp, 1)?;
                    let lce = logcumsumexp(&x_lp, 1)?;
                    let hyp = hypot(&x_lp, &y_lp)?;
                    let (_, fe_lp) = frexp(&x_lp)?;
                    let ld = ldexp(&x_lp, &fe_lp)?;
                    let tot = cmv
                        .sum_dims(&[], false)?
                        .add(&lce.sum_dims(&[], false)?)?
                        .add(&hyp.sum_dims(&[], false)?)?
                        .add(&ld.sum_dims(&[], false)?)?;
                    tot.backward()?;
                    assert!(x_lp.grad().is_some());
                }
            }

            if dev == Device::Igpu {
                let stats = fire_backend::execution_stats();
                assert!(stats.igpu_ops > 0, "expected real OpenCL iGPU execution");
                assert_eq!(
                    stats.cpu_fallback_ops, fb0,
                    "float manipulation ops on iGPU must have zero CPU fallback"
                );
            }
        }

        // Broadcasted F64 gradcheck for hypot, copysign, ldexp
        let a64 = Tensor::from_f64(&[1.5, -2.2], &[2, 1], Device::Cpu)?.with_requires_grad(true);
        let b64 =
            Tensor::from_f64(&[-0.7, 3.1, -1.4], &[1, 3], Device::Cpu)?.with_requires_grad(true);
        let e32 = Tensor::from_i32(&[-2, 0, 3], &[1, 3], Device::Cpu)?;
        gradcheck(
            |ins| hypot(&ins[0], &ins[1]),
            &[&a64, &b64],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| copysign(&ins[0], &ins[1]),
            &[&a64, &b64],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| ldexp(&ins[0], &ins[1]),
            &[&a64, &e32],
            GradcheckConfig::default(),
        )?;
        Ok(())
    }

    #[test]
    fn test_gcd_lcm_and_bitwise_ops_all_devices() -> FireResult<()> {
        for dev in test_devices() {
            let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

            let a = Tensor::from_i32(&[12, -18, 0, 7], &[4], dev)?;
            let b = Tensor::from_i32(&[8, 24, 0, 0], &[4], dev)?;
            assert_eq!(gcd(&a, &b)?.to_i32_vec()?, vec![4, 6, 0, 7]);
            assert_eq!(lcm(&a, &b)?.to_i32_vec()?, vec![24, 72, 0, 0]);

            // Bitwise on I32 (signed arithmetic right shift)
            let x = Tensor::from_i32(&[-8, 5, 12, -1], &[4], dev)?;
            let m = Tensor::from_i32(&[3, 3, 10, 15], &[4], dev)?;
            assert_eq!(bitwise_and(&x, &m)?.to_i32_vec()?, vec![0, 1, 8, 15]);
            assert_eq!(bitwise_or(&x, &m)?.to_i32_vec()?, vec![-5, 7, 14, -1]);
            assert_eq!(bitwise_xor(&x, &m)?.to_i32_vec()?, vec![-5, 6, 6, -16]);
            assert_eq!(bitwise_not(&x)?.to_i32_vec()?, vec![7, -6, -13, 0]);

            let sh = Tensor::from_i32(&[1, 2, 0, 35], &[4], dev)?;
            assert_eq!(
                bitwise_left_shift(&x, &sh)?.to_i32_vec()?,
                vec![-16, 20, 12, 0]
            );
            assert_eq!(
                bitwise_right_shift(&x, &sh)?.to_i32_vec()?,
                vec![-4, 1, 12, -1]
            );

            // Unsigned U8 logical right shift vs signed I8 arithmetic right shift
            let u8_t = Tensor::from_bytes(&[0xF0u8, 0x81u8], &[2], DType::U8, dev)?;
            assert_eq!(
                bitwise_right_shift_scalar(&u8_t, 4)?.to_bytes()?,
                vec![0x0Fu8, 0x08u8]
            );
            // PyTorch category-based scalar promotion preserves integer tensor dtypes via wrapping
            // cast (e.g. `256 as u8 == 0`, `200 as i8 == -56`, `~1 as u8 == 0xFE`).
            assert_eq!(
                bitwise_left_shift_scalar(&u8_t, 8)?.to_bytes()?,
                vec![0u8, 0u8]
            );
            let sh256 = bitwise_left_shift_scalar(&u8_t, 256)?;
            assert_eq!(sh256.dtype(), DType::U8);
            assert_eq!(sh256.to_bytes()?, vec![0xF0u8, 0x81u8]);
            let or256 = bitwise_or_scalar(&u8_t, 256)?;
            assert_eq!(or256.dtype(), DType::U8);
            assert_eq!(or256.to_bytes()?, vec![0xF0u8, 0x81u8]);
            let i8_t = Tensor::from_i8(&[-16, 32], &[2], dev)?;
            assert_eq!(
                bitwise_right_shift_scalar(&i8_t, 2)?.to_i8_vec()?,
                vec![-4, 8]
            );
            assert_eq!(
                bitwise_right_shift_scalar(&i8_t, 12)?.to_i8_vec()?,
                vec![-1, 0]
            );
            let i8_wrap = bitwise_or_scalar(&i8_t, 200)?;
            assert_eq!(i8_wrap.dtype(), DType::I8);
            assert_eq!(
                i8_wrap.to_i8_vec()?,
                vec![-16i8 | (200i64 as i8), 32i8 | (200i64 as i8)]
            );

            // Bool bitwise (AND/OR/XOR/NOT valid; tensor-tensor shift/gcd rejected;
            // scalar ops outside {0, 1} or shifts promote to I64 per A10-B M8).
            let ba = Tensor::from_bool(&[true, true, false, false], &[4], dev)?;
            let bb = Tensor::from_bool(&[true, false, true, false], &[4], dev)?;
            assert_eq!(
                bitwise_and(&ba, &bb)?.to_bool_vec()?,
                vec![true, false, false, false]
            );
            assert_eq!(
                bitwise_or(&ba, &bb)?.to_bool_vec()?,
                vec![true, true, true, false]
            );
            assert_eq!(
                bitwise_xor(&ba, &bb)?.to_bool_vec()?,
                vec![false, true, true, false]
            );
            assert_eq!(
                bitwise_not(&ba)?.to_bool_vec()?,
                vec![false, false, true, true]
            );
            assert!(bitwise_left_shift(&ba, &bb).is_err());
            assert!(gcd(&ba, &bb).is_err());

            let ba_in_range = bitwise_and_scalar(&ba, 1)?;
            assert_eq!(ba_in_range.dtype(), DType::Bool);
            assert_eq!(ba_in_range.to_bool_vec()?, vec![true, true, false, false]);
            let ba_promo = bitwise_or_scalar(&ba, 2)?;
            assert_eq!(ba_promo.dtype(), DType::I64);
            assert_eq!(ba_promo.to_i64_vec()?, vec![3, 3, 2, 2]);
            let ba_shift = bitwise_left_shift_scalar(&ba, 2)?;
            assert_eq!(ba_shift.dtype(), DType::I64);
            assert_eq!(ba_shift.to_i64_vec()?, vec![4, 4, 0, 0]);
            let i32_wrap = bitwise_or_scalar(&x, 1i64 << 40)?;
            assert_eq!(i32_wrap.dtype(), DType::I32);
            assert_eq!(i32_wrap.to_i32_vec()?, vec![-8, 5, 12, -1]);
            let i32_mask = bitwise_and_scalar(&x, 0x8000_0000i64)?;
            assert_eq!(i32_mask.dtype(), DType::I32);
            assert_eq!(i32_mask.to_i32_vec()?, vec![i32::MIN, 0, 0, i32::MIN]);

            // Scalar overloads
            assert_eq!(
                bitwise_and_scalar(&x, 0xF)?.to_i32_vec()?,
                vec![8, 5, 12, 15]
            );
            assert_eq!(bitwise_or_scalar(&x, 1)?.to_i32_vec()?, vec![-7, 5, 13, -1]);
            assert_eq!(
                bitwise_xor_scalar(&x, -1)?.to_i32_vec()?,
                vec![7, -6, -13, 0]
            );
            assert_eq!(
                bitwise_left_shift_scalar(&x, 2)?.to_i32_vec()?,
                vec![-32, 20, 48, -4]
            );

            // Mixed integer promotion (I32 + I64 -> I64)
            let a64 = Tensor::from_i64(&[18, 25], &[2], dev)?;
            let b32 = Tensor::from_i32(&[12, 15], &[2], dev)?;
            let g_mix = gcd(&a64, &b32)?;
            assert_eq!(g_mix.dtype(), DType::I64);
            assert_eq!(g_mix.to_i64_vec()?, vec![6, 5]);

            if dev == Device::Igpu {
                assert_eq!(
                    fire_backend::execution_stats().cpu_fallback_ops,
                    fb0,
                    "gcd/lcm/bitwise ops on iGPU must have zero CPU fallback"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_layout_helpers_and_gradcheck() -> FireResult<()> {
        for dev in test_devices() {
            let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

            // hstack: 1D -> cat(0), 0D -> cat(0), 2D -> cat(1)
            let a1 = Tensor::from_f32(&[1.0, 2.0], &[2], dev)?;
            let b1 = Tensor::from_f32(&[3.0, 4.0, 5.0], &[3], dev)?;
            let hs1 = hstack(&[&a1, &b1])?;
            assert_eq!(hs1.dims(), &[5]);
            assert_close_f64(
                &hs1.to_f64_vec()?,
                &[1.0, 2.0, 3.0, 4.0, 5.0],
                1e-6,
                "hstack 1D",
            );

            let s0 = Tensor::from_f32(&[9.0], &[], dev)?;
            let hs0 = hstack(&[&s0, &a1])?;
            assert_eq!(hs0.dims(), &[3]);
            assert_close_f64(&hs0.to_f64_vec()?, &[9.0, 1.0, 2.0], 1e-6, "hstack 0D+1D");

            let m1 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], dev)?;
            let m2 = Tensor::from_f32(&[5.0, 6.0], &[2, 1], dev)?;
            let hs2 = hstack(&[&m1, &m2])?;
            assert_eq!(hs2.dims(), &[2, 3]);
            assert_close_f64(
                &hs2.to_f64_vec()?,
                &[1.0, 2.0, 5.0, 3.0, 4.0, 6.0],
                1e-6,
                "hstack 2D",
            );

            // vstack: 1D -> [2, 2]
            let v1 = Tensor::from_f32(&[1.0, 2.0], &[2], dev)?;
            let v2 = Tensor::from_f32(&[3.0, 4.0], &[2], dev)?;
            let vs = vstack(&[&v1, &v2])?;
            assert_eq!(vs.dims(), &[2, 2]);
            assert_close_f64(&vs.to_f64_vec()?, &[1.0, 2.0, 3.0, 4.0], 1e-6, "vstack 1D");

            // dstack: 2D [2, 2] -> [2, 2, 2]
            let ds = dstack(&[&m1, &m1])?;
            assert_eq!(ds.dims(), &[2, 2, 2]);
            assert_close_f64(
                &ds.to_f64_vec()?,
                &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
                1e-6,
                "dstack 2D",
            );

            // column_stack: 1D [2] + 2D [2, 2] -> [2, 3]
            let cs = column_stack(&[&v1, &m1])?;
            assert_eq!(cs.dims(), &[2, 3]);
            assert_close_f64(
                &cs.to_f64_vec()?,
                &[1.0, 1.0, 2.0, 2.0, 3.0, 4.0],
                1e-6,
                "column_stack",
            );

            // tensor_split: uneven sections, sections > dim_size, negative & out-of-range indices
            let seq = Tensor::from_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], &[8], dev)?;
            let sec = tensor_split(&seq, TensorSplitSpec::Sections(3), 0)?;
            assert_eq!(sec.len(), 3);
            assert_eq!(sec[0].dims(), &[3]);
            assert_eq!(sec[1].dims(), &[3]);
            assert_eq!(sec[2].dims(), &[2]);
            assert_close_f64(
                &sec[2].to_f64_vec()?,
                &[6.0, 7.0],
                1e-6,
                "tensor_split uneven",
            );

            let many = tensor_split(&a1, TensorSplitSpec::Sections(4), 0)?;
            assert_eq!(
                many.iter().map(|t| t.dims()[0]).collect::<Vec<_>>(),
                vec![1, 1, 0, 0]
            );

            let idxs = tensor_split(&seq, TensorSplitSpec::Indices(&[-10, 2, 6, 4, 20]), 0)?;
            assert_eq!(idxs.len(), 6);
            assert_eq!(idxs[0].dims(), &[0]);
            assert_close_f64(&idxs[1].to_f64_vec()?, &[0.0, 1.0], 1e-6, "split idx 1");
            assert_close_f64(
                &idxs[2].to_f64_vec()?,
                &[2.0, 3.0, 4.0, 5.0],
                1e-6,
                "split idx 2",
            );
            assert_eq!(idxs[3].dims(), &[0]);
            assert_close_f64(
                &idxs[4].to_f64_vec()?,
                &[4.0, 5.0, 6.0, 7.0],
                1e-6,
                "split idx 4",
            );
            assert_eq!(idxs[5].dims(), &[0]);

            // rot90 on non-square [2, 3] for k = 0, 1, 2, 3, -1
            let r_in = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], dev)?;
            let r0 = rot90(&r_in, 0, [0, 1])?;
            assert_eq!(r0.dims(), &[2, 3]);
            assert_close_f64(
                &r0.to_f64_vec()?,
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                1e-6,
                "rot90 k=0",
            );
            let r1 = rot90(&r_in, 1, [0, 1])?;
            assert_eq!(r1.dims(), &[3, 2]);
            assert_close_f64(
                &r1.to_f64_vec()?,
                &[3.0, 6.0, 2.0, 5.0, 1.0, 4.0],
                1e-6,
                "rot90 k=1",
            );
            let r2 = rot90(&r_in, 2, [0, 1])?;
            assert_eq!(r2.dims(), &[2, 3]);
            assert_close_f64(
                &r2.to_f64_vec()?,
                &[6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
                1e-6,
                "rot90 k=2",
            );
            let r3 = rot90(&r_in, -1, [0, 1])?;
            assert_eq!(r3.dims(), &[3, 2]);
            assert_close_f64(
                &r3.to_f64_vec()?,
                &[4.0, 1.0, 5.0, 2.0, 6.0, 3.0],
                1e-6,
                "rot90 k=-1",
            );
            assert!(rot90(&r_in, 1, [0, 0]).is_err());

            // broadcast_tensors: zero-copy expand views sharing storage_id
            let bt_a = Tensor::from_f32(&[1.0, 2.0], &[2, 1], dev)?;
            let bt_b = Tensor::from_f32(&[10.0, 20.0, 30.0], &[1, 3], dev)?;
            let bts = broadcast_tensors(&[&bt_a, &bt_b])?;
            assert_eq!(bts.len(), 2);
            assert_eq!(bts[0].dims(), &[2, 3]);
            assert_eq!(bts[1].dims(), &[2, 3]);
            assert!(bts[0].is_view() && bts[1].is_view());
            assert_eq!(bts[0].storage_id(), bt_a.storage_id());
            assert_eq!(bts[1].storage_id(), bt_b.storage_id());
            assert_close_f64(
                &bts[0].add(&bts[1])?.to_f64_vec()?,
                &[11.0, 21.0, 31.0, 12.0, 22.0, 32.0],
                1e-6,
                "broadcast_tensors sum",
            );

            // Empty/error edge cases & 3D rot90
            assert!(hstack(&[]).is_err());
            assert!(vstack(&[]).is_err());
            assert!(dstack(&[]).is_err());
            assert!(column_stack(&[]).is_err());
            assert!(tensor_split(&seq, TensorSplitSpec::Sections(0), 0).is_err());
            assert_eq!(
                tensor_split(&seq, TensorSplitSpec::Indices(&[]), 0)?.len(),
                1
            );
            assert!(rot90(&a1, 1, [0, 1]).is_err());
            assert!(broadcast_tensors(&[])?.is_empty());

            let t3 = Tensor::from_f32(
                &(0..24).map(|i| i as f32).collect::<Vec<_>>(),
                &[2, 3, 4],
                dev,
            )?;
            let r3d = rot90(&t3, -3, [2, 0])?;
            assert_eq!(r3d.dims(), &[4, 3, 2]);
            let r3d_back = rot90(&r3d, 3, [2, 0])?;
            assert_eq!(r3d_back.dims(), &[2, 3, 4]);
            assert_close_f64(
                &r3d_back.to_f64_vec()?,
                &t3.to_f64_vec()?,
                1e-6,
                "rot90 3D roundtrip",
            );

            if dev == Device::Igpu {
                assert_eq!(
                    fire_backend::execution_stats().cpu_fallback_ops,
                    fb0,
                    "layout helpers on iGPU must have zero CPU fallback"
                );
            }
        }

        // F64 gradcheck for layout helpers
        let x1 = Tensor::from_f64(&[1.0, -2.0, 3.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let x2 = Tensor::from_f64(&[4.0, 5.0, -6.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let mat = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let col = Tensor::from_f64(&[0.5, -1.5], &[2, 1], Device::Cpu)?.with_requires_grad(true);
        let row =
            Tensor::from_f64(&[2.0, -3.0, 4.0], &[1, 3], Device::Cpu)?.with_requires_grad(true);

        gradcheck(
            |ins| hstack(&[&ins[0], &ins[1]]),
            &[&x1, &x2],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| vstack(&[&ins[0], &ins[1]]),
            &[&x1, &x2],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| dstack(&[&ins[0], &ins[1]]),
            &[&x1, &x2],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| column_stack(&[&ins[0], &ins[1]]),
            &[&x1, &x2],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| {
                let parts = tensor_split(&ins[0], TensorSplitSpec::Sections(2), 1)?;
                let w = Tensor::full_like(&parts[1], 2.5)?;
                parts[0]
                    .sum_dims(&[], false)?
                    .add(&parts[1].mul(&w)?.sum_dims(&[], false)?)
            },
            &[&mat],
            GradcheckConfig::default(),
        )?;
        for k in [0, 1, 2, 3, -1] {
            gradcheck(
                |ins| rot90(&ins[0], k, [0, 1]),
                &[&mat],
                GradcheckConfig::default(),
            )?;
        }
        gradcheck(
            |ins| {
                let b = broadcast_tensors(&[&ins[0], &ins[1]])?;
                b[0].mul(&b[1])
            },
            &[&col, &row],
            GradcheckConfig::default(),
        )?;
        Ok(())
    }

    #[test]
    fn test_meta_device_shape_and_dtype_inference() -> FireResult<()> {
        let mf = Tensor::empty(&[2, 5], DType::F32, Device::Meta)?;
        let mi = Tensor::empty(&[2, 5], DType::I32, Device::Meta)?;
        let (cv, ci) = cummax(&mf, 1)?;
        assert_eq!(cv.dims(), &[2, 5]);
        assert_eq!(ci.dtype(), DType::I64);
        assert_eq!(logcumsumexp(&mf, -1)?.dims(), &[2, 5]);
        assert_eq!(diff(&mf, 2, 1, None, None)?.dims(), &[2, 3]);
        assert_eq!(trapezoid(&mf, None, 0.5, 1)?.dims(), &[2]);
        assert_eq!(cumulative_trapezoid(&mf, None, 0.5, 1)?.dims(), &[2, 4]);
        assert_eq!(hypot(&mf, &mf)?.dims(), &[2, 5]);
        assert_eq!(copysign(&mf, &mf)?.dims(), &[2, 5]);
        assert_eq!(nextafter(&mf, &mf)?.dims(), &[2, 5]);
        assert_eq!(heaviside(&mf, &mf)?.dims(), &[2, 5]);
        let (fm, fe) = frexp(&mf)?;
        assert_eq!(fm.dtype(), DType::F32);
        assert_eq!(fe.dtype(), DType::I32);
        assert_eq!(ldexp(&mf, &mi)?.dims(), &[2, 5]);
        assert_eq!(gcd(&mi, &mi)?.dims(), &[2, 5]);
        assert_eq!(lcm(&mi, &mi)?.dims(), &[2, 5]);
        assert_eq!(bitwise_not(&mi)?.dims(), &[2, 5]);
        assert_eq!(bitwise_and_scalar(&mi, 7)?.dims(), &[2, 5]);
        assert_eq!(rot90(&mf, 1, [0, 1])?.dims(), &[5, 2]);
        Ok(())
    }

    #[test]
    fn test_a10b_remediation_regressions() -> FireResult<()> {
        use crate::autograd::grad_ext;

        for dev in test_devices() {
            let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

            // 1. A10-B C2: Exact native wrapping integer diff (I64 > 2^53, I32 > 2^24, I8 wrap)
            let big_i64 = 1i64 << 55;
            let t_i64 = Tensor::from_i64(&[big_i64, big_i64 + 1, big_i64 + 4], &[3], dev)?;
            assert_eq!(diff(&t_i64, 1, 0, None, None)?.to_i64_vec()?, vec![1, 3]);

            let big_i32 = 1i32 << 25;
            let t_i32 = Tensor::from_i32(&[big_i32, big_i32 + 1, big_i32 + 5], &[3], dev)?;
            assert_eq!(diff(&t_i32, 1, 0, None, None)?.to_i32_vec()?, vec![1, 4]);

            let t_i8 = Tensor::from_i8(&[-100, 100], &[2], dev)?;
            assert_eq!(diff(&t_i8, 1, 0, None, None)?.to_i8_vec()?, vec![-56]);

            // 2. A10-B C3: CopysignBackward at +0.0, -0.0, +inf, -inf, NaN
            let ca = Tensor::from_f32(
                &[0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 2.5],
                &[6],
                dev,
            )?
            .with_requires_grad(true);
            let cb = Tensor::from_f32(&[-1.0, 1.0, -1.0, 1.0, 1.0, -1.0], &[6], dev)?;
            let cs = copysign(&ca, &cb)?;
            cs.sum_dims(&[], false)?.backward()?;
            assert_close_f64(
                &ca.grad().expect("copysign edge da").to_f64_vec()?,
                &[0.0, 0.0, f64::NAN, f64::NAN, f64::NAN, -1.0],
                1e-6,
                "copysign edge da",
            );

            // 3. A10-B M7 & Minor #8: trapezoid Bool rejection, rank-padded x, len <= 1 autograd + NaN
            let tb = Tensor::from_bool(&[true, false, true], &[3], dev)?;
            assert!(matches!(
                trapezoid(&tb, None, 1.0, 0),
                Err(FireError::DTypeMismatch(_))
            ));
            assert!(matches!(
                cumulative_trapezoid(&tb, None, 1.0, 0),
                Err(FireError::DTypeMismatch(_))
            ));
            let ty_ok = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], dev)?;
            assert!(matches!(
                trapezoid(&ty_ok, Some(&tb), 1.0, 0),
                Err(FireError::DTypeMismatch(_))
            ));

            // 1 < x.rank() < y.rank(): 2-D x [2, 3] with 3-D y [2, 2, 3]
            let y3 = Tensor::from_f32(
                &(1..=12).map(|v| v as f32).collect::<Vec<_>>(),
                &[2, 2, 3],
                dev,
            )?
            .with_requires_grad(true);
            let x2 = Tensor::from_f32(&[0.0, 1.0, 3.0, 0.0, 2.0, 4.0], &[2, 3], dev)?;
            let t3 = trapezoid(&y3, Some(&x2), 1.0, -1)?;
            assert_eq!(t3.dims(), &[2, 2]);
            // batch 0 row 0: y=[1,2,3], x=[0,1,3] -> 1.5*1 + 2.5*2 = 6.5
            // batch 0 row 1: y=[4,5,6], x=[0,2,4] -> 4.5*2 + 5.5*2 = 20.0
            // batch 1 row 0: y=[7,8,9], x=[0,1,3] -> 7.5*1 + 8.5*2 = 24.5
            // batch 1 row 1: y=[10,11,12], x=[0,2,4] -> 10.5*2 + 11.5*2 = 44.0
            assert_close_f64(
                &t3.to_f64_vec()?,
                &[6.5, 20.0, 24.5, 44.0],
                1e-4,
                "trapezoid 3D/2D",
            );
            let ct3 = cumulative_trapezoid(&y3, Some(&x2), 1.0, -1)?;
            assert_eq!(ct3.dims(), &[2, 2, 2]);

            // len == 1 propagates NaN and preserves autograd graph with 0 grad
            let y_nan = Tensor::from_f32(&[f32::NAN], &[1], dev)?.with_requires_grad(true);
            let t_nan = trapezoid(&y_nan, None, 1.0, 0)?;
            assert!(t_nan.requires_grad());
            assert!(t_nan.to_f64_vec()?[0].is_nan());

            let y_one = Tensor::from_f32(&[3.5, 7.0], &[2, 1], dev)?.with_requires_grad(true);
            let t_one = trapezoid(&y_one, None, 1.0, 1)?;
            assert!(t_one.requires_grad());
            assert_close_f64(&t_one.to_f64_vec()?, &[0.0, 0.0], 1e-6, "trapezoid len=1");
            t_one.sum_dims(&[], false)?.backward()?;
            assert_close_f64(
                &y_one.grad().expect("trapezoid len=1 grad").to_f64_vec()?,
                &[0.0, 0.0],
                1e-6,
                "trapezoid len=1 grad",
            );

            let y_zero = Tensor::zeros(&[2, 0], DType::F32, dev)?.with_requires_grad(true);
            let t_zero = trapezoid(&y_zero, None, 1.0, 1)?;
            assert!(t_zero.requires_grad());
            assert_eq!(t_zero.dims(), &[2]);
            t_zero.sum_dims(&[], false)?.backward()?;
            assert_eq!(y_zero.grad().expect("trapezoid len=0 grad").dims(), &[2, 0]);

            let y_ct1 = Tensor::from_f32(&[2.0, 4.0], &[2, 1], dev)?.with_requires_grad(true);
            let ct_one = cumulative_trapezoid(&y_ct1, None, 1.0, 1)?;
            assert!(ct_one.requires_grad());
            assert_eq!(ct_one.dims(), &[2, 0]);
            ct_one.sum_dims(&[], false)?.backward()?;
            assert_close_f64(
                &y_ct1.grad().expect("ct len=1 grad").to_f64_vec()?,
                &[0.0, 0.0],
                1e-6,
                "cumulative_trapezoid len=1 grad",
            );

            // 4. A10-B M9: diff(x, n=0) validates prepend/append rank, non-diff dims, and device
            let dx = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], dev)?;
            let bad_rank = Tensor::from_f32(&[1.0, 2.0], &[2], dev)?;
            let bad_dim = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3, 1], dev)?;
            let good_edge = Tensor::from_f32(&[0.0, 0.0], &[2, 1], dev)?;
            assert!(diff(&dx, 0, 1, Some(&bad_rank), None).is_err());
            assert!(diff(&dx, 0, 1, None, Some(&bad_dim)).is_err());
            assert_eq!(
                diff(&dx, 0, 1, Some(&good_edge), Some(&good_edge))?.dims(),
                &[2, 3]
            );
            if dev == Device::Igpu {
                let cpu_edge = Tensor::from_f32(&[0.0, 0.0], &[2, 1], Device::Cpu)?;
                assert!(diff(&dx, 0, 1, Some(&cpu_edge), None).is_err());
            }

            // 5. A10-B Minor #3: create_graph = true on CumExtremumBackward & LogCumSumExpBackward
            let cm_x = Tensor::from_f32(&[1.0, 4.0, 2.0], &[3], dev)?.with_requires_grad(true);
            let (cm_v, _) = cummax(&cm_x, 0)?;
            let cm_g1 = grad_ext(
                &[cm_v.mul(&cm_v)?.sum_dims(&[], false)?],
                std::slice::from_ref(&cm_x),
                None,
                false,
                true,
                false,
            )?[0]
                .clone()
                .expect("cummax g1");
            assert!(cm_g1.requires_grad());
            assert_close_f64(&cm_g1.to_f64_vec()?, &[2.0, 16.0, 0.0], 1e-4, "cummax g1");
            let cm_g2 = grad_ext(
                &[cm_g1.sum_dims(&[], false)?],
                std::slice::from_ref(&cm_x),
                None,
                false,
                false,
                false,
            )?[0]
                .clone()
                .expect("cummax g2");
            assert_close_f64(&cm_g2.to_f64_vec()?, &[2.0, 4.0, 0.0], 1e-4, "cummax g2");

            let lce_x = Tensor::from_f32(&[0.5, 1.5], &[2], dev)?.with_requires_grad(true);
            let lce_w = Tensor::from_f32(&[1.0, -2.0], &[2], dev)?;
            let lce_g1 = grad_ext(
                &[logcumsumexp(&lce_x, 0)?.sum_dims(&[], false)?],
                std::slice::from_ref(&lce_x),
                None,
                false,
                true,
                false,
            )?[0]
                .clone()
                .expect("logcumsumexp g1");
            assert!(lce_g1.requires_grad());
            let lce_g2 = grad_ext(
                &[lce_g1.mul(&lce_w)?.sum_dims(&[], false)?],
                std::slice::from_ref(&lce_x),
                None,
                false,
                false,
                false,
            )?[0]
                .clone()
                .expect("logcumsumexp g2");
            // For x = [a, b], g1 = [1 + p, 1 - p], p = sigmoid(a - b).
            // H = w0*(1+p) + w1*(1-p) => dH/da = (w0 - w1)*p*(1-p), dH/db = -(w0 - w1)*p*(1-p).
            let p = 1.0 / (1.0 + (1.5_f64 - 0.5_f64).exp());
            let d2 = (1.0 - (-2.0)) * p * (1.0 - p);
            assert_close_f64(&lce_g2.to_f64_vec()?, &[d2, -d2], 1e-4, "logcumsumexp g2");

            if dev == Device::Igpu {
                assert_eq!(
                    fire_backend::execution_stats().cpu_fallback_ops,
                    fb0,
                    "A10-B regressions on iGPU must have cpu_fallback_ops == 0"
                );
            }
        }

        // High-precision F64 create_graph check on LogCumSumExp with mixed-sign upstream grads
        let lx = Tensor::from_f64(&[80.0, 80.5, 81.2], &[3], Device::Cpu)?.with_requires_grad(true);
        let lw = Tensor::from_f64(&[1.2, -0.7, 0.5], &[3], Device::Cpu)?;
        let lv = Tensor::from_f64(&[0.3, -1.1, 0.8], &[3], Device::Cpu)?;
        let lg1 = grad_ext(
            &[logcumsumexp(&lx, 0)?.mul(&lw)?.sum_dims(&[], false)?],
            std::slice::from_ref(&lx),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("lce shifted g1");
        let lg2 = grad_ext(
            &[lg1.mul(&lv)?.sum_dims(&[], false)?],
            std::slice::from_ref(&lx),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("lce shifted g2")
            .to_f64_vec()?;
        let eps = 1e-6_f64;
        let base = lx.to_f64_vec()?;
        let mut fd_g2 = vec![0.0_f64; 3];
        for i in 0..3 {
            let mut plus = base.clone();
            let mut minus = base.clone();
            plus[i] += eps;
            minus[i] -= eps;
            let eval = |vals: &[f64]| -> FireResult<f64> {
                let tx = Tensor::from_f64(vals, &[3], Device::Cpu)?.with_requires_grad(true);
                let g = grad_ext(
                    &[logcumsumexp(&tx, 0)?.mul(&lw)?.sum_dims(&[], false)?],
                    std::slice::from_ref(&tx),
                    None,
                    false,
                    false,
                    false,
                )?[0]
                    .clone()
                    .expect("fd lce g1");
                Ok(g.mul(&lv)?.sum_dims(&[], false)?.to_f64_vec()?[0])
            };
            fd_g2[i] = (eval(&plus)? - eval(&minus)?) / (2.0 * eps);
        }
        assert_close_f64(&lg2, &fd_g2, 1e-5, "logcumsumexp shifted mixed-sign g2");
        Ok(())
    }
}
