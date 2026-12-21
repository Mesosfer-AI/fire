use std::sync::Arc;

use fire_types::{DType, FireError, FireResult, Shape};

use super::bitwise_xor;
use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::{scalar_const_f64_like, validate_float_dtype, validate_same_device};
use crate::tensor::Tensor;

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
