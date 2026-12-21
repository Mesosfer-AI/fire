use fire_types::{DType, FireError, FireResult, Shape};

use super::{mask_count_float, mask_to_float, reduce_mask_any, resolve_reduce_axes, scalar_fill};
use crate::autograd::{is_grad_enabled, no_grad};
use crate::ops::{validate_float_dtype, validate_same_device};
use crate::tensor::Tensor;

/// Accumulates low-precision (`F16`/`BF16`) mask counts, sums, and denominators in `F32` so
/// reductions over `> 256` (`BF16`) or `> 65504` (`F16`) elements never lose integer precision
/// or overflow.
#[inline]
fn mask_accum_dtype(dtype: DType) -> DType {
    match dtype {
        DType::F16 | DType::BF16 => DType::F32,
        other => other,
    }
}

/// Attaches a zero-gradient dependency on `dep` to constant `out` when autograd is active,
/// ensuring `.backward()` succeeds with zero gradients instead of failing on a detached tensor.
fn attach_zero_grad_dep(out: &Tensor, dep: &Tensor) -> FireResult<Tensor> {
    if !is_grad_enabled() || !dep.requires_grad() {
        return Ok(out.clone());
    }
    let zero = scalar_fill(0.0, dep.dtype(), dep.device())?;
    let dep_zero = if dep.rank() == 0 {
        dep.mul(&zero)?
    } else {
        dep.sum_dims(&[], false)?.mul(&zero)?
    };
    out.add(&dep_zero)
}

/// Validates and broadcasts `(input, mask)` to their common shape (zero-copy `expand` when
/// broadcasting, preserving autograd through `input`).
fn prepare_masked_input(
    op: &str,
    input: &Tensor,
    mask: Option<&Tensor>,
) -> FireResult<(Tensor, Option<Tensor>)> {
    validate_float_dtype(op, input)?;
    let Some(m) = mask else {
        return Ok((input.clone(), None));
    };
    validate_same_device(op, input, m)?;
    if m.dtype() != DType::Bool {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: mask must have dtype Bool, got {}",
            m.dtype()
        )));
    }
    let common = Shape::broadcast(input.shape(), m.shape())?;
    let x_exp = if input.shape() == &common {
        input.clone()
    } else {
        input.expand(common.dims())?
    };
    let m_exp = if m.shape() == &common {
        m.clone()
    } else {
        m.expand(common.dims())?
    };
    Ok((x_exp, Some(m_exp)))
}

/// Computes the expected output dimensions after reducing `axes` with `keepdim`.
fn reduced_shape_dims(dims: &[usize], axes: &[usize], keepdim: bool) -> Vec<usize> {
    let mut out = Vec::with_capacity(dims.len());
    for (i, &sz) in dims.iter().enumerate() {
        if axes.binary_search(&i).is_ok() {
            if keepdim {
                out.push(1);
            }
        } else {
            out.push(sz);
        }
    }
    out
}

/// Computes a detached finite shift constant (`max` over valid entries, falling back to `0.0`
/// where all masked or non-finite) so `exp(x - shift)` never produces `NaN`/`Inf` at masked slots.
fn stable_masked_max_shift(
    x: &Tensor,
    mask: Option<&Tensor>,
    dims: &[isize],
) -> FireResult<Tensor> {
    no_grad(|| {
        let m_max = masked_amax(x, dims, true, mask)?;
        let zero = scalar_fill(0.0, x.dtype(), x.device())?;
        let is_finite = m_max
            .gt_scalar(f64::NEG_INFINITY)?
            .logical_and(&m_max.lt_scalar(f64::INFINITY)?)?;
        Tensor::where_cond(&is_finite, &m_max, &zero)
    })
}

/// Differentiable masked sum over `dims` (`dims: &[]` reduces all axes; `0.0` where all masked),
/// matching `torch.masked.sum`.
pub fn masked_sum(
    input: &Tensor,
    dims: &[isize],
    keepdim: bool,
    mask: Option<&Tensor>,
) -> FireResult<Tensor> {
    let (x, m_opt) = prepare_masked_input("masked_sum", input, mask)?;
    let _ = resolve_reduce_axes(x.shape(), dims, "masked_sum")?;
    let safe_x = match &m_opt {
        Some(m) => {
            let zero = scalar_fill(0.0, x.dtype(), x.device())?;
            Tensor::where_cond(m, &x, &zero)?
        }
        None => x,
    };
    if safe_x.rank() == 0 {
        return Ok(safe_x);
    }
    safe_x.sum_dims(dims, keepdim)
}

/// Differentiable masked product over `dims` (`dims: &[]` reduces all axes; `1.0` where all masked),
/// matching `torch.masked.prod`.
pub fn masked_prod(
    input: &Tensor,
    dims: &[isize],
    keepdim: bool,
    mask: Option<&Tensor>,
) -> FireResult<Tensor> {
    let (x, m_opt) = prepare_masked_input("masked_prod", input, mask)?;
    let axes = resolve_reduce_axes(x.shape(), dims, "masked_prod")?;
    let safe_x = match &m_opt {
        Some(m) => {
            let one = scalar_fill(1.0, x.dtype(), x.device())?;
            Tensor::where_cond(m, &x, &one)?
        }
        None => x,
    };
    if safe_x.rank() == 0 || axes.is_empty() {
        return Ok(safe_x);
    }

    let out_dims = reduced_shape_dims(safe_x.dims(), &axes, keepdim);
    // If any reduced axis has size 0, the empty product is 1.0 everywhere.
    if axes.iter().any(|&a| safe_x.dims()[a] == 0) {
        let out = Tensor::ones(&out_dims, safe_x.dtype(), safe_x.device())?;
        return attach_zero_grad_dep(&out, &safe_x);
    }

    let mut cur = safe_x;
    for &axis in axes.iter().rev() {
        let len = cur.dims()[axis];
        if len > 1 {
            cur = cur
                .cumprod(axis as isize)?
                .narrow(axis as isize, len - 1, 1)?;
        }
    }
    if keepdim {
        Ok(cur)
    } else {
        cur.reshape(&out_dims)
    }
}

/// Differentiable masked arithmetic mean over `dims` (`NaN` where count == 0, `NaN`-safe backward),
/// matching `torch.masked.mean`.
pub fn masked_mean(
    input: &Tensor,
    dims: &[isize],
    keepdim: bool,
    mask: Option<&Tensor>,
) -> FireResult<Tensor> {
    let (x, m_opt) = prepare_masked_input("masked_mean", input, mask)?;
    let _ = resolve_reduce_axes(x.shape(), dims, "masked_mean")?;
    let Some(m) = m_opt else {
        if x.rank() == 0 {
            return Ok(x);
        }
        return x.mean_dims(dims, keepdim);
    };

    let acc_dt = mask_accum_dtype(x.dtype());
    let zero_x = scalar_fill(0.0, x.dtype(), x.device())?;
    let one_acc = scalar_fill(1.0, acc_dt, x.device())?;
    let nan_acc = scalar_fill(f64::NAN, acc_dt, x.device())?;

    let safe_x = Tensor::where_cond(&m, &x, &zero_x)?;
    let safe_x_acc = if acc_dt == x.dtype() {
        safe_x
    } else {
        safe_x.to_dtype(acc_dt)?
    };
    let sum = if safe_x_acc.rank() == 0 {
        safe_x_acc
    } else {
        safe_x_acc.sum_dims(dims, keepdim)?
    };
    let cnt = mask_count_float(&m, dims, keepdim, acc_dt)?;
    let valid = no_grad(|| cnt.gt_scalar(0.0))?;
    let safe_cnt = no_grad(|| Tensor::where_cond(&valid, &cnt, &one_acc))?;
    let raw = sum.div(&safe_cnt)?;
    let out_acc = Tensor::where_cond(&valid, &raw, &nan_acc)?;
    if acc_dt == x.dtype() {
        Ok(out_acc)
    } else {
        out_acc.to_dtype(x.dtype())
    }
}

/// Internal masked variance returning `(var_in_acc_dtype, valid_mask_opt)` so `masked_std` never
/// feeds `NaN` into `sqrt` backward and retains `F32` accumulation precision for `F16`/`BF16`.
fn masked_var_impl(
    op: &str,
    input: &Tensor,
    dims: &[isize],
    correction: usize,
    keepdim: bool,
    mask: Option<&Tensor>,
) -> FireResult<(Tensor, Option<Tensor>)> {
    let (x, m_opt) = prepare_masked_input(op, input, mask)?;
    let _ = resolve_reduce_axes(x.shape(), dims, op)?;
    let Some(m) = m_opt else {
        if x.rank() == 0 {
            let out = if 1 <= correction {
                scalar_fill(f64::NAN, x.dtype(), x.device())?
            } else {
                Tensor::zeros(&[], x.dtype(), x.device())?
            };
            return Ok((attach_zero_grad_dep(&out, &x)?, None));
        }
        return Ok((x.var_ext(dims, correction, keepdim)?, None));
    };

    let acc_dt = mask_accum_dtype(x.dtype());
    let zero_x = scalar_fill(0.0, x.dtype(), x.device())?;
    let zero_acc = scalar_fill(0.0, acc_dt, x.device())?;
    let one_acc = scalar_fill(1.0, acc_dt, x.device())?;
    let nan_acc = scalar_fill(f64::NAN, acc_dt, x.device())?;

    let cnt_keep = mask_count_float(&m, dims, true, acc_dt)?;
    let has_any = no_grad(|| cnt_keep.gt_scalar(0.0))?;
    let safe_cnt_keep = no_grad(|| Tensor::where_cond(&has_any, &cnt_keep, &one_acc))?;

    let safe_x = Tensor::where_cond(&m, &x, &zero_x)?;
    let safe_x_acc = if acc_dt == x.dtype() {
        safe_x
    } else {
        safe_x.to_dtype(acc_dt)?
    };
    let sum_keep = if safe_x_acc.rank() == 0 {
        safe_x_acc.clone()
    } else {
        safe_x_acc.sum_dims(dims, true)?
    };
    let mean_keep = sum_keep.div(&safe_cnt_keep)?;
    let diff = safe_x_acc.sub(&mean_keep)?;
    let masked_diff = Tensor::where_cond(&m, &diff, &zero_acc)?;
    let sq_sum = if masked_diff.rank() == 0 {
        masked_diff.square()?
    } else {
        masked_diff.square()?.sum_dims(dims, keepdim)?
    };

    let cnt_out = if keepdim || m.rank() == 0 {
        cnt_keep
    } else {
        mask_count_float(&m, dims, false, acc_dt)?
    };
    let corr_t = scalar_fill(correction as f64, acc_dt, x.device())?;
    let denom = no_grad(|| cnt_out.sub(&corr_t))?;
    let valid = no_grad(|| denom.gt_scalar(0.0))?;
    let safe_denom = no_grad(|| Tensor::where_cond(&valid, &denom, &one_acc))?;
    let raw_var = sq_sum.div(&safe_denom)?;
    let var_out = Tensor::where_cond(&valid, &raw_var, &nan_acc)?;
    Ok((var_out, Some(valid)))
}

/// Differentiable masked variance over `dims` with Bessel `correction` (`NaN` where
/// `count <= correction`, `NaN`-safe backward), matching `torch.masked.var`.
pub fn masked_var(
    input: &Tensor,
    dims: &[isize],
    correction: usize,
    keepdim: bool,
    mask: Option<&Tensor>,
) -> FireResult<Tensor> {
    let target_dt = input.dtype();
    let (var, _) = masked_var_impl("masked_var", input, dims, correction, keepdim, mask)?;
    if var.dtype() == target_dt {
        Ok(var)
    } else {
        var.to_dtype(target_dt)
    }
}

/// Differentiable masked standard deviation over `dims` with Bessel `correction` (`NaN` where
/// `count <= correction`, `NaN`-safe backward), matching `torch.masked.std`.
pub fn masked_std(
    input: &Tensor,
    dims: &[isize],
    correction: usize,
    keepdim: bool,
    mask: Option<&Tensor>,
) -> FireResult<Tensor> {
    let target_dt = input.dtype();
    let (var, valid_opt) = masked_var_impl("masked_std", input, dims, correction, keepdim, mask)?;
    let Some(valid) = valid_opt else {
        return var.sqrt();
    };
    let one = scalar_fill(1.0, var.dtype(), var.device())?;
    let nan = scalar_fill(f64::NAN, var.dtype(), var.device())?;
    let safe_var = Tensor::where_cond(&valid, &var, &one)?;
    let raw_std = safe_var.sqrt()?;
    let out = Tensor::where_cond(&valid, &raw_std, &nan)?;
    if out.dtype() == target_dt {
        Ok(out)
    } else {
        out.to_dtype(target_dt)
    }
}

fn masked_extremum_impl(
    op: &str,
    input: &Tensor,
    dims: &[isize],
    keepdim: bool,
    mask: Option<&Tensor>,
    is_max: bool,
) -> FireResult<Tensor> {
    let (x, m_opt) = prepare_masked_input(op, input, mask)?;
    let axes = resolve_reduce_axes(x.shape(), dims, op)?;
    let fill_val = if is_max {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };

    let safe_x = match &m_opt {
        Some(m) => {
            let fill = scalar_fill(fill_val, x.dtype(), x.device())?;
            Tensor::where_cond(m, &x, &fill)?
        }
        None => x,
    };
    if safe_x.rank() == 0 || axes.is_empty() {
        return Ok(safe_x);
    }

    let out_dims = reduced_shape_dims(safe_x.dims(), &axes, keepdim);
    if axes.iter().any(|&a| safe_x.dims()[a] == 0) {
        let out = Tensor::full_with_dtype(&out_dims, fill_val, safe_x.dtype(), safe_x.device())?;
        return attach_zero_grad_dep(&out, &safe_x);
    }

    let mut cur = safe_x;
    for &axis in axes.iter().rev() {
        cur = if is_max {
            cur.max_dim(axis as isize, keepdim)?
        } else {
            cur.min_dim(axis as isize, keepdim)?.0
        };
    }
    Ok(cur)
}

/// Differentiable masked maximum over `dims` (`-inf` where all masked), matching `torch.masked.amax`.
pub fn masked_amax(
    input: &Tensor,
    dims: &[isize],
    keepdim: bool,
    mask: Option<&Tensor>,
) -> FireResult<Tensor> {
    masked_extremum_impl("masked_amax", input, dims, keepdim, mask, true)
}

/// Differentiable masked minimum over `dims` (`+inf` where all masked), matching `torch.masked.amin`.
pub fn masked_amin(
    input: &Tensor,
    dims: &[isize],
    keepdim: bool,
    mask: Option<&Tensor>,
) -> FireResult<Tensor> {
    masked_extremum_impl("masked_amin", input, dims, keepdim, mask, false)
}

fn masked_argext_impl(
    op: &str,
    input: &Tensor,
    dim: Option<isize>,
    keepdim: bool,
    mask: Option<&Tensor>,
    is_max: bool,
) -> FireResult<Tensor> {
    let (x, m_opt) = prepare_masked_input(op, input, mask)?;
    let fill_val = if is_max {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    let safe_x = match &m_opt {
        Some(m) => no_grad(|| {
            let fill = scalar_fill(fill_val, x.dtype(), x.device())?;
            Tensor::where_cond(m, &x, &fill)
        })?,
        None => x,
    };

    match dim {
        Some(d) => {
            if is_max {
                safe_x.argmax_dim(d, keepdim)
            } else {
                safe_x.argmin(d, keepdim)
            }
        }
        None => {
            if safe_x.numel() == 0 {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: cannot compute arg-extremum of an empty tensor with shape {}",
                    safe_x.shape()
                )));
            }
            let flat = safe_x.reshape(&[safe_x.numel()])?;
            let idx = if is_max {
                flat.argmax_dim(0, false)?
            } else {
                flat.argmin(0, false)?
            };
            if keepdim && safe_x.rank() > 0 {
                let ones = vec![1usize; safe_x.rank()];
                idx.reshape(&ones)
            } else {
                Ok(idx)
            }
        }
    }
}

/// Returns `DType::I32` indices of masked maximum elements along `dim` (or flattened tensor when
/// `dim` is `None`), matching `torch.masked.argmax`.
pub fn masked_argmax(
    input: &Tensor,
    dim: Option<isize>,
    keepdim: bool,
    mask: Option<&Tensor>,
) -> FireResult<Tensor> {
    masked_argext_impl("masked_argmax", input, dim, keepdim, mask, true)
}

/// Returns `DType::I32` indices of masked minimum elements along `dim` (or flattened tensor when
/// `dim` is `None`), matching `torch.masked.argmin`.
pub fn masked_argmin(
    input: &Tensor,
    dim: Option<isize>,
    keepdim: bool,
    mask: Option<&Tensor>,
) -> FireResult<Tensor> {
    masked_argext_impl("masked_argmin", input, dim, keepdim, mask, false)
}

/// Differentiable masked vector `ord`-norm over `dims`, matching `torch.masked.norm`.
pub fn masked_norm(
    input: &Tensor,
    ord: f64,
    dims: &[isize],
    keepdim: bool,
    mask: Option<&Tensor>,
) -> FireResult<Tensor> {
    let (x, m_opt) = prepare_masked_input("masked_norm", input, mask)?;
    if ord.is_nan() {
        return Err(FireError::InvalidArgument(
            "masked_norm: ord cannot be NaN".into(),
        ));
    }
    let _ = resolve_reduce_axes(x.shape(), dims, "masked_norm")?;
    let Some(m) = m_opt else {
        if x.rank() == 0 {
            return if ord == 0.0 {
                let nz = no_grad(|| x.ne_scalar(0.0))?;
                mask_to_float(&nz, x.dtype())
            } else {
                x.abs()
            };
        }
        return x.vector_norm(ord, dims, keepdim);
    };

    let zero = scalar_fill(0.0, x.dtype(), x.device())?;
    let one = scalar_fill(1.0, x.dtype(), x.device())?;

    if ord == f64::NEG_INFINITY {
        // Sanitize masked NaNs to 0.0 before `abs`, then apply `masked_amin` (+inf at masked slots).
        let safe_x = Tensor::where_cond(&m, &x, &zero)?;
        let abs_x = safe_x.abs()?;
        return masked_amin(&abs_x, dims, keepdim, Some(&m));
    }

    if ord < 0.0 {
        // Finite negative order: (sum_{mask} |x|^ord)^(1/ord) via exp/log (zero iGPU fallback).
        let pos_inf = scalar_fill(f64::INFINITY, x.dtype(), x.device())?;
        let ord_t = scalar_fill(ord, x.dtype(), x.device())?;
        let inv_ord_t = scalar_fill(1.0 / ord, x.dtype(), x.device())?;

        let safe_x = Tensor::where_cond(&m, &x, &one)?;
        let abs_x = safe_x.abs()?;
        let is_zero_valid = no_grad(|| abs_x.eq_scalar(0.0)?.logical_and(&m))?;
        let safe_abs = Tensor::where_cond(&is_zero_valid, &one, &abs_x)?;
        let raw_term = safe_abs.log()?.mul(&ord_t)?.exp()?;
        let masked_terms = Tensor::where_cond(&m, &raw_term, &zero)?;
        let s = if masked_terms.rank() == 0 {
            masked_terms
        } else {
            masked_terms.sum_dims(dims, keepdim)?
        };
        let any_valid = reduce_mask_any(&m, dims, keepdim)?;
        let any_zero = reduce_mask_any(&is_zero_valid, dims, keepdim)?;
        let normal = no_grad(|| any_valid.logical_and(&any_zero.logical_not()?))?;
        let safe_s = Tensor::where_cond(&normal, &s, &one)?;
        let raw_norm = safe_s.log()?.mul(&inv_ord_t)?.exp()?;
        let with_zero = Tensor::where_cond(&any_zero, &zero, &raw_norm)?;
        return Tensor::where_cond(&any_valid, &with_zero, &pos_inf);
    }

    // ord >= 0.0 (including 0.0, 1.0, 2.0, finite p > 0, and +inf):
    // Filling masked slots with 0.0 is exact for forward and NaN-safe for backward.
    let safe_x = Tensor::where_cond(&m, &x, &zero)?;
    if safe_x.rank() == 0 {
        return if ord == 0.0 {
            let nz = no_grad(|| safe_x.ne_scalar(0.0))?;
            mask_to_float(&nz, safe_x.dtype())
        } else {
            safe_x.abs()
        };
    }
    safe_x.vector_norm(ord, dims, keepdim)
}

/// Differentiable numerically stable masked log-sum-exp over `dims` (`-inf` where all masked,
/// `NaN`-safe backward), matching `torch.masked.logsumexp`.
pub fn masked_logsumexp(
    input: &Tensor,
    dims: &[isize],
    keepdim: bool,
    mask: Option<&Tensor>,
) -> FireResult<Tensor> {
    let (x, m_opt) = prepare_masked_input("masked_logsumexp", input, mask)?;
    let _ = resolve_reduce_axes(x.shape(), dims, "masked_logsumexp")?;

    let zero = scalar_fill(0.0, x.dtype(), x.device())?;
    let one = scalar_fill(1.0, x.dtype(), x.device())?;
    let neg_inf = scalar_fill(f64::NEG_INFINITY, x.dtype(), x.device())?;

    let Some(m) = m_opt else {
        if x.rank() == 0 {
            return Ok(x);
        }
        let shift = stable_masked_max_shift(&x, None, dims)?;
        let sum_exp = x.sub(&shift)?.exp()?.sum_dims(dims, keepdim)?;
        let shift_out = if keepdim {
            shift
        } else {
            shift.reshape(sum_exp.dims())?
        };
        return shift_out.add(&sum_exp.log()?);
    };

    if x.rank() == 0 {
        return Tensor::where_cond(&m, &x, &neg_inf);
    }

    let shift = stable_masked_max_shift(&x, Some(&m), dims)?;
    let any_valid_out = reduce_mask_any(&m, dims, keepdim)?;
    let x_for_exp = Tensor::where_cond(&m, &x, &shift)?;
    let exp_terms = Tensor::where_cond(&m, &x_for_exp.sub(&shift)?.exp()?, &zero)?;
    let sum_exp = exp_terms.sum_dims(dims, keepdim)?;
    let safe_sum = Tensor::where_cond(&any_valid_out, &sum_exp, &one)?;
    let shift_out = if keepdim {
        shift
    } else {
        shift.reshape(sum_exp.dims())?
    };
    let raw = shift_out.add(&safe_sum.log()?)?;
    Tensor::where_cond(&any_valid_out, &raw, &neg_inf)
}

/// Differentiable numerically stable masked softmax along `dim` (`0.0` on masked entries, `NaN`
/// on all-False slices, `NaN`-safe backward), matching `torch.masked.softmax`.
pub fn masked_softmax(input: &Tensor, dim: isize, mask: Option<&Tensor>) -> FireResult<Tensor> {
    let (x, m_opt) = prepare_masked_input("masked_softmax", input, mask)?;
    let _ = x.shape().resolve_dim(dim)?;
    let Some(m) = m_opt else {
        return x.softmax(dim);
    };

    let zero = scalar_fill(0.0, x.dtype(), x.device())?;
    let one = scalar_fill(1.0, x.dtype(), x.device())?;
    let nan = scalar_fill(f64::NAN, x.dtype(), x.device())?;

    let any_valid = reduce_mask_any(&m, &[dim], true)?;
    let shift = stable_masked_max_shift(&x, Some(&m), &[dim])?;
    let x_for_exp = Tensor::where_cond(&m, &x, &shift)?;
    let exp_terms = Tensor::where_cond(&m, &x_for_exp.sub(&shift)?.exp()?, &zero)?;
    let sum_exp = exp_terms.sum_dim(dim, true)?;
    let safe_sum = Tensor::where_cond(&any_valid, &sum_exp, &one)?;
    let raw = exp_terms.div(&safe_sum)?;
    Tensor::where_cond(&any_valid, &raw, &nan)
}

/// Differentiable numerically stable masked log-softmax along `dim` (`-inf` on masked entries,
/// `NaN` on all-False slices, `NaN`-safe backward), matching `torch.masked.log_softmax`.
pub fn masked_log_softmax(input: &Tensor, dim: isize, mask: Option<&Tensor>) -> FireResult<Tensor> {
    let (x, m_opt) = prepare_masked_input("masked_log_softmax", input, mask)?;
    let _ = x.shape().resolve_dim(dim)?;
    let Some(m) = m_opt else {
        return x.log_softmax(dim);
    };

    let zero = scalar_fill(0.0, x.dtype(), x.device())?;
    let one = scalar_fill(1.0, x.dtype(), x.device())?;
    let neg_inf = scalar_fill(f64::NEG_INFINITY, x.dtype(), x.device())?;
    let nan = scalar_fill(f64::NAN, x.dtype(), x.device())?;

    let any_valid = reduce_mask_any(&m, &[dim], true)?;
    let shift = stable_masked_max_shift(&x, Some(&m), &[dim])?;
    let x_for_exp = Tensor::where_cond(&m, &x, &shift)?;
    let shifted = x_for_exp.sub(&shift)?;
    let exp_terms = Tensor::where_cond(&m, &shifted.exp()?, &zero)?;
    let sum_exp = exp_terms.sum_dim(dim, true)?;
    let safe_sum = Tensor::where_cond(&any_valid, &sum_exp, &one)?;
    let log_z = safe_sum.log()?;
    let raw_lsm = shifted.sub(&log_z)?;
    let with_masked_neginf = Tensor::where_cond(&m, &raw_lsm, &neg_inf)?;
    Tensor::where_cond(&any_valid, &with_masked_neginf, &nan)
}

/// Differentiable masked softmin along `dim` (`masked_softmax(-input, dim, mask)`), matching
/// `torch.masked.softmin`.
pub fn masked_softmin(input: &Tensor, dim: isize, mask: Option<&Tensor>) -> FireResult<Tensor> {
    let (x, m_opt) = prepare_masked_input("masked_softmin", input, mask)?;
    let _ = x.shape().resolve_dim(dim)?;
    match &m_opt {
        Some(m) => {
            let zero = scalar_fill(0.0, x.dtype(), x.device())?;
            let safe_neg = Tensor::where_cond(m, &x, &zero)?.neg()?;
            masked_softmax(&safe_neg, dim, Some(m))
        }
        None => masked_softmax(&x.neg()?, dim, None),
    }
}

/// Differentiable masked Lp normalization along `dim`, dividing by `max(masked_norm, eps)`,
/// matching `torch.masked.normalize`.
pub fn masked_normalize(
    input: &Tensor,
    ord: f64,
    dim: isize,
    eps: f64,
    mask: Option<&Tensor>,
) -> FireResult<Tensor> {
    if !eps.is_finite() || eps < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "masked_normalize: eps must be finite and >= 0.0, got {eps}"
        )));
    }
    let (x, m_opt) = prepare_masked_input("masked_normalize", input, mask)?;
    let _ = x.shape().resolve_dim(dim)?;
    let safe_x = match &m_opt {
        Some(m) => {
            let zero = scalar_fill(0.0, x.dtype(), x.device())?;
            Tensor::where_cond(m, &x, &zero)?
        }
        None => x,
    };
    let norm_val = masked_norm(&safe_x, ord, &[dim], true, m_opt.as_ref())?;
    let denom = norm_val.clamp(Some(eps), None)?;
    safe_x.div(&denom)
}

/// Differentiable masked cumulative sum along `dim` (masked positions contribute `0.0`),
/// matching `torch.masked.cumsum`.
pub fn masked_cumsum(input: &Tensor, dim: isize, mask: Option<&Tensor>) -> FireResult<Tensor> {
    let (x, m_opt) = prepare_masked_input("masked_cumsum", input, mask)?;
    let safe_x = match &m_opt {
        Some(m) => {
            let zero = scalar_fill(0.0, x.dtype(), x.device())?;
            Tensor::where_cond(m, &x, &zero)?
        }
        None => x,
    };
    safe_x.cumsum(dim)
}

/// Differentiable masked cumulative product along `dim` (masked positions contribute `1.0`),
/// matching `torch.masked.cumprod`.
pub fn masked_cumprod(input: &Tensor, dim: isize, mask: Option<&Tensor>) -> FireResult<Tensor> {
    let (x, m_opt) = prepare_masked_input("masked_cumprod", input, mask)?;
    let safe_x = match &m_opt {
        Some(m) => {
            let one = scalar_fill(1.0, x.dtype(), x.device())?;
            Tensor::where_cond(m, &x, &one)?
        }
        None => x,
    };
    safe_x.cumprod(dim)
}
