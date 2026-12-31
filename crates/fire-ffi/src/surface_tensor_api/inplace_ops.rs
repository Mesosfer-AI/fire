//! Version-bumping in-place ops, `index_put`, stochastic fills, leaf queries, and autograd toggles.

use std::os::raw::c_int;

use fire_tensor::{
    is_anomaly_check_nan_enabled, is_anomaly_enabled, set_detect_anomaly, set_grad_enabled, Tensor,
};
use fire_types::{FireError, FireResult, Generator};

use crate::handles::{
    catch_handle, catch_i32, catch_status, get_tensor, insert_tensor, read_slice,
};

fn resolve_tensors(handles: &[u64]) -> FireResult<Vec<Tensor>> {
    handles.iter().map(|&h| get_tensor(h)).collect()
}

fn f64_to_i64_bound(v: f64, name: &str) -> FireResult<i64> {
    if !v.is_finite() || v.fract() != 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "fire_tensor_stochastic_inplace(random_): '{name}' must be a finite integer, got {v}"
        )));
    }
    // `i64::MIN` (-2^63) is exact in f64; `i64::MAX` rounds up to 2^63 (9223372036854775808.0).
    if v < (i64::MIN as f64) || v >= 9_223_372_036_854_775_808.0 {
        return Err(FireError::InvalidArgument(format!(
            "fire_tensor_stochastic_inplace(random_): '{name}' ({v}) is out of i64 range"
        )));
    }
    Ok(v as i64)
}

/// In-place scaled addition `t += alpha * other` (`torch.Tensor.add_`).
#[no_mangle]
pub extern "C" fn fire_tensor_add_inplace(t: u64, other: u64, alpha: f64) -> c_int {
    catch_status(|| {
        let dst = get_tensor(t)?;
        let rhs = get_tensor(other)?;
        let _ = dst.add_(&rhs, alpha)?;
        Ok(())
    })
}

/// In-place scalar addition `t += val` (`torch.Tensor.add_(scalar)`).
#[no_mangle]
pub extern "C" fn fire_tensor_add_scalar_inplace(t: u64, val: f64) -> c_int {
    catch_status(|| {
        let _ = get_tensor(t)?.add_scalar_(val)?;
        Ok(())
    })
}

/// In-place exact `i64` scalar addition `t += val` for integer tensors.
#[no_mangle]
pub extern "C" fn fire_tensor_add_scalar_i64_inplace(t: u64, val: i64) -> c_int {
    catch_status(|| {
        let _ = get_tensor(t)?.add_scalar_i64_(val)?;
        Ok(())
    })
}

/// In-place scaled subtraction `t -= alpha * other` (`torch.Tensor.sub_`).
#[no_mangle]
pub extern "C" fn fire_tensor_sub_inplace(t: u64, other: u64, alpha: f64) -> c_int {
    catch_status(|| {
        let dst = get_tensor(t)?;
        let rhs = get_tensor(other)?;
        let _ = dst.sub_(&rhs, alpha)?;
        Ok(())
    })
}

/// In-place scalar subtraction `t -= val` (`torch.Tensor.sub_(scalar)`).
#[no_mangle]
pub extern "C" fn fire_tensor_sub_scalar_inplace(t: u64, val: f64) -> c_int {
    catch_status(|| {
        let _ = get_tensor(t)?.sub_scalar_(val)?;
        Ok(())
    })
}

/// In-place exact `i64` scalar subtraction `t -= val` for integer tensors.
#[no_mangle]
pub extern "C" fn fire_tensor_sub_scalar_i64_inplace(t: u64, val: i64) -> c_int {
    catch_status(|| {
        let _ = get_tensor(t)?.sub_scalar_i64_(val)?;
        Ok(())
    })
}

/// In-place elementwise multiplication `t *= other` (`torch.Tensor.mul_`).
#[no_mangle]
pub extern "C" fn fire_tensor_mul_inplace(t: u64, other: u64) -> c_int {
    catch_status(|| {
        let dst = get_tensor(t)?;
        let rhs = get_tensor(other)?;
        let _ = dst.mul_(&rhs)?;
        Ok(())
    })
}

/// In-place scalar multiplication `t *= val` (`torch.Tensor.mul_(scalar)`).
#[no_mangle]
pub extern "C" fn fire_tensor_mul_scalar_inplace(t: u64, val: f64) -> c_int {
    catch_status(|| {
        let _ = get_tensor(t)?.mul_scalar_(val)?;
        Ok(())
    })
}

/// In-place exact `i64` scalar multiplication `t *= val` for integer tensors.
#[no_mangle]
pub extern "C" fn fire_tensor_mul_scalar_i64_inplace(t: u64, val: i64) -> c_int {
    catch_status(|| {
        let _ = get_tensor(t)?.mul_scalar_i64_(val)?;
        Ok(())
    })
}

/// In-place elementwise division `t /= other` (`torch.Tensor.div_`).
#[no_mangle]
pub extern "C" fn fire_tensor_div_inplace(t: u64, other: u64) -> c_int {
    catch_status(|| {
        let dst = get_tensor(t)?;
        let rhs = get_tensor(other)?;
        let _ = dst.div_(&rhs)?;
        Ok(())
    })
}

/// In-place scalar division `t /= val` (`torch.Tensor.div_(scalar)`).
#[no_mangle]
pub extern "C" fn fire_tensor_div_scalar_inplace(t: u64, val: f64) -> c_int {
    catch_status(|| {
        let _ = get_tensor(t)?.div_scalar_(val)?;
        Ok(())
    })
}

/// In-place elementwise power `t **= other` (`torch.Tensor.pow_`).
#[no_mangle]
pub extern "C" fn fire_tensor_pow_inplace(t: u64, other: u64) -> c_int {
    catch_status(|| {
        let dst = get_tensor(t)?;
        let rhs = get_tensor(other)?;
        let _ = dst.pow_(&rhs)?;
        Ok(())
    })
}

/// In-place scalar power `t **= exponent` (`torch.Tensor.pow_(scalar)`).
#[no_mangle]
pub extern "C" fn fire_tensor_pow_scalar_inplace(t: u64, exponent: f64) -> c_int {
    catch_status(|| {
        let _ = get_tensor(t)?.pow_scalar_(exponent)?;
        Ok(())
    })
}

/// In-place clamping to `[min_val, max_val]` (`has_min == 0` / `has_max == 0` omits the bound;
/// `torch.Tensor.clamp_`).
#[no_mangle]
pub extern "C" fn fire_tensor_clamp_inplace(
    t: u64,
    has_min: c_int,
    min_val: f64,
    has_max: c_int,
    max_val: f64,
) -> c_int {
    catch_status(|| {
        let min_opt = (has_min != 0).then_some(min_val);
        let max_opt = (has_max != 0).then_some(max_val);
        let _ = get_tensor(t)?.clamp_(min_opt, max_opt)?;
        Ok(())
    })
}

/// Dispatches all 32 in-place unary tensor operations by `op_code`:
/// - `0=abs_`, `1=neg_`, `2=exp_`, `3=log_`, `4=sqrt_`, `5=rsqrt_`, `6=sin_`, `7=cos_`,
/// - `8=tanh_`, `9=sigmoid_`, `10=relu_`, `11=silu_`, `12=gelu_`, `13=floor_`, `14=ceil_`,
/// - `15=round_`, `16=trunc_`, `17=reciprocal_`, `18=square_`, `19=erf_`, `20=erfc_`,
/// - `21=expm1_`, `22=log1p_`, `23=asin_`, `24=acos_`, `25=atan_`, `26=sinh_`, `27=cosh_`,
/// - `28=acosh_`, `29=asinh_`, `30=atanh_`, `31=sign_`.
#[no_mangle]
pub extern "C" fn fire_tensor_unary_inplace(t: u64, op_code: u32) -> c_int {
    catch_status(|| {
        let tensor = get_tensor(t)?;
        let _ = match op_code {
            0 => tensor.abs_()?,
            1 => tensor.neg_()?,
            2 => tensor.exp_()?,
            3 => tensor.log_()?,
            4 => tensor.sqrt_()?,
            5 => tensor.rsqrt_()?,
            6 => tensor.sin_()?,
            7 => tensor.cos_()?,
            8 => tensor.tanh_()?,
            9 => tensor.sigmoid_()?,
            10 => tensor.relu_()?,
            11 => tensor.silu_()?,
            12 => tensor.gelu_()?,
            13 => tensor.floor_()?,
            14 => tensor.ceil_()?,
            15 => tensor.round_()?,
            16 => tensor.trunc_()?,
            17 => tensor.reciprocal_()?,
            18 => tensor.square_()?,
            19 => tensor.erf_()?,
            20 => tensor.erfc_()?,
            21 => tensor.expm1_()?,
            22 => tensor.log1p_()?,
            23 => tensor.asin_()?,
            24 => tensor.acos_()?,
            25 => tensor.atan_()?,
            26 => tensor.sinh_()?,
            27 => tensor.cosh_()?,
            28 => tensor.acosh_()?,
            29 => tensor.asinh_()?,
            30 => tensor.atanh_()?,
            31 => tensor.sign_()?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_tensor_unary_inplace op_code {op_code} (expected 0..=31)"
                )));
            }
        };
        Ok(())
    })
}

/// In-place fused multiply-add `t += value * (t1 * t2)` (`torch.Tensor.addcmul_`).
#[no_mangle]
pub extern "C" fn fire_tensor_addcmul_inplace(t: u64, t1: u64, t2: u64, value: f64) -> c_int {
    catch_status(|| {
        let dst = get_tensor(t)?;
        let a = get_tensor(t1)?;
        let b = get_tensor(t2)?;
        let _ = dst.addcmul_(&a, &b, value)?;
        Ok(())
    })
}

/// In-place fused divide-add `t += value * (t1 / t2)` (`torch.Tensor.addcdiv_`).
#[no_mangle]
pub extern "C" fn fire_tensor_addcdiv_inplace(t: u64, t1: u64, t2: u64, value: f64) -> c_int {
    catch_status(|| {
        let dst = get_tensor(t)?;
        let a = get_tensor(t1)?;
        let b = get_tensor(t2)?;
        let _ = dst.addcdiv_(&a, &b, value)?;
        Ok(())
    })
}

/// In-place main-diagonal fill (`torch.Tensor.fill_diagonal_`).
#[no_mangle]
pub extern "C" fn fire_tensor_fill_diagonal_inplace(t: u64, fill_value: f64, wrap: c_int) -> c_int {
    catch_status(|| {
        let _ = get_tensor(t)?.fill_diagonal_(fill_value, wrap != 0)?;
        Ok(())
    })
}

/// Out-of-place multi-tensor indexed assignment or accumulation (`torch.index_put`).
///
/// # Safety
/// `indices` must be valid for reads of `n_indices` `u64` tensor handles when `n_indices > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_index_put(
    t: u64,
    indices: *const u64,
    n_indices: usize,
    values: u64,
    accumulate: c_int,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `indices` is readable for `n_indices` elements; `read_slice` validates pointer.
        let idx_ids = unsafe { read_slice(indices, n_indices, "indices")? };
        let idx_tensors = resolve_tensors(idx_ids)?;
        let tx = get_tensor(t)?;
        let tv = get_tensor(values)?;
        insert_tensor(tx.index_put(&idx_tensors, &tv, accumulate != 0)?)
    })
}

/// In-place multi-tensor indexed assignment or accumulation (`torch.Tensor.index_put_`).
///
/// # Safety
/// `indices` must be valid for reads of `n_indices` `u64` tensor handles when `n_indices > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_index_put_inplace(
    t: u64,
    indices: *const u64,
    n_indices: usize,
    values: u64,
    accumulate: c_int,
) -> c_int {
    catch_status(|| {
        // SAFETY: Caller guarantees `indices` is readable for `n_indices` elements; `read_slice` validates pointer.
        let idx_ids = unsafe { read_slice(indices, n_indices, "indices")? };
        let idx_tensors = resolve_tensors(idx_ids)?;
        let tx = get_tensor(t)?;
        let tv = get_tensor(values)?;
        let _ = tx.index_put_(&idx_tensors, &tv, accumulate != 0)?;
        Ok(())
    })
}

/// Dispatches in-place stochastic fill operations by `kind`:
/// - `0 = bernoulli_(p = p1)`
/// - `1 = exponential_(lambd = p1)`
/// - `2 = cauchy_(median = p1, sigma = p2 if has_p2 != 0 else 1.0)`
/// - `3 = log_normal_(mean = p1, std = p2 if has_p2 != 0 else 1.0)`
/// - `4 = geometric_(p = p1)`
/// - `5 = random_(from = p1 as i64, to = Some(p2 as i64) if has_p2 != 0 else None)`
///
/// Uses a deterministic `Generator::new(seed as u64)` when `has_seed != 0`, or the process-wide
/// default RNG when `has_seed == 0`.
#[no_mangle]
pub extern "C" fn fire_tensor_stochastic_inplace(
    t: u64,
    kind: u32,
    p1: f64,
    p2: f64,
    has_p2: c_int,
    seed: i64,
    has_seed: c_int,
) -> c_int {
    catch_status(|| {
        let tensor = get_tensor(t)?;
        let mut local_gen = (has_seed != 0).then(|| Generator::new(seed as u64));
        let gen_opt = local_gen.as_mut();
        let _ = match kind {
            0 => tensor.bernoulli_(p1, gen_opt)?,
            1 => tensor.exponential_(p1, gen_opt)?,
            2 => {
                let sigma = if has_p2 != 0 { p2 } else { 1.0 };
                tensor.cauchy_(p1, sigma, gen_opt)?
            }
            3 => {
                let std = if has_p2 != 0 { p2 } else { 1.0 };
                tensor.log_normal_(p1, std, gen_opt)?
            }
            4 => tensor.geometric_(p1, gen_opt)?,
            5 => {
                let from = f64_to_i64_bound(p1, "from")?;
                let to = if has_p2 != 0 {
                    Some(f64_to_i64_bound(p2, "to")?)
                } else {
                    None
                };
                tensor.random_(from, to, gen_opt)?
            }
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_tensor_stochastic_inplace kind {kind} (expected 0=bernoulli_, 1=exponential_, 2=cauchy_, 3=log_normal_, 4=geometric_, 5=random_)"
                )));
            }
        };
        Ok(())
    })
}

/// Returns `1` if tensor `t` is a non-leaf autograd tensor with a `grad_fn`, `0` if leaf / no
/// `grad_fn`, or `-1` on an invalid/null (`0`) handle.
#[no_mangle]
pub extern "C" fn fire_tensor_has_grad_fn(t: u64) -> c_int {
    catch_i32(|| {
        let tensor = get_tensor(t)?;
        Ok(i32::from(tensor.has_grad_fn()))
    })
}

/// Returns `1` if tensor `t` is a leaf tensor (`!requires_grad || grad_fn is None`), `0` if
/// non-leaf, or `-1` on an invalid/null (`0`) handle.
#[no_mangle]
pub extern "C" fn fire_tensor_is_leaf(t: u64) -> c_int {
    catch_i32(|| {
        let tensor = get_tensor(t)?;
        Ok(i32::from(tensor.is_leaf()))
    })
}

/// Sets thread-local autograd anomaly detection flags (`torch.autograd.set_detect_anomaly`).
/// Returns `0` on success or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_autograd_set_detect_anomaly(mode: c_int, check_nan: c_int) -> c_int {
    catch_status(|| {
        set_detect_anomaly(mode != 0, check_nan != 0);
        Ok(())
    })
}

/// Returns `1` if thread-local autograd anomaly detection is enabled, `0` otherwise (`-1` on error).
#[no_mangle]
pub extern "C" fn fire_autograd_is_anomaly_enabled() -> c_int {
    catch_i32(|| Ok(i32::from(is_anomaly_enabled())))
}

/// Returns `1` if NaN anomaly checking is enabled while anomaly detection is active, `0` otherwise
/// (`-1` on error).
#[no_mangle]
pub extern "C" fn fire_autograd_is_anomaly_check_nan_enabled() -> c_int {
    catch_i32(|| Ok(i32::from(is_anomaly_check_nan_enabled())))
}

/// Sets thread-local gradient recording state (`torch.set_grad_enabled`), returning the previous
/// state (`0` or `1`), or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_autograd_set_grad_enabled(mode: c_int) -> c_int {
    catch_i32(|| Ok(i32::from(set_grad_enabled(mode != 0))))
}
