//! ROCm probes, numeric limits, extended math, scans, views, `einsum`, set ops, and foreach.

use std::os::raw::c_char;

use fire_backend::rocm::{rocm_device_count, rocm_is_available};
use fire_tensor::ops::foreach::{
    foreach_abs, foreach_abs_, foreach_add_list, foreach_add_list_, foreach_add_scalar,
    foreach_add_scalar_, foreach_clamp_max, foreach_clamp_max_, foreach_clamp_min,
    foreach_clamp_min_, foreach_copy_, foreach_div_list, foreach_div_list_, foreach_div_scalar,
    foreach_div_scalar_, foreach_lerp_list, foreach_lerp_list_, foreach_lerp_scalar,
    foreach_lerp_scalar_, foreach_mul_list, foreach_mul_list_, foreach_mul_scalar,
    foreach_mul_scalar_, foreach_neg, foreach_neg_, foreach_norm, foreach_reciprocal,
    foreach_reciprocal_, foreach_sqrt, foreach_sqrt_, foreach_sub_list, foreach_sub_list_,
    foreach_zero_,
};
use fire_tensor::Tensor;
use fire_types::{finfo, iinfo, FireError};

use super::{collect_tensors, store_tensor_list};
use crate::handles::{
    catch_handle, catch_i32, catch_i64, catch_status, decode_device, decode_dtype, get_tensor,
    insert_tensor, read_cstr, read_slice, remove_tensor, write_slice,
};

/// Returns `1` if a live ROCm HIP runtime and at least one AMD GPU are available, `0` otherwise.
#[no_mangle]
pub extern "C" fn fire_rocm_is_available() -> i32 {
    catch_i32(|| Ok(i32::from(rocm_is_available())))
}

/// Returns the number of discovered ROCm devices (`0` if unavailable), or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_rocm_device_count() -> i64 {
    catch_i64(|| Ok(rocm_device_count() as i64))
}

/// Writes floating-point limits matching `torch.finfo(dtype)` into the output pointers.
///
/// # Safety
/// All `out_*` pointers must be non-null and writable.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_finfo(
    dtype_code: i32,
    out_bits: *mut i32,
    out_eps: *mut f64,
    out_max: *mut f64,
    out_min: *mut f64,
    out_tiny: *mut f64,
    out_smallest_normal: *mut f64,
    out_resolution: *mut f64,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees output pointers are writable; `write_slice` rejects null.
        let bits_slot = unsafe { write_slice(out_bits, 1, "out_bits")? };
        // SAFETY: See above.
        let eps_slot = unsafe { write_slice(out_eps, 1, "out_eps")? };
        // SAFETY: See above.
        let max_slot = unsafe { write_slice(out_max, 1, "out_max")? };
        // SAFETY: See above.
        let min_slot = unsafe { write_slice(out_min, 1, "out_min")? };
        // SAFETY: See above.
        let tiny_slot = unsafe { write_slice(out_tiny, 1, "out_tiny")? };
        // SAFETY: See above.
        let sn_slot = unsafe { write_slice(out_smallest_normal, 1, "out_smallest_normal")? };
        // SAFETY: See above.
        let res_slot = unsafe { write_slice(out_resolution, 1, "out_resolution")? };

        let dt = decode_dtype(dtype_code)?;
        let info = finfo(dt)?;
        bits_slot[0] = i32::from(info.bits);
        eps_slot[0] = info.eps;
        max_slot[0] = info.max;
        min_slot[0] = info.min;
        tiny_slot[0] = info.tiny;
        sn_slot[0] = info.smallest_normal;
        res_slot[0] = info.resolution;
        Ok(())
    })
}

/// Writes integer limits matching `torch.iinfo(dtype)` into the output pointers.
///
/// # Safety
/// All `out_*` pointers must be non-null and writable.
#[no_mangle]
pub unsafe extern "C" fn fire_iinfo(
    dtype_code: i32,
    out_bits: *mut i32,
    out_min: *mut i64,
    out_max: *mut i64,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees output pointers are writable; `write_slice` rejects null.
        let bits_slot = unsafe { write_slice(out_bits, 1, "out_bits")? };
        // SAFETY: See above.
        let min_slot = unsafe { write_slice(out_min, 1, "out_min")? };
        // SAFETY: See above.
        let max_slot = unsafe { write_slice(out_max, 1, "out_max")? };

        let dt = decode_dtype(dtype_code)?;
        let info = iinfo(dt)?;
        let min_i64 = i64::try_from(info.min)
            .map_err(|_| FireError::InvalidArgument("iinfo min overflows i64".into()))?;
        let max_i64 = i64::try_from(info.max)
            .map_err(|_| FireError::InvalidArgument("iinfo max overflows i64".into()))?;
        bits_slot[0] = i32::from(info.bits);
        min_slot[0] = min_i64;
        max_slot[0] = max_i64;
        Ok(())
    })
}

/// Allocates a contiguous tensor matching `handle`'s shape, with optional `dtype` / `device`
/// overrides (pass `< 0` to inherit from `handle`).
#[no_mangle]
pub extern "C" fn fire_tensor_empty_like(handle: u64, dtype_code: i32, device_code: i32) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        let dt_opt = if dtype_code < 0 {
            None
        } else {
            Some(decode_dtype(dtype_code)?)
        };
        let dev_opt = if device_code < 0 {
            None
        } else {
            Some(decode_device(device_code)?)
        };
        insert_tensor(t.empty_like(dt_opt, dev_opt)?)
    })
}

/// Executes a Wave 7 High-Priority differentiable unary math operation.
///
/// Op codes: `0=asin, 1=acos, 2=atan, 3=sinh, 4=cosh, 5=erf, 6=erfc, 7=expm1, 8=log1p, 9=floor,
/// 10=ceil, 11=round, 12=trunc, 13=sign`.
#[no_mangle]
pub extern "C" fn fire_tensor_unary_hp(op_code: i32, handle: u64) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        let out = match op_code {
            0 => t.asin()?,
            1 => t.acos()?,
            2 => t.atan()?,
            3 => t.sinh()?,
            4 => t.cosh()?,
            5 => t.erf()?,
            6 => t.erfc()?,
            7 => t.expm1()?,
            8 => t.log1p()?,
            9 => t.floor()?,
            10 => t.ceil()?,
            11 => t.round()?,
            12 => t.trunc()?,
            13 => t.sign()?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown HP unary op code {op_code} (expected 0..=13)"
                )))
            }
        };
        insert_tensor(out)
    })
}

/// Elementwise `atan2(y, x)` matching `torch.atan2`.
#[no_mangle]
pub extern "C" fn fire_tensor_atan2(y: u64, x: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(y)?.atan2(&get_tensor(x)?)?))
}

/// Elementwise C-style floating-point remainder `fmod(a, b)` matching `torch.fmod`.
#[no_mangle]
pub extern "C" fn fire_tensor_fmod(a: u64, b: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(a)?.fmod(&get_tensor(b)?)?))
}

/// Elementwise Python-style floored remainder `remainder(a, b)` matching `torch.remainder`.
#[no_mangle]
pub extern "C" fn fire_tensor_remainder(a: u64, b: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(a)?.remainder(&get_tensor(b)?)?))
}

/// Out-of-place scalar linear interpolation `lerp(start, end, weight)`.
#[no_mangle]
pub extern "C" fn fire_tensor_lerp_scalar(start: u64, end: u64, weight: f64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(start)?.lerp_scalar(&get_tensor(end)?, weight)?))
}

/// Out-of-place tensor-weighted linear interpolation `lerp(start, end, weight)`.
#[no_mangle]
pub extern "C" fn fire_tensor_lerp_tensor(start: u64, end: u64, weight: u64) -> u64 {
    catch_handle(|| {
        let ts = get_tensor(start)?;
        let te = get_tensor(end)?;
        let tw = get_tensor(weight)?;
        insert_tensor(ts.lerp_tensor(&te, &tw)?)
    })
}

/// In-place scalar linear interpolation `start.lerp_(end, weight)`, bumping storage version.
#[no_mangle]
pub extern "C" fn fire_tensor_lerp_scalar_(start: u64, end: u64, weight: f64) -> i32 {
    catch_status(|| get_tensor(start)?.lerp_scalar_(&get_tensor(end)?, weight))
}

/// In-place tensor-weighted linear interpolation `start.lerp_(end, weight)`, bumping storage version.
#[no_mangle]
pub extern "C" fn fire_tensor_lerp_tensor_(start: u64, end: u64, weight: u64) -> i32 {
    catch_status(|| {
        let ts = get_tensor(start)?;
        let te = get_tensor(end)?;
        let tw = get_tensor(weight)?;
        ts.lerp_tensor_(&te, &tw)
    })
}

/// Replaces `NaN`, `+Inf`, and `-Inf` with custom or dtype-default values (`torch.nan_to_num`).
#[no_mangle]
pub extern "C" fn fire_tensor_nan_to_num(
    handle: u64,
    has_nan: i32,
    nan: f64,
    has_posinf: i32,
    posinf: f64,
    has_neginf: i32,
    neginf: f64,
) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        if !t.dtype().is_floating_point() {
            return insert_tensor(t.nan_to_num(0.0, 0.0, 0.0)?);
        }
        let limits = finfo(t.dtype())?;
        let nan_v = if has_nan != 0 { nan } else { 0.0 };
        let pos_v = if has_posinf != 0 { posinf } else { limits.max };
        let neg_v = if has_neginf != 0 { neginf } else { limits.min };
        insert_tensor(t.nan_to_num(nan_v, pos_v, neg_v)?)
    })
}

/// Cumulative sum along `dim` matching `torch.cumsum`.
#[no_mangle]
pub extern "C" fn fire_tensor_cumsum(handle: u64, dim: isize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.cumsum(dim)?))
}

/// Cumulative product along `dim` matching `torch.cumprod`.
#[no_mangle]
pub extern "C" fn fire_tensor_cumprod(handle: u64, dim: isize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.cumprod(dim)?))
}

/// Circularly shifts elements along `dims[0..n_dims]` (or flattened if `n_dims == 0`).
///
/// # Safety
/// - `shifts` must be readable for `n_shifts` elements when `n_shifts > 0`.
/// - `dims` must be readable for `n_dims` elements when `n_dims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_roll(
    handle: u64,
    shifts: *const isize,
    n_shifts: usize,
    dims: *const isize,
    n_dims: usize,
) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        // SAFETY: Caller guarantees `shifts` is readable for `n_shifts` elements; `read_slice` checks null.
        let shift_slice = unsafe { read_slice(shifts, n_shifts, "shifts")? };
        let dims_opt = if n_dims == 0 {
            None
        } else {
            // SAFETY: `n_dims > 0`; `read_slice` validates non-null.
            Some(unsafe { read_slice(dims, n_dims, "dims")? })
        };
        insert_tensor(t.roll(shift_slice, dims_opt)?)
    })
}

/// Reverses elements along dimensions `dims[0..n_dims]` matching `torch.flip`.
///
/// # Safety
/// `dims` must be readable for `n_dims` elements when `n_dims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_flip(handle: u64, dims: *const isize, n_dims: usize) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        // SAFETY: Caller guarantees `dims` is readable for `n_dims` elements; `read_slice` checks null.
        let dim_slice = unsafe { read_slice(dims, n_dims, "dims")? };
        insert_tensor(t.flip(dim_slice)?)
    })
}

/// Repeats `handle` along each dimension according to `repeats[0..n]` matching `Tensor.repeat`.
///
/// # Safety
/// `repeats` must be readable for `n` elements when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_repeat(handle: u64, repeats: *const usize, n: usize) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        // SAFETY: Caller guarantees `repeats` is readable for `n` elements; `read_slice` checks null.
        let rep_slice = unsafe { read_slice(repeats, n, "repeats")? };
        insert_tensor(t.repeat(rep_slice)?)
    })
}

/// Tiles `handle` according to `reps[0..n]` matching `torch.tile`.
///
/// # Safety
/// `reps` must be readable for `n` elements when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_tile(handle: u64, reps: *const usize, n: usize) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        // SAFETY: Caller guarantees `reps` is readable for `n` elements; `read_slice` checks null.
        let rep_slice = unsafe { read_slice(reps, n, "reps")? };
        insert_tensor(t.tile(rep_slice)?)
    })
}

/// Moves dimensions at `src[0..n]` to positions `dst[0..n]` (zero-copy view) matching `torch.movedim`.
///
/// # Safety
/// `src` and `dst` must each be readable for `n` elements when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_movedim(
    handle: u64,
    src: *const isize,
    dst: *const isize,
    n: usize,
) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        // SAFETY: Caller guarantees `src` and `dst` are readable for `n` elements; `read_slice` checks null.
        let src_slice = unsafe { read_slice(src, n, "src")? };
        // SAFETY: See above.
        let dst_slice = unsafe { read_slice(dst, n, "dst")? };
        insert_tensor(t.movedim(src_slice, dst_slice)?)
    })
}

/// Extracts a 1D diagonal from a 2D matrix or builds a 2D diagonal matrix from a 1D vector.
#[no_mangle]
pub extern "C" fn fire_tensor_diag(handle: u64, diagonal: isize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.diag(diagonal)?))
}

/// Returns a zero-copy strided view of the `(dim1, dim2)` diagonal at `offset`.
#[no_mangle]
pub extern "C" fn fire_tensor_diagonal(
    handle: u64,
    offset: isize,
    dim1: isize,
    dim2: isize,
) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.diagonal(offset, dim1, dim2)?))
}

/// Computes the sum of the main diagonal of a 2D matrix matching `torch.trace`.
#[no_mangle]
pub extern "C" fn fire_tensor_trace(handle: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.trace()?))
}

/// Evaluates general differentiable Einstein summation matching `torch.einsum`.
///
/// # Safety
/// - `eq` must be a valid NUL-terminated UTF-8 C string.
/// - `ops` must be readable for `n_ops` handles when `n_ops > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_einsum(eq: *const c_char, ops: *const u64, n_ops: usize) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `eq` is a valid NUL-terminated UTF-8 string; `read_cstr` checks null.
        let equation = unsafe { read_cstr(eq, "eq")? };
        // SAFETY: Caller guarantees `ops` is readable for `n_ops` handles; `read_slice` checks null.
        let tensors = unsafe { collect_tensors(ops, n_ops, "ops")? };
        let refs: Vec<&Tensor> = tensors.iter().collect();
        insert_tensor(Tensor::einsum(equation, &refs)?)
    })
}

/// One-hot encodes integer class indices into an `I64` tensor (`num_classes == -1` infers `max + 1`).
#[no_mangle]
pub extern "C" fn fire_tensor_one_hot(handle: u64, num_classes: isize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.one_hot(num_classes)?))
}

/// Returns a 2D `I64` tensor `[N, ndim]` of coordinates of all nonzero elements.
#[no_mangle]
pub extern "C" fn fire_tensor_nonzero(handle: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.nonzero()?))
}

/// Computes unique elements of `handle`, optionally writing `inverse` and `counts` handles.
///
/// # Safety
/// - When `return_inverse != 0`, `out_inv` must be non-null and writable.
/// - When `return_counts != 0`, `out_cnt` must be non-null and writable.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_unique(
    handle: u64,
    sorted: i32,
    return_inverse: i32,
    return_counts: i32,
    out_inv: *mut u64,
    out_cnt: *mut u64,
) -> u64 {
    catch_handle(|| {
        let want_inv = return_inverse != 0;
        let want_cnt = return_counts != 0;
        if want_inv && out_inv.is_null() {
            return Err(FireError::InvalidArgument(
                "fire_tensor_unique: null out_inv pointer with return_inverse != 0".into(),
            ));
        }
        if want_cnt && out_cnt.is_null() {
            return Err(FireError::InvalidArgument(
                "fire_tensor_unique: null out_cnt pointer with return_counts != 0".into(),
            ));
        }

        let (vals, inv_opt, cnt_opt) =
            get_tensor(handle)?.unique(sorted != 0, want_inv, want_cnt)?;
        let val_h = insert_tensor(vals)?;

        let inv_h = if let Some(inv_t) = inv_opt {
            match insert_tensor(inv_t) {
                Ok(h) => Some(h),
                Err(err) => {
                    let _ = remove_tensor(val_h);
                    return Err(err);
                }
            }
        } else {
            None
        };

        let cnt_h = if let Some(cnt_t) = cnt_opt {
            match insert_tensor(cnt_t) {
                Ok(h) => Some(h),
                Err(err) => {
                    let _ = remove_tensor(val_h);
                    if let Some(ih) = inv_h {
                        let _ = remove_tensor(ih);
                    }
                    return Err(err);
                }
            }
        } else {
            None
        };

        if let Some(ih) = inv_h {
            // SAFETY: `want_inv` is true and `out_inv` was validated non-null above.
            let slot = unsafe { write_slice(out_inv, 1, "out_inv")? };
            slot[0] = ih;
        }
        if let Some(ch) = cnt_h {
            // SAFETY: `want_cnt` is true and `out_cnt` was validated non-null above.
            let slot = unsafe { write_slice(out_cnt, 1, "out_cnt")? };
            slot[0] = ch;
        }
        Ok(val_h)
    })
}

/// Counts frequency of each non-negative integer in 1D tensor `handle` (`weights == 0` for none).
#[no_mangle]
pub extern "C" fn fire_tensor_bincount(handle: u64, weights: u64, minlength: usize) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        let w_opt = if weights == 0 {
            None
        } else {
            Some(get_tensor(weights)?)
        };
        insert_tensor(t.bincount(w_opt.as_ref(), minlength)?)
    })
}

/// Multi-tensor scalar binary operation (`0=add, 1=sub, 2=mul, 3=div`).
///
/// When `inplace == 0`, writes `n` new tensor handles into `out[0..n]`. When `inplace != 0`,
/// mutates `tensors[0..n]` in place with atomic pre-validation and ignores `out`.
///
/// # Safety
/// - `tensors` must be readable for `n` handles when `n > 0`.
/// - When `inplace == 0` and `n > 0`, `out` must be non-null and writable for `n` handles.
#[no_mangle]
pub unsafe extern "C" fn fire_foreach_scalar(
    op_code: i32,
    tensors: *const u64,
    n: usize,
    scalar: f64,
    inplace: i32,
    out: *mut u64,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `tensors` is readable for `n` handles; `read_slice` checks null.
        let ts = unsafe { collect_tensors(tensors, n, "tensors")? };
        if inplace != 0 {
            match op_code {
                0 => foreach_add_scalar_(&ts, scalar),
                1 => foreach_add_scalar_(&ts, -scalar),
                2 => foreach_mul_scalar_(&ts, scalar),
                3 => foreach_div_scalar_(&ts, scalar),
                _ => Err(FireError::InvalidArgument(format!(
                    "Unknown foreach scalar op code {op_code} (expected 0=add, 1=sub, 2=mul, 3=div)"
                ))),
            }
        } else {
            // SAFETY: Caller guarantees `out` is writable for `n` handles when `n > 0`.
            let out_slots = unsafe { write_slice(out, n, "out")? };
            let res = match op_code {
                0 => foreach_add_scalar(&ts, scalar)?,
                1 => foreach_add_scalar(&ts, -scalar)?,
                2 => foreach_mul_scalar(&ts, scalar)?,
                3 => foreach_div_scalar(&ts, scalar)?,
                _ => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown foreach scalar op code {op_code} (expected 0=add, 1=sub, 2=mul, 3=div)"
                    )))
                }
            };
            store_tensor_list(res, out_slots)
        }
    })
}

/// Multi-tensor list binary operation (`0=add, 1=sub, 2=mul, 3=div`) with `alpha` for `add`/`sub`.
///
/// # Safety
/// - `a` and `b` must each be readable for `n` handles when `n > 0`.
/// - When `inplace == 0` and `n > 0`, `out` must be non-null and writable for `n` handles.
#[no_mangle]
pub unsafe extern "C" fn fire_foreach_list(
    op_code: i32,
    a: *const u64,
    b: *const u64,
    n: usize,
    alpha: f64,
    inplace: i32,
    out: *mut u64,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `a` and `b` are readable for `n` handles; `read_slice` checks null.
        let ta = unsafe { collect_tensors(a, n, "a")? };
        // SAFETY: See above.
        let tb = unsafe { collect_tensors(b, n, "b")? };
        if inplace != 0 {
            match op_code {
                0 => foreach_add_list_(&ta, &tb, alpha),
                1 => foreach_sub_list_(&ta, &tb, alpha),
                2 => foreach_mul_list_(&ta, &tb),
                3 => foreach_div_list_(&ta, &tb),
                _ => Err(FireError::InvalidArgument(format!(
                    "Unknown foreach list op code {op_code} (expected 0=add, 1=sub, 2=mul, 3=div)"
                ))),
            }
        } else {
            // SAFETY: Caller guarantees `out` is writable for `n` handles when `n > 0`.
            let out_slots = unsafe { write_slice(out, n, "out")? };
            let res = match op_code {
                0 => foreach_add_list(&ta, &tb, alpha)?,
                1 => foreach_sub_list(&ta, &tb, alpha)?,
                2 => foreach_mul_list(&ta, &tb)?,
                3 => foreach_div_list(&ta, &tb)?,
                _ => {
                    return Err(FireError::InvalidArgument(format!(
                    "Unknown foreach list op code {op_code} (expected 0=add, 1=sub, 2=mul, 3=div)"
                )))
                }
            };
            store_tensor_list(res, out_slots)
        }
    })
}

/// Multi-tensor scalar linear interpolation (`_foreach_lerp` / `_foreach_lerp_`).
///
/// # Safety
/// - `start` and `end` must each be readable for `n` handles when `n > 0`.
/// - When `inplace == 0` and `n > 0`, `out` must be non-null and writable for `n` handles.
#[no_mangle]
pub unsafe extern "C" fn fire_foreach_lerp_scalar(
    start: *const u64,
    end: *const u64,
    n: usize,
    weight: f64,
    inplace: i32,
    out: *mut u64,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `start` and `end` are readable for `n` handles.
        let ts = unsafe { collect_tensors(start, n, "start")? };
        // SAFETY: See above.
        let te = unsafe { collect_tensors(end, n, "end")? };
        if inplace != 0 {
            foreach_lerp_scalar_(&ts, &te, weight)
        } else {
            // SAFETY: Caller guarantees `out` is writable for `n` handles when `n > 0`.
            let out_slots = unsafe { write_slice(out, n, "out")? };
            let res = foreach_lerp_scalar(&ts, &te, weight)?;
            store_tensor_list(res, out_slots)
        }
    })
}

/// Multi-tensor tensor-weighted linear interpolation (`_foreach_lerp` / `_foreach_lerp_`).
///
/// # Safety
/// - `start`, `end`, and `weights` must each be readable for `n` handles when `n > 0`.
/// - When `inplace == 0` and `n > 0`, `out` must be non-null and writable for `n` handles.
#[no_mangle]
pub unsafe extern "C" fn fire_foreach_lerp_list(
    start: *const u64,
    end: *const u64,
    weights: *const u64,
    n: usize,
    inplace: i32,
    out: *mut u64,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `start`, `end`, and `weights` are readable for `n` handles.
        let ts = unsafe { collect_tensors(start, n, "start")? };
        // SAFETY: See above.
        let te = unsafe { collect_tensors(end, n, "end")? };
        // SAFETY: See above.
        let tw = unsafe { collect_tensors(weights, n, "weights")? };
        if inplace != 0 {
            foreach_lerp_list_(&ts, &te, &tw)
        } else {
            // SAFETY: Caller guarantees `out` is writable for `n` handles when `n > 0`.
            let out_slots = unsafe { write_slice(out, n, "out")? };
            let res = foreach_lerp_list(&ts, &te, &tw)?;
            store_tensor_list(res, out_slots)
        }
    })
}

/// In-place multi-tensor copy `_foreach_copy_(dst, src)` with atomic pre-validation.
///
/// # Safety
/// `dst` and `src` must each be readable for `n` handles when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_foreach_copy_(dst: *const u64, src: *const u64, n: usize) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `dst` and `src` are readable for `n` handles.
        let td = unsafe { collect_tensors(dst, n, "dst")? };
        // SAFETY: See above.
        let ts = unsafe { collect_tensors(src, n, "src")? };
        foreach_copy_(&td, &ts)
    })
}

/// In-place multi-tensor zero-fill `_foreach_zero_(tensors)`.
///
/// # Safety
/// `tensors` must be readable for `n` handles when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_foreach_zero_(tensors: *const u64, n: usize) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `tensors` is readable for `n` handles.
        let ts = unsafe { collect_tensors(tensors, n, "tensors")? };
        foreach_zero_(&ts)
    })
}

/// Multi-tensor unary operation (`0=neg, 1=abs, 2=sqrt, 3=reciprocal, 4=clamp_min, 5=clamp_max`).
///
/// # Safety
/// - `tensors` must be readable for `n` handles when `n > 0`.
/// - When `inplace == 0` and `n > 0`, `out` must be non-null and writable for `n` handles.
#[no_mangle]
pub unsafe extern "C" fn fire_foreach_unary(
    op_code: i32,
    tensors: *const u64,
    n: usize,
    bound: f64,
    inplace: i32,
    out: *mut u64,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `tensors` is readable for `n` handles.
        let ts = unsafe { collect_tensors(tensors, n, "tensors")? };
        if inplace != 0 {
            match op_code {
                0 => foreach_neg_(&ts),
                1 => foreach_abs_(&ts),
                2 => foreach_sqrt_(&ts),
                3 => foreach_reciprocal_(&ts),
                4 => foreach_clamp_min_(&ts, bound),
                5 => foreach_clamp_max_(&ts, bound),
                _ => Err(FireError::InvalidArgument(format!(
                    "Unknown foreach unary op code {op_code} (expected 0..=5)"
                ))),
            }
        } else {
            // SAFETY: Caller guarantees `out` is writable for `n` handles when `n > 0`.
            let out_slots = unsafe { write_slice(out, n, "out")? };
            let res = match op_code {
                0 => foreach_neg(&ts)?,
                1 => foreach_abs(&ts)?,
                2 => foreach_sqrt(&ts)?,
                3 => foreach_reciprocal(&ts)?,
                4 => foreach_clamp_min(&ts, bound)?,
                5 => foreach_clamp_max(&ts, bound)?,
                _ => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown foreach unary op code {op_code} (expected 0..=5)"
                    )))
                }
            };
            store_tensor_list(res, out_slots)
        }
    })
}

/// Computes per-tensor Lp / Inf vector norms `_foreach_norm(tensors, ord)` into `out[0..n]`.
///
/// # Safety
/// - `tensors` must be readable for `n` handles when `n > 0`.
/// - `out` must be writable for `n` handles when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_foreach_norm(
    tensors: *const u64,
    n: usize,
    ord: f64,
    out: *mut u64,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `tensors` is readable and `out` is writable for `n` handles.
        let ts = unsafe { collect_tensors(tensors, n, "tensors")? };
        // SAFETY: See above.
        let out_slots = unsafe { write_slice(out, n, "out")? };
        let res = foreach_norm(&ts, ord)?;
        store_tensor_list(res, out_slots)
    })
}
