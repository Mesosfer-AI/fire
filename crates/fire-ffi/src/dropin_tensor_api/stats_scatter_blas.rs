//! Order statistics, NaN reductions, covariance, elementary math, scatter/segment ops, and BLAS.

use std::os::raw::c_char;

use fire_tensor::ops::dropin_scatter_blas::{
    addr, baddbmm, bmm, diagonal_scatter, dot, index_reduce, inner, masked_scatter, mm, mv, pdist,
    put, put_, scatter_reduce, segment_reduce, select_scatter, slice_scatter, take,
    unique_consecutive, vdot, ScatterReduceMode, SegmentReduceMode,
};
use fire_tensor::ops::dropin_stats_math::{
    kthvalue, median, median_dim, mode, nanmedian, nanmedian_dim, nanquantile, quantile,
    QuantileInterp,
};
use fire_types::{FireError, FireResult};
use serde_json::json;

use super::{get_opt_tensor, store_primary_and_opt_secondary, validate_opt_out_u64};
use crate::handles::{
    catch_cstring, catch_handle, catch_status, get_tensor, insert_tensor, read_slice, remove_tensor,
};

fn decode_quantile_interp(code: i32) -> FireResult<QuantileInterp> {
    match code {
        0 => Ok(QuantileInterp::Linear),
        1 => Ok(QuantileInterp::Lower),
        2 => Ok(QuantileInterp::Higher),
        3 => Ok(QuantileInterp::Midpoint),
        4 => Ok(QuantileInterp::Nearest),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown quantile interpolation code {code} (expected 0=Linear, 1=Lower, 2=Higher, 3=Midpoint, 4=Nearest)"
        ))),
    }
}

fn decode_scatter_reduce_mode(code: i32) -> FireResult<ScatterReduceMode> {
    match code {
        0 => Ok(ScatterReduceMode::Sum),
        1 => Ok(ScatterReduceMode::Prod),
        2 => Ok(ScatterReduceMode::Mean),
        3 => Ok(ScatterReduceMode::Amax),
        4 => Ok(ScatterReduceMode::Amin),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown scatter/index reduce mode code {code} (expected 0=Sum, 1=Prod, 2=Mean, 3=Amax, 4=Amin)"
        ))),
    }
}

fn decode_segment_reduce_mode(code: i32) -> FireResult<SegmentReduceMode> {
    match code {
        0 => Ok(SegmentReduceMode::Sum),
        1 => Ok(SegmentReduceMode::Prod),
        2 => Ok(SegmentReduceMode::Mean),
        3 => Ok(SegmentReduceMode::Max),
        4 => Ok(SegmentReduceMode::Min),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown segment_reduce mode code {code} (expected 0=Sum, 1=Prod, 2=Mean, 3=Max, 4=Min)"
        ))),
    }
}

/// Computes the global scalar `median` (`ignore_nan == 0`) or `nanmedian` (`ignore_nan != 0`).
#[no_mangle]
pub extern "C" fn fire_median_scalar(x: u64, ignore_nan: i32) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let out = if ignore_nan != 0 {
            nanmedian(&tx)?
        } else {
            median(&tx)?
        };
        insert_tensor(out)
    })
}

/// Computes `median` (`ignore_nan == 0`) or `nanmedian` (`ignore_nan != 0`) along `dim`,
/// returning the `values` handle and writing the `I64` `indices` handle into `*out_indices`
/// (when non-null).
///
/// # Safety
/// `out_indices` must be null or valid and aligned for writing a single `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_median_dim(
    x: u64,
    dim: isize,
    keepdim: i32,
    ignore_nan: i32,
    out_indices: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_indices, "out_indices")?;
        let tx = get_tensor(x)?;
        let (vals, idxs) = if ignore_nan != 0 {
            nanmedian_dim(&tx, dim, keepdim != 0)?
        } else {
            median_dim(&tx, dim, keepdim != 0)?
        };
        // SAFETY: Caller guarantees `out_indices` is null or writable for one `u64`.
        unsafe { store_primary_and_opt_secondary(vals, idxs, out_indices, "out_indices") }
    })
}

/// Computes the 1-indexed `k`-th smallest element along `dim`, returning `values` and writing
/// `indices` into `*out_indices` (when non-null).
///
/// # Safety
/// `out_indices` must be null or valid and aligned for writing a single `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_kthvalue(
    x: u64,
    k: usize,
    dim: isize,
    keepdim: i32,
    out_indices: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_indices, "out_indices")?;
        let tx = get_tensor(x)?;
        let (vals, idxs) = kthvalue(&tx, k, dim, keepdim != 0)?;
        // SAFETY: Caller guarantees `out_indices` is null or writable for one `u64`.
        unsafe { store_primary_and_opt_secondary(vals, idxs, out_indices, "out_indices") }
    })
}

/// Computes the most frequent element along `dim`, returning `values` and writing `indices` into
/// `*out_indices` (when non-null).
///
/// # Safety
/// `out_indices` must be null or valid and aligned for writing a single `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_mode(x: u64, dim: isize, keepdim: i32, out_indices: *mut u64) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_indices, "out_indices")?;
        let tx = get_tensor(x)?;
        let (vals, idxs) = mode(&tx, dim, keepdim != 0)?;
        // SAFETY: Caller guarantees `out_indices` is null or writable for one `u64`.
        unsafe { store_primary_and_opt_secondary(vals, idxs, out_indices, "out_indices") }
    })
}

/// Computes `quantile` (`ignore_nan == 0`) or `nanquantile` (`ignore_nan != 0`) at `qs[0..q_len]`
/// using `interp_code` (`0=Linear, 1=Lower, 2=Higher, 3=Midpoint, 4=Nearest`).
///
/// # Safety
/// `qs` must be readable for `q_len` `f64` elements when `q_len > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_quantile(
    x: u64,
    qs: *const f64,
    q_len: usize,
    is_scalar_q: i32,
    has_dim: i32,
    dim: isize,
    keepdim: i32,
    interp_code: i32,
    ignore_nan: i32,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `qs` is readable for `q_len` elements when `q_len > 0`.
        let q_slice = unsafe { read_slice(qs, q_len, "qs")? };
        let interp = decode_quantile_interp(interp_code)?;
        let dim_opt = (has_dim != 0).then_some(dim);
        let tx = get_tensor(x)?;
        let out = if ignore_nan != 0 {
            nanquantile(
                &tx,
                q_slice,
                is_scalar_q != 0,
                dim_opt,
                keepdim != 0,
                interp,
            )?
        } else {
            quantile(
                &tx,
                q_slice,
                is_scalar_q != 0,
                dim_opt,
                keepdim != 0,
                interp,
            )?
        };
        insert_tensor(out)
    })
}

/// Computes `nansum` (`is_mean == 0`) or `nanmean` (`is_mean != 0`) over `dims[0..ndims]`
/// (`has_dims == 0` reduces all axes).
///
/// # Safety
/// `dims` must be readable for `ndims` `isize` elements when `has_dims != 0 && ndims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_nan_reduce(
    x: u64,
    dims: *const isize,
    ndims: usize,
    has_dims: i32,
    keepdim: i32,
    is_mean: i32,
) -> u64 {
    catch_handle(|| {
        let dim_opt = if has_dims != 0 {
            // SAFETY: Caller guarantees `dims` is readable for `ndims` elements when `ndims > 0`.
            Some(unsafe { read_slice(dims, ndims, "dims")? })
        } else {
            None
        };
        let tx = get_tensor(x)?;
        let out = if is_mean != 0 {
            tx.nanmean(dim_opt, keepdim != 0)?
        } else {
            tx.nansum(dim_opt, keepdim != 0)?
        };
        insert_tensor(out)
    })
}

/// Estimates the covariance matrix of `x` with Bessel `correction` and optional `fweights` / `aweights` (`0` = `None`).
#[no_mangle]
pub extern "C" fn fire_cov(x: u64, correction: usize, fweights: u64, aweights: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let fw = get_opt_tensor(fweights)?;
        let aw = get_opt_tensor(aweights)?;
        insert_tensor(tx.cov(correction, fw.as_ref(), aw.as_ref())?)
    })
}

/// Estimates the Pearson correlation coefficient matrix of `x` (`torch.corrcoef`).
#[no_mangle]
pub extern "C" fn fire_corrcoef(x: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.corrcoef()?))
}

/// Computes `(var, mean)` (`is_std == 0`) or `(std, mean)` (`is_std != 0`), returning the `var`/`std`
/// handle and writing the `mean` handle into `*out_mean` (when non-null).
///
/// # Safety
/// - `dims` must be readable for `ndims` `isize` elements when `has_dims != 0 && ndims > 0`.
/// - `out_mean` must be null or valid and aligned for writing a single `u64`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_stat_mean(
    x: u64,
    dims: *const isize,
    ndims: usize,
    has_dims: i32,
    correction: usize,
    keepdim: i32,
    is_std: i32,
    out_mean: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_mean, "out_mean")?;
        let dim_opt = if has_dims != 0 {
            // SAFETY: Caller guarantees `dims` is readable for `ndims` elements when `ndims > 0`.
            Some(unsafe { read_slice(dims, ndims, "dims")? })
        } else {
            None
        };
        let tx = get_tensor(x)?;
        let (stat, mean) = if is_std != 0 {
            tx.std_mean(dim_opt, correction, keepdim != 0)?
        } else {
            tx.var_mean(dim_opt, correction, keepdim != 0)?
        };
        // SAFETY: Caller guarantees `out_mean` is null or writable for one `u64`.
        unsafe { store_primary_and_opt_secondary(stat, mean, out_mean, "out_mean") }
    })
}

/// Evaluates an elementary unary math op selected by `op_code`:
/// `0=log2, 1=log10, 2=deg2rad, 3=rad2deg, 4=frac`.
#[no_mangle]
pub extern "C" fn fire_dropin_unary_math(op_code: i32, x: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let out = match op_code {
            0 => tx.log2()?,
            1 => tx.log10()?,
            2 => tx.deg2rad()?,
            3 => tx.rad2deg()?,
            4 => tx.frac()?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_dropin_unary_math op_code {op_code} (expected 0=log2, 1=log10, 2=deg2rad, 3=rad2deg, 4=frac)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Evaluates an elementary binary math op selected by `op_code`:
/// `0=logaddexp, 1=logaddexp2, 2=fmax, 3=fmin, 4=float_power`.
#[no_mangle]
pub extern "C" fn fire_dropin_binary_math(op_code: i32, a: u64, b: u64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        let out = match op_code {
            0 => ta.logaddexp(&tb)?,
            1 => ta.logaddexp2(&tb)?,
            2 => ta.fmax(&tb)?,
            3 => ta.fmin(&tb)?,
            4 => ta.float_power(&tb)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_dropin_binary_math op_code {op_code} (expected 0=logaddexp, 1=logaddexp2, 2=fmax, 3=fmin, 4=float_power)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Evaluates `float_power(a, exp)` promoted to `F64` (`torch.float_power`).
#[no_mangle]
pub extern "C" fn fire_float_power_scalar(a: u64, exp: f64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(a)?.float_power_scalar(exp)?))
}

/// Constructs a strided view of `x` with `size[0..rank]`, `stride[0..rank]`, and optional `storage_offset`.
///
/// # Safety
/// `size` and `stride` must each be readable for `rank` `usize` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_as_strided(
    x: u64,
    size: *const usize,
    stride: *const usize,
    rank: usize,
    has_offset: i32,
    storage_offset: usize,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `size` is readable for `rank` elements when `rank > 0`.
        let sz = unsafe { read_slice(size, rank, "size")? };
        // SAFETY: Caller guarantees `stride` is readable for `rank` elements when `rank > 0`.
        let st = unsafe { read_slice(stride, rank, "stride")? };
        let off = (has_offset != 0).then_some(storage_offset);
        let tx = get_tensor(x)?;
        insert_tensor(tx.as_strided(sz, st, off)?)
    })
}

/// Out-of-place scatter reduction (`mode_code`: `0=Sum, 1=Prod, 2=Mean, 3=Amax, 4=Amin`).
#[no_mangle]
pub extern "C" fn fire_scatter_reduce(
    input: u64,
    dim: isize,
    index: u64,
    src: u64,
    mode_code: i32,
    include_self: i32,
) -> u64 {
    catch_handle(|| {
        let mode = decode_scatter_reduce_mode(mode_code)?;
        let tin = get_tensor(input)?;
        let tidx = get_tensor(index)?;
        let tsrc = get_tensor(src)?;
        insert_tensor(scatter_reduce(
            &tin,
            dim,
            &tidx,
            &tsrc,
            mode,
            include_self != 0,
        )?)
    })
}

/// Out-of-place 1-D indexed slice reduction (`mode_code`: `0=Sum, 1=Prod, 2=Mean, 3=Amax, 4=Amin`).
#[no_mangle]
pub extern "C" fn fire_index_reduce(
    input: u64,
    dim: isize,
    index: u64,
    source: u64,
    mode_code: i32,
    include_self: i32,
) -> u64 {
    catch_handle(|| {
        let mode = decode_scatter_reduce_mode(mode_code)?;
        let tin = get_tensor(input)?;
        let tidx = get_tensor(index)?;
        let tsrc = get_tensor(source)?;
        insert_tensor(index_reduce(
            &tin,
            dim,
            &tidx,
            &tsrc,
            mode,
            include_self != 0,
        )?)
    })
}

/// Variable-length segmented reduction (`mode_code`: `0=Sum, 1=Prod, 2=Mean, 3=Max, 4=Min`;
/// `lengths == 0` / `offsets == 0` => `None`).
#[no_mangle]
pub extern "C" fn fire_segment_reduce(
    data: u64,
    mode_code: i32,
    lengths: u64,
    offsets: u64,
    axis: isize,
    has_initial: i32,
    initial: f64,
) -> u64 {
    catch_handle(|| {
        let mode = decode_segment_reduce_mode(mode_code)?;
        let td = get_tensor(data)?;
        let len_opt = get_opt_tensor(lengths)?;
        let off_opt = get_opt_tensor(offsets)?;
        let init_opt = (has_initial != 0).then_some(initial);
        insert_tensor(segment_reduce(
            &td,
            mode,
            len_opt.as_ref(),
            off_opt.as_ref(),
            axis,
            init_opt,
        )?)
    })
}

/// Gathers flat elements of `input` at positions `index` (`torch.take`).
#[no_mangle]
pub extern "C" fn fire_take(input: u64, index: u64) -> u64 {
    catch_handle(|| {
        let tin = get_tensor(input)?;
        let tidx = get_tensor(index)?;
        insert_tensor(take(&tin, &tidx)?)
    })
}

/// Out-of-place flat indexed write or accumulation into a copy of `input` (`torch.put`).
#[no_mangle]
pub extern "C" fn fire_put(input: u64, index: u64, source: u64, accumulate: i32) -> u64 {
    catch_handle(|| {
        let tin = get_tensor(input)?;
        let tidx = get_tensor(index)?;
        let tsrc = get_tensor(source)?;
        insert_tensor(put(&tin, &tidx, &tsrc, accumulate != 0)?)
    })
}

/// In-place flat indexed write or accumulation into `input`, bumping storage version (`Tensor.put_`).
#[no_mangle]
pub extern "C" fn fire_put_inplace(input: u64, index: u64, source: u64, accumulate: i32) -> i32 {
    catch_status(|| {
        let mut tin = get_tensor(input)?;
        let tidx = get_tensor(index)?;
        let tsrc = get_tensor(source)?;
        put_(&mut tin, &tidx, &tsrc, accumulate != 0)
    })
}

/// Copies elements from `source` into a copy of `input` where `mask` is true (`torch.masked_scatter`).
#[no_mangle]
pub extern "C" fn fire_masked_scatter(input: u64, mask: u64, source: u64) -> u64 {
    catch_handle(|| {
        let tin = get_tensor(input)?;
        let tm = get_tensor(mask)?;
        let tsrc = get_tensor(source)?;
        insert_tensor(masked_scatter(&tin, &tm, &tsrc)?)
    })
}

/// Eliminates consecutive duplicates, returning a heap-allocated JSON object
/// `{"output": u64, "inverse": u64|null, "counts": u64|null}` (must be freed with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_unique_consecutive_json(
    input: u64,
    return_inverse: i32,
    return_counts: i32,
    has_dim: i32,
    dim: isize,
) -> *mut c_char {
    catch_cstring(|| {
        let tin = get_tensor(input)?;
        let dim_opt = (has_dim != 0).then_some(dim);
        let (out_t, inv_opt, cnt_opt) =
            unique_consecutive(&tin, return_inverse != 0, return_counts != 0, dim_opt)?;

        let out_h = insert_tensor(out_t)?;
        let inv_h = match inv_opt {
            Some(t) => match insert_tensor(t) {
                Ok(h) => Some(h),
                Err(err) => {
                    let _ = remove_tensor(out_h);
                    return Err(err);
                }
            },
            None => None,
        };
        let cnt_h = match cnt_opt {
            Some(t) => match insert_tensor(t) {
                Ok(h) => Some(h),
                Err(err) => {
                    let _ = remove_tensor(out_h);
                    if let Some(ih) = inv_h {
                        let _ = remove_tensor(ih);
                    }
                    return Err(err);
                }
            },
            None => None,
        };
        Ok(json!({
            "output": out_h,
            "inverse": inv_h,
            "counts": cnt_h,
        })
        .to_string())
    })
}

/// Out-of-place inverse of `select`: replaces slice `index` along `dim` with `src` (`torch.select_scatter`).
#[no_mangle]
pub extern "C" fn fire_select_scatter(input: u64, src: u64, dim: isize, index: isize) -> u64 {
    catch_handle(|| {
        let tin = get_tensor(input)?;
        let tsrc = get_tensor(src)?;
        insert_tensor(select_scatter(&tin, &tsrc, dim, index)?)
    })
}

/// Out-of-place inverse of `slice`: replaces slice `[start:end:step]` along `dim` with `src` (`torch.slice_scatter`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_slice_scatter(
    input: u64,
    src: u64,
    dim: isize,
    has_start: i32,
    start: isize,
    has_end: i32,
    end: isize,
    step: usize,
) -> u64 {
    catch_handle(|| {
        let tin = get_tensor(input)?;
        let tsrc = get_tensor(src)?;
        let start_opt = (has_start != 0).then_some(start);
        let end_opt = (has_end != 0).then_some(end);
        insert_tensor(slice_scatter(&tin, &tsrc, dim, start_opt, end_opt, step)?)
    })
}

/// Out-of-place inverse of `diagonal`: scatters `src` onto the `(dim1, dim2)` diagonal at `offset`.
#[no_mangle]
pub extern "C" fn fire_diagonal_scatter(
    input: u64,
    src: u64,
    offset: isize,
    dim1: isize,
    dim2: isize,
) -> u64 {
    catch_handle(|| {
        let tin = get_tensor(input)?;
        let tsrc = get_tensor(src)?;
        insert_tensor(diagonal_scatter(&tin, &tsrc, offset, dim1, dim2)?)
    })
}

/// Evaluates a binary BLAS / contraction op selected by `op_code`:
/// `0=bmm, 1=mm, 2=mv, 3=dot, 4=vdot, 5=inner`.
#[no_mangle]
pub extern "C" fn fire_blas_binary(op_code: i32, a: u64, b: u64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        let out = match op_code {
            0 => bmm(&ta, &tb)?,
            1 => mm(&ta, &tb)?,
            2 => mv(&ta, &tb)?,
            3 => dot(&ta, &tb)?,
            4 => vdot(&ta, &tb)?,
            5 => inner(&ta, &tb)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_blas_binary op_code {op_code} (expected 0=bmm, 1=mm, 2=mv, 3=dot, 4=vdot, 5=inner)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Computes `beta * input + alpha * (batch1 @ batch2)` (`torch.baddbmm`).
#[no_mangle]
pub extern "C" fn fire_baddbmm(input: u64, batch1: u64, batch2: u64, beta: f64, alpha: f64) -> u64 {
    catch_handle(|| {
        let tin = get_tensor(input)?;
        let tb1 = get_tensor(batch1)?;
        let tb2 = get_tensor(batch2)?;
        insert_tensor(baddbmm(&tin, &tb1, &tb2, beta, alpha)?)
    })
}

/// Computes `beta * input + alpha * outer(vec1, vec2)` (`torch.addr`).
#[no_mangle]
pub extern "C" fn fire_addr(input: u64, vec1: u64, vec2: u64, beta: f64, alpha: f64) -> u64 {
    catch_handle(|| {
        let tin = get_tensor(input)?;
        let tv1 = get_tensor(vec1)?;
        let tv2 = get_tensor(vec2)?;
        insert_tensor(addr(&tin, &tv1, &tv2, beta, alpha)?)
    })
}

/// Computes condensed pairwise `L_p` distances between rows of a 2-D matrix (`torch.nn.functional.pdist`).
#[no_mangle]
pub extern "C" fn fire_pdist(input: u64, p: f64) -> u64 {
    catch_handle(|| insert_tensor(pdist(&get_tensor(input)?, p)?))
}
