//! Wave 12 C-ABI entrypoints for Group 28 surface tensor operations and autograd mode toggles:
//! - Inverse hyperbolics (`acosh`, `asinh`, `atanh` for real & complex dtypes)
//! - Reductions & array helpers (`logsumexp`, `amax`, `amin`, `aminmax`, `prod_all`, `prod_dim`,
//!   `count_nonzero`, `argwhere`, `fliplr`, `flipud`, `broadcast_to`)
//! - Fused arithmetic, algebra, combinatorics, calculus, histograms & linalg (`addcmul`,
//!   `addcdiv`, `addmv`, `addbmm`, `linalg_cross`, `combinations`, `gradient`, `histogramdd`,
//!   `cholesky_inverse`, `lu_unpack`, `linalg_polar`)
//! - Version-bumping in-place ops, `index_put` / `index_put_`, stochastic fills, and autograd
//!   leaf / `grad_fn` queries
//! - Thread-local autograd mode toggles (`set_detect_anomaly`, `is_anomaly_enabled`,
//!   `is_anomaly_check_nan_enabled`, `set_grad_enabled`)
//!
//! All handles use the crate-wide opaque `u64` registry (`crate::handles`), returning `0` on
//! handle-producing errors or `-1` on `c_int` status/query errors with diagnostics stored in
//! `fire_last_error` / `fire_last_error_code`.

use std::os::raw::c_int;

use fire_tensor::{
    is_anomaly_check_nan_enabled, is_anomaly_enabled, set_detect_anomaly, set_grad_enabled, Tensor,
};
use fire_types::{FireError, FireResult, Generator};

use crate::handles::{
    catch_handle, catch_i32, catch_status, get_tensor, insert_tensor, read_slice, remove_tensor,
};

// ---------------------------------------------------------------------------
// Internal Validation, Conversion & Atomic Multi-Output Helpers
// ---------------------------------------------------------------------------

#[inline]
fn i64_to_isize(v: i64, name: &str) -> FireResult<isize> {
    isize::try_from(v).map_err(|_| {
        FireError::InvalidArgument(format!("Dimension '{name}' ({v}) overflows isize"))
    })
}

fn decode_dims_i64(dims: &[i64], name: &str) -> FireResult<Vec<isize>> {
    dims.iter().map(|&d| i64_to_isize(d, name)).collect()
}

fn resolve_tensors(handles: &[u64]) -> FireResult<Vec<Tensor>> {
    handles.iter().map(|&h| get_tensor(h)).collect()
}

/// Validates a raw C output buffer pointer for `len` elements of `T` (non-null, aligned,
/// `len * size_of::<T>() <= isize::MAX`, and non-wrapping address range) without forming `&mut [T]`.
/// Returns the validated byte length (`0` when `len == 0`).
fn validate_out_buf<T>(ptr: *mut T, len: usize, name: &str) -> FireResult<usize> {
    if len == 0 {
        return Ok(0);
    }
    if ptr.is_null() {
        return Err(FireError::InvalidArgument(format!(
            "Null output pointer for '{name}' with len {len}"
        )));
    }
    let align = std::mem::align_of::<T>();
    if !(ptr as usize).is_multiple_of(align) {
        return Err(FireError::InvalidArgument(format!(
            "Unaligned output pointer {:p} for '{name}' (required alignment {align})",
            ptr
        )));
    }
    let elem_size = std::mem::size_of::<T>();
    let byte_len = len
        .checked_mul(elem_size)
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "Output buffer byte length overflow for '{name}' (len={len}, elem_size={elem_size})"
            ))
        })?;
    if (ptr as usize).checked_add(byte_len).is_none() {
        return Err(FireError::InvalidArgument(format!(
            "Output buffer address overflow for '{name}'"
        )));
    }
    Ok(byte_len)
}

fn validate_req_out_ptr<T>(ptr: *mut T, name: &str) -> FireResult<()> {
    validate_out_buf(ptr, 1, name).map(|_| ())
}

fn validate_opt_out_ptr<T>(ptr: *mut T, name: &str) -> FireResult<()> {
    if ptr.is_null() {
        return Ok(());
    }
    validate_req_out_ptr(ptr, name)
}

fn check_distinct_u64_ptrs(a: *mut u64, name_a: &str, b: *mut u64, name_b: &str) -> FireResult<()> {
    let size = std::mem::size_of::<u64>();
    if !a.is_null() && (a as usize).checked_add(size).is_none() {
        return Err(FireError::InvalidArgument(format!(
            "Output pointer address overflow for '{name_a}'"
        )));
    }
    if !b.is_null() && (b as usize).checked_add(size).is_none() {
        return Err(FireError::InvalidArgument(format!(
            "Output pointer address overflow for '{name_b}'"
        )));
    }
    if !a.is_null() && !b.is_null() && (a as usize).abs_diff(b as usize) < size {
        return Err(FireError::InvalidArgument(format!(
            "Overlapping output pointers for '{name_a}' and '{name_b}'"
        )));
    }
    Ok(())
}

/// Writes a single value to a pre-validated output pointer without reading uninitialized memory.
///
/// # Safety
/// `dst` must be non-null, aligned, non-wrapping, and writable for one `T`.
#[inline]
unsafe fn write_out_scalar<T>(dst: *mut T, val: T) {
    // SAFETY: Caller guarantees `dst` is valid, aligned, and writable for one `T`.
    unsafe {
        dst.write(val);
    }
}

/// Copies `src` into a pre-validated raw output buffer without forming `&mut [T]` over
/// potentially uninitialized memory.
///
/// # Safety
/// When `!src.is_empty()`, `dst` must be non-null, aligned, non-wrapping, writable for
/// `src.len()` elements of `T`, and non-overlapping with `src`.
#[inline]
unsafe fn write_out_slice<T: Copy>(dst: *mut T, src: &[T]) {
    if !src.is_empty() {
        // SAFETY: Caller guarantees `dst` is valid, aligned, writable for `src.len()` `T`s,
        // and non-overlapping with `src`.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
        }
    }
}

fn check_disjoint_ranges(
    addr_a: usize,
    bytes_a: usize,
    name_a: &str,
    addr_b: usize,
    bytes_b: usize,
    name_b: &str,
) -> FireResult<()> {
    if bytes_a == 0 || bytes_b == 0 {
        return Ok(());
    }
    let end_a = addr_a.checked_add(bytes_a).ok_or_else(|| {
        FireError::InvalidArgument(format!("Output buffer address overflow for '{name_a}'"))
    })?;
    let end_b = addr_b.checked_add(bytes_b).ok_or_else(|| {
        FireError::InvalidArgument(format!("Output buffer address overflow for '{name_b}'"))
    })?;
    if addr_a < end_b && addr_b < end_a {
        return Err(FireError::InvalidArgument(format!(
            "Overlapping output buffers for '{name_a}' and '{name_b}'"
        )));
    }
    Ok(())
}

fn insert_vec_atomic(tensors: Vec<Tensor>) -> FireResult<Vec<u64>> {
    let mut handles = Vec::with_capacity(tensors.len());
    for t in tensors {
        match insert_tensor(t) {
            Ok(h) => handles.push(h),
            Err(err) => {
                for prev in handles {
                    let _ = remove_tensor(prev);
                }
                return Err(err);
            }
        }
    }
    Ok(handles)
}

/// Inserts `(first, second)` atomically into the registry and writes both handles to `out_first`
/// and `out_second` only after both insertions succeed.
///
/// # Safety
/// `out_first` and `out_second` must be distinct, non-null, aligned, writable pointers to a `u64`.
unsafe fn store_two_outputs(
    first: Tensor,
    second: Tensor,
    out_first: *mut u64,
    name_first: &str,
    out_second: *mut u64,
    name_second: &str,
) -> FireResult<()> {
    validate_req_out_ptr(out_first, name_first)?;
    validate_req_out_ptr(out_second, name_second)?;
    check_distinct_u64_ptrs(out_first, name_first, out_second, name_second)?;

    let h1 = insert_tensor(first)?;
    let h2 = match insert_tensor(second) {
        Ok(h) => h,
        Err(err) => {
            let _ = remove_tensor(h1);
            return Err(err);
        }
    };

    // SAFETY: `out_first` and `out_second` were validated non-null, aligned, non-wrapping,
    // and 8-byte disjoint above; caller guarantees both are writable for one `u64`.
    unsafe {
        write_out_scalar(out_first, h1);
        write_out_scalar(out_second, h2);
    }
    Ok(())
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

// ---------------------------------------------------------------------------
// 1. Inverse Hyperbolics (Real & Complex)
// ---------------------------------------------------------------------------

/// Elementwise inverse hyperbolic cosine `acosh(t)` for real floating-point and complex dtypes.
#[no_mangle]
pub extern "C" fn fire_tensor_acosh(t: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(t)?.acosh()?))
}

/// Elementwise inverse hyperbolic sine `asinh(t)` for real floating-point and complex dtypes.
#[no_mangle]
pub extern "C" fn fire_tensor_asinh(t: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(t)?.asinh()?))
}

/// Elementwise inverse hyperbolic tangent `atanh(t)` for real floating-point and complex dtypes.
#[no_mangle]
pub extern "C" fn fire_tensor_atanh(t: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(t)?.atanh()?))
}

// ---------------------------------------------------------------------------
// 2. Reductions & Array Helpers
// ---------------------------------------------------------------------------

/// Numerically stable `log(sum(exp(t), dims))` (`ndims == 0` reduces all axes).
///
/// # Safety
/// `dims` must be valid for reads of `ndims` `i64` elements when `ndims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_logsumexp(
    t: u64,
    dims: *const i64,
    ndims: usize,
    keepdim: c_int,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `dims` is readable for `ndims` elements; `read_slice` validates null/alignment/overflow.
        let raw_dims = unsafe { read_slice(dims, ndims, "dims")? };
        let axes = decode_dims_i64(raw_dims, "dims")?;
        insert_tensor(get_tensor(t)?.logsumexp(&axes, keepdim != 0)?)
    })
}

/// NaN-propagating maximum over `dims` (`ndims == 0` reduces all axes) with even tie-splitting backward.
///
/// # Safety
/// `dims` must be valid for reads of `ndims` `i64` elements when `ndims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_amax(
    t: u64,
    dims: *const i64,
    ndims: usize,
    keepdim: c_int,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `dims` is readable for `ndims` elements; `read_slice` validates null/alignment/overflow.
        let raw_dims = unsafe { read_slice(dims, ndims, "dims")? };
        let axes = decode_dims_i64(raw_dims, "dims")?;
        insert_tensor(get_tensor(t)?.amax(&axes, keepdim != 0)?)
    })
}

/// NaN-propagating minimum over `dims` (`ndims == 0` reduces all axes) with even tie-splitting backward.
///
/// # Safety
/// `dims` must be valid for reads of `ndims` `i64` elements when `ndims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_amin(
    t: u64,
    dims: *const i64,
    ndims: usize,
    keepdim: c_int,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `dims` is readable for `ndims` elements; `read_slice` validates null/alignment/overflow.
        let raw_dims = unsafe { read_slice(dims, ndims, "dims")? };
        let axes = decode_dims_i64(raw_dims, "dims")?;
        insert_tensor(get_tensor(t)?.amin(&axes, keepdim != 0)?)
    })
}

/// Computes `(min, max)` simultaneously along optional `dim` (`has_dim == 0` reduces all axes),
/// writing the output handles into `*out_min` and `*out_max`. Returns `0` on success or `-1` on error.
///
/// # Safety
/// `out_min` and `out_max` must be distinct, non-null, aligned, writable pointers to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_aminmax(
    t: u64,
    has_dim: c_int,
    dim: i64,
    keepdim: c_int,
    out_min: *mut u64,
    out_max: *mut u64,
) -> c_int {
    catch_status(|| {
        validate_req_out_ptr(out_min, "out_min")?;
        validate_req_out_ptr(out_max, "out_max")?;
        check_distinct_u64_ptrs(out_min, "out_min", out_max, "out_max")?;
        let dim_opt = if has_dim != 0 {
            Some(i64_to_isize(dim, "dim")?)
        } else {
            None
        };
        let (min_t, max_t) = get_tensor(t)?.aminmax(dim_opt, keepdim != 0)?;
        // SAFETY: Caller guarantees `out_min` and `out_max` are distinct writable `u64` pointers; validated above.
        unsafe { store_two_outputs(min_t, max_t, out_min, "out_min", out_max, "out_max") }
    })
}

/// Computes the product of all elements of `t`, returning a 0-D scalar tensor handle.
#[no_mangle]
pub extern "C" fn fire_tensor_prod_all(t: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(t)?.prod_all()?))
}

/// Computes the product of elements along `dim` with zero-safe prefix-suffix backward.
#[no_mangle]
pub extern "C" fn fire_tensor_prod_dim(t: u64, dim: i64, keepdim: c_int) -> u64 {
    catch_handle(|| {
        let d = i64_to_isize(dim, "dim")?;
        insert_tensor(get_tensor(t)?.prod(d, keepdim != 0)?)
    })
}

/// Counts nonzero elements globally (`has_dim == 0`) or along `dim`, returning an `I64` tensor handle.
#[no_mangle]
pub extern "C" fn fire_tensor_count_nonzero(t: u64, has_dim: c_int, dim: i64) -> u64 {
    catch_handle(|| {
        let dim_opt = if has_dim != 0 {
            Some(i64_to_isize(dim, "dim")?)
        } else {
            None
        };
        insert_tensor(get_tensor(t)?.count_nonzero(dim_opt)?)
    })
}

/// Returns a 2-D `I64` tensor `[K, rank]` of row-major nonzero element coordinates (`torch.argwhere`).
#[no_mangle]
pub extern "C" fn fire_tensor_argwhere(t: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(t)?.argwhere()?))
}

/// Reverses elements left-to-right along axis `1` (`rank >= 2`, `torch.fliplr`).
#[no_mangle]
pub extern "C" fn fire_tensor_fliplr(t: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(t)?.fliplr()?))
}

/// Reverses elements up-to-down along axis `0` (`rank >= 1`, `torch.flipud`).
#[no_mangle]
pub extern "C" fn fire_tensor_flipud(t: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(t)?.flipud()?))
}

/// Broadcasts `t` to `shape[0..ndim]` as a zero-copy view (`torch.broadcast_to`).
///
/// # Safety
/// `shape` must be valid for reads of `ndim` `usize` elements when `ndim > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_broadcast_to(t: u64, shape: *const usize, ndim: usize) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `shape` is readable for `ndim` elements; `read_slice` validates null/alignment/overflow.
        let dims = unsafe { read_slice(shape, ndim, "shape")? };
        insert_tensor(get_tensor(t)?.broadcast_to(dims)?)
    })
}

// ---------------------------------------------------------------------------
// 3. Algebra, Fused Arithmetic, Cross, Combinations, Gradient, Histogramdd & Linalg
// ---------------------------------------------------------------------------

/// Computes broadcasted `input + value * (t1 * t2)` (`torch.addcmul`).
#[no_mangle]
pub extern "C" fn fire_tensor_addcmul(input: u64, t1: u64, t2: u64, value: f64) -> u64 {
    catch_handle(|| {
        let tin = get_tensor(input)?;
        let a = get_tensor(t1)?;
        let b = get_tensor(t2)?;
        insert_tensor(tin.addcmul(&a, &b, value)?)
    })
}

/// Computes broadcasted `input + value * (t1 / t2)` (`torch.addcdiv`).
#[no_mangle]
pub extern "C" fn fire_tensor_addcdiv(input: u64, t1: u64, t2: u64, value: f64) -> u64 {
    catch_handle(|| {
        let tin = get_tensor(input)?;
        let a = get_tensor(t1)?;
        let b = get_tensor(t2)?;
        insert_tensor(tin.addcdiv(&a, &b, value)?)
    })
}

/// Computes `beta * input + alpha * (mat @ vec)` (`torch.addmv`).
#[no_mangle]
pub extern "C" fn fire_tensor_addmv(input: u64, mat: u64, vec: u64, beta: f64, alpha: f64) -> u64 {
    catch_handle(|| {
        let tin = get_tensor(input)?;
        let tm = get_tensor(mat)?;
        let tv = get_tensor(vec)?;
        insert_tensor(tin.addmv(&tm, &tv, beta, alpha)?)
    })
}

/// Computes `beta * input + alpha * sum_b (b1[b] @ b2[b])` (`torch.addbmm`).
#[no_mangle]
pub extern "C" fn fire_tensor_addbmm(input: u64, b1: u64, b2: u64, beta: f64, alpha: f64) -> u64 {
    catch_handle(|| {
        let tin = get_tensor(input)?;
        let tb1 = get_tensor(b1)?;
        let tb2 = get_tensor(b2)?;
        insert_tensor(tin.addbmm(&tb1, &tb2, beta, alpha)?)
    })
}

/// Computes the 3-element vector cross product `a x b` along optional `dim` (`has_dim == 0`
/// selects the first axis of size 3; `torch.linalg.cross`).
#[no_mangle]
pub extern "C" fn fire_tensor_linalg_cross(a: u64, b: u64, has_dim: c_int, dim: i64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        let dim_opt = if has_dim != 0 {
            Some(i64_to_isize(dim, "dim")?)
        } else {
            None
        };
        insert_tensor(ta.linalg_cross(&tb, dim_opt)?)
    })
}

/// Generates all length-`r` lexicographic combinations of 1-D tensor `t` (`torch.combinations`).
#[no_mangle]
pub extern "C" fn fire_tensor_combinations(t: u64, r: usize, with_replacement: c_int) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(t)?.combinations(r, with_replacement != 0)?))
}

/// Estimates numerical partial derivatives of `t` along `dims` (`n_dims == 0` => all dimensions)
/// with uniform `spacing` (`n_spacing == 0` => `1.0`) and `edge_order` in `{1, 2}` (`torch.gradient`).
///
/// Writes resulting tensor handles into `out_handles[0..count]` and the output count into
/// `*out_count`. Returns `0` on success or `-1` on error without leaking partial handles.
///
/// # Safety
/// - `spacing` must be valid for reads of `n_spacing` `f64` elements when `n_spacing > 0`.
/// - `dims` must be valid for reads of `n_dims` `i64` elements when `n_dims > 0`.
/// - `out_handles` must be valid for writes of `max_out` `u64` elements when `max_out > 0`.
/// - `out_count` must be non-null, aligned, writable for one `usize`, and non-overlapping with `out_handles`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_tensor_gradient(
    t: u64,
    spacing: *const f64,
    n_spacing: usize,
    dims: *const i64,
    n_dims: usize,
    edge_order: usize,
    out_handles: *mut u64,
    max_out: usize,
    out_count: *mut usize,
) -> c_int {
    catch_status(|| {
        validate_req_out_ptr(out_count, "out_count")?;
        let max_out_bytes = validate_out_buf(out_handles, max_out, "out_handles")?;
        check_disjoint_ranges(
            out_handles as usize,
            max_out_bytes,
            "out_handles",
            out_count as usize,
            std::mem::size_of::<usize>(),
            "out_count",
        )?;

        let grads = {
            let spacing_opt = if n_spacing > 0 {
                // SAFETY: Caller guarantees `spacing` is readable for `n_spacing` elements; `read_slice` validates pointer.
                Some(unsafe { read_slice(spacing, n_spacing, "spacing")? })
            } else {
                None
            };
            let dims_vec = if n_dims > 0 {
                // SAFETY: Caller guarantees `dims` is readable for `n_dims` elements; `read_slice` validates pointer.
                let raw_dims = unsafe { read_slice(dims, n_dims, "dims")? };
                Some(decode_dims_i64(raw_dims, "dims")?)
            } else {
                None
            };
            get_tensor(t)?.gradient(spacing_opt, dims_vec.as_deref(), edge_order)?
        };
        let count = grads.len();
        if count > max_out {
            return Err(FireError::InvalidArgument(format!(
                "fire_tensor_gradient: out_handles capacity ({max_out}) is smaller than gradient count ({count})"
            )));
        }

        let inserted = insert_vec_atomic(grads)?;
        // SAFETY: `out_handles[..count]` (`count <= max_out`) and `out_count` were validated
        // non-null, aligned, non-wrapping, and disjoint above; input borrows have ended,
        // `inserted` is a freshly allocated `Vec`, and caller guarantees writability.
        unsafe {
            write_out_slice(out_handles, &inserted);
            write_out_scalar(out_count, count);
        }
        Ok(())
    })
}

/// Computes a multidimensional histogram `(hist, bin_edges)` over coordinates `t [..., D]`
/// (`torch.histogramdd`), writing `hist` to `*out_hist` and `D` edge tensor handles into
/// `out_edges[0..D]`. Returns `0` on success or `-1` on error without leaking partial handles.
///
/// # Safety
/// - `bins` must be valid for reads of `n_bins` `usize` elements when `n_bins > 0`.
/// - When `has_range != 0`, `range_lo` and `range_hi` must each be valid for reads of `n_bins` `f64` elements.
/// - `out_hist` must be non-null, aligned, and writable for one `u64`.
/// - `out_edges` must be valid for writes of `max_edges` `u64` elements when `max_edges > 0`, and
///   must not overlap `out_hist`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_tensor_histogramdd(
    t: u64,
    bins: *const usize,
    n_bins: usize,
    range_lo: *const f64,
    range_hi: *const f64,
    has_range: c_int,
    density: c_int,
    out_hist: *mut u64,
    out_edges: *mut u64,
    max_edges: usize,
) -> c_int {
    catch_status(|| {
        validate_req_out_ptr(out_hist, "out_hist")?;
        let max_edges_bytes = validate_out_buf(out_edges, max_edges, "out_edges")?;
        check_disjoint_ranges(
            out_hist as usize,
            std::mem::size_of::<u64>(),
            "out_hist",
            out_edges as usize,
            max_edges_bytes,
            "out_edges",
        )?;

        let (hist, edges) = {
            // SAFETY: Caller guarantees `bins` is readable for `n_bins` elements; `read_slice` validates pointer.
            let bins_slice = unsafe { read_slice(bins, n_bins, "bins")? };
            let ranges_vec = if has_range != 0 {
                // SAFETY: Caller guarantees `range_lo` is readable for `n_bins` elements when `has_range != 0`.
                let lo = unsafe { read_slice(range_lo, n_bins, "range_lo")? };
                // SAFETY: Caller guarantees `range_hi` is readable for `n_bins` elements when `has_range != 0`.
                let hi = unsafe { read_slice(range_hi, n_bins, "range_hi")? };
                Some(
                    lo.iter()
                        .copied()
                        .zip(hi.iter().copied())
                        .collect::<Vec<(f64, f64)>>(),
                )
            } else {
                None
            };
            get_tensor(t)?.histogramdd(bins_slice, ranges_vec.as_deref(), density != 0)?
        };
        let n_edges = edges.len();
        if n_edges > max_edges {
            return Err(FireError::InvalidArgument(format!(
                "fire_tensor_histogramdd: out_edges capacity ({max_edges}) is smaller than edge count ({n_edges})"
            )));
        }

        let hist_h = insert_tensor(hist)?;
        let edge_hs = match insert_vec_atomic(edges) {
            Ok(v) => v,
            Err(err) => {
                let _ = remove_tensor(hist_h);
                return Err(err);
            }
        };

        // SAFETY: `out_hist` and `out_edges[..n_edges]` (`n_edges <= max_edges`) were validated
        // non-null, aligned, non-wrapping, and disjoint above; input borrows have ended,
        // `edge_hs` is a freshly allocated `Vec`, and caller guarantees writability.
        unsafe {
            write_out_scalar(out_hist, hist_h);
            write_out_slice(out_edges, &edge_hs);
        }
        Ok(())
    })
}

/// Computes the inverse of an SPD/HPD matrix from its Cholesky factor `t` (`torch.cholesky_inverse`).
#[no_mangle]
pub extern "C" fn fire_tensor_cholesky_inverse(t: u64, upper: c_int) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(t)?.cholesky_inverse(upper != 0)?))
}

/// Unpacks compact partial-pivoting LU factors `(lu_data, lu_pivots)` into `(P, L, U)`
/// (`torch.lu_unpack`), writing requested handles (or `0` for non-unpacked non-null outputs) into
/// `*out_p`, `*out_l`, and `*out_u`. Returns `0` on success or `-1` on error.
///
/// # Safety
/// - `out_p` must be non-null and writable for one `u64` when `unpack_pivots != 0` (or null/writable when `0`).
/// - `out_l` and `out_u` must each be non-null and writable for one `u64` when `unpack_data != 0`
///   (or null/writable when `0`).
/// - All non-null pointers among `(out_p, out_l, out_u)` must be pairwise distinct.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_lu_unpack(
    lu_data: u64,
    lu_pivots: u64,
    unpack_data: c_int,
    unpack_pivots: c_int,
    out_p: *mut u64,
    out_l: *mut u64,
    out_u: *mut u64,
) -> c_int {
    catch_status(|| {
        let do_data = unpack_data != 0;
        let do_pivots = unpack_pivots != 0;

        if do_pivots {
            validate_req_out_ptr(out_p, "out_p")?;
        } else {
            validate_opt_out_ptr(out_p, "out_p")?;
        }
        if do_data {
            validate_req_out_ptr(out_l, "out_l")?;
            validate_req_out_ptr(out_u, "out_u")?;
        } else {
            validate_opt_out_ptr(out_l, "out_l")?;
            validate_opt_out_ptr(out_u, "out_u")?;
        }
        check_distinct_u64_ptrs(out_p, "out_p", out_l, "out_l")?;
        check_distinct_u64_ptrs(out_p, "out_p", out_u, "out_u")?;
        check_distinct_u64_ptrs(out_l, "out_l", out_u, "out_u")?;

        let t_data = get_tensor(lu_data)?;
        let t_piv = get_tensor(lu_pivots)?;
        let (p_opt, l_opt, u_opt) = Tensor::lu_unpack(&t_data, &t_piv, do_data, do_pivots)?;

        let p_h = match p_opt {
            Some(p) => Some(insert_tensor(p)?),
            None => None,
        };
        let l_h = match l_opt {
            Some(l) => match insert_tensor(l) {
                Ok(h) => Some(h),
                Err(err) => {
                    if let Some(prev) = p_h {
                        let _ = remove_tensor(prev);
                    }
                    return Err(err);
                }
            },
            None => None,
        };
        let u_h = match u_opt {
            Some(u) => match insert_tensor(u) {
                Ok(h) => Some(h),
                Err(err) => {
                    if let Some(prev) = p_h {
                        let _ = remove_tensor(prev);
                    }
                    if let Some(prev) = l_h {
                        let _ = remove_tensor(prev);
                    }
                    return Err(err);
                }
            },
            None => None,
        };

        // SAFETY: All non-null pointers among `(out_p, out_l, out_u)` were validated aligned,
        // non-wrapping, and pairwise 8-byte disjoint above; caller guarantees writability.
        unsafe {
            if !out_p.is_null() {
                write_out_scalar(out_p, p_h.unwrap_or(0));
            }
            if !out_l.is_null() {
                write_out_scalar(out_l, l_h.unwrap_or(0));
            }
            if !out_u.is_null() {
                write_out_scalar(out_u, u_h.unwrap_or(0));
            }
        }
        Ok(())
    })
}

/// Computes the right polar decomposition `a = U @ P` (`M >= N`, `torch.linalg.polar`), writing
/// handles to `*out_u` and `*out_p`. Returns `0` on success or `-1` on error.
///
/// # Safety
/// `out_u` and `out_p` must be distinct, non-null, aligned, writable pointers to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_linalg_polar(
    a: u64,
    out_u: *mut u64,
    out_p: *mut u64,
) -> c_int {
    catch_status(|| {
        validate_req_out_ptr(out_u, "out_u")?;
        validate_req_out_ptr(out_p, "out_p")?;
        check_distinct_u64_ptrs(out_u, "out_u", out_p, "out_p")?;
        let (u_t, p_t) = get_tensor(a)?.linalg_polar()?;
        // SAFETY: Caller guarantees `out_u` and `out_p` are distinct writable `u64` pointers; validated above.
        unsafe { store_two_outputs(u_t, p_t, out_u, "out_u", out_p, "out_p") }
    })
}

// ---------------------------------------------------------------------------
// 4. In-Place Ops, `index_put`, Stochastic Fills & Leaf / `grad_fn` Queries
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// 5. Autograd Mode Toggles
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::mem::MaybeUninit;
    use std::ptr;

    use fire_tensor::{inference_mode, no_grad};
    use fire_types::{DType, Device};

    use crate::tensor_api::{fire_is_grad_enabled, fire_set_grad_enabled};

    use super::*;

    fn make_f64(data: &[f64], shape: &[usize]) -> FireResult<u64> {
        insert_tensor(Tensor::from_f64(data, shape, Device::Cpu)?)
    }

    #[test]
    fn surface_inv_hyp_reductions_algebra_and_multi_out() -> FireResult<()> {
        // Inverse hyperbolics
        let x_acosh = make_f64(&[1.0, 2.0], &[2])?;
        let y_acosh = fire_tensor_acosh(x_acosh);
        assert_ne!(y_acosh, 0);
        assert!((get_tensor(y_acosh)?.to_f64_vec()?[0]).abs() < 1e-12);

        let x_asinh = make_f64(&[0.0, 1.0], &[2])?;
        let y_asinh = fire_tensor_asinh(x_asinh);
        assert_ne!(y_asinh, 0);

        let x_atanh = make_f64(&[0.0, 0.5], &[2])?;
        let y_atanh = fire_tensor_atanh(x_atanh);
        assert_ne!(y_atanh, 0);

        // Reductions & array helpers
        let mat = make_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
        let dims = [1i64];
        // SAFETY: `dims` is a valid 1-element `i64` stack array.
        let lse = unsafe { fire_tensor_logsumexp(mat, dims.as_ptr(), 1, 0) };
        // SAFETY: `dims` is a valid 1-element `i64` stack array.
        let mx = unsafe { fire_tensor_amax(mat, dims.as_ptr(), 1, 0) };
        // SAFETY: `dims` is a valid 1-element `i64` stack array.
        let mn = unsafe { fire_tensor_amin(mat, dims.as_ptr(), 1, 0) };
        assert_ne!(lse, 0);
        assert_eq!(get_tensor(mx)?.to_f64_vec()?, vec![3.0, 6.0]);
        assert_eq!(get_tensor(mn)?.to_f64_vec()?, vec![1.0, 4.0]);

        let mut out_min = 0u64;
        let mut out_max = 0u64;
        assert_eq!(
            // SAFETY: `out_min` and `out_max` are distinct writable `u64` stack locals.
            unsafe { fire_tensor_aminmax(mat, 1, 1, 0, &mut out_min, &mut out_max) },
            0
        );
        assert_eq!(get_tensor(out_min)?.to_f64_vec()?, vec![1.0, 4.0]);
        assert_eq!(get_tensor(out_max)?.to_f64_vec()?, vec![3.0, 6.0]);
        // Aliasing & null rejected without mutating
        let alias_ptr: *mut u64 = &mut out_min;
        assert_eq!(
            // SAFETY: Testing runtime rejection of aliased output pointers before any write occurs.
            unsafe { fire_tensor_aminmax(mat, 0, 0, 0, alias_ptr, alias_ptr) },
            -1
        );
        assert_eq!(
            // SAFETY: Testing runtime rejection of a null output pointer before any write occurs.
            unsafe { fire_tensor_aminmax(mat, 0, 0, 0, ptr::null_mut(), &mut out_max) },
            -1
        );

        let p_all = fire_tensor_prod_all(mat);
        let p_dim = fire_tensor_prod_dim(mat, 1, 0);
        let cnz = fire_tensor_count_nonzero(mat, 0, 0);
        let aw = fire_tensor_argwhere(mat);
        let flr = fire_tensor_fliplr(mat);
        let fud = fire_tensor_flipud(mat);
        assert_eq!(get_tensor(p_all)?.to_f64_vec()?, vec![720.0]);
        assert_eq!(get_tensor(p_dim)?.to_f64_vec()?, vec![6.0, 120.0]);
        assert_eq!(get_tensor(cnz)?.to_i64_vec()?, vec![6]);
        assert_eq!(get_tensor(aw)?.dims(), &[6, 2]);
        assert_eq!(
            get_tensor(flr)?.to_f64_vec()?,
            vec![3.0, 2.0, 1.0, 6.0, 5.0, 4.0]
        );
        assert_eq!(
            get_tensor(fud)?.to_f64_vec()?,
            vec![4.0, 5.0, 6.0, 1.0, 2.0, 3.0]
        );

        let v1 = make_f64(&[1.0, 2.0, 3.0], &[1, 3])?;
        let bshape = [2usize, 3];
        // SAFETY: `bshape` is a valid 2-element `usize` stack array.
        let bcast = unsafe { fire_tensor_broadcast_to(v1, bshape.as_ptr(), 2) };
        assert_eq!(get_tensor(bcast)?.dims(), &[2, 3]);

        // Algebra, cross, combinations, gradient, histogramdd, linalg
        let acm = fire_tensor_addcmul(mat, mat, mat, 0.5);
        let acd = fire_tensor_addcdiv(mat, mat, mat, 2.0);
        assert_ne!(acm, 0);
        assert_ne!(acd, 0);

        let bias_v = make_f64(&[1.0, 2.0], &[2])?;
        let vec3 = make_f64(&[1.0, 0.0, -1.0], &[3])?;
        let amv = fire_tensor_addmv(bias_v, mat, vec3, 1.0, 1.0);
        assert_ne!(amv, 0);

        let b1 = make_f64(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2])?;
        let b2 = make_f64(&[1.0, 0.0, 0.0, 1.0], &[1, 2, 2])?;
        let bias_m = make_f64(&[0.0; 4], &[2, 2])?;
        let abmm = fire_tensor_addbmm(bias_m, b1, b2, 0.0, 1.0);
        assert_eq!(get_tensor(abmm)?.to_f64_vec()?, vec![1.0, 2.0, 3.0, 4.0]);

        let ca = make_f64(&[1.0, 0.0, 0.0], &[3])?;
        let cb = make_f64(&[0.0, 1.0, 0.0], &[3])?;
        let cr = fire_tensor_linalg_cross(ca, cb, 0, 0);
        assert_eq!(get_tensor(cr)?.to_f64_vec()?, vec![0.0, 0.0, 1.0]);

        let comb = fire_tensor_combinations(ca, 2, 0);
        assert_eq!(get_tensor(comb)?.dims(), &[3, 2]);

        let mut grad_out = [0u64; 2];
        let mut grad_cnt = 0usize;
        assert_eq!(
            // SAFETY: `grad_out` is writable for 2 `u64`s, `grad_cnt` is a distinct writable `usize`,
            // and null `spacing`/`dims` are paired with zero lengths.
            unsafe {
                fire_tensor_gradient(
                    mat,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    1,
                    grad_out.as_mut_ptr(),
                    2,
                    &mut grad_cnt,
                )
            },
            0
        );
        assert_eq!(grad_cnt, 2);
        assert_ne!(grad_out[0], 0);
        assert_ne!(grad_out[1], 0);
        // Capacity too small rejected
        assert_eq!(
            // SAFETY: `grad_out` is writable for >= 1 `u64`, `grad_cnt` is distinct, and small capacity returns `-1`.
            unsafe {
                fire_tensor_gradient(
                    mat,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    1,
                    grad_out.as_mut_ptr(),
                    1,
                    &mut grad_cnt,
                )
            },
            -1
        );

        let pts = make_f64(&[0.1, 0.2, 0.8, 0.9], &[2, 2])?;
        let bins = [2usize, 2];
        let lo = [0.0f64, 0.0];
        let hi = [1.0f64, 1.0];
        let mut h_out = 0u64;
        let mut e_out = [0u64; 2];
        assert_eq!(
            // SAFETY: `bins`/`lo`/`hi` are valid 2-element arrays, and `h_out`/`e_out` are disjoint writable outputs.
            unsafe {
                fire_tensor_histogramdd(
                    pts,
                    bins.as_ptr(),
                    2,
                    lo.as_ptr(),
                    hi.as_ptr(),
                    1,
                    0,
                    &mut h_out,
                    e_out.as_mut_ptr(),
                    2,
                )
            },
            0
        );
        assert_eq!(get_tensor(h_out)?.dims(), &[2, 2]);
        assert_eq!(get_tensor(e_out[0])?.dims(), &[3]);

        let chol_l = make_f64(&[2.0, 0.0, 0.0, 2.0], &[2, 2])?;
        let cinv = fire_tensor_cholesky_inverse(chol_l, 0);
        assert_eq!(get_tensor(cinv)?.to_f64_vec()?, vec![0.25, 0.0, 0.0, 0.25]);

        let (lu_data_t, lu_piv_t) = get_tensor(chol_l)?.lu_factor()?;
        let lu_data = insert_tensor(lu_data_t)?;
        let lu_piv = insert_tensor(lu_piv_t)?;
        let (mut p_h, mut l_h, mut u_h) = (0u64, 0u64, 0u64);
        assert_eq!(
            // SAFETY: `p_h`, `l_h`, and `u_h` are pairwise distinct writable `u64` stack locals.
            unsafe { fire_tensor_lu_unpack(lu_data, lu_piv, 1, 1, &mut p_h, &mut l_h, &mut u_h) },
            0
        );
        assert_ne!(p_h, 0);
        assert_ne!(l_h, 0);
        assert_ne!(u_h, 0);

        let (mut pol_u, mut pol_p) = (0u64, 0u64);
        assert_eq!(
            // SAFETY: `pol_u` and `pol_p` are distinct writable `u64` stack locals.
            unsafe { fire_tensor_linalg_polar(chol_l, &mut pol_u, &mut pol_p) },
            0
        );
        assert_ne!(pol_u, 0);
        assert_ne!(pol_p, 0);

        for h in [
            x_acosh,
            y_acosh,
            x_asinh,
            y_asinh,
            x_atanh,
            y_atanh,
            mat,
            lse,
            mx,
            mn,
            out_min,
            out_max,
            p_all,
            p_dim,
            cnz,
            aw,
            flr,
            fud,
            v1,
            bcast,
            acm,
            acd,
            bias_v,
            vec3,
            amv,
            b1,
            b2,
            bias_m,
            abmm,
            ca,
            cb,
            cr,
            comb,
            grad_out[0],
            grad_out[1],
            pts,
            h_out,
            e_out[0],
            e_out[1],
            chol_l,
            cinv,
            lu_data,
            lu_piv,
            p_h,
            l_h,
            u_h,
            pol_u,
            pol_p,
        ] {
            let _ = remove_tensor(h);
        }
        Ok(())
    }

    #[test]
    fn surface_inplace_leaf_queries_and_autograd_modes() -> FireResult<()> {
        let x = make_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
        let y = make_f64(&[0.5, 0.5, 0.5, 0.5], &[2, 2])?;
        assert_eq!(fire_tensor_add_inplace(x, y, 2.0), 0);
        assert_eq!(fire_tensor_add_scalar_inplace(x, 1.0), 0);
        assert_eq!(fire_tensor_sub_inplace(x, y, 2.0), 0);
        assert_eq!(fire_tensor_sub_scalar_inplace(x, 1.0), 0);
        assert_eq!(fire_tensor_mul_inplace(x, y), 0);
        assert_eq!(fire_tensor_mul_scalar_inplace(x, 2.0), 0);
        assert_eq!(fire_tensor_div_inplace(x, y), 0);
        assert_eq!(fire_tensor_div_scalar_inplace(x, 2.0), 0);
        assert_eq!(fire_tensor_pow_scalar_inplace(x, 2.0), 0);
        let half = make_f64(&[0.5; 4], &[2, 2])?;
        assert_eq!(fire_tensor_pow_inplace(x, half), 0);
        assert_eq!(fire_tensor_clamp_inplace(x, 1, 1.5, 1, 3.5), 0);
        assert_eq!(fire_tensor_addcmul_inplace(x, y, y, 1.0), 0);
        assert_eq!(fire_tensor_addcdiv_inplace(x, y, y, 1.0), 0);
        assert_eq!(fire_tensor_fill_diagonal_inplace(x, 9.0, 0), 0);

        // Unary in-place dispatch spot check + invalid opcode rejection
        let u = make_f64(&[0.25, 0.5], &[2])?;
        assert_eq!(fire_tensor_unary_inplace(u, 0), 0);
        assert_eq!(fire_tensor_unary_inplace(u, 30), 0);
        assert_eq!(fire_tensor_unary_inplace(u, 31), 0);
        assert_eq!(fire_tensor_unary_inplace(u, 32), -1);

        // index_put / index_put_
        let idx = insert_tensor(Tensor::from_i32(&[0, 1], &[2], Device::Cpu)?)?;
        let vals = make_f64(&[10.0, 20.0], &[2])?;
        let idxs = [idx, idx];
        // SAFETY: `idxs` is a valid 2-element array of live tensor handles.
        let ip_out = unsafe { fire_tensor_index_put(x, idxs.as_ptr(), 2, vals, 0) };
        assert_ne!(ip_out, 0);
        assert_eq!(
            // SAFETY: `idxs` is a valid 2-element array of live tensor handles.
            unsafe { fire_tensor_index_put_inplace(x, idxs.as_ptr(), 2, vals, 1) },
            0
        );

        // Stochastic fills (all 6 kinds + invalid kind)
        let sf = insert_tensor(Tensor::zeros(&[4], DType::F64, Device::Cpu)?)?;
        assert_eq!(fire_tensor_stochastic_inplace(sf, 0, 0.5, 0.0, 0, 42, 1), 0);
        assert_eq!(fire_tensor_stochastic_inplace(sf, 1, 2.0, 0.0, 0, 42, 1), 0);
        assert_eq!(fire_tensor_stochastic_inplace(sf, 2, 0.0, 1.0, 1, 42, 1), 0);
        assert_eq!(fire_tensor_stochastic_inplace(sf, 3, 0.0, 0.5, 1, 42, 1), 0);
        assert_eq!(fire_tensor_stochastic_inplace(sf, 4, 0.5, 0.0, 0, 42, 1), 0);
        assert_eq!(
            fire_tensor_stochastic_inplace(sf, 5, 0.0, 10.0, 1, 42, 1),
            0
        );
        assert_eq!(
            fire_tensor_stochastic_inplace(sf, 99, 0.0, 0.0, 0, 0, 0),
            -1
        );

        // Leaf / grad_fn queries (without mutating storage_version)
        let plain = make_f64(&[1.0, 2.0], &[2])?;
        assert_eq!(fire_tensor_has_grad_fn(plain), 0);
        assert_eq!(fire_tensor_is_leaf(plain), 1);

        let leaf_t = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let v0 = leaf_t.storage_version();
        let leaf_h = insert_tensor(leaf_t.clone())?;
        assert_eq!(fire_tensor_has_grad_fn(leaf_h), 0);
        assert_eq!(fire_tensor_is_leaf(leaf_h), 1);
        assert_eq!(leaf_t.storage_version(), v0);

        let leaf_view = insert_tensor(leaf_t.narrow(0, 0, 1)?)?;
        assert_eq!(fire_tensor_has_grad_fn(leaf_view), 1);
        assert_eq!(fire_tensor_is_leaf(leaf_view), 0);

        let two = Tensor::full_with_dtype(&[1], 2.0, DType::F64, Device::Cpu)?;
        let non_leaf_t = leaf_t.mul(&two)?;
        let nv0 = non_leaf_t.storage_version();
        let non_leaf_h = insert_tensor(non_leaf_t.clone())?;
        assert_eq!(fire_tensor_has_grad_fn(non_leaf_h), 1);
        assert_eq!(fire_tensor_is_leaf(non_leaf_h), 0);
        assert_eq!(non_leaf_t.storage_version(), nv0);

        // Queries remain exact under no_grad and inference_mode
        no_grad(|| {
            assert_eq!(fire_tensor_is_leaf(leaf_h), 1);
            assert_eq!(fire_tensor_has_grad_fn(non_leaf_h), 1);
        });
        inference_mode(|| {
            assert_eq!(fire_tensor_is_leaf(leaf_h), 1);
            assert_eq!(fire_tensor_has_grad_fn(non_leaf_h), 1);
        });
        assert_eq!(fire_tensor_has_grad_fn(0), -1);
        assert_eq!(fire_tensor_is_leaf(0), -1);

        // Autograd mode toggles
        assert_eq!(fire_autograd_set_detect_anomaly(1, 0), 0);
        assert_eq!(fire_autograd_is_anomaly_enabled(), 1);
        assert_eq!(fire_autograd_is_anomaly_check_nan_enabled(), 0);
        assert_eq!(fire_autograd_set_detect_anomaly(0, 1), 0);
        assert_eq!(fire_autograd_is_anomaly_enabled(), 0);
        assert_eq!(fire_autograd_is_anomaly_check_nan_enabled(), 1);

        let prev = fire_autograd_set_grad_enabled(0);
        assert_eq!(prev, 1);
        assert_eq!(fire_autograd_set_grad_enabled(1), 0);
        assert_eq!(fire_autograd_set_grad_enabled(prev), 1);

        for h in [
            x, y, half, u, idx, vals, ip_out, sf, plain, leaf_h, leaf_view, non_leaf_h,
        ] {
            let _ = remove_tensor(h);
        }
        Ok(())
    }

    #[test]
    fn interleaved_grad_enabled_ffi_is_consistent() {
        let initial = fire_is_grad_enabled();
        assert_eq!(initial, 1);

        assert_eq!(fire_set_grad_enabled(0), 0);
        assert_eq!(fire_is_grad_enabled(), 0);

        assert_eq!(fire_autograd_set_grad_enabled(1), 0);
        assert_eq!(fire_is_grad_enabled(), 1);

        assert_eq!(fire_set_grad_enabled(0), 0);
        assert_eq!(fire_is_grad_enabled(), 0);

        assert_eq!(fire_set_grad_enabled(1), 0);
        assert_eq!(fire_is_grad_enabled(), 1);

        assert_eq!(fire_autograd_set_grad_enabled(0), 1);
        assert_eq!(fire_is_grad_enabled(), 0);

        assert_eq!(fire_set_grad_enabled(initial), 0);
        assert_eq!(fire_is_grad_enabled(), initial);
    }

    #[test]
    fn uninit_and_overlapping_out_buffers_handled_safely() -> FireResult<()> {
        let mat = make_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;

        // Uninitialized output slots for aminmax
        let mut uninit_min = MaybeUninit::<u64>::uninit();
        let mut uninit_max = MaybeUninit::<u64>::uninit();
        assert_eq!(
            // SAFETY: Both `MaybeUninit<u64>` pointers are distinct, aligned, and writable for one `u64`.
            unsafe {
                fire_tensor_aminmax(
                    mat,
                    0,
                    0,
                    0,
                    uninit_min.as_mut_ptr(),
                    uninit_max.as_mut_ptr(),
                )
            },
            0
        );
        // SAFETY: `fire_tensor_aminmax` returned 0 after initializing both output slots.
        let (min_h, max_h) = unsafe { (uninit_min.assume_init(), uninit_max.assume_init()) };
        assert_ne!(min_h, 0);
        assert_ne!(max_h, 0);

        // Uninitialized output buffers for gradient + upfront overflow/overlap rejection
        let mut uninit_grads = [MaybeUninit::<u64>::uninit(); 2];
        let mut uninit_cnt = MaybeUninit::<usize>::uninit();
        assert_eq!(
            // SAFETY: `uninit_grads` (2 `u64`s) and `uninit_cnt` (1 `usize`) are disjoint writable stack slots.
            unsafe {
                fire_tensor_gradient(
                    mat,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    1,
                    uninit_grads.as_mut_ptr().cast::<u64>(),
                    2,
                    uninit_cnt.as_mut_ptr(),
                )
            },
            0
        );
        // SAFETY: `fire_tensor_gradient` returned 0 after initializing `uninit_cnt` and both handle slots.
        let (g_cnt, g0, g1) = unsafe {
            (
                uninit_cnt.assume_init(),
                uninit_grads[0].assume_init(),
                uninit_grads[1].assume_init(),
            )
        };
        assert_eq!(g_cnt, 2);
        assert_ne!(g0, 0);
        assert_ne!(g1, 0);

        // Reject overflowing max_out and overlapping out_handles/out_count upfront (even with handle 0)
        let mut buf_u64 = [0u64; 2];
        let mut cnt = 0usize;
        assert_eq!(
            // SAFETY: Testing upfront byte-length overflow rejection before any dereference.
            unsafe {
                fire_tensor_gradient(
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    1,
                    buf_u64.as_mut_ptr(),
                    usize::MAX,
                    &mut cnt,
                )
            },
            -1
        );
        let buf_ptr = buf_u64.as_mut_ptr();
        let overlap_cnt = buf_ptr.cast::<usize>();
        assert_eq!(
            // SAFETY: Testing upfront overlap rejection between `out_handles` and `out_count`.
            unsafe {
                fire_tensor_gradient(
                    mat,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    1,
                    buf_ptr,
                    2,
                    overlap_cnt,
                )
            },
            -1
        );

        // Verify 8-byte range disjointness check rejects partial 4-byte overlap
        let mut raw = [0u64; 2];
        let raw_ptr = raw.as_mut_ptr();
        // SAFETY: `raw` spans 16 bytes, so offsetting by 4 bytes stays within the same stack object.
        let partial_overlap = unsafe { raw_ptr.cast::<u8>().add(4) }.cast::<u64>();
        assert!(check_distinct_u64_ptrs(raw_ptr, "a", partial_overlap, "b").is_err());

        for h in [mat, min_h, max_h, g0, g1] {
            let _ = remove_tensor(h);
        }
        Ok(())
    }
}
