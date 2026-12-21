//! Inverse hyperbolics, reductions, array helpers, fused arithmetic, algebra, and linalg.

use std::os::raw::c_int;

use fire_tensor::Tensor;
use fire_types::{FireError, FireResult};

use super::check_distinct_u64_ptrs;
use crate::handles::{
    catch_handle, catch_status, get_tensor, insert_tensor, read_slice, remove_tensor,
};

#[inline]
fn i64_to_isize(v: i64, name: &str) -> FireResult<isize> {
    isize::try_from(v).map_err(|_| {
        FireError::InvalidArgument(format!("Dimension '{name}' ({v}) overflows isize"))
    })
}

fn decode_dims_i64(dims: &[i64], name: &str) -> FireResult<Vec<isize>> {
    dims.iter().map(|&d| i64_to_isize(d, name)).collect()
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
