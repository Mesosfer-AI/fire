//! Panic-guarded C-ABI bindings for Wave 10 complementary tensor, complex linalg, `eig`,
//! `masked`, and CUDA/ROCm queries.

use std::fmt::Write as _;
use std::os::raw::{c_char, c_int};

use fire_backend::cuda::cuda_full_kernel_catalog;
use fire_backend::rocm::{rocm_driver_version, rocm_full_kernel_catalog};
use fire_tensor::masked::{
    masked_amax, masked_amin, masked_argmax, masked_argmin, masked_cumprod, masked_cumsum,
    masked_log_softmax, masked_logsumexp, masked_mean, masked_norm, masked_normalize, masked_prod,
    masked_softmax, masked_softmin, masked_std, masked_sum, masked_var,
};
use fire_tensor::ops::comp_scan_bitwise::{
    bitwise_and, bitwise_and_scalar, bitwise_left_shift, bitwise_left_shift_scalar, bitwise_not,
    bitwise_or, bitwise_or_scalar, bitwise_right_shift, bitwise_right_shift_scalar, bitwise_xor,
    bitwise_xor_scalar, broadcast_tensors, column_stack, copysign, cummax, cummin,
    cumulative_trapezoid, diff, dstack, frexp, gcd, heaviside, hstack, hypot, lcm, ldexp,
    logcumsumexp, nextafter, rot90, tensor_split, trapezoid, vstack, TensorSplitSpec,
};
use fire_tensor::ops::comp_search_grid::{
    block_diag, bucketize, cartesian_prod, cdist, histc, histogram, isin, meshgrid, searchsorted,
    tensordot, vander, HistogramBins, MeshgridIndexing, TensordotDims,
};
use fire_tensor::ops::linalg_full::{eig, eigvals, inv_ex};
use fire_tensor::ops::scan_einsum::einsum_path;
use fire_tensor::Tensor;
use fire_types::{FireError, FireResult};

use crate::handles::{
    catch_cstring, catch_handle, catch_i32, catch_isize, catch_status, get_tensor, insert_tensor,
    read_cstr, read_slice, remove_tensor, validate_out_ptr, write_out_scalar, write_out_slice,
};

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

fn get_opt_tensor(id: u64) -> FireResult<Option<Tensor>> {
    if id == 0 {
        Ok(None)
    } else {
        Ok(Some(get_tensor(id)?))
    }
}

fn resolve_tensors(handles: &[u64]) -> FireResult<Vec<Tensor>> {
    handles.iter().map(|&h| get_tensor(h)).collect()
}

/// Inserts `(first, second)` atomically, writing `second`'s handle into `*out_second`
/// without forming `&mut [u64]` over potentially uninitialized memory, and returning `first`'s
/// handle. Rolls back `first` if inserting `second` fails.
///
/// # Safety
/// `out_second` must have been validated via `validate_out_ptr(out_second, 1, ...)` and be
/// writable for one `u64` (may point to uninitialized memory).
unsafe fn insert_pair_with_out(
    first: Tensor,
    second: Tensor,
    out_second: *mut u64,
) -> FireResult<u64> {
    let h_first = insert_tensor(first)?;
    match insert_tensor(second) {
        Ok(h_second) => {
            // SAFETY: Caller validated `out_second` is non-null, aligned, non-wrapping, and
            // writable for one `u64`.
            unsafe { write_out_scalar(out_second, h_second) };
            Ok(h_first)
        }
        Err(err) => {
            let _ = remove_tensor(h_first);
            Err(err)
        }
    }
}

/// Inserts a vector of tensors atomically into `out_ptr[0..tensors.len()]` without forming
/// `&mut [u64]` over potentially uninitialized memory, rolling back all inserted handles if any
/// insertion fails.
///
/// # Safety
/// `out_ptr` must have been validated via `validate_out_ptr(out_ptr, out_cap, ...)` and (when
/// `out_cap > 0`) be writable for `out_cap` `u64` elements (may point to uninitialized memory).
unsafe fn insert_vec_into(
    tensors: Vec<Tensor>,
    out_ptr: *mut u64,
    out_cap: usize,
    op: &str,
) -> FireResult<usize> {
    if tensors.len() > out_cap {
        return Err(FireError::InvalidArgument(format!(
            "{op}: output buffer length ({out_cap}) is smaller than result count ({})",
            tensors.len()
        )));
    }
    let mut inserted = Vec::with_capacity(tensors.len());
    for t in tensors {
        match insert_tensor(t) {
            Ok(h) => inserted.push(h),
            Err(err) => {
                for h in inserted {
                    let _ = remove_tensor(h);
                }
                return Err(err);
            }
        }
    }
    // SAFETY: Caller validated `out_ptr` is non-null, aligned, non-wrapping, and writable for
    // `out_cap >= inserted.len()` elements of `u64`; `inserted` is a fresh local Vec so it cannot
    // overlap `out_ptr`.
    unsafe { write_out_slice(out_ptr, &inserted) };
    Ok(inserted.len())
}

// ---------------------------------------------------------------------------
// Pairwise Distance, Contractions & Einsum Path
// ---------------------------------------------------------------------------

/// Computes batched pairwise `p`-norm distances between `x1` and `x2` (`torch.cdist`).
#[no_mangle]
pub extern "C" fn fire_tensor_cdist(x1: u64, x2: u64, p: f64) -> u64 {
    catch_handle(|| {
        let t1 = get_tensor(x1)?;
        let t2 = get_tensor(x2)?;
        insert_tensor(cdist(&t1, &t2, p)?)
    })
}

/// Computes generalized tensor contraction contracting the last `dims` axes of `a` with the
/// first `dims` axes of `b` (`torch.tensordot(a, b, dims=int)`).
#[no_mangle]
pub extern "C" fn fire_tensor_tensordot_int(a: u64, b: u64, dims: usize) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        insert_tensor(tensordot(&ta, &tb, TensordotDims::Count(dims))?)
    })
}

/// Computes generalized tensor contraction over explicit axis pairs `(dims_a, dims_b)`
/// (`torch.tensordot(a, b, dims=(dims_a, dims_b))`).
///
/// # Safety
/// `dims_a` must be valid for `len_a` reads and `dims_b` valid for `len_b` reads (when non-zero).
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_tensordot_axes(
    a: u64,
    b: u64,
    dims_a: *const isize,
    len_a: usize,
    dims_b: *const isize,
    len_b: usize,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `dims_a` is readable for `len_a` elements; `read_slice` checks null/alignment/overflow.
        let da = unsafe { read_slice(dims_a, len_a, "dims_a")? };
        // SAFETY: Caller guarantees `dims_b` is readable for `len_b` elements; `read_slice` checks null/alignment/overflow.
        let db = unsafe { read_slice(dims_b, len_b, "dims_b")? };
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        insert_tensor(tensordot(
            &ta,
            &tb,
            TensordotDims::Axes(da.to_vec(), db.to_vec()),
        )?)
    })
}

/// Plans a greedy pairwise contraction path for `einsum` without executing kernels, returning a
/// heap-allocated JSON string `{"pairs":[[i,j],...],"naive_flops":...,"optimized_flops":...,"largest_intermediate":...}`
/// (must be freed with `fire_string_free`).
///
/// # Safety
/// `eq_ptr` must be a valid NUL-terminated UTF-8 C string; `handles` must be readable for `len` `u64`s.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_einsum_path_json(
    eq_ptr: *const c_char,
    handles: *const u64,
    len: usize,
) -> *mut c_char {
    catch_cstring(|| {
        // SAFETY: Caller guarantees `eq_ptr` is NUL-terminated; `read_cstr` checks null and UTF-8.
        let eq = unsafe { read_cstr(eq_ptr, "eq_ptr")? };
        // SAFETY: Caller guarantees `handles` is readable for `len` elements; `read_slice` validates pointer.
        let hs = unsafe { read_slice(handles, len, "handles")? };
        let tensors = resolve_tensors(hs)?;
        let refs: Vec<&Tensor> = tensors.iter().collect();
        let path = einsum_path(eq, &refs)?;

        let mut json = String::with_capacity(96 + path.pairs.len() * 8);
        json.push_str("{\"pairs\":[");
        for (idx, &(i, j)) in path.pairs.iter().enumerate() {
            if idx > 0 {
                json.push(',');
            }
            let _ = write!(json, "[{i},{j}]");
        }
        let _ = write!(
            json,
            "],\"naive_flops\":{},\"optimized_flops\":{},\"largest_intermediate\":{}}}",
            path.naive_flops, path.optimized_flops, path.largest_intermediate
        );
        Ok(json)
    })
}

// ---------------------------------------------------------------------------
// Search, Histograms, Set Membership & Grid/Matrix Builders
// ---------------------------------------------------------------------------

/// Computes `searchsorted(boundaries, values, ...)` when `is_bucketize == 0` or
/// `bucketize(values, boundaries, ...)` (validating 1-D `boundaries`) when `is_bucketize != 0`.
#[no_mangle]
pub extern "C" fn fire_tensor_searchsorted(
    boundaries: u64,
    values: u64,
    out_int32: c_int,
    right: c_int,
    is_bucketize: c_int,
) -> u64 {
    catch_handle(|| {
        let tb = get_tensor(boundaries)?;
        let tv = get_tensor(values)?;
        let out = if is_bucketize != 0 {
            bucketize(&tv, &tb, out_int32 != 0, right != 0)?
        } else {
            searchsorted(&tb, &tv, out_int32 != 0, right != 0)?
        };
        insert_tensor(out)
    })
}

/// Computes uniform 1-D histogram `histc(input, bins, min, max)`.
#[no_mangle]
pub extern "C" fn fire_tensor_histc(input: u64, bins: usize, min: f64, max: f64) -> u64 {
    catch_handle(|| {
        let tin = get_tensor(input)?;
        insert_tensor(histc(&tin, bins, min, max)?)
    })
}

/// Computes general 1-D histogram `(hist, edges)`, returning the `hist` handle and writing the
/// `edges` handle into `*out_edges`.
///
/// `edges_handle == 0` uses `num_bins` uniform bins; `weight_handle == 0` means unweighted;
/// `has_range != 0` supplies `Some((rmin, rmax))`.
///
/// # Safety
/// `out_edges` must be non-null, aligned, and writable for one `u64` (may point to uninitialized memory).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_tensor_histogram(
    input: u64,
    edges_handle: u64,
    num_bins: usize,
    has_range: c_int,
    rmin: f64,
    rmax: f64,
    weight_handle: u64,
    density: c_int,
    out_edges: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_out_ptr(out_edges, 1, "out_edges")?;
        let tin = get_tensor(input)?;
        let edges_opt = get_opt_tensor(edges_handle)?;
        let weight_opt = get_opt_tensor(weight_handle)?;
        let bins = match &edges_opt {
            Some(e) => HistogramBins::Edges(e),
            None => HistogramBins::Count(num_bins),
        };
        let range = (has_range != 0).then_some((rmin, rmax));
        let (hist_t, edges_t) = histogram(&tin, bins, range, weight_opt.as_ref(), density != 0)?;
        // SAFETY: `out_edges` was validated non-null, aligned, and non-wrapping above; caller
        // guarantees writability for one `u64`.
        unsafe { insert_pair_with_out(hist_t, edges_t, out_edges) }
    })
}

/// Tests elementwise membership of `elements` in `test_elements` (`torch.isin`).
#[no_mangle]
pub extern "C" fn fire_tensor_isin(
    elements: u64,
    test_elements: u64,
    assume_unique: c_int,
    invert: c_int,
) -> u64 {
    catch_handle(|| {
        let te = get_tensor(elements)?;
        let tt = get_tensor(test_elements)?;
        insert_tensor(isin(&te, &tt, assume_unique != 0, invert != 0)?)
    })
}

/// Builds `len` coordinate grid tensors from 1-D inputs, writing output handles into
/// `out_handles[0..len]` (`indexing_xy == 0` -> `"ij"`, non-zero -> `"xy"`).
/// Returns `0` on success or `-1` on error.
///
/// # Safety
/// `handles` must be readable for `len` `u64`s, `out_handles` must be writable for `len` `u64`s
/// (may point to uninitialized memory), and the two regions must not overlap (when `len > 0`).
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_meshgrid(
    handles: *const u64,
    len: usize,
    indexing_xy: c_int,
    out_handles: *mut u64,
) -> c_int {
    catch_status(|| {
        let tensors = {
            // SAFETY: Caller guarantees `handles` is readable for `len` elements; `read_slice` validates pointer.
            let hs = unsafe { read_slice(handles, len, "handles")? };
            resolve_tensors(hs)?
        };
        validate_out_ptr(out_handles, len, "out_handles")?;
        let refs: Vec<&Tensor> = tensors.iter().collect();
        let indexing = if indexing_xy != 0 {
            MeshgridIndexing::Xy
        } else {
            MeshgridIndexing::Ij
        };
        let grids = meshgrid(&refs, indexing)?;
        // SAFETY: `out_handles` was validated for `len` `u64` elements above; caller guarantees
        // writability for `len` elements (and `hs` has already been dropped above).
        let _ = unsafe { insert_vec_into(grids, out_handles, len, "fire_tensor_meshgrid")? };
        Ok(())
    })
}

/// Computes the Cartesian product of `len` 1-D input tensors (`torch.cartesian_prod`).
///
/// # Safety
/// `handles` must be readable for `len` `u64`s (when `len > 0`).
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_cartesian_prod(handles: *const u64, len: usize) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `handles` is readable for `len` elements; `read_slice` validates pointer.
        let hs = unsafe { read_slice(handles, len, "handles")? };
        let tensors = resolve_tensors(hs)?;
        let refs: Vec<&Tensor> = tensors.iter().collect();
        insert_tensor(cartesian_prod(&refs)?)
    })
}

/// Creates a 2-D block-diagonal matrix from `len` 0-D/1-D/2-D input tensors (`torch.block_diag`).
///
/// # Safety
/// `handles` must be readable for `len` `u64`s (when `len > 0`).
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_block_diag(handles: *const u64, len: usize) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `handles` is readable for `len` elements; `read_slice` validates pointer.
        let hs = unsafe { read_slice(handles, len, "handles")? };
        let tensors = resolve_tensors(hs)?;
        let refs: Vec<&Tensor> = tensors.iter().collect();
        insert_tensor(block_diag(&refs)?)
    })
}

/// Generates a Vandermonde matrix from 1-D tensor `x` (`has_n != 0` sets column count to `n`).
#[no_mangle]
pub extern "C" fn fire_tensor_vander(x: u64, has_n: c_int, n: usize, increasing: c_int) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let n_opt = (has_n != 0).then_some(n);
        insert_tensor(vander(&tx, n_opt, increasing != 0)?)
    })
}

// ---------------------------------------------------------------------------
// Scans, Discrete Calculus, Float Manipulation & Bitwise Ops
// ---------------------------------------------------------------------------

/// Computes `cummax` (`is_max != 0`) or `cummin` (`is_max == 0`) along `dim`, returning the
/// `values` handle and writing the `I64` `indices` handle into `*out_indices`.
///
/// # Safety
/// `out_indices` must be non-null, aligned, and writable for one `u64` (may point to uninitialized memory).
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_cummax_cummin(
    x: u64,
    dim: isize,
    is_max: c_int,
    out_indices: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_out_ptr(out_indices, 1, "out_indices")?;
        let tx = get_tensor(x)?;
        let (vals, idx) = if is_max != 0 {
            cummax(&tx, dim)?
        } else {
            cummin(&tx, dim)?
        };
        // SAFETY: `out_indices` was validated non-null, aligned, and non-wrapping above; caller
        // guarantees writability for one `u64`.
        unsafe { insert_pair_with_out(vals, idx, out_indices) }
    })
}

/// Computes numerically stable cumulative log-sum-exp along `dim` (`torch.logcumsumexp`).
#[no_mangle]
pub extern "C" fn fire_tensor_logcumsumexp(x: u64, dim: isize) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        insert_tensor(logcumsumexp(&tx, dim)?)
    })
}

/// Computes `n`-th forward finite difference along `dim` with optional `prepend`/`append` (`0` = `None`).
#[no_mangle]
pub extern "C" fn fire_tensor_diff(x: u64, n: usize, dim: isize, prepend: u64, append: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let prep_opt = get_opt_tensor(prepend)?;
        let app_opt = get_opt_tensor(append)?;
        insert_tensor(diff(&tx, n, dim, prep_opt.as_ref(), app_opt.as_ref())?)
    })
}

/// Computes composite trapezoidal (`cumulative == 0`) or cumulative trapezoidal (`cumulative != 0`)
/// integration along `dim` (`x == 0` uses uniform spacing `dx`).
#[no_mangle]
pub extern "C" fn fire_tensor_trapezoid(
    y: u64,
    x: u64,
    dx: f64,
    dim: isize,
    cumulative: c_int,
) -> u64 {
    catch_handle(|| {
        let ty = get_tensor(y)?;
        let x_opt = get_opt_tensor(x)?;
        let out = if cumulative != 0 {
            cumulative_trapezoid(&ty, x_opt.as_ref(), dx, dim)?
        } else {
            trapezoid(&ty, x_opt.as_ref(), dx, dim)?
        };
        insert_tensor(out)
    })
}

/// Evaluates a binary floating-point manipulation op selected by `op_code`:
/// `0=hypot, 1=copysign, 2=nextafter, 3=heaviside`.
#[no_mangle]
pub extern "C" fn fire_tensor_comp_float_binary(a: u64, b: u64, op_code: u32) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        let out = match op_code {
            0 => hypot(&ta, &tb)?,
            1 => copysign(&ta, &tb)?,
            2 => nextafter(&ta, &tb)?,
            3 => heaviside(&ta, &tb)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_tensor_comp_float_binary op_code {op_code} (expected 0..=3)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Decomposes floating-point tensor `x` into `(mantissa, exponent [I32])`, returning the
/// `mantissa` handle and writing the `exponent` handle into `*out_exp`.
///
/// # Safety
/// `out_exp` must be non-null, aligned, and writable for one `u64` (may point to uninitialized memory).
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_frexp(x: u64, out_exp: *mut u64) -> u64 {
    catch_handle(|| {
        validate_out_ptr(out_exp, 1, "out_exp")?;
        let tx = get_tensor(x)?;
        let (mant, exp) = frexp(&tx)?;
        // SAFETY: `out_exp` was validated non-null, aligned, and non-wrapping above; caller
        // guarantees writability for one `u64`.
        unsafe { insert_pair_with_out(mant, exp, out_exp) }
    })
}

/// Computes `ldexp(a, b) = a * 2^b` (`torch.ldexp`).
#[no_mangle]
pub extern "C" fn fire_tensor_ldexp(a: u64, b: u64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        insert_tensor(ldexp(&ta, &tb)?)
    })
}

/// Evaluates a binary integer/bitwise op selected by `op_code`:
/// `0=gcd, 1=lcm, 2=bitwise_and, 3=bitwise_or, 4=bitwise_xor, 5=bitwise_left_shift, 6=bitwise_right_shift`.
#[no_mangle]
pub extern "C" fn fire_tensor_comp_int_binary(a: u64, b: u64, op_code: u32) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        let out = match op_code {
            0 => gcd(&ta, &tb)?,
            1 => lcm(&ta, &tb)?,
            2 => bitwise_and(&ta, &tb)?,
            3 => bitwise_or(&ta, &tb)?,
            4 => bitwise_xor(&ta, &tb)?,
            5 => bitwise_left_shift(&ta, &tb)?,
            6 => bitwise_right_shift(&ta, &tb)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_tensor_comp_int_binary op_code {op_code} (expected 0..=6)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Computes elementwise bitwise NOT (`torch.bitwise_not`).
#[no_mangle]
pub extern "C" fn fire_tensor_bitwise_not(a: u64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        insert_tensor(bitwise_not(&ta)?)
    })
}

/// Evaluates a bitwise tensor-scalar op selected by `op_code`:
/// `0=and, 1=or, 2=xor, 3=left_shift, 4=right_shift`.
#[no_mangle]
pub extern "C" fn fire_tensor_bitwise_scalar(a: u64, scalar: i64, op_code: u32) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let out = match op_code {
            0 => bitwise_and_scalar(&ta, scalar)?,
            1 => bitwise_or_scalar(&ta, scalar)?,
            2 => bitwise_xor_scalar(&ta, scalar)?,
            3 => bitwise_left_shift_scalar(&ta, scalar)?,
            4 => bitwise_right_shift_scalar(&ta, scalar)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_tensor_bitwise_scalar op_code {op_code} (expected 0..=4)"
                )));
            }
        };
        insert_tensor(out)
    })
}

// ---------------------------------------------------------------------------
// Layout Helpers (`hstack`, `vstack`, `dstack`, `column_stack`, `tensor_split`, `rot90`, `broadcast_tensors`)
// ---------------------------------------------------------------------------

/// Stacks `len` tensors according to `kind_code`:
/// `0=hstack, 1=vstack, 2=dstack, 3=column_stack`.
///
/// # Safety
/// `handles` must be readable for `len` `u64`s (when `len > 0`).
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_layout_cat(
    handles: *const u64,
    len: usize,
    kind_code: u32,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `handles` is readable for `len` elements; `read_slice` validates pointer.
        let hs = unsafe { read_slice(handles, len, "handles")? };
        let tensors = resolve_tensors(hs)?;
        let refs: Vec<&Tensor> = tensors.iter().collect();
        let out = match kind_code {
            0 => hstack(&refs)?,
            1 => vstack(&refs)?,
            2 => dstack(&refs)?,
            3 => column_stack(&refs)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_tensor_layout_cat kind_code {kind_code} (expected 0..=3)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Splits `x` into `sections` views along `dim`, writing handles to `out_handles[0..max_out]`
/// and returning the number of split tensors (or `-1` on error).
///
/// # Safety
/// `out_handles` must be writable for `max_out` `u64`s (when `max_out > 0`; may point to uninitialized memory).
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_split_sections(
    x: u64,
    sections: usize,
    dim: isize,
    out_handles: *mut u64,
    max_out: usize,
) -> isize {
    catch_isize(|| {
        validate_out_ptr(out_handles, max_out, "out_handles")?;
        let tx = get_tensor(x)?;
        let parts = tensor_split(&tx, TensorSplitSpec::Sections(sections), dim)?;
        let n_out = isize::try_from(parts.len()).map_err(|_| {
            FireError::InvalidArgument("fire_tensor_split_sections: split count overflow".into())
        })?;
        // SAFETY: `out_handles` was validated for `max_out` `u64` elements above; caller
        // guarantees writability for `max_out` elements.
        let _ =
            unsafe { insert_vec_into(parts, out_handles, max_out, "fire_tensor_split_sections")? };
        Ok(n_out)
    })
}

/// Splits `x` at explicit boundary `indices[0..n_idx]` along `dim`, writing handles to
/// `out_handles[0..max_out]` and returning the number of split tensors (or `-1` on error).
///
/// # Safety
/// `indices` must be readable for `n_idx` `isize`s, `out_handles` must be writable for `max_out` `u64`s
/// (may point to uninitialized memory), and the two regions must not overlap (when both lengths are non-zero).
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_split_indices(
    x: u64,
    indices: *const isize,
    n_idx: usize,
    dim: isize,
    out_handles: *mut u64,
    max_out: usize,
) -> isize {
    catch_isize(|| {
        let indices_vec = {
            // SAFETY: Caller guarantees `indices` is readable for `n_idx` elements; `read_slice` validates pointer.
            let idx_slice = unsafe { read_slice(indices, n_idx, "indices")? };
            idx_slice.to_vec()
        };
        validate_out_ptr(out_handles, max_out, "out_handles")?;
        let tx = get_tensor(x)?;
        let parts = tensor_split(&tx, TensorSplitSpec::Indices(&indices_vec), dim)?;
        let n_out = isize::try_from(parts.len()).map_err(|_| {
            FireError::InvalidArgument("fire_tensor_split_indices: split count overflow".into())
        })?;
        // SAFETY: `out_handles` was validated for `max_out` `u64` elements above; caller
        // guarantees writability for `max_out` elements (and `idx_slice` has already been dropped).
        let _ =
            unsafe { insert_vec_into(parts, out_handles, max_out, "fire_tensor_split_indices")? };
        Ok(n_out)
    })
}

/// Rotates `x` by `k * 90` degrees in the `(dim0, dim1)` plane (`torch.rot90`).
#[no_mangle]
pub extern "C" fn fire_tensor_rot90(x: u64, k: i64, dim0: isize, dim1: isize) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        insert_tensor(rot90(&tx, k, [dim0, dim1])?)
    })
}

/// Broadcasts `len` tensors to their common shape, writing zero-copy view handles into
/// `out_handles[0..len]`. Returns `0` on success or `-1` on error.
///
/// # Safety
/// `handles` must be readable for `len` `u64`s, `out_handles` must be writable for `len` `u64`s
/// (may point to uninitialized memory), and the two regions must not overlap (when `len > 0`).
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_broadcast_tensors(
    handles: *const u64,
    len: usize,
    out_handles: *mut u64,
) -> c_int {
    catch_status(|| {
        let tensors = {
            // SAFETY: Caller guarantees `handles` is readable for `len` elements; `read_slice` validates pointer.
            let hs = unsafe { read_slice(handles, len, "handles")? };
            resolve_tensors(hs)?
        };
        validate_out_ptr(out_handles, len, "out_handles")?;
        let refs: Vec<&Tensor> = tensors.iter().collect();
        let expanded = broadcast_tensors(&refs)?;
        // SAFETY: `out_handles` was validated for `len` `u64` elements above; caller guarantees
        // writability for `len` elements (and `hs` has already been dropped above).
        let _ = unsafe {
            insert_vec_into(expanded, out_handles, len, "fire_tensor_broadcast_tensors")?
        };
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Linear Algebra (`eig` / `eigvals`, `inv_ex`)
// ---------------------------------------------------------------------------

/// Computes general non-symmetric eigendecomposition (`torch.linalg.eig` / `eigvals`).
///
/// Always returns the complex `eigenvalues` handle (`0` on error). When `out_vectors` is
/// non-null, computes `eig` and writes the complex `eigenvectors` handle into `*out_vectors`;
/// when `out_vectors` is null, computes `eigvals` only.
///
/// # Safety
/// When non-null, `out_vectors` must be aligned and writable for one `u64` (may point to uninitialized memory).
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_eig(a: u64, out_vectors: *mut u64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        if out_vectors.is_null() {
            insert_tensor(eigvals(&ta)?)
        } else {
            validate_out_ptr(out_vectors, 1, "out_vectors")?;
            let (w, v) = eig(&ta)?;
            // SAFETY: Non-null `out_vectors` was validated aligned and non-wrapping above; caller
            // guarantees writability for one `u64`.
            unsafe { insert_pair_with_out(w, v, out_vectors) }
        }
    })
}

/// Computes matrix inverse `(A^{-1}, info)` without erroring on singular slices (`torch.linalg.inv_ex`),
/// returning the inverse handle and writing the `I32` `info` handle into `*out_info`.
///
/// # Safety
/// `out_info` must be non-null, aligned, and writable for one `u64` (may point to uninitialized memory).
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_inv_ex(a: u64, out_info: *mut u64) -> u64 {
    catch_handle(|| {
        validate_out_ptr(out_info, 1, "out_info")?;
        let ta = get_tensor(a)?;
        let (inv_t, info_t) = inv_ex(&ta)?;
        // SAFETY: `out_info` was validated non-null, aligned, and non-wrapping above; caller
        // guarantees writability for one `u64`.
        unsafe { insert_pair_with_out(inv_t, info_t, out_info) }
    })
}

// ---------------------------------------------------------------------------
// Masked Reductions, Normalizations & Scans (`fire.masked`)
// ---------------------------------------------------------------------------

/// Evaluates a `fire.masked` reduction over `dims[0..ndims]` (`ndims == 0` reduces all axes;
/// `mask == 0` means `None`), selected by `op_code`:
/// `0=sum, 1=prod, 2=mean, 3=var, 4=std, 5=amax, 6=amin, 7=norm, 8=logsumexp`.
///
/// `correction` applies to `var`/`std` (`op_code` 3–4); `ord` applies to `norm` (`op_code` 7).
///
/// # Safety
/// `dims` must be readable for `ndims` `isize`s (when `ndims > 0`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_masked_reduce(
    input: u64,
    mask: u64,
    dims: *const isize,
    ndims: usize,
    keepdim: c_int,
    op_code: u32,
    correction: usize,
    ord: f64,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `dims` is readable for `ndims` elements; `read_slice` validates pointer.
        let dim_slice = unsafe { read_slice(dims, ndims, "dims")? };
        let tin = get_tensor(input)?;
        let mask_opt = get_opt_tensor(mask)?;
        let kd = keepdim != 0;
        let out = match op_code {
            0 => masked_sum(&tin, dim_slice, kd, mask_opt.as_ref())?,
            1 => masked_prod(&tin, dim_slice, kd, mask_opt.as_ref())?,
            2 => masked_mean(&tin, dim_slice, kd, mask_opt.as_ref())?,
            3 => masked_var(&tin, dim_slice, correction, kd, mask_opt.as_ref())?,
            4 => masked_std(&tin, dim_slice, correction, kd, mask_opt.as_ref())?,
            5 => masked_amax(&tin, dim_slice, kd, mask_opt.as_ref())?,
            6 => masked_amin(&tin, dim_slice, kd, mask_opt.as_ref())?,
            7 => masked_norm(&tin, ord, dim_slice, kd, mask_opt.as_ref())?,
            8 => masked_logsumexp(&tin, dim_slice, kd, mask_opt.as_ref())?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_masked_reduce op_code {op_code} (expected 0..=8)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Evaluates a single-dim `fire.masked` op (`mask == 0` means `None`), selected by `op_code`:
/// `0=softmax, 1=log_softmax, 2=softmin, 3=normalize, 4=cumsum, 5=cumprod, 6=argmax, 7=argmin`.
///
/// `ord` and `eps` apply to `normalize` (`op_code` 3). `has_dim` (`0` = `None`, non-zero =
/// `Some(dim)`) and `keepdim` apply to `argmax`/`argmin` (`op_code` 6–7); `op_code` 0–5 use `dim`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_masked_dim_op(
    input: u64,
    mask: u64,
    has_dim: c_int,
    dim: isize,
    keepdim: c_int,
    op_code: u32,
    ord: f64,
    eps: f64,
) -> u64 {
    catch_handle(|| {
        let tin = get_tensor(input)?;
        let mask_opt = get_opt_tensor(mask)?;
        let dim_opt = (has_dim != 0).then_some(dim);
        let kd = keepdim != 0;
        let out = match op_code {
            0 => masked_softmax(&tin, dim, mask_opt.as_ref())?,
            1 => masked_log_softmax(&tin, dim, mask_opt.as_ref())?,
            2 => masked_softmin(&tin, dim, mask_opt.as_ref())?,
            3 => masked_normalize(&tin, ord, dim, eps, mask_opt.as_ref())?,
            4 => masked_cumsum(&tin, dim, mask_opt.as_ref())?,
            5 => masked_cumprod(&tin, dim, mask_opt.as_ref())?,
            6 => masked_argmax(&tin, dim_opt, kd, mask_opt.as_ref())?,
            7 => masked_argmin(&tin, dim_opt, kd, mask_opt.as_ref())?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_masked_dim_op op_code {op_code} (expected 0..=7)"
                )));
            }
        };
        insert_tensor(out)
    })
}

// ---------------------------------------------------------------------------
// CUDA & ROCm Backend Introspection Queries
// ---------------------------------------------------------------------------

/// Returns a heap-allocated JSON array of all standalone CUDA NVRTC kernel names
/// (must be freed with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_cuda_kernel_names_json() -> *mut c_char {
    catch_cstring(|| {
        let names: Vec<&'static str> = cuda_full_kernel_catalog()
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        serde_json::to_string(&names).map_err(|e| {
            FireError::BackendError(format!("Failed to serialize CUDA kernel names: {e}"))
        })
    })
}

/// Returns a heap-allocated JSON array of all standalone ROCm HIPRTC kernel names
/// (must be freed with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_rocm_kernel_names_json() -> *mut c_char {
    catch_cstring(|| {
        let names: Vec<&'static str> = rocm_full_kernel_catalog()
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        serde_json::to_string(&names).map_err(|e| {
            FireError::BackendError(format!("Failed to serialize ROCm kernel names: {e}"))
        })
    })
}

/// Returns the discovered ROCm HIP driver version, or `-1` if unavailable.
#[no_mangle]
pub extern "C" fn fire_rocm_driver_version() -> c_int {
    catch_i32(|| Ok(rocm_driver_version().unwrap_or(-1)))
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile_api::fire_string_free;
    use crate::handles::{fire_last_error, remove_tensor};
    use fire_types::{DType, Device};
    use std::ffi::{CStr, CString};
    use std::mem::MaybeUninit;
    use std::ptr;

    fn make_f64(data: &[f64], shape: &[usize]) -> u64 {
        insert_tensor(Tensor::from_f64(data, shape, Device::Cpu).expect("f64")).expect("insert")
    }

    fn make_i32(data: &[i32], shape: &[usize]) -> u64 {
        insert_tensor(Tensor::from_i32(data, shape, Device::Cpu).expect("i32")).expect("insert")
    }

    fn make_bool(data: &[bool], shape: &[usize]) -> u64 {
        insert_tensor(Tensor::from_bool(data, shape, Device::Cpu).expect("bool")).expect("insert")
    }

    fn take_cstr(ptr: *mut c_char) -> String {
        assert!(!ptr.is_null(), "expected non-null C string");
        // SAFETY: `ptr` was returned by `catch_cstring` and is valid until `fire_string_free`.
        let s = unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned();
        // SAFETY: `ptr` came from `catch_cstring` (`CString::into_raw`).
        unsafe { fire_string_free(ptr) };
        s
    }

    fn last_err() -> String {
        // SAFETY: `fire_last_error` returns a valid NUL-terminated thread-local C string.
        unsafe { CStr::from_ptr(fire_last_error()) }
            .to_string_lossy()
            .into_owned()
    }

    #[test]
    fn test_search_grid_contraction_and_einsum_path_ffi() {
        // cdist
        let x1 = make_f64(&[0.0, 0.0, 3.0, 4.0], &[2, 2]);
        let x2 = make_f64(&[3.0, 4.0, 0.0, 0.0], &[2, 2]);
        let d = fire_tensor_cdist(x1, x2, 2.0);
        assert_ne!(d, 0);
        assert_eq!(
            get_tensor(d).expect("d").to_f64_vec().expect("v"),
            vec![5.0, 0.0, 0.0, 5.0]
        );

        // tensordot_int & tensordot_axes
        let a = make_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let b = make_f64(&[5.0, 6.0, 7.0, 8.0], &[2, 2]);
        let td_int = fire_tensor_tensordot_int(a, b, 1);
        let da = [1isize];
        let db = [0isize];
        // SAFETY: `da` and `db` are valid readable 1-element `isize` arrays.
        let td_ax = unsafe { fire_tensor_tensordot_axes(a, b, da.as_ptr(), 1, db.as_ptr(), 1) };
        assert_ne!(td_int, 0);
        assert_eq!(
            get_tensor(td_int).expect("td_int").to_f64_vec().expect("v"),
            get_tensor(td_ax).expect("td_ax").to_f64_vec().expect("v")
        );

        // einsum_path_json
        let eq = CString::new("ij,jk,kl->il").expect("cstr");
        let c = make_f64(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let hs = [a, b, c];
        // SAFETY: `eq` is a valid NUL-terminated CString and `hs` is readable for 3 `u64`s.
        let path_json =
            take_cstr(unsafe { fire_tensor_einsum_path_json(eq.as_ptr(), hs.as_ptr(), 3) });
        let parsed: serde_json::Value = serde_json::from_str(&path_json).expect("valid json");
        assert_eq!(parsed["pairs"].as_array().expect("pairs").len(), 2);
        assert!(parsed["naive_flops"].as_u64().expect("naive") > 0);
        assert!(parsed["optimized_flops"].as_u64().expect("opt") > 0);
        assert!(parsed["largest_intermediate"].as_u64().expect("largest") > 0);

        // searchsorted & bucketize
        let bounds = make_f64(&[1.0, 3.0, 5.0], &[3]);
        let vals = make_f64(&[0.5, 3.0, 6.0], &[3]);
        let ss = fire_tensor_searchsorted(bounds, vals, 0, 0, 0);
        let bk = fire_tensor_searchsorted(bounds, vals, 1, 1, 1);
        assert_eq!(
            get_tensor(ss).expect("ss").to_i64_vec().expect("i64"),
            vec![0, 1, 3]
        );
        assert_eq!(get_tensor(bk).expect("bk").dtype(), DType::I32);
        assert_eq!(
            get_tensor(bk).expect("bk").to_i32_vec().expect("i32"),
            vec![0, 2, 3]
        );

        // histc & histogram
        let h_in = make_f64(&[1.0, 2.0, 2.0, 3.0], &[4]);
        let hc = fire_tensor_histc(h_in, 3, 1.0, 3.0);
        assert_eq!(get_tensor(hc).expect("hc").dims(), &[3]);
        let mut out_edges = 0u64;
        // SAFETY: `&mut out_edges` is an aligned writable `u64` slot.
        let hg = unsafe { fire_tensor_histogram(h_in, 0, 3, 1, 0.0, 4.0, 0, 0, &mut out_edges) };
        assert_ne!(hg, 0);
        assert_ne!(out_edges, 0);
        assert_eq!(get_tensor(out_edges).expect("edges").dims(), &[4]);
        // Null out_edges rejected
        assert_eq!(
            // SAFETY: Testing runtime rejection of a null `out_edges` pointer.
            unsafe { fire_tensor_histogram(h_in, 0, 3, 0, 0.0, 0.0, 0, 0, ptr::null_mut()) },
            0
        );

        // isin, meshgrid, cartesian_prod, block_diag, vander
        let isin_h = fire_tensor_isin(vals, bounds, 0, 0);
        assert_eq!(
            get_tensor(isin_h).expect("isin").to_bool_vec().expect("b"),
            vec![false, true, false]
        );

        let g1 = make_f64(&[1.0, 2.0], &[2]);
        let g2 = make_f64(&[3.0, 4.0, 5.0], &[3]);
        let g_in = [g1, g2];
        let mut g_out = [0u64; 2];
        assert_eq!(
            // SAFETY: `g_in` is readable for 2 handles and `g_out` is writable for 2 handles.
            unsafe { fire_tensor_meshgrid(g_in.as_ptr(), 2, 1, g_out.as_mut_ptr()) },
            0
        );
        assert_eq!(get_tensor(g_out[0]).expect("gx").dims(), &[3, 2]);
        assert_eq!(get_tensor(g_out[1]).expect("gy").dims(), &[3, 2]);

        // SAFETY: `g_in` is readable for 2 handles.
        let cp = unsafe { fire_tensor_cartesian_prod(g_in.as_ptr(), 2) };
        assert_eq!(get_tensor(cp).expect("cp").dims(), &[6, 2]);

        let bd_in = [a, b];
        // SAFETY: `bd_in` is readable for 2 handles.
        let bd = unsafe { fire_tensor_block_diag(bd_in.as_ptr(), 2) };
        assert_eq!(get_tensor(bd).expect("bd").dims(), &[4, 4]);

        let vn = fire_tensor_vander(g1, 1, 3, 1);
        assert_eq!(
            get_tensor(vn).expect("vn").to_f64_vec().expect("v"),
            vec![1.0, 1.0, 1.0, 1.0, 2.0, 4.0]
        );

        for h in [
            x1, x2, d, a, b, c, td_int, td_ax, bounds, vals, ss, bk, h_in, hc, hg, out_edges,
            isin_h, g1, g2, g_out[0], g_out[1], cp, bd, vn,
        ] {
            let _ = remove_tensor(h);
        }
    }

    #[test]
    fn test_scan_bitwise_layout_linalg_masked_and_queries_ffi() {
        // cummax/cummin, logcumsumexp, diff, trapezoid
        let x = make_f64(&[1.0, 3.0, 2.0, 4.0], &[4]);
        let mut idx_h = 0u64;
        // SAFETY: `&mut idx_h` is an aligned writable `u64` slot.
        let cm_h = unsafe { fire_tensor_cummax_cummin(x, 0, 1, &mut idx_h) };
        assert_ne!(cm_h, 0);
        assert_eq!(
            get_tensor(cm_h).expect("cm").to_f64_vec().expect("v"),
            vec![1.0, 3.0, 3.0, 4.0]
        );
        assert_eq!(
            get_tensor(idx_h).expect("idx").to_i64_vec().expect("v"),
            vec![0, 1, 1, 3]
        );

        let lcse = fire_tensor_logcumsumexp(x, 0);
        assert_ne!(lcse, 0);
        let df = fire_tensor_diff(x, 1, 0, 0, 0);
        assert_eq!(
            get_tensor(df).expect("df").to_f64_vec().expect("v"),
            vec![2.0, -1.0, 2.0]
        );
        let tr = fire_tensor_trapezoid(x, 0, 1.0, 0, 0);
        let ctr = fire_tensor_trapezoid(x, 0, 1.0, 0, 1);
        assert_eq!(
            get_tensor(tr).expect("tr").to_f64_vec().expect("v"),
            vec![7.5]
        );
        assert_eq!(get_tensor(ctr).expect("ctr").dims(), &[3]);

        // float binary, frexp, ldexp
        let fa = make_f64(&[3.0, -4.0], &[2]);
        let fb = make_f64(&[4.0, 3.0], &[2]);
        for op in 0..=3u32 {
            let h = fire_tensor_comp_float_binary(fa, fb, op);
            assert_ne!(h, 0, "float binary {op} failed: {}", last_err());
            let _ = remove_tensor(h);
        }
        assert_eq!(fire_tensor_comp_float_binary(fa, fb, 9), 0);

        let mut exp_h = 0u64;
        // SAFETY: `&mut exp_h` is an aligned writable `u64` slot.
        let mant_h = unsafe { fire_tensor_frexp(fa, &mut exp_h) };
        assert_ne!(mant_h, 0);
        let re_h = fire_tensor_ldexp(mant_h, exp_h);
        assert_eq!(
            get_tensor(re_h).expect("ldexp").to_f64_vec().expect("v"),
            vec![3.0, -4.0]
        );

        // int binary, bitwise_not, bitwise_scalar
        let ia = make_i32(&[12, 18], &[2]);
        let ib = make_i32(&[8, 2], &[2]);
        for op in 0..=6u32 {
            let h = fire_tensor_comp_int_binary(ia, ib, op);
            assert_ne!(h, 0, "int binary {op} failed: {}", last_err());
            let _ = remove_tensor(h);
        }
        let bnot = fire_tensor_bitwise_not(ia);
        assert_ne!(bnot, 0);
        for op in 0..=4u32 {
            let h = fire_tensor_bitwise_scalar(ia, 1, op);
            assert_ne!(h, 0, "bitwise scalar {op} failed: {}", last_err());
            let _ = remove_tensor(h);
        }

        // layout_cat, split_sections, split_indices, rot90, broadcast_tensors
        let p1 = make_f64(&[1.0, 2.0], &[2]);
        let p2 = make_f64(&[3.0, 4.0], &[2]);
        let cat_in = [p1, p2];
        for kind in 0..=3u32 {
            // SAFETY: `cat_in` is readable for 2 handles.
            let h = unsafe { fire_tensor_layout_cat(cat_in.as_ptr(), 2, kind) };
            assert_ne!(h, 0, "layout_cat {kind} failed: {}", last_err());
            let _ = remove_tensor(h);
        }

        let mut sp_out = [0u64; 3];
        // SAFETY: `sp_out` is writable for 3 handles.
        let n_sec = unsafe { fire_tensor_split_sections(x, 2, 0, sp_out.as_mut_ptr(), 3) };
        assert_eq!(n_sec, 2);
        let _ = remove_tensor(sp_out[0]);
        let _ = remove_tensor(sp_out[1]);

        let split_idx = [1isize, 3];
        // SAFETY: `split_idx` is readable for 2 `isize`s and `sp_out` is writable for 3 handles.
        let n_idx = unsafe {
            fire_tensor_split_indices(x, split_idx.as_ptr(), 2, 0, sp_out.as_mut_ptr(), 3)
        };
        assert_eq!(n_idx, 3);
        for h in sp_out {
            let _ = remove_tensor(h);
        }

        let m2 = make_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let r90 = fire_tensor_rot90(m2, 1, 0, 1);
        assert_eq!(
            get_tensor(r90).expect("r90").to_f64_vec().expect("v"),
            vec![2.0, 4.0, 1.0, 3.0]
        );

        let b1 = make_f64(&[1.0, 2.0], &[2, 1]);
        let b2 = make_f64(&[3.0, 4.0, 5.0], &[1, 3]);
        let b_in = [b1, b2];
        let mut b_out = [0u64; 2];
        assert_eq!(
            // SAFETY: `b_in` is readable for 2 handles and `b_out` is writable for 2 handles.
            unsafe { fire_tensor_broadcast_tensors(b_in.as_ptr(), 2, b_out.as_mut_ptr()) },
            0
        );
        assert_eq!(get_tensor(b_out[0]).expect("bo0").dims(), &[2, 3]);
        assert_eq!(get_tensor(b_out[1]).expect("bo1").dims(), &[2, 3]);

        // linalg eig (with & without vectors) & inv_ex
        let mat = make_f64(&[4.0, 1.0, 2.0, 3.0], &[2, 2]);
        let mut eig_vecs = 0u64;
        // SAFETY: `&mut eig_vecs` is an aligned writable `u64` slot.
        let eig_w = unsafe { fire_linalg_eig(mat, &mut eig_vecs) };
        // SAFETY: `ptr::null_mut()` requests eigenvalues only without writing eigenvectors.
        let eig_w_only = unsafe { fire_linalg_eig(mat, ptr::null_mut()) };
        assert_ne!(eig_w, 0);
        assert_ne!(eig_vecs, 0);
        assert_ne!(eig_w_only, 0);
        assert_eq!(get_tensor(eig_w).expect("w").dtype(), DType::Complex128);
        assert_eq!(get_tensor(eig_vecs).expect("v").dims(), &[2, 2]);

        let mut inv_info = 0u64;
        // SAFETY: `&mut inv_info` is an aligned writable `u64` slot.
        let inv_h = unsafe { fire_linalg_inv_ex(mat, &mut inv_info) };
        assert_ne!(inv_h, 0);
        assert_eq!(
            get_tensor(inv_info).expect("info").to_i32_vec().expect("v"),
            vec![0]
        );

        // masked_reduce (0..=8) & masked_dim_op (0..=7)
        let mx = make_f64(&[1.0, f64::NAN, 3.0, 4.0, 5.0, f64::NAN], &[2, 3]);
        let mm = make_bool(&[true, false, true, true, true, false], &[2, 3]);
        let dims = [1isize];
        for op in 0..=8u32 {
            // SAFETY: `dims` is readable for 1 `isize`.
            let h = unsafe { fire_masked_reduce(mx, mm, dims.as_ptr(), 1, 0, op, 1, 2.0) };
            assert_ne!(h, 0, "masked_reduce {op} failed: {}", last_err());
            let _ = remove_tensor(h);
        }
        assert_eq!(
            // SAFETY: `dims` is readable for 1 `isize`.
            unsafe { fire_masked_reduce(mx, mm, dims.as_ptr(), 1, 0, 99, 0, 2.0) },
            0
        );

        for op in 0..=7u32 {
            let h = fire_masked_dim_op(mx, mm, 1, 1, 0, op, 2.0, 1e-12);
            assert_ne!(h, 0, "masked_dim_op {op} failed: {}", last_err());
            let _ = remove_tensor(h);
        }
        // argmax / argmin with has_dim == 0 (flattened)
        let amax_flat = fire_masked_dim_op(mx, mm, 0, 0, 0, 6, 2.0, 1e-12);
        let amin_flat = fire_masked_dim_op(mx, mm, 0, 0, 0, 7, 2.0, 1e-12);
        assert_ne!(amax_flat, 0);
        assert_ne!(amin_flat, 0);

        // CUDA & ROCm introspection
        let cuda_json = take_cstr(fire_cuda_kernel_names_json());
        let cuda_list: Vec<String> = serde_json::from_str(&cuda_json).expect("cuda json");
        assert_eq!(
            cuda_list.len(),
            80,
            "expected 80 CUDA kernels matching full catalog, got {}",
            cuda_list.len()
        );

        let rocm_json = take_cstr(fire_rocm_kernel_names_json());
        let rocm_list: Vec<String> = serde_json::from_str(&rocm_json).expect("rocm json");
        assert_eq!(
            rocm_list.len(),
            80,
            "expected 80 ROCm kernels matching full catalog, got {}",
            rocm_list.len()
        );

        let drv = fire_rocm_driver_version();
        assert!(drv == -1 || drv > 0, "unexpected rocm driver version {drv}");

        for h in [
            x, cm_h, idx_h, lcse, df, tr, ctr, fa, fb, mant_h, exp_h, re_h, ia, ib, bnot, p1, p2,
            m2, r90, b1, b2, b_out[0], b_out[1], mat, eig_w, eig_vecs, eig_w_only, inv_h, inv_info,
            mx, mm, amax_flat, amin_flat,
        ] {
            let _ = remove_tensor(h);
        }
    }

    #[test]
    fn test_uninit_output_pointers_across_all_nine_entrypoints() {
        let h_in = make_f64(&[1.0, 2.0, 2.0, 3.0], &[4]);
        let g1 = make_f64(&[1.0, 2.0], &[2]);
        let g2 = make_f64(&[3.0, 4.0, 5.0], &[3]);
        let g_in = [g1, g2];
        let b1 = make_f64(&[1.0, 2.0], &[2, 1]);
        let b2 = make_f64(&[3.0, 4.0, 5.0], &[1, 3]);
        let b_in = [b1, b2];
        let mat = make_f64(&[4.0, 1.0, 2.0, 3.0], &[2, 2]);
        let split_idx = [1isize, 3];

        let mut u_edges = MaybeUninit::<u64>::uninit();
        // SAFETY: `u_edges` is an aligned writable uninitialized `u64` slot.
        let hg =
            unsafe { fire_tensor_histogram(h_in, 0, 3, 1, 0.0, 4.0, 0, 0, u_edges.as_mut_ptr()) };
        assert_ne!(hg, 0);
        // SAFETY: Initialized on success.
        let h_edges = unsafe { u_edges.assume_init() };
        assert_ne!(h_edges, 0);

        let mut u_mesh = [MaybeUninit::<u64>::uninit(); 2];
        assert_eq!(
            // SAFETY: `g_in` is readable and `u_mesh` is writable for 2 uninitialized `u64`s.
            unsafe { fire_tensor_meshgrid(g_in.as_ptr(), 2, 0, u_mesh.as_mut_ptr().cast::<u64>()) },
            0
        );
        // SAFETY: Both slots initialized on success.
        let (m0, m1) = unsafe { (u_mesh[0].assume_init(), u_mesh[1].assume_init()) };
        assert_ne!(m0, 0);
        assert_ne!(m1, 0);

        let mut u_idx = MaybeUninit::<u64>::uninit();
        // SAFETY: `u_idx` is an aligned writable uninitialized `u64` slot.
        let cm = unsafe { fire_tensor_cummax_cummin(h_in, 0, 1, u_idx.as_mut_ptr()) };
        assert_ne!(cm, 0);
        // SAFETY: Initialized on success.
        let cm_idx = unsafe { u_idx.assume_init() };
        assert_ne!(cm_idx, 0);

        let mut u_exp = MaybeUninit::<u64>::uninit();
        // SAFETY: `u_exp` is an aligned writable uninitialized `u64` slot.
        let mant = unsafe { fire_tensor_frexp(h_in, u_exp.as_mut_ptr()) };
        assert_ne!(mant, 0);
        // SAFETY: Initialized on success.
        let exp = unsafe { u_exp.assume_init() };
        assert_ne!(exp, 0);

        let mut u_sp = [MaybeUninit::<u64>::uninit(); 3];
        // SAFETY: `u_sp` is writable for 3 uninitialized `u64`s.
        let n_sec =
            unsafe { fire_tensor_split_sections(h_in, 2, 0, u_sp.as_mut_ptr().cast::<u64>(), 3) };
        assert_eq!(n_sec, 2);
        // SAFETY: First 2 slots initialized on success.
        let (s0, s1) = unsafe { (u_sp[0].assume_init(), u_sp[1].assume_init()) };
        assert_ne!(s0, 0);
        assert_ne!(s1, 0);

        // Buffer-too-small error preserves INVALID_ARGUMENT behavior without UB.
        let mut u_small = [MaybeUninit::<u64>::uninit(); 1];
        assert_eq!(
            // SAFETY: `u_small` is writable for 1 `u64`; split requires 2 so returns -1.
            unsafe {
                fire_tensor_split_sections(h_in, 2, 0, u_small.as_mut_ptr().cast::<u64>(), 1)
            },
            -1
        );

        let mut u_spi = [MaybeUninit::<u64>::uninit(); 3];
        // SAFETY: `split_idx` is readable for 2 `isize`s and `u_spi` is writable for 3 `u64`s.
        let n_idx = unsafe {
            fire_tensor_split_indices(
                h_in,
                split_idx.as_ptr(),
                2,
                0,
                u_spi.as_mut_ptr().cast::<u64>(),
                3,
            )
        };
        assert_eq!(n_idx, 3);
        // SAFETY: All 3 slots initialized on success.
        let (si0, si1, si2) = unsafe {
            (
                u_spi[0].assume_init(),
                u_spi[1].assume_init(),
                u_spi[2].assume_init(),
            )
        };

        let mut u_bc = [MaybeUninit::<u64>::uninit(); 2];
        assert_eq!(
            // SAFETY: `b_in` is readable and `u_bc` is writable for 2 uninitialized `u64`s.
            unsafe {
                fire_tensor_broadcast_tensors(b_in.as_ptr(), 2, u_bc.as_mut_ptr().cast::<u64>())
            },
            0
        );
        // SAFETY: Both slots initialized on success.
        let (bc0, bc1) = unsafe { (u_bc[0].assume_init(), u_bc[1].assume_init()) };

        let mut u_eig = MaybeUninit::<u64>::uninit();
        // SAFETY: `u_eig` is an aligned writable uninitialized `u64` slot.
        let ew = unsafe { fire_linalg_eig(mat, u_eig.as_mut_ptr()) };
        assert_ne!(ew, 0);
        // SAFETY: Initialized on success.
        let ev = unsafe { u_eig.assume_init() };
        assert_ne!(ev, 0);

        let mut u_info = MaybeUninit::<u64>::uninit();
        // SAFETY: `u_info` is an aligned writable uninitialized `u64` slot.
        let inv = unsafe { fire_linalg_inv_ex(mat, u_info.as_mut_ptr()) };
        assert_ne!(inv, 0);
        // SAFETY: Initialized on success.
        let info = unsafe { u_info.assume_init() };
        assert_ne!(info, 0);

        for h in [
            h_in, g1, g2, b1, b2, mat, hg, h_edges, m0, m1, cm, cm_idx, mant, exp, s0, s1, si0,
            si1, si2, bc0, bc1, ew, ev, inv, info,
        ] {
            let _ = remove_tensor(h);
        }
    }
}
