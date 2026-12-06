//! Wave 11 C-ABI entrypoints for Groups 23, 24, and 26A runtime state, checkpoint bundles,
//! tensor factories & predicates, order statistics & elementary math, scatter/segment reductions,
//! BLAS contractions, linear algebra extensions, special/Chebyshev functions, Hermitian FFTs,
//! spectral windows, and masked tensor tails.

use std::os::raw::c_char;
use std::path::Path;

use fire_nn::checkpoint_io::{
    load_checkpoint_to_json_manifest, save_checkpoint_from_json_manifest,
};
use fire_tensor::masked::MaskedTensor;
use fire_tensor::ops::complex_fft::FftNorm;
use fire_tensor::ops::dropin_factories_pred::{
    allclose, diag_embed, diagflat, eye, get_rng_state, isclose, isfinite, isneginf, isposinf,
    logical_xor, logspace, rand_like, randint_like, randn_like, randperm, set_rng_state, sgn,
    signbit, tensor_equal, tril_indices, triu_indices, unravel_index,
};
use fire_tensor::ops::dropin_scatter_blas::{
    addr, baddbmm, bmm, diagonal_scatter, dot, index_reduce, inner, masked_scatter, mm, mv, pdist,
    put, put_, scatter_reduce, segment_reduce, select_scatter, slice_scatter, take,
    unique_consecutive, vdot, ScatterReduceMode, SegmentReduceMode,
};
use fire_tensor::ops::dropin_stats_math::{
    kthvalue, median, median_dim, mode, nanmedian, nanmedian_dim, nanquantile, quantile,
    QuantileInterp,
};
use fire_tensor::ops::linalg_dropin::{
    cholesky_solve, geqrf, linalg_cholesky_ex, linalg_householder_product, linalg_ldl_factor_ex,
    linalg_ldl_solve, linalg_lu_factor_ex, linalg_matrix_exp, linalg_matrix_power,
    linalg_matrix_rank, linalg_multi_dot, linalg_norm, linalg_solve_ex, linalg_tensorinv,
    linalg_tensorsolve, linalg_vecdot, lobpcg, ormqr, pca_lowrank, svd_lowrank,
};
use fire_tensor::ops::special_fft_masked_dropin::{
    airy_ai, chebyshev_polynomial_v, chebyshev_polynomial_w, hfft2, hfftn, ihfft2, ihfftn,
    masked_logaddexp, masked_median, modified_bessel_i0, modified_bessel_i1, modified_bessel_k0,
    modified_bessel_k1, scaled_modified_bessel_k0, scaled_modified_bessel_k1,
    shifted_chebyshev_polynomial_t, shifted_chebyshev_polynomial_u, shifted_chebyshev_polynomial_v,
    shifted_chebyshev_polynomial_w, signal_window_general_cosine, signal_window_general_hamming,
    signal_window_nuttall, spherical_bessel_j0,
};
use fire_tensor::Tensor;
use fire_types::{
    get_default_device, get_default_dtype, get_float32_matmul_precision, get_num_threads,
    initial_seed, manual_seed, seed_random, set_default_device, set_default_dtype,
    set_float32_matmul_precision, set_num_threads, FireError, FireResult, Float32MatmulPrecision,
};
use serde_json::{json, Map, Value};

use crate::handles::{
    catch_cstring, catch_handle, catch_i32, catch_i64, catch_status, decode_device, decode_dtype,
    encode_device, encode_dtype, get_tensor, insert_tensor, read_cstr, read_slice, remove_tensor,
    write_slice,
};
use crate::indexing_api::with_gen_or_default;

// ---------------------------------------------------------------------------
// Internal Decoding & Atomic Multi-Output Helpers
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

/// Validates that an optional output pointer is either null or properly aligned for `u64`.
fn validate_opt_out_u64(ptr: *mut u64, name: &str) -> FireResult<()> {
    if ptr.is_null() {
        return Ok(());
    }
    let align = std::mem::align_of::<u64>();
    if !(ptr as usize).is_multiple_of(align) {
        return Err(FireError::InvalidArgument(format!(
            "Unaligned output pointer {:p} for '{name}' (required alignment {align})",
            ptr
        )));
    }
    Ok(())
}

/// Inserts `primary` and (when `out_secondary` is non-null) `secondary` atomically, rolling back
/// `primary` if inserting or writing `secondary` fails.
///
/// # Safety
/// `out_secondary` must be null or valid and aligned for writing a single `u64`.
unsafe fn store_primary_and_opt_secondary(
    primary: Tensor,
    secondary: Tensor,
    out_secondary: *mut u64,
    name: &str,
) -> FireResult<u64> {
    let primary_h = insert_tensor(primary)?;
    if !out_secondary.is_null() {
        // SAFETY: Caller guarantees non-null `out_secondary` is writable for one `u64`;
        // `write_slice` validates alignment before dereferencing.
        let slot = match unsafe { write_slice(out_secondary, 1, name) } {
            Ok(s) => s,
            Err(err) => {
                let _ = remove_tensor(primary_h);
                return Err(err);
            }
        };
        match insert_tensor(secondary) {
            Ok(sec_h) => slot[0] = sec_h,
            Err(err) => {
                let _ = remove_tensor(primary_h);
                return Err(err);
            }
        }
    }
    Ok(primary_h)
}

/// Inserts `primary` and up to two optional secondary tensors atomically, rolling back all
/// inserted handles if any step fails.
///
/// # Safety
/// Each non-null pointer (`out_second`, `out_third`) must be valid, aligned, and distinct for
/// writing a single `u64`.
#[allow(clippy::too_many_arguments)]
unsafe fn store_primary_and_two_opt(
    primary: Tensor,
    second: Tensor,
    out_second: *mut u64,
    name_second: &str,
    third: Tensor,
    out_third: *mut u64,
    name_third: &str,
) -> FireResult<u64> {
    validate_opt_out_u64(out_second, name_second)?;
    validate_opt_out_u64(out_third, name_third)?;
    if !out_second.is_null() && out_second == out_third {
        return Err(FireError::InvalidArgument(format!(
            "Aliasing output pointers for '{name_second}' and '{name_third}'"
        )));
    }

    let h0 = insert_tensor(primary)?;
    let h1 = if out_second.is_null() {
        None
    } else {
        match insert_tensor(second) {
            Ok(h) => Some(h),
            Err(err) => {
                let _ = remove_tensor(h0);
                return Err(err);
            }
        }
    };
    let h2 = if out_third.is_null() {
        None
    } else {
        match insert_tensor(third) {
            Ok(h) => Some(h),
            Err(err) => {
                let _ = remove_tensor(h0);
                if let Some(prev) = h1 {
                    let _ = remove_tensor(prev);
                }
                return Err(err);
            }
        }
    };

    if let Some(v1) = h1 {
        // SAFETY: Caller guarantees non-null `out_second` is writable for one `u64`; validated above.
        let dst = unsafe { write_slice(out_second, 1, name_second)? };
        dst[0] = v1;
    }
    if let Some(v2) = h2 {
        // SAFETY: Caller guarantees non-null `out_third` is writable for one `u64` and distinct from `out_second`.
        let dst = unsafe { write_slice(out_third, 1, name_third)? };
        dst[0] = v2;
    }
    Ok(h0)
}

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

fn decode_hermitian_fft_norm(code: i32) -> FireResult<FftNorm> {
    match code {
        0 => Ok(FftNorm::Backward),
        1 => Ok(FftNorm::Forward),
        2 => Ok(FftNorm::Ortho),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown fire_fft_hermitian norm_code {code} (expected 0=backward, 1=forward, 2=ortho)"
        ))),
    }
}

// ---------------------------------------------------------------------------
// 1. Global Runtime State, Default RNG & Checkpoint Bundles (Symbols 1-15)
// ---------------------------------------------------------------------------

/// Sets the seed of the process-wide default RNG (`torch.manual_seed`).
#[no_mangle]
pub extern "C" fn fire_manual_seed(seed: u64) -> u64 {
    catch_handle(|| Ok(manual_seed(seed)))
}

/// Reseeds the process-wide default RNG with a non-deterministic seed (`torch.seed`).
#[no_mangle]
pub extern "C" fn fire_seed_random() -> u64 {
    catch_handle(|| Ok(seed_random()))
}

/// Returns the seed last supplied to `fire_manual_seed` or `fire_seed_random` (`torch.initial_seed`).
#[no_mangle]
pub extern "C" fn fire_initial_seed() -> u64 {
    catch_handle(|| Ok(initial_seed()))
}

/// Captures the process-wide default RNG state into a 1-D `[16]` `U8` CPU tensor handle (`torch.get_rng_state`).
#[no_mangle]
pub extern "C" fn fire_get_rng_state() -> u64 {
    catch_handle(|| insert_tensor(get_rng_state()?))
}

/// Restores the process-wide default RNG state from a 16-element `U8` tensor handle (`torch.set_rng_state`).
#[no_mangle]
pub extern "C" fn fire_set_rng_state(state_handle: u64) -> i32 {
    catch_status(|| {
        let state = get_tensor(state_handle)?;
        set_rng_state(&state)
    })
}

/// Sets the process-wide default floating-point dtype (`torch.set_default_dtype`).
#[no_mangle]
pub extern "C" fn fire_set_default_dtype(dtype: i32) -> i32 {
    catch_status(|| {
        let dt = decode_dtype(dtype)?;
        set_default_dtype(dt)
    })
}

/// Returns the process-wide default dtype code (`torch.get_default_dtype`).
#[no_mangle]
pub extern "C" fn fire_get_default_dtype() -> i32 {
    catch_i32(|| Ok(encode_dtype(get_default_dtype())))
}

/// Sets the process-wide default compute device (`torch.set_default_device`).
#[no_mangle]
pub extern "C" fn fire_set_default_device(device: i32) -> i32 {
    catch_status(|| {
        let dev = decode_device(device)?;
        set_default_device(dev);
        Ok(())
    })
}

/// Returns the process-wide default compute device code (`torch.get_default_device`).
#[no_mangle]
pub extern "C" fn fire_get_default_device() -> i32 {
    catch_i32(|| Ok(encode_device(get_default_device())))
}

/// Sets the logical CPU thread count (`torch.set_num_threads`).
#[no_mangle]
pub extern "C" fn fire_set_num_threads(threads: usize) -> i32 {
    catch_status(|| set_num_threads(threads))
}

/// Returns the logical CPU thread count (`torch.get_num_threads`), or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_get_num_threads() -> i64 {
    catch_i64(|| {
        i64::try_from(get_num_threads()).map_err(|_| {
            FireError::InvalidArgument("fire_get_num_threads: thread count overflow".into())
        })
    })
}

/// Sets the float32 matrix multiplication precision hint (`0=Highest, 1=High, 2=Medium`).
#[no_mangle]
pub extern "C" fn fire_set_float32_matmul_precision(mode: i32) -> i32 {
    catch_status(|| {
        let prec = match mode {
            0 => Float32MatmulPrecision::Highest,
            1 => Float32MatmulPrecision::High,
            2 => Float32MatmulPrecision::Medium,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown float32 matmul precision mode {mode} (expected 0=Highest, 1=High, 2=Medium)"
                )));
            }
        };
        set_float32_matmul_precision(prec);
        Ok(())
    })
}

/// Returns the float32 matrix multiplication precision hint (`0=Highest, 1=High, 2=Medium`).
#[no_mangle]
pub extern "C" fn fire_get_float32_matmul_precision() -> i32 {
    catch_i32(|| Ok(i32::from(get_float32_matmul_precision() as u8)))
}

/// Saves a Fire Safetensors-backed checkpoint bundle from a pre-encoded UTF-8 JSON manifest and
/// `count` `(name, tensor_handle)` leaves.
///
/// # Safety
/// - `path` and `manifest_json` must be valid NUL-terminated UTF-8 C strings.
/// - `names` and `handles` must be valid for reads of `count` elements when `count > 0`, and each
///   entry in `names` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_checkpoint_save_manifest(
    path: *const c_char,
    manifest_json: *const c_char,
    names: *const *const c_char,
    handles: *const u64,
    count: usize,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `path` is a valid NUL-terminated UTF-8 C string.
        let path_str = unsafe { read_cstr(path, "path")? };
        // SAFETY: Caller guarantees `manifest_json` is a valid NUL-terminated UTF-8 C string.
        let manifest_str = unsafe { read_cstr(manifest_json, "manifest_json")? };
        // SAFETY: Caller guarantees `names` is readable for `count` pointers when `count > 0`.
        let name_ptrs = unsafe { read_slice(names, count, "names")? };
        // SAFETY: Caller guarantees `handles` is readable for `count` handles when `count > 0`.
        let handle_ids = unsafe { read_slice(handles, count, "handles")? };

        let mut decoded_names = Vec::with_capacity(count);
        let mut decoded_tensors = Vec::with_capacity(count);
        for (&np, &hid) in name_ptrs.iter().zip(handle_ids.iter()) {
            // SAFETY: Caller guarantees each string pointer in `names` is valid NUL-terminated UTF-8.
            decoded_names.push(unsafe { read_cstr(np, "names[i]")? });
            decoded_tensors.push(get_tensor(hid)?);
        }
        let pairs: Vec<(&str, &Tensor)> = decoded_names
            .iter()
            .copied()
            .zip(decoded_tensors.iter())
            .collect();
        save_checkpoint_from_json_manifest(Path::new(path_str), manifest_str, &pairs)
    })
}

/// Loads a Fire Safetensors checkpoint bundle (or plain `.safetensors` file) and returns a
/// heap-allocated JSON string `{"manifest": <str>, "tensors": {"t0": <u64_handle>, ...}}`
/// (must be freed with `fire_string_free`).
///
/// # Safety
/// `path` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_checkpoint_load_manifest_json(
    path: *const c_char,
    has_map_location: i32,
    map_device: i32,
) -> *mut c_char {
    catch_cstring(|| {
        // SAFETY: Caller guarantees `path` is a valid NUL-terminated UTF-8 C string.
        let path_str = unsafe { read_cstr(path, "path")? };
        let map_loc = if has_map_location != 0 {
            Some(decode_device(map_device)?)
        } else {
            None
        };
        let (manifest_json, loaded_tensors) =
            load_checkpoint_to_json_manifest(Path::new(path_str), map_loc)?;

        let mut tensors_obj = Map::with_capacity(loaded_tensors.len());
        let mut inserted_ids = Vec::with_capacity(loaded_tensors.len());
        for (name, tensor) in loaded_tensors {
            match insert_tensor(tensor) {
                Ok(h) => {
                    inserted_ids.push(h);
                    tensors_obj.insert(name, Value::from(h));
                }
                Err(err) => {
                    for prev in inserted_ids {
                        let _ = remove_tensor(prev);
                    }
                    return Err(err);
                }
            }
        }
        Ok(json!({
            "manifest": manifest_json,
            "tensors": Value::Object(tensors_obj),
        })
        .to_string())
    })
}

// ---------------------------------------------------------------------------
// 2. Factories, Matrix Helpers, Predicates & Comparisons (Symbols 16-28)
// ---------------------------------------------------------------------------

/// Creates a 2-D identity-diagonal tensor of shape `[n, m]` (`torch.eye`).
#[no_mangle]
pub extern "C" fn fire_eye(n: usize, m: usize, dtype: i32, device: i32) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        insert_tensor(eye(n, Some(m), dt, dev)?)
    })
}

/// Returns a random permutation of integers `0..n` (`gen_handle == 0` uses default RNG).
#[no_mangle]
pub extern "C" fn fire_randperm(n: usize, gen_handle: u64, dtype: i32, device: i32) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        let out = with_gen_or_default(gen_handle, |rng| randperm(n, Some(rng), dt, dev))?;
        insert_tensor(out)
    })
}

/// Evaluates `rand_like` (`0`), `randn_like` (`1`), or `randint_like` (`2`) with optional
/// `dtype`/`device` overrides and optional `gen_handle` (`0` = default RNG).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_rand_like_op(
    op_kind: i32,
    x: u64,
    low: i64,
    high: i64,
    has_dtype: i32,
    dtype: i32,
    has_device: i32,
    device: i32,
    gen_handle: u64,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let dt_opt = if has_dtype != 0 {
            Some(decode_dtype(dtype)?)
        } else {
            None
        };
        let dev_opt = if has_device != 0 {
            Some(decode_device(device)?)
        } else {
            None
        };
        let out = with_gen_or_default(gen_handle, |rng| {
            match op_kind {
            0 => rand_like(&tx, dt_opt, dev_opt, Some(rng)),
            1 => randn_like(&tx, dt_opt, dev_opt, Some(rng)),
            2 => randint_like(&tx, low, high, dt_opt, dev_opt, Some(rng)),
            _ => Err(FireError::InvalidArgument(format!(
                "Unknown fire_rand_like_op op_kind {op_kind} (expected 0=rand_like, 1=randn_like, 2=randint_like)"
            ))),
        }
        })?;
        insert_tensor(out)
    })
}

/// Creates a 1-D tensor of `steps` logarithmically spaced values from `base^start` to `base^end`.
#[no_mangle]
pub extern "C" fn fire_logspace(
    start: f64,
    end: f64,
    steps: usize,
    base: f64,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        insert_tensor(logspace(start, end, steps, base, dt, dev)?)
    })
}

/// Returns `[2, K]` row-major coordinates of the lower (`is_upper == 0`) or upper (`is_upper != 0`)
/// triangular part of a `row x col` matrix with diagonal `offset`.
#[no_mangle]
pub extern "C" fn fire_tri_indices(
    is_upper: i32,
    row: usize,
    col: usize,
    offset: isize,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        let out = if is_upper != 0 {
            triu_indices(row, col, offset, dt, dev)?
        } else {
            tril_indices(row, col, offset, dt, dev)?
        };
        insert_tensor(out)
    })
}

/// Embeds the last dimension of `x` onto the `offset`-th diagonal across `(dim1, dim2)`.
#[no_mangle]
pub extern "C" fn fire_diag_embed(x: u64, offset: isize, dim1: isize, dim2: isize) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        insert_tensor(diag_embed(&tx, offset, dim1, dim2)?)
    })
}

/// Flattens `x` to 1-D and embeds it onto diagonal `offset` of a 2-D matrix (`torch.diagflat`).
#[no_mangle]
pub extern "C" fn fire_diagflat(x: u64, offset: isize) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        insert_tensor(diagflat(&tx, offset)?)
    })
}

/// Converts flat C-order `indices` into coordinate tensors for `shape[0..rank]`, returning a
/// heap-allocated JSON array `[h0, h1, ...]` (must be freed with `fire_string_free`).
///
/// # Safety
/// `shape` must be readable for `rank` `usize` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_unravel_index_json(
    indices: u64,
    shape: *const usize,
    rank: usize,
) -> *mut c_char {
    catch_cstring(|| {
        // SAFETY: Caller guarantees `shape` is readable for `rank` elements when `rank > 0`.
        let dims = unsafe { read_slice(shape, rank, "shape")? };
        let tidx = get_tensor(indices)?;
        let coords = unravel_index(&tidx, dims)?;
        let mut handles = Vec::with_capacity(coords.len());
        for t in coords {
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
        serde_json::to_string(&handles).map_err(|e| {
            for h in &handles {
                let _ = remove_tensor(*h);
            }
            FireError::BackendError(format!(
                "fire_unravel_index_json: failed to serialize handle array: {e}"
            ))
        })
    })
}

/// Evaluates an elementwise predicate/sign op selected by `op_code`:
/// `0=isfinite, 1=isposinf, 2=isneginf, 3=signbit, 4=sgn`.
#[no_mangle]
pub extern "C" fn fire_dropin_pred(op_code: i32, x: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let out = match op_code {
            0 => isfinite(&tx)?,
            1 => isposinf(&tx)?,
            2 => isneginf(&tx)?,
            3 => signbit(&tx)?,
            4 => sgn(&tx)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_dropin_pred op_code {op_code} (expected 0=isfinite, 1=isposinf, 2=isneginf, 3=signbit, 4=sgn)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Broadcasted elementwise logical exclusive-OR returning a `Bool` tensor (`torch.logical_xor`).
#[no_mangle]
pub extern "C" fn fire_logical_xor(a: u64, b: u64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        insert_tensor(logical_xor(&ta, &tb)?)
    })
}

/// Broadcasted elementwise approximate equality returning a `Bool` tensor (`torch.isclose`).
#[no_mangle]
pub extern "C" fn fire_isclose(a: u64, b: u64, rtol: f64, atol: f64, equal_nan: i32) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        insert_tensor(isclose(&ta, &tb, rtol, atol, equal_nan != 0)?)
    })
}

/// Returns `1` if all broadcasted elements of `a` and `b` satisfy `isclose`, `0` otherwise, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_allclose(a: u64, b: u64, rtol: f64, atol: f64, equal_nan: i32) -> i32 {
    catch_i32(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        Ok(i32::from(allclose(&ta, &tb, rtol, atol, equal_nan != 0)?))
    })
}

/// Returns `1` if `a` and `b` have identical shape, dtype, and element values (`torch.equal`), `0` otherwise, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_tensor_equal(a: u64, b: u64) -> i32 {
    catch_i32(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        Ok(i32::from(tensor_equal(&ta, &tb)?))
    })
}

// ---------------------------------------------------------------------------
// 3. Order Statistics, NaN Reductions, Covariance, Elementary Math & Views (Symbols 29-41)
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// 4. Scatter/Segment Reductions, Functional View-Scatters & BLAS (Symbols 42-56)
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// 5. Linear Algebra Extensions (`fire.linalg`, Low-Rank SVD/PCA, LOBPCG) (Symbols 57-75)
// ---------------------------------------------------------------------------

/// Computes the matrix exponential `exp(a)` (`torch.linalg.matrix_exp`).
#[no_mangle]
pub extern "C" fn fire_linalg_matrix_exp(a: u64) -> u64 {
    catch_handle(|| insert_tensor(linalg_matrix_exp(&get_tensor(a)?)?))
}

/// Computes the integer matrix power `a^n` (`torch.linalg.matrix_power`).
#[no_mangle]
pub extern "C" fn fire_linalg_matrix_power(a: u64, n: i64) -> u64 {
    catch_handle(|| insert_tensor(linalg_matrix_power(&get_tensor(a)?, n)?))
}

/// Computes the numerical rank of matrix/batch `a` (`torch.linalg.matrix_rank`).
#[no_mangle]
pub extern "C" fn fire_linalg_matrix_rank(
    a: u64,
    has_atol: i32,
    atol: f64,
    has_rtol: i32,
    rtol: f64,
    hermitian: i32,
) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let atol_opt = (has_atol != 0).then_some(atol);
        let rtol_opt = (has_rtol != 0).then_some(rtol);
        insert_tensor(linalg_matrix_rank(&ta, atol_opt, rtol_opt, hermitian != 0)?)
    })
}

/// Multiplies a chain of `count` tensors with optimal parenthesization (`torch.linalg.multi_dot`).
///
/// # Safety
/// `handles` must be readable for `count` `u64` elements when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_multi_dot(handles: *const u64, count: usize) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `handles` is readable for `count` elements when `count > 0`.
        let hs = unsafe { read_slice(handles, count, "handles")? };
        let tensors = resolve_tensors(hs)?;
        let refs: Vec<&Tensor> = tensors.iter().collect();
        insert_tensor(linalg_multi_dot(&refs)?)
    })
}

/// Computes the batched dot product along `dim` (conjugating `x` for complex inputs; `torch.linalg.vecdot`).
#[no_mangle]
pub extern "C" fn fire_linalg_vecdot(x: u64, y: u64, dim: isize) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let ty = get_tensor(y)?;
        insert_tensor(linalg_vecdot(&tx, &ty, dim)?)
    })
}

/// Computes vector or matrix norm (`torch.linalg.norm`) with optional string `ord` (null/empty = default)
/// and optional `dims[0..ndims]` (`has_dims == 0` => `None`).
///
/// # Safety
/// - `ord` must be null or a valid NUL-terminated UTF-8 C string.
/// - `dims` must be readable for `ndims` `isize` elements when `has_dims != 0 && ndims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_norm(
    a: u64,
    ord: *const c_char,
    dims: *const isize,
    ndims: usize,
    has_dims: i32,
    keepdim: i32,
) -> u64 {
    catch_handle(|| {
        let ord_opt = if ord.is_null() {
            None
        } else {
            // SAFETY: Caller guarantees non-null `ord` is a valid NUL-terminated UTF-8 C string.
            let s = unsafe { read_cstr(ord, "ord")? };
            if s.is_empty() {
                None
            } else {
                Some(s)
            }
        };
        let dims_opt = if has_dims != 0 {
            // SAFETY: Caller guarantees `dims` is readable for `ndims` elements when `ndims > 0`.
            Some(unsafe { read_slice(dims, ndims, "dims")? })
        } else {
            None
        };
        let ta = get_tensor(a)?;
        insert_tensor(linalg_norm(&ta, ord_opt, dims_opt, keepdim != 0)?)
    })
}

/// Computes compact Householder QR `(a_out, tau)` (`torch.geqrf`), returning `a_out` and writing
/// `tau` into `*out_tau` (when non-null).
///
/// # Safety
/// `out_tau` must be null or valid and aligned for writing a single `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_geqrf(a: u64, out_tau: *mut u64) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_tau, "out_tau")?;
        let ta = get_tensor(a)?;
        let (a_out, tau) = geqrf(&ta)?;
        // SAFETY: Caller guarantees `out_tau` is null or writable for one `u64`.
        unsafe { store_primary_and_opt_secondary(a_out, tau, out_tau, "out_tau") }
    })
}

/// Expands compact Householder reflectors `(a, tau)` into the leading `n` columns of orthogonal `Q`
/// (`torch.linalg.householder_product`).
#[no_mangle]
pub extern "C" fn fire_linalg_householder_product(a: u64, tau: u64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let ttau = get_tensor(tau)?;
        insert_tensor(linalg_householder_product(&ta, &ttau)?)
    })
}

/// Multiplies `other` by the orthogonal/unitary Householder matrix `Q` represented by `(a, tau)`
/// (`torch.ormqr`).
#[no_mangle]
pub extern "C" fn fire_ormqr(a: u64, tau: u64, other: u64, left: i32, transpose: i32) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let ttau = get_tensor(tau)?;
        let tother = get_tensor(other)?;
        insert_tensor(ormqr(&ta, &ttau, &tother, left != 0, transpose != 0)?)
    })
}

/// Computes Bunch-Kaufman LDL factorization `(ld, pivots, info)` (`torch.linalg.ldl_factor_ex`),
/// returning `ld` and writing `pivots` and `info` into `*out_pivots` / `*out_info`.
///
/// # Safety
/// `out_pivots` and `out_info` must each be null or distinct, aligned, writable pointers to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_ldl_factor_ex(
    a: u64,
    hermitian: i32,
    out_pivots: *mut u64,
    out_info: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_pivots, "out_pivots")?;
        validate_opt_out_u64(out_info, "out_info")?;
        let ta = get_tensor(a)?;
        let (ld, pivots, info) = linalg_ldl_factor_ex(&ta, hermitian != 0)?;
        // SAFETY: Caller guarantees `out_pivots` and `out_info` are null or valid writable `u64` pointers.
        unsafe {
            store_primary_and_two_opt(
                ld,
                pivots,
                out_pivots,
                "out_pivots",
                info,
                out_info,
                "out_info",
            )
        }
    })
}

/// Solves `A X = B` from a Bunch-Kaufman factorization `(ld, pivots)` (`torch.linalg.ldl_solve`).
#[no_mangle]
pub extern "C" fn fire_linalg_ldl_solve(ld: u64, pivots: u64, b: u64, hermitian: i32) -> u64 {
    catch_handle(|| {
        let tld = get_tensor(ld)?;
        let tpiv = get_tensor(pivots)?;
        let tb = get_tensor(b)?;
        insert_tensor(linalg_ldl_solve(&tld, &tpiv, &tb, hermitian != 0)?)
    })
}

/// Computes checked Cholesky factorization `(L/U, info)` without erroring on non-SPD matrices
/// (`torch.linalg.cholesky_ex`).
///
/// # Safety
/// `out_info` must be null or valid and aligned for writing a single `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_cholesky_ex(a: u64, upper: i32, out_info: *mut u64) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_info, "out_info")?;
        let ta = get_tensor(a)?;
        let (factor, info) = linalg_cholesky_ex(&ta, upper != 0)?;
        // SAFETY: Caller guarantees `out_info` is null or writable for one `u64`.
        unsafe { store_primary_and_opt_secondary(factor, info, out_info, "out_info") }
    })
}

/// Solves `A X = B` given a Cholesky factor `u` (`torch.cholesky_solve`).
#[no_mangle]
pub extern "C" fn fire_cholesky_solve(b: u64, u: u64, upper: i32) -> u64 {
    catch_handle(|| {
        let tb = get_tensor(b)?;
        let tu = get_tensor(u)?;
        insert_tensor(cholesky_solve(&tb, &tu, upper != 0)?)
    })
}

/// Computes compact partial-pivoting LU factorization `(LU, pivots, info)` (`torch.linalg.lu_factor_ex`).
///
/// # Safety
/// `out_pivots` and `out_info` must each be null or distinct, aligned, writable pointers to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_lu_factor_ex(
    a: u64,
    out_pivots: *mut u64,
    out_info: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_pivots, "out_pivots")?;
        validate_opt_out_u64(out_info, "out_info")?;
        let ta = get_tensor(a)?;
        let (lu, pivots, info) = linalg_lu_factor_ex(&ta)?;
        // SAFETY: Caller guarantees `out_pivots` and `out_info` are null or valid writable `u64` pointers.
        unsafe {
            store_primary_and_two_opt(
                lu,
                pivots,
                out_pivots,
                "out_pivots",
                info,
                out_info,
                "out_info",
            )
        }
    })
}

/// Solves `A X = B` (`left != 0`) or `X A = B` (`left == 0`) returning `(solution, info)`
/// without raising on singular slices (`torch.linalg.solve_ex`).
///
/// # Safety
/// `out_info` must be null or valid and aligned for writing a single `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_solve_ex(
    a: u64,
    b: u64,
    left: i32,
    out_info: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_info, "out_info")?;
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        let (sol, info) = linalg_solve_ex(&ta, &tb, left != 0)?;
        // SAFETY: Caller guarantees `out_info` is null or writable for one `u64`.
        unsafe { store_primary_and_opt_secondary(sol, info, out_info, "out_info") }
    })
}

/// Solves the tensor equation `tensordot(a, x) = b` (`torch.linalg.tensorsolve`).
///
/// # Safety
/// `dims` must be readable for `ndims` `isize` elements when `has_dims != 0 && ndims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_tensorsolve(
    a: u64,
    b: u64,
    dims: *const isize,
    ndims: usize,
    has_dims: i32,
) -> u64 {
    catch_handle(|| {
        let dims_opt = if has_dims != 0 {
            // SAFETY: Caller guarantees `dims` is readable for `ndims` elements when `ndims > 0`.
            Some(unsafe { read_slice(dims, ndims, "dims")? })
        } else {
            None
        };
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        insert_tensor(linalg_tensorsolve(&ta, &tb, dims_opt)?)
    })
}

/// Computes the multiplicative inverse tensor of `a` wrt `tensordot(..., ind)` (`torch.linalg.tensorinv`).
#[no_mangle]
pub extern "C" fn fire_linalg_tensorinv(a: u64, ind: usize) -> u64 {
    catch_handle(|| insert_tensor(linalg_tensorinv(&get_tensor(a)?, ind)?))
}

/// Computes randomized low-rank SVD (`is_pca == 0`) or PCA (`is_pca != 0`), returning `U` and
/// writing `S` into `*out_s` and `V` into `*out_v`.
///
/// # Safety
/// `out_s` and `out_v` must each be null or distinct, aligned, writable pointers to a `u64`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_svd_pca_lowrank(
    a: u64,
    has_q: i32,
    q: usize,
    niter: usize,
    is_pca: i32,
    center: i32,
    m_handle: u64,
    out_s: *mut u64,
    out_v: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_s, "out_s")?;
        validate_opt_out_u64(out_v, "out_v")?;
        let ta = get_tensor(a)?;
        let q_opt = (has_q != 0).then_some(q);
        let (u, s, v) = if is_pca != 0 {
            pca_lowrank(&ta, q_opt, center != 0, niter)?
        } else {
            let m_opt = get_opt_tensor(m_handle)?;
            svd_lowrank(&ta, q_opt, niter, m_opt.as_ref())?
        };
        // SAFETY: Caller guarantees `out_s` and `out_v` are null or valid writable `u64` pointers.
        unsafe { store_primary_and_two_opt(u, s, out_s, "out_s", v, out_v, "out_v") }
    })
}

/// Computes `k` largest or smallest eigenpairs of symmetric `A` (optionally generalized `A v = lambda B v`)
/// via LOBPCG (`torch.lobpcg`), returning eigenvalues and writing eigenvectors into `*out_vecs`.
///
/// # Safety
/// `out_vecs` must be null or valid and aligned for writing a single `u64`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_lobpcg(
    a: u64,
    k: usize,
    b_handle: u64,
    x_handle: u64,
    largest: i32,
    tol: f64,
    niter: usize,
    out_vecs: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_vecs, "out_vecs")?;
        let ta = get_tensor(a)?;
        let b_opt = get_opt_tensor(b_handle)?;
        let x_opt = get_opt_tensor(x_handle)?;
        let (vals, vecs) = lobpcg(
            &ta,
            k,
            b_opt.as_ref(),
            x_opt.as_ref(),
            None,
            largest != 0,
            tol,
            niter,
        )?;
        // SAFETY: Caller guarantees `out_vecs` is null or writable for one `u64`.
        unsafe { store_primary_and_opt_secondary(vals, vecs, out_vecs, "out_vecs") }
    })
}

// ---------------------------------------------------------------------------
// 6. Special, Chebyshev, Hermitian FFT, Spectral Windows & Masked Tails (Symbols 76-81)
// ---------------------------------------------------------------------------

/// Evaluates a Wave 11 unary `fire.special` function selected by `op_code`:
/// `0=modified_bessel_i0, 1=modified_bessel_i1, 2=modified_bessel_k0, 3=modified_bessel_k1,
/// 4=scaled_modified_bessel_k0, 5=scaled_modified_bessel_k1, 6=spherical_bessel_j0, 7=airy_ai`.
#[no_mangle]
pub extern "C" fn fire_dropin_special_unary(op_code: i32, x: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let out = match op_code {
            0 => modified_bessel_i0(&tx)?,
            1 => modified_bessel_i1(&tx)?,
            2 => modified_bessel_k0(&tx)?,
            3 => modified_bessel_k1(&tx)?,
            4 => scaled_modified_bessel_k0(&tx)?,
            5 => scaled_modified_bessel_k1(&tx)?,
            6 => spherical_bessel_j0(&tx)?,
            7 => airy_ai(&tx)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_dropin_special_unary op_code {op_code} (expected 0..=7)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Evaluates a Chebyshev polynomial tail of degree tensor `n` at `x` selected by `kind_code`:
/// `0=v, 1=w, 2=shifted_t, 3=shifted_u, 4=shifted_v, 5=shifted_w`.
#[no_mangle]
pub extern "C" fn fire_dropin_chebyshev(kind_code: i32, x: u64, n: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tn = get_tensor(n)?;
        let out = match kind_code {
            0 => chebyshev_polynomial_v(&tx, &tn)?,
            1 => chebyshev_polynomial_w(&tx, &tn)?,
            2 => shifted_chebyshev_polynomial_t(&tx, &tn)?,
            3 => shifted_chebyshev_polynomial_u(&tx, &tn)?,
            4 => shifted_chebyshev_polynomial_v(&tx, &tn)?,
            5 => shifted_chebyshev_polynomial_w(&tx, &tn)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_dropin_chebyshev kind_code {kind_code} (expected 0..=5)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Computes Hermitian 2-D or N-D FFT selected by `op_code` (`0=hfft2, 1=ihfft2, 2=hfftn, 3=ihfftn`)
/// with `norm_code` (`0=backward, 1=forward, 2=ortho`).
///
/// # Safety
/// - `s` must be readable for `s_len` `usize` elements when `s_len > 0`.
/// - `dims` must be readable for `d_len` `isize` elements when `d_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_fft_hermitian(
    op_code: i32,
    x: u64,
    s: *const usize,
    s_len: usize,
    dims: *const isize,
    d_len: usize,
    norm_code: i32,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `s` is readable for `s_len` elements when `s_len > 0`.
        let s_slice = unsafe { read_slice(s, s_len, "s")? };
        // SAFETY: Caller guarantees `dims` is readable for `d_len` elements when `d_len > 0`.
        let d_slice = unsafe { read_slice(dims, d_len, "dims")? };
        let norm = decode_hermitian_fft_norm(norm_code)?;
        let tx = get_tensor(x)?;

        let out = match op_code {
            0 | 1 => {
                let s2 = match s_slice {
                    [] => None,
                    [a, b] => Some([*a, *b]),
                    other => {
                        return Err(FireError::InvalidArgument(format!(
                            "fire_fft_hermitian (2D): s must be empty or length 2, got {}",
                            other.len()
                        )));
                    }
                };
                let d2 = match d_slice {
                    [] => None,
                    [a, b] => Some([*a, *b]),
                    other => {
                        return Err(FireError::InvalidArgument(format!(
                            "fire_fft_hermitian (2D): dims must be empty or length 2, got {}",
                            other.len()
                        )));
                    }
                };
                if op_code == 0 {
                    hfft2(&tx, s2, d2, norm)?
                } else {
                    ihfft2(&tx, s2, d2, norm)?
                }
            }
            2 | 3 => {
                let s_opt = (!s_slice.is_empty()).then_some(s_slice);
                let d_opt = (!d_slice.is_empty()).then_some(d_slice);
                if op_code == 2 {
                    hfftn(&tx, s_opt, d_opt, norm)?
                } else {
                    ihfftn(&tx, s_opt, d_opt, norm)?
                }
            }
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_fft_hermitian op_code {op_code} (expected 0=hfft2, 1=ihfft2, 2=hfftn, 3=ihfftn)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Generates a Wave 11 1-D spectral window selected by `kind_code`:
/// `0=general_cosine` (uses `coeffs[0..coeffs_len]`), `1=nuttall`, `2=general_hamming` (uses `alpha`).
///
/// # Safety
/// `coeffs` must be readable for `coeffs_len` `f64` elements when `kind_code == 0 && coeffs_len > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_signal_window_dropin(
    kind_code: i32,
    m: usize,
    coeffs: *const f64,
    coeffs_len: usize,
    alpha: f64,
    sym: i32,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        let is_sym = sym != 0;
        let out = match kind_code {
            0 => {
                // SAFETY: Caller guarantees `coeffs` is readable for `coeffs_len` elements when `coeffs_len > 0`.
                let a = unsafe { read_slice(coeffs, coeffs_len, "coeffs")? };
                signal_window_general_cosine(m, a, is_sym, dt, dev)?
            }
            1 => signal_window_nuttall(m, is_sym, dt, dev)?,
            2 => signal_window_general_hamming(m, alpha, is_sym, dt, dev)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_signal_window_dropin kind_code {kind_code} (expected 0=general_cosine, 1=nuttall, 2=general_hamming)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Computes `masked_median(x, mask, dim, keepdim)`, returning the data tensor handle and writing
/// the output `Bool` mask handle into `*out_mask` (when non-null).
///
/// # Safety
/// `out_mask` must be null or valid and aligned for writing a single `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_masked_median(
    x: u64,
    mask: u64,
    has_dim: i32,
    dim: isize,
    keepdim: i32,
    out_mask: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_mask, "out_mask")?;
        let tx = get_tensor(x)?;
        let tm = get_tensor(mask)?;
        let dim_opt = (has_dim != 0).then_some(dim);
        let mt = masked_median(&tx, &tm, dim_opt, keepdim != 0)?;
        // SAFETY: Caller guarantees `out_mask` is null or writable for one `u64`.
        unsafe {
            store_primary_and_opt_secondary(
                mt.data().clone(),
                mt.mask().clone(),
                out_mask,
                "out_mask",
            )
        }
    })
}

/// Computes elementwise `masked_logaddexp((a, ma), (b, mb))`, returning the data tensor handle
/// and writing the intersected `Bool` mask handle into `*out_mask` (when non-null).
///
/// # Safety
/// `out_mask` must be null or valid and aligned for writing a single `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_masked_logaddexp(
    a: u64,
    ma: u64,
    b: u64,
    mb: u64,
    out_mask: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_mask, "out_mask")?;
        let m_a = MaskedTensor::new(get_tensor(a)?, get_tensor(ma)?)?;
        let m_b = MaskedTensor::new(get_tensor(b)?, get_tensor(mb)?)?;
        let mt = masked_logaddexp(&m_a, &m_b)?;
        // SAFETY: Caller guarantees `out_mask` is null or writable for one `u64`.
        unsafe {
            store_primary_and_opt_secondary(
                mt.data().clone(),
                mt.mask().clone(),
                out_mask,
                "out_mask",
            )
        }
    })
}
