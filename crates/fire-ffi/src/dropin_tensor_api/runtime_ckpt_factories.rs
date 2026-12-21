//! Global runtime state, default RNG, checkpoint manifest I/O, tensor factories, and predicates.

use std::os::raw::c_char;
use std::path::Path;

use fire_nn::checkpoint_io::{
    load_checkpoint_to_json_manifest, save_checkpoint_from_json_manifest,
};
use fire_tensor::ops::dropin_factories_pred::{
    allclose, diag_embed, diagflat, eye, get_rng_state, isclose, isfinite, isneginf, isposinf,
    logical_xor, logspace, rand_like, randint_like, randn_like, randperm, set_rng_state, sgn,
    signbit, tensor_equal, tril_indices, triu_indices, unravel_index,
};
use fire_tensor::Tensor;
use fire_types::{
    get_default_device, get_default_dtype, get_float32_matmul_precision, get_num_threads,
    initial_seed, manual_seed, seed_random, set_default_device, set_default_dtype,
    set_float32_matmul_precision, set_num_threads, FireError, Float32MatmulPrecision,
};
use serde_json::{json, Map, Value};

use crate::handles::{
    catch_cstring, catch_handle, catch_i32, catch_i64, catch_status, decode_device, decode_dtype,
    encode_device, encode_dtype, get_tensor, insert_tensor, read_cstr, read_slice, remove_tensor,
};
use crate::indexing_api::with_gen_or_default;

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
