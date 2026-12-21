//! Symmetric CUDA and ROCm introspection, VRAM telemetry, per-GPU RNG, NVTX/ROCTX, and NCCL/RCCL.

use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};

use fire_backend::{
    cuda_get_device_properties, cuda_get_rng_state, cuda_get_rng_state_all, cuda_initial_seed,
    cuda_manual_seed, cuda_manual_seed_all, cuda_mem_get_info, cuda_memory_stats,
    cuda_memory_summary, cuda_reset_peak_memory_stats, cuda_set_rng_state, cuda_set_rng_state_all,
    nccl_capabilities, nvtx_is_available, nvtx_mark, nvtx_range_pop, nvtx_range_push,
    rccl_capabilities, rocm_get_device_properties, rocm_get_rng_state, rocm_get_rng_state_all,
    rocm_initial_seed, rocm_manual_seed, rocm_manual_seed_all, rocm_mem_get_info,
    rocm_memory_stats, rocm_memory_summary, rocm_reset_peak_memory_stats, rocm_set_rng_state,
    rocm_set_rng_state_all, roctx_is_available, roctx_mark, roctx_range_pop, roctx_range_push,
};
use fire_types::{FireError, FireResult};
use serde_json::{json, Value};

use super::{b64_decode, b64_encode};
use crate::handles::{
    catch_cstring, catch_i32, catch_status, clear_last_error, read_cstr, read_slice,
    set_last_error_raw, validate_out_ptr, write_out_scalar,
};

/// Executes an infallible-style FFI closure returning `u64`, trapping panics and returning `0`.
fn catch_u64<F>(f: F) -> u64
where
    F: FnOnce() -> u64,
{
    match catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        f()
    })) {
        Ok(v) => v,
        Err(_) => {
            set_last_error_raw("BACKEND_ERROR", "Internal panic caught at FFI boundary");
            0
        }
    }
}

fn validate_disjoint_u64_pair(
    a: *mut u64,
    name_a: &str,
    b: *mut u64,
    name_b: &str,
) -> FireResult<()> {
    validate_out_ptr(a, 1, name_a)?;
    validate_out_ptr(b, 1, name_b)?;
    if (a as usize).abs_diff(b as usize) < std::mem::size_of::<u64>() {
        return Err(FireError::InvalidArgument(format!(
            "Overlapping output pointers for '{name_a}' and '{name_b}'"
        )));
    }
    Ok(())
}

fn parse_rng_states_json(raw: &str, ctx: &str) -> FireResult<Vec<Vec<u8>>> {
    let val: Value = serde_json::from_str(raw)
        .map_err(|e| FireError::InvalidArgument(format!("{ctx}: invalid states JSON: {e}")))?;

    let decode_item = |idx: usize, item: &Value| -> FireResult<Vec<u8>> {
        if let Some(s) = item.as_str() {
            return b64_decode(s);
        }
        if let Some(arr) = item.as_array() {
            let mut bytes = Vec::with_capacity(arr.len());
            for (bidx, bv) in arr.iter().enumerate() {
                let n = bv.as_u64().ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "{ctx}: state[{idx}][{bidx}] must be a byte integer (0..=255)"
                    ))
                })?;
                let byte = u8::try_from(n).map_err(|_| {
                    FireError::InvalidArgument(format!(
                        "{ctx}: state[{idx}][{bidx}] value {n} out of u8 range"
                    ))
                })?;
                bytes.push(byte);
            }
            return Ok(bytes);
        }
        Err(FireError::InvalidArgument(format!(
            "{ctx}: state[{idx}] must be a base64 string or byte array"
        )))
    };

    let arr = if let Some(a) = val.as_array() {
        a
    } else if let Some(obj) = val.as_object() {
        if let Some(a) = obj.get("states_b64").and_then(Value::as_array) {
            a
        } else if let Some(a) = obj.get("states").and_then(Value::as_array) {
            a
        } else {
            return Err(FireError::InvalidArgument(format!(
                "{ctx}: JSON object must contain 'states_b64' or 'states' array"
            )));
        }
    } else {
        return Err(FireError::InvalidArgument(format!(
            "{ctx}: expected JSON array or object with 'states_b64' / 'states'"
        )));
    };

    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        out.push(decode_item(idx, item)?);
    }
    Ok(out)
}

/// Queries hardware properties for `cuda:<ordinal>`, returning JSON (free with `fire_string_free`)
/// or null on error / unavailable driver.
#[no_mangle]
pub extern "C" fn fire_w14_cuda_device_properties_json(ordinal: usize) -> *mut c_char {
    catch_cstring(|| {
        let p = cuda_get_device_properties(ordinal)?;
        Ok(json!({
            "ordinal": p.ordinal,
            "name": p.name,
            "major": p.major,
            "minor": p.minor,
            "total_memory": p.total_memory,
            "multi_processor_count": p.multi_processor_count,
            "max_threads_per_block": p.max_threads_per_block,
            "warp_size": p.warp_size,
        })
        .to_string())
    })
}

/// Queries `(free_bytes, total_bytes)` global VRAM for `cuda:<ordinal>` into `*out_free` and
/// `*out_total`. Returns `0` on success or `-1` on error / unavailable driver.
///
/// # Safety
/// `out_free` and `out_total` must be distinct, aligned, non-null pointers writable for one `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_cuda_mem_get_info(
    ordinal: usize,
    out_free: *mut u64,
    out_total: *mut u64,
) -> i32 {
    catch_status(|| {
        validate_disjoint_u64_pair(out_free, "out_free", out_total, "out_total")?;
        let (free_b, total_b) = cuda_mem_get_info(ordinal)?;
        // SAFETY: Both pointers were validated non-null, aligned, and 8-byte disjoint above.
        unsafe {
            write_out_scalar(out_free, free_b);
            write_out_scalar(out_total, total_b);
        }
        Ok(())
    })
}

/// Returns rich CUDA allocator memory statistics for `cuda:<ordinal>` as JSON (free with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_w14_cuda_memory_stats_json(ordinal: usize) -> *mut c_char {
    catch_cstring(|| {
        let s = cuda_memory_stats(ordinal);
        Ok(json!({
            "allocated_bytes_current": s.allocated_bytes_current,
            "allocated_bytes_peak": s.allocated_bytes_peak,
            "reserved_bytes_current": s.reserved_bytes_current,
            "reserved_bytes_peak": s.reserved_bytes_peak,
            "num_allocs": s.num_allocs,
            "num_frees": s.num_frees,
        })
        .to_string())
    })
}

/// Returns a formatted human-readable CUDA VRAM usage summary table for `cuda:<ordinal>`
/// (free with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_w14_cuda_memory_summary(ordinal: usize) -> *mut c_char {
    catch_cstring(|| Ok(cuda_memory_summary(ordinal)))
}

/// Resets peak allocated and peak reserved VRAM telemetry for `cuda:<ordinal>`.
#[no_mangle]
pub extern "C" fn fire_w14_cuda_reset_peak_memory_stats(ordinal: usize) -> i32 {
    catch_status(|| {
        cuda_reset_peak_memory_stats(ordinal);
        Ok(())
    })
}

/// Seeds the per-device CUDA PRNG for `cuda:<ordinal>`.
#[no_mangle]
pub extern "C" fn fire_w14_cuda_manual_seed(ordinal: usize, seed: u64) -> i32 {
    catch_status(|| {
        cuda_manual_seed(ordinal, seed);
        Ok(())
    })
}

/// Seeds the CUDA PRNG across all discovered/active CUDA ordinals and updates the default seed.
#[no_mangle]
pub extern "C" fn fire_w14_cuda_manual_seed_all(seed: u64) -> i32 {
    catch_status(|| {
        cuda_manual_seed_all(seed);
        Ok(())
    })
}

/// Returns the initial seed for `cuda:<ordinal>`.
#[no_mangle]
pub extern "C" fn fire_w14_cuda_initial_seed(ordinal: usize) -> u64 {
    catch_u64(|| cuda_initial_seed(ordinal))
}

/// Captures the 16-byte serialized RNG state of `cuda:<ordinal>` as JSON
/// `{"bytes":[...],"bytes_b64":"..."}` (free with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_w14_cuda_get_rng_state_json(ordinal: usize) -> *mut c_char {
    catch_cstring(|| {
        let state = cuda_get_rng_state(ordinal);
        Ok(json!({
            "bytes": state,
            "bytes_b64": b64_encode(&state),
        })
        .to_string())
    })
}

/// Restores the 16-byte serialized RNG state of `cuda:<ordinal>` from `ptr[0..len]`.
///
/// # Safety
/// `ptr` must be readable for `len` bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_cuda_set_rng_state(
    ordinal: usize,
    ptr: *const u8,
    len: usize,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `ptr` is readable for `len` bytes when `len > 0`.
        let state = unsafe { read_slice(ptr, len, "ptr")? };
        cuda_set_rng_state(ordinal, state)
    })
}

/// Captures serialized 16-byte RNG states for all discovered/active CUDA ordinals as JSON
/// `{"states":[[...],...],"states_b64":["...",...]}` (free with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_w14_cuda_get_rng_state_all_json() -> *mut c_char {
    catch_cstring(|| {
        let states = cuda_get_rng_state_all();
        let states_b64: Vec<String> = states.iter().map(|s| b64_encode(s)).collect();
        Ok(json!({
            "states": states,
            "states_b64": states_b64,
        })
        .to_string())
    })
}

/// Atomically restores serialized 16-byte CUDA RNG states across ordinals `0..n` from JSON
/// (`{"states_b64":[...]}`, `{"states":[[...]]}`, `["<b64>", ...]`, or `[[u8, ...], ...]`).
///
/// # Safety
/// `states_json_ptr` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_cuda_set_rng_state_all_json(
    states_json_ptr: *const c_char,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `states_json_ptr` is a valid NUL-terminated UTF-8 C string.
        let raw = unsafe { read_cstr(states_json_ptr, "states_json_ptr")? };
        let states = parse_rng_states_json(raw, "fire_w14_cuda_set_rng_state_all_json")?;
        let refs: Vec<&[u8]> = states.iter().map(Vec::as_slice).collect();
        cuda_set_rng_state_all(&refs)
    })
}

/// Pushes a named NVTX profiling range, returning the zero-based nesting depth (`-1` on error).
///
/// # Safety
/// `msg_ptr` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_cuda_nvtx_range_push(msg_ptr: *const c_char) -> i32 {
    catch_i32(|| {
        // SAFETY: Caller guarantees `msg_ptr` is a valid NUL-terminated UTF-8 C string.
        let msg = unsafe { read_cstr(msg_ptr, "msg_ptr")? };
        Ok(nvtx_range_push(msg))
    })
}

/// Pops the most recent NVTX profiling range, returning the zero-based ended depth or `-1` if empty.
#[no_mangle]
pub extern "C" fn fire_w14_cuda_nvtx_range_pop() -> i32 {
    catch_i32(|| Ok(nvtx_range_pop()))
}

/// Emits an instantaneous NVTX profiling marker (`0` on success, `-1` on invalid pointer).
///
/// # Safety
/// `msg_ptr` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_cuda_nvtx_mark(msg_ptr: *const c_char) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `msg_ptr` is a valid NUL-terminated UTF-8 C string.
        let msg = unsafe { read_cstr(msg_ptr, "msg_ptr")? };
        nvtx_mark(msg);
        Ok(())
    })
}

/// Returns NVIDIA NCCL availability, version, collective capability flags, and NVTX availability
/// as JSON (free with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_w14_cuda_nccl_info_json() -> *mut c_char {
    catch_cstring(|| {
        let caps = nccl_capabilities();
        Ok(json!({
            "available": caps.available,
            "version": caps.version,
            "has_all_reduce": caps.has_all_reduce,
            "has_broadcast": caps.has_broadcast,
            "has_all_gather": caps.has_all_gather,
            "has_reduce_scatter": caps.has_reduce_scatter,
            "has_p2p": caps.has_p2p,
            "has_group": caps.has_group,
            "nvtx_available": nvtx_is_available(),
        })
        .to_string())
    })
}

/// Queries hardware properties for `rocm:<ordinal>`, returning JSON (free with `fire_string_free`)
/// or null on error / unavailable driver.
#[no_mangle]
pub extern "C" fn fire_w14_rocm_device_properties_json(ordinal: usize) -> *mut c_char {
    catch_cstring(|| {
        let p = rocm_get_device_properties(ordinal)?;
        Ok(json!({
            "ordinal": p.ordinal,
            "name": p.name,
            "major": p.major,
            "minor": p.minor,
            "total_memory": p.total_memory,
            "multi_processor_count": p.multi_processor_count,
            "max_threads_per_block": p.max_threads_per_block,
            "warp_size": p.warp_size,
        })
        .to_string())
    })
}

/// Queries `(free_bytes, total_bytes)` global VRAM for `rocm:<ordinal>` into `*out_free` and
/// `*out_total`. Returns `0` on success or `-1` on error / unavailable driver.
///
/// # Safety
/// `out_free` and `out_total` must be distinct, aligned, non-null pointers writable for one `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_rocm_mem_get_info(
    ordinal: usize,
    out_free: *mut u64,
    out_total: *mut u64,
) -> i32 {
    catch_status(|| {
        validate_disjoint_u64_pair(out_free, "out_free", out_total, "out_total")?;
        let (free_b, total_b) = rocm_mem_get_info(ordinal)?;
        // SAFETY: Both pointers were validated non-null, aligned, and 8-byte disjoint above.
        unsafe {
            write_out_scalar(out_free, free_b);
            write_out_scalar(out_total, total_b);
        }
        Ok(())
    })
}

/// Returns rich ROCm allocator memory statistics for `rocm:<ordinal>` as JSON (free with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_w14_rocm_memory_stats_json(ordinal: usize) -> *mut c_char {
    catch_cstring(|| {
        let s = rocm_memory_stats(ordinal);
        Ok(json!({
            "allocated_bytes_current": s.allocated_bytes_current,
            "allocated_bytes_peak": s.allocated_bytes_peak,
            "reserved_bytes_current": s.reserved_bytes_current,
            "reserved_bytes_peak": s.reserved_bytes_peak,
            "num_allocs": s.num_allocs,
            "num_frees": s.num_frees,
        })
        .to_string())
    })
}

/// Returns a formatted human-readable ROCm VRAM usage summary table for `rocm:<ordinal>`
/// (free with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_w14_rocm_memory_summary(ordinal: usize) -> *mut c_char {
    catch_cstring(|| Ok(rocm_memory_summary(ordinal)))
}

/// Resets peak allocated and peak reserved VRAM telemetry for `rocm:<ordinal>`.
#[no_mangle]
pub extern "C" fn fire_w14_rocm_reset_peak_memory_stats(ordinal: usize) -> i32 {
    catch_status(|| {
        rocm_reset_peak_memory_stats(ordinal);
        Ok(())
    })
}

/// Seeds the per-device ROCm PRNG for `rocm:<ordinal>`.
#[no_mangle]
pub extern "C" fn fire_w14_rocm_manual_seed(ordinal: usize, seed: u64) -> i32 {
    catch_status(|| {
        rocm_manual_seed(ordinal, seed);
        Ok(())
    })
}

/// Seeds the ROCm PRNG across all discovered/active ROCm ordinals and updates the default seed.
#[no_mangle]
pub extern "C" fn fire_w14_rocm_manual_seed_all(seed: u64) -> i32 {
    catch_status(|| {
        rocm_manual_seed_all(seed);
        Ok(())
    })
}

/// Returns the initial seed for `rocm:<ordinal>`.
#[no_mangle]
pub extern "C" fn fire_w14_rocm_initial_seed(ordinal: usize) -> u64 {
    catch_u64(|| rocm_initial_seed(ordinal))
}

/// Captures the 16-byte serialized RNG state of `rocm:<ordinal>` as JSON
/// `{"bytes":[...],"bytes_b64":"..."}` (free with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_w14_rocm_get_rng_state_json(ordinal: usize) -> *mut c_char {
    catch_cstring(|| {
        let state = rocm_get_rng_state(ordinal);
        Ok(json!({
            "bytes": state,
            "bytes_b64": b64_encode(&state),
        })
        .to_string())
    })
}

/// Restores the 16-byte serialized RNG state of `rocm:<ordinal>` from `ptr[0..len]`.
///
/// # Safety
/// `ptr` must be readable for `len` bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_rocm_set_rng_state(
    ordinal: usize,
    ptr: *const u8,
    len: usize,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `ptr` is readable for `len` bytes when `len > 0`.
        let state = unsafe { read_slice(ptr, len, "ptr")? };
        rocm_set_rng_state(ordinal, state)
    })
}

/// Captures serialized 16-byte RNG states for all discovered/active ROCm ordinals as JSON
/// `{"states":[[...],...],"states_b64":["...",...]}` (free with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_w14_rocm_get_rng_state_all_json() -> *mut c_char {
    catch_cstring(|| {
        let states = rocm_get_rng_state_all();
        let states_b64: Vec<String> = states.iter().map(|s| b64_encode(s)).collect();
        Ok(json!({
            "states": states,
            "states_b64": states_b64,
        })
        .to_string())
    })
}

/// Atomically restores serialized 16-byte ROCm RNG states across ordinals `0..n` from JSON
/// (`{"states_b64":[...]}`, `{"states":[[...]]}`, `["<b64>", ...]`, or `[[u8, ...], ...]`).
///
/// # Safety
/// `states_json_ptr` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_rocm_set_rng_state_all_json(
    states_json_ptr: *const c_char,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `states_json_ptr` is a valid NUL-terminated UTF-8 C string.
        let raw = unsafe { read_cstr(states_json_ptr, "states_json_ptr")? };
        let states = parse_rng_states_json(raw, "fire_w14_rocm_set_rng_state_all_json")?;
        let refs: Vec<&[u8]> = states.iter().map(Vec::as_slice).collect();
        rocm_set_rng_state_all(&refs)
    })
}

/// Pushes a named ROCTX profiling range, returning the zero-based nesting depth (`-1` on error).
///
/// # Safety
/// `msg_ptr` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_rocm_roctx_range_push(msg_ptr: *const c_char) -> i32 {
    catch_i32(|| {
        // SAFETY: Caller guarantees `msg_ptr` is a valid NUL-terminated UTF-8 C string.
        let msg = unsafe { read_cstr(msg_ptr, "msg_ptr")? };
        Ok(roctx_range_push(msg))
    })
}

/// Pops the most recent ROCTX profiling range, returning the zero-based ended depth or `-1` if empty.
#[no_mangle]
pub extern "C" fn fire_w14_rocm_roctx_range_pop() -> i32 {
    catch_i32(|| Ok(roctx_range_pop()))
}

/// Emits an instantaneous ROCTX profiling marker (`0` on success, `-1` on invalid pointer).
///
/// # Safety
/// `msg_ptr` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_rocm_roctx_mark(msg_ptr: *const c_char) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `msg_ptr` is a valid NUL-terminated UTF-8 C string.
        let msg = unsafe { read_cstr(msg_ptr, "msg_ptr")? };
        roctx_mark(msg);
        Ok(())
    })
}

/// Returns AMD RCCL availability, version, collective capability flags, and ROCTX availability
/// as JSON (free with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_w14_rocm_rccl_info_json() -> *mut c_char {
    catch_cstring(|| {
        let caps = rccl_capabilities();
        Ok(json!({
            "available": caps.available,
            "version": caps.version,
            "has_all_reduce": caps.has_all_reduce,
            "has_broadcast": caps.has_broadcast,
            "has_all_gather": caps.has_all_gather,
            "has_reduce_scatter": caps.has_reduce_scatter,
            "has_p2p": caps.has_p2p,
            "has_group": caps.has_group,
            "roctx_available": roctx_is_available(),
        })
        .to_string())
    })
}
