//! Wave 14 C-ABI entrypoints for distributed coordination stores (`InMemoryStore`, `FileStore`,
//! `TCPStore`, `PrefixStore`), extended collectives (`reduce`, `all_reduce_coalesced`,
//! `all_gather_coalesced`, `reduce_scatter_list`, `monitored_barrier`, `split_group`,
//! `new_subgroups`, and variable-length byte collectives), interleaved / zero-bubble pipeline
//! schedule plans, FSDP2 per-parameter sharding with pinned CPU offload & `distribute_tensor`,
//! all 24 new Wave 14 static SSA `GraphBuilder` IR ops, and symmetric CUDA / ROCm device
//! introspection, VRAM telemetry, per-GPU RNG state, NVTX / ROCTX markers, and NCCL / RCCL probes.
//!
//! All `extern "C"` entrypoints trap panics at the FFI boundary, validate raw pointers and lengths
//! before dereferencing, use module-local handle tables without touching `handles.rs`, and clean
//! up partial allocations on error so handles never leak.

use std::collections::{HashMap, VecDeque};
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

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
use fire_distributed::{
    all_gather_bytes, all_gather_coalesced, all_reduce_coalesced, broadcast_bytes,
    distribute_tensor, fully_shard, gather_bytes, monitored_barrier, new_subgroups, recv_bytes,
    reduce, reduce_scatter_list, scatter_bytes, send_bytes, split_group, CPUOffloadPolicy,
    DeviceMesh, DistReduceOp, DistStore, FileStore, Fsdp2Config, Fsdp2Module, InMemoryStore,
    Placement, PrefixStore, ScheduleInterleaved1F1B, ScheduleInterleavedZeroBubble, TCPStore,
    ZeroBubbleEvent, ZeroBubbleScheduleTrace, DEFAULT_STORE_TIMEOUT_MS,
};
use fire_nn::Module;
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, FireError, FireResult};
use serde_json::{json, Value};

use crate::handles::{
    catch_cstring, catch_handle, catch_i32, catch_i64, catch_status, clear_last_error,
    decode_dtype, get_process_group, get_tensor, insert_blob, insert_process_group, insert_tensor,
    read_cstr, read_slice, remove_tensor, set_last_error, set_last_error_raw, validate_out_ptr,
    with_graph_mut, write_out_scalar, write_out_slice,
};

// ---------------------------------------------------------------------------
// Module-Local Handle Tables (DistStore & Fsdp2Module)
// ---------------------------------------------------------------------------

static NEXT_W14_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_w14_id() -> u64 {
    NEXT_W14_ID.fetch_add(1, Ordering::Relaxed)
}

fn store_table() -> &'static Mutex<HashMap<u64, Arc<dyn DistStore>>> {
    static TABLE: OnceLock<Mutex<HashMap<u64, Arc<dyn DistStore>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn insert_store(store: Arc<dyn DistStore>) -> FireResult<u64> {
    let id = next_w14_id();
    let prev = {
        store_table()
            .lock()
            .map_err(|_| {
                FireError::BackendError("Poisoned Wave 14 DistStore registry lock".into())
            })?
            .insert(id, store)
    };
    drop(prev);
    Ok(id)
}

fn get_store(id: u64) -> FireResult<Arc<dyn DistStore>> {
    if id == 0 {
        return Err(FireError::InvalidArgument(
            "Null DistStore handle (0)".into(),
        ));
    }
    // Clone the Arc and drop the registry mutex immediately so blocking store operations
    // (`get` / `wait`) never hold the global lock across threads.
    store_table()
        .lock()
        .map_err(|_| FireError::BackendError("Poisoned Wave 14 DistStore registry lock".into()))?
        .get(&id)
        .cloned()
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown DistStore handle {id}")))
}

fn remove_store(id: u64) -> FireResult<()> {
    if id == 0 {
        return Ok(());
    }
    let removed = {
        store_table()
            .lock()
            .map_err(|_| {
                FireError::BackendError("Poisoned Wave 14 DistStore registry lock".into())
            })?
            .remove(&id)
    };
    // Drop outside the mutex because `TCPStore` master drop joins its accept thread.
    drop(removed);
    Ok(())
}

/// Lightweight parameter-list `Module` wrapper enabling `Fsdp2Module` across the C-ABI boundary.
struct FfiParamModule {
    named_params: Vec<(String, Tensor)>,
}

impl Module for FfiParamModule {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(x.clone())
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.named_params.iter().map(|(_, t)| t.clone()).collect()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.named_params.clone()
    }
}

struct Fsdp2HandleEntry {
    module: Fsdp2Module<FfiParamModule>,
    mixed_precision_dtype: Option<DType>,
}

fn fsdp2_table() -> &'static Mutex<HashMap<u64, Arc<Fsdp2HandleEntry>>> {
    static TABLE: OnceLock<Mutex<HashMap<u64, Arc<Fsdp2HandleEntry>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn insert_fsdp2(entry: Fsdp2HandleEntry) -> FireResult<u64> {
    let id = next_w14_id();
    let prev = {
        fsdp2_table()
            .lock()
            .map_err(|_| FireError::BackendError("Poisoned Wave 14 FSDP2 registry lock".into()))?
            .insert(id, Arc::new(entry))
    };
    drop(prev);
    Ok(id)
}

fn get_fsdp2(id: u64) -> FireResult<Arc<Fsdp2HandleEntry>> {
    if id == 0 {
        return Err(FireError::InvalidArgument(
            "Null Fsdp2Module handle (0)".into(),
        ));
    }
    // Clone the Arc and drop the registry mutex immediately so cross-rank collectives
    // (`unshard`, `post_backward_reduce_scatter`) never deadlock across rank threads.
    fsdp2_table()
        .lock()
        .map_err(|_| FireError::BackendError("Poisoned Wave 14 FSDP2 registry lock".into()))?
        .get(&id)
        .cloned()
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown Fsdp2Module handle {id}")))
}

fn remove_fsdp2(id: u64) -> FireResult<()> {
    if id == 0 {
        return Ok(());
    }
    let removed = {
        fsdp2_table()
            .lock()
            .map_err(|_| FireError::BackendError("Poisoned Wave 14 FSDP2 registry lock".into()))?
            .remove(&id)
    };
    drop(removed);
    Ok(())
}

// ---------------------------------------------------------------------------
// Internal Helpers (Panic Catchers, Pointer Checks, Base64, JSON Parsing)
// ---------------------------------------------------------------------------

/// Executes a fallible FFI closure returning `i64`, returning `i64::MIN` on error or panic so
/// negative values like `-1` remain unambiguous (callers inspect `fire_last_error` on `i64::MIN`).
fn catch_i64_min<F>(f: F) -> i64
where
    F: FnOnce() -> FireResult<i64>,
{
    match catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        f()
    })) {
        Ok(Ok(v)) => v,
        Ok(Err(err)) => {
            set_last_error(&err);
            i64::MIN
        }
        Err(_) => {
            set_last_error_raw("BACKEND_ERROR", "Internal panic caught at FFI boundary");
            i64::MIN
        }
    }
}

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

fn decode_dist_reduce_op(code: i32) -> FireResult<DistReduceOp> {
    match code {
        0 => Ok(DistReduceOp::Sum),
        1 => Ok(DistReduceOp::Avg),
        2 => Ok(DistReduceOp::Min),
        3 => Ok(DistReduceOp::Max),
        4 => Ok(DistReduceOp::Product),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown distributed reduce_op code {code} (expected 0=Sum, 1=Avg, 2=Min, 3=Max, 4=Product)"
        ))),
    }
}

#[inline]
fn decode_opt_vid(id: i64) -> Option<usize> {
    if id < 0 {
        None
    } else {
        Some(id as usize)
    }
}

/// Reads a fixed 2-element `usize` array from a C pointer.
///
/// # Safety
/// `ptr` must be valid and aligned for reads of 2 `usize` elements.
unsafe fn read_array2(ptr: *const usize, name: &str) -> FireResult<[usize; 2]> {
    // SAFETY: Caller guarantees `ptr` is readable for 2 `usize` elements; `read_slice` checks null/align/overflow.
    let s = unsafe { read_slice(ptr, 2, name)? };
    Ok([s[0], s[1]])
}

/// Reads a fixed 3-element `usize` array from a C pointer.
///
/// # Safety
/// `ptr` must be valid and aligned for reads of 3 `usize` elements.
unsafe fn read_array3(ptr: *const usize, name: &str) -> FireResult<[usize; 3]> {
    // SAFETY: Caller guarantees `ptr` is readable for 3 `usize` elements; `read_slice` checks null/align/overflow.
    let s = unsafe { read_slice(ptr, 3, name)? };
    Ok([s[0], s[1], s[2]])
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

/// Inserts every tensor into the global FFI tensor registry atomically, rolling back all inserted
/// handles if any insertion fails.
fn insert_tensors_atomic(tensors: Vec<Tensor>) -> FireResult<Vec<u64>> {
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

/// Inserts optional tensors (`None` -> `0`) atomically, rolling back all non-zero handles on error.
fn insert_opt_tensors_atomic(tensors: Vec<Option<Tensor>>) -> FireResult<Vec<u64>> {
    let mut handles = Vec::with_capacity(tensors.len());
    for opt_t in tensors {
        match opt_t {
            Some(t) => match insert_tensor(t) {
                Ok(h) => handles.push(h),
                Err(err) => {
                    for prev in handles {
                        if prev != 0 {
                            let _ = remove_tensor(prev);
                        }
                    }
                    return Err(err);
                }
            },
            None => handles.push(0),
        }
    }
    Ok(handles)
}

fn b64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= input.len() {
        let n =
            (u32::from(input[i]) << 16) | (u32::from(input[i + 1]) << 8) | u32::from(input[i + 2]);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = u32::from(input[i]) << 16;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = (u32::from(input[i]) << 16) | (u32::from(input[i + 1]) << 8);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push('=');
    }
    out
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn b64_decode(input: &str) -> FireResult<Vec<u8>> {
    let bytes = input.as_bytes();
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    if !bytes.len().is_multiple_of(4) {
        return Err(FireError::InvalidArgument(format!(
            "Invalid base64 length {} (must be a multiple of 4)",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    let (chunks, _) = bytes.as_chunks::<4>();
    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        let is_last = (chunk_idx + 1) * 4 == bytes.len();
        let a = b64_val(chunk[0]).ok_or_else(|| {
            FireError::InvalidArgument(format!("Invalid base64 byte at offset {}", chunk_idx * 4))
        })?;
        let b = b64_val(chunk[1]).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "Invalid base64 byte at offset {}",
                chunk_idx * 4 + 1
            ))
        })?;
        if chunk[2] == b'=' {
            if !is_last || chunk[3] != b'=' {
                return Err(FireError::InvalidArgument(
                    "Invalid base64 padding sequence".into(),
                ));
            }
            out.push((a << 2) | (b >> 4));
        } else {
            let c = b64_val(chunk[2]).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "Invalid base64 byte at offset {}",
                    chunk_idx * 4 + 2
                ))
            })?;
            if chunk[3] == b'=' {
                if !is_last {
                    return Err(FireError::InvalidArgument(
                        "Invalid base64 padding before end of input".into(),
                    ));
                }
                out.push((a << 2) | (b >> 4));
                out.push((b << 4) | (c >> 2));
            } else {
                let d = b64_val(chunk[3]).ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "Invalid base64 byte at offset {}",
                        chunk_idx * 4 + 3
                    ))
                })?;
                out.push((a << 2) | (b >> 4));
                out.push((b << 4) | (c >> 2));
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

fn parse_keys_json(raw: &str, ctx: &str) -> FireResult<Vec<String>> {
    serde_json::from_str::<Vec<String>>(raw)
        .map_err(|e| FireError::InvalidArgument(format!("{ctx}: invalid keys JSON array: {e}")))
}

fn parse_scatter_items_json(raw: &str) -> FireResult<Option<Vec<Vec<u8>>>> {
    let val: Value = serde_json::from_str(raw).map_err(|e| {
        FireError::InvalidArgument(format!(
            "fire_w14_dist_scatter_bytes_json: invalid items_json: {e}"
        ))
    })?;
    if val.is_null() {
        return Ok(None);
    }
    let arr = if let Some(a) = val.as_array() {
        a
    } else if let Some(obj) = val.as_object() {
        let Some(field) = obj.get("items_b64") else {
            return Err(FireError::InvalidArgument(
                "fire_w14_dist_scatter_bytes_json: JSON object must contain 'items_b64'".into(),
            ));
        };
        if field.is_null() {
            return Ok(None);
        }
        field.as_array().ok_or_else(|| {
            FireError::InvalidArgument(
                "fire_w14_dist_scatter_bytes_json: 'items_b64' must be a JSON array or null".into(),
            )
        })?
    } else {
        return Err(FireError::InvalidArgument(
            "fire_w14_dist_scatter_bytes_json: expected JSON array, object with 'items_b64', or null"
                .into(),
        ));
    };

    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let s = item.as_str().ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "fire_w14_dist_scatter_bytes_json: item[{idx}] must be a base64 string"
            ))
        })?;
        out.push(b64_decode(s)?);
    }
    Ok(Some(out))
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

// ===========================================================================
// 1. Distributed Coordination Stores (`DistStore`)
// ===========================================================================

/// Creates an empty in-process [`InMemoryStore`] handle (`0` on error).
#[no_mangle]
pub extern "C" fn fire_w14_store_in_memory_new() -> u64 {
    catch_handle(|| {
        let store: Arc<dyn DistStore> = Arc::new(InMemoryStore::new());
        insert_store(store)
    })
}

/// Creates an empty [`InMemoryStore`] handle with explicit blocking `get` timeout in milliseconds.
#[no_mangle]
pub extern "C" fn fire_w14_store_in_memory_with_timeout_new(timeout_ms: u64) -> u64 {
    catch_handle(|| {
        let eff = if timeout_ms == 0 {
            DEFAULT_STORE_TIMEOUT_MS
        } else {
            timeout_ms
        };
        let store: Arc<dyn DistStore> = Arc::new(InMemoryStore::with_timeout_ms(eff));
        insert_store(store)
    })
}

/// Opens or creates a directory-backed [`FileStore`] at `path_ptr` (`world_size` must be `>= -1`,
/// where `-1` or `0` denotes unspecified), returning an opaque `DistStore` handle (`0` on error).
///
/// # Safety
/// `path_ptr` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_store_file_new(path_ptr: *const c_char, world_size: i32) -> u64 {
    catch_handle(|| {
        if world_size < -1 {
            return Err(FireError::InvalidArgument(format!(
                "fire_w14_store_file_new: world_size must be >= -1, got {world_size}"
            )));
        }
        // SAFETY: Caller guarantees `path_ptr` is a valid NUL-terminated UTF-8 C string.
        let path = unsafe { read_cstr(path_ptr, "path_ptr")? };
        if path.trim().is_empty() {
            return Err(FireError::InvalidArgument(
                "fire_w14_store_file_new: path must be non-empty".into(),
            ));
        }
        let store: Arc<dyn DistStore> = Arc::new(FileStore::new(path)?);
        insert_store(store)
    })
}

/// Creates a [`TCPStore`] server (`is_master != 0`) or client (`is_master == 0`) bound to /
/// connecting to `host_ptr:port` with timeout `timeout_ms` (`0` uses `DEFAULT_STORE_TIMEOUT_MS`).
///
/// When `out_port` is non-null, writes the active bound TCP port (including the OS-assigned
/// ephemeral port when `is_master != 0` and `port == 0`) into `*out_port`.
///
/// # Safety
/// - `host_ptr` must be a valid NUL-terminated UTF-8 C string.
/// - When non-null, `out_port` must be aligned and writable for one `u16`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_store_tcp_new(
    host_ptr: *const c_char,
    port: u16,
    is_master: i32,
    timeout_ms: u64,
    out_port: *mut u16,
) -> u64 {
    catch_handle(|| {
        if !out_port.is_null() {
            validate_out_ptr(out_port, 1, "out_port")?;
        }
        // SAFETY: Caller guarantees `host_ptr` is a valid NUL-terminated UTF-8 C string.
        let host = unsafe { read_cstr(host_ptr, "host_ptr")? };
        let eff_timeout = if timeout_ms == 0 {
            DEFAULT_STORE_TIMEOUT_MS
        } else {
            timeout_ms
        };
        let tcp = TCPStore::new(host, port, None, is_master != 0, eff_timeout)?;
        let actual_port = tcp.port();
        let store: Arc<dyn DistStore> = Arc::new(tcp);
        let handle = insert_store(store)?;
        if !out_port.is_null() {
            // SAFETY: `out_port` was validated non-null and aligned above.
            unsafe { write_out_scalar(out_port, actual_port) };
        }
        Ok(handle)
    })
}

/// Wraps an existing `DistStore` handle in a [`PrefixStore`] namespace (`"{prefix}/{key}"`).
///
/// # Safety
/// `prefix_ptr` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_store_prefix_new(
    prefix_ptr: *const c_char,
    inner_store_id: u64,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `prefix_ptr` is a valid NUL-terminated UTF-8 C string.
        let prefix = unsafe { read_cstr(prefix_ptr, "prefix_ptr")? };
        let inner = get_store(inner_store_id)?;
        let store: Arc<dyn DistStore> = Arc::new(PrefixStore::new(prefix, inner));
        insert_store(store)
    })
}

/// Stores raw bytes `val_ptr[0..val_len]` under `key_ptr` in `store_id` (`0` on success, `-1` on error).
///
/// # Safety
/// - `key_ptr` must be a valid NUL-terminated UTF-8 C string.
/// - `val_ptr` must be readable for `val_len` bytes when `val_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_store_set(
    store_id: u64,
    key_ptr: *const c_char,
    val_ptr: *const u8,
    val_len: usize,
) -> i32 {
    catch_status(|| {
        let store = get_store(store_id)?;
        // SAFETY: Caller guarantees `key_ptr` is a valid NUL-terminated UTF-8 C string.
        let key = unsafe { read_cstr(key_ptr, "key_ptr")? };
        // SAFETY: Caller guarantees `val_ptr` is readable for `val_len` bytes when `val_len > 0`.
        let val = unsafe { read_slice(val_ptr, val_len, "val_ptr")? };
        store.set(key, val)
    })
}

/// Blocking lookup for `key_ptr` in `store_id`, returning an opaque `fire-ffi` blob handle (`0` on
/// error or timeout). Inspect and release the returned blob with `fire_blob_len`, `fire_blob_copy`,
/// and `fire_blob_free` (binary-safe, including empty 0-byte values).
///
/// # Safety
/// `key_ptr` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_store_get(store_id: u64, key_ptr: *const c_char) -> u64 {
    catch_handle(|| {
        let store = get_store(store_id)?;
        // SAFETY: Caller guarantees `key_ptr` is a valid NUL-terminated UTF-8 C string.
        let key = unsafe { read_cstr(key_ptr, "key_ptr")? };
        let bytes = store.get(key)?;
        insert_blob(bytes)
    })
}

/// Non-blocking lookup for `key_ptr` in `store_id`.
///
/// - If present: writes `1` into `*out_found` (when non-null) and returns an opaque blob handle
///   (`> 0`, readable via `fire_blob_len`/`fire_blob_copy`/`fire_blob_free`).
/// - If absent: writes `0` into `*out_found` (when non-null) and returns `0` with no error.
/// - On error: sets `fire_last_error` and returns `0`.
///
/// # Safety
/// - `key_ptr` must be a valid NUL-terminated UTF-8 C string.
/// - When non-null, `out_found` must be aligned and writable for one `i32`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_store_try_get(
    store_id: u64,
    key_ptr: *const c_char,
    out_found: *mut i32,
) -> u64 {
    catch_handle(|| {
        if !out_found.is_null() {
            validate_out_ptr(out_found, 1, "out_found")?;
        }
        let store = get_store(store_id)?;
        // SAFETY: Caller guarantees `key_ptr` is a valid NUL-terminated UTF-8 C string.
        let key = unsafe { read_cstr(key_ptr, "key_ptr")? };
        match store.try_get(key)? {
            Some(bytes) => {
                let blob = insert_blob(bytes)?;
                if !out_found.is_null() {
                    // SAFETY: `out_found` was validated non-null and aligned above.
                    unsafe { write_out_scalar(out_found, 1) };
                }
                Ok(blob)
            }
            None => {
                if !out_found.is_null() {
                    // SAFETY: `out_found` was validated non-null and aligned above.
                    unsafe { write_out_scalar(out_found, 0) };
                }
                Ok(0)
            }
        }
    })
}

/// Atomically adds `amount` to decimal ASCII `i64` key `key_ptr` in `store_id`, returning the new
/// value, or `i64::MIN` on error (check `fire_last_error` when `i64::MIN` is returned).
///
/// # Safety
/// `key_ptr` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_store_add(
    store_id: u64,
    key_ptr: *const c_char,
    amount: i64,
) -> i64 {
    catch_i64_min(|| {
        let store = get_store(store_id)?;
        // SAFETY: Caller guarantees `key_ptr` is a valid NUL-terminated UTF-8 C string.
        let key = unsafe { read_cstr(key_ptr, "key_ptr")? };
        store.add(key, amount)
    })
}

/// Non-blocking check whether all keys in JSON array `keys_json_ptr` exist in `store_id`.
/// Returns `1` if all exist, `0` otherwise, or `-1` on error.
///
/// # Safety
/// `keys_json_ptr` must be a valid NUL-terminated UTF-8 C string containing a JSON string array.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_store_check(store_id: u64, keys_json_ptr: *const c_char) -> i32 {
    catch_i32(|| {
        let store = get_store(store_id)?;
        // SAFETY: Caller guarantees `keys_json_ptr` is a valid NUL-terminated UTF-8 C string.
        let raw = unsafe { read_cstr(keys_json_ptr, "keys_json_ptr")? };
        let keys = parse_keys_json(raw, "fire_w14_store_check")?;
        let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        Ok(i32::from(store.check(&refs)?))
    })
}

/// Blocks until all keys in JSON array `keys_json_ptr` exist in `store_id` or `timeout_ms` elapses.
/// Returns `0` on success or `-1` on error / timeout.
///
/// # Safety
/// `keys_json_ptr` must be a valid NUL-terminated UTF-8 C string containing a JSON string array.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_store_wait(
    store_id: u64,
    keys_json_ptr: *const c_char,
    timeout_ms: u64,
) -> i32 {
    catch_status(|| {
        let store = get_store(store_id)?;
        // SAFETY: Caller guarantees `keys_json_ptr` is a valid NUL-terminated UTF-8 C string.
        let raw = unsafe { read_cstr(keys_json_ptr, "keys_json_ptr")? };
        let keys = parse_keys_json(raw, "fire_w14_store_wait")?;
        let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        store.wait(&refs, timeout_ms)
    })
}

/// Deletes `key_ptr` from `store_id`, returning `1` if deleted, `0` if absent, or `-1` on error.
///
/// # Safety
/// `key_ptr` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_store_delete_key(store_id: u64, key_ptr: *const c_char) -> i32 {
    catch_i32(|| {
        let store = get_store(store_id)?;
        // SAFETY: Caller guarantees `key_ptr` is a valid NUL-terminated UTF-8 C string.
        let key = unsafe { read_cstr(key_ptr, "key_ptr")? };
        Ok(i32::from(store.delete_key(key)?))
    })
}

/// Returns the number of keys stored in `store_id`, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_w14_store_num_keys(store_id: u64) -> i64 {
    catch_i64(|| {
        let store = get_store(store_id)?;
        let n = store.num_keys()?;
        i64::try_from(n).map_err(|_| {
            FireError::InvalidArgument("fire_w14_store_num_keys: count overflows i64".into())
        })
    })
}

/// Releases a `DistStore` handle from the Wave 14 FFI registry.
#[no_mangle]
pub extern "C" fn fire_w14_store_free(store_id: u64) -> i32 {
    catch_status(|| remove_store(store_id))
}

// ===========================================================================
// 2. Extended Collectives on `ProcessGroup`
// ===========================================================================

/// Executes single-destination `reduce` across `pg_id` with `reduce_op` (`0=Sum, 1=Avg, 2=Min,
/// 3=Max, 4=Product`), returning a new tensor handle (`0` on error) containing the reduced result
/// on rank `dst` and an unmodified copy of `tensor_id` on non-destination ranks.
#[no_mangle]
pub extern "C" fn fire_w14_dist_reduce(
    pg_id: u64,
    tensor_id: u64,
    dst: usize,
    reduce_op: i32,
) -> u64 {
    catch_handle(|| {
        let pg = get_process_group(pg_id)?;
        let op = decode_dist_reduce_op(reduce_op)?;
        let inp = get_tensor(tensor_id)?;
        let out = no_grad(|| inp.clone_tensor())?;
        let _ = reduce(&pg, &out, dst, op, false)?;
        insert_tensor(out)
    })
}

/// Executes coalesced `all_reduce_coalesced` across `pg_id` on `tensor_ids_ptr[0..count]` with
/// `reduce_op`, writing `count` newly owned reduced tensor handles into `out_ids_ptr[0..count]`.
/// Returns `0` on success or `-1` on error.
///
/// # Safety
/// - `tensor_ids_ptr` must be readable for `count` `u64` handles when `count > 0`.
/// - `out_ids_ptr` must be aligned and writable for `count` `u64` handles when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_all_reduce_coalesced(
    pg_id: u64,
    tensor_ids_ptr: *const u64,
    count: usize,
    reduce_op: i32,
    out_ids_ptr: *mut u64,
) -> i32 {
    catch_status(|| {
        validate_out_ptr(out_ids_ptr, count, "out_ids_ptr")?;
        let pg = get_process_group(pg_id)?;
        let op = decode_dist_reduce_op(reduce_op)?;
        let cloned = {
            // SAFETY: Caller guarantees `tensor_ids_ptr` is readable for `count` handles.
            let ids = unsafe { read_slice(tensor_ids_ptr, count, "tensor_ids_ptr")? };
            let mut list = Vec::with_capacity(ids.len());
            for &id in ids {
                let t = get_tensor(id)?;
                list.push(no_grad(|| t.clone_tensor())?);
            }
            list
        };
        let _ = all_reduce_coalesced(&pg, &cloned, op, false)?;
        let handles = insert_tensors_atomic(cloned)?;
        // SAFETY: `out_ids_ptr` was validated for `count == handles.len()` `u64` elements above.
        unsafe { write_out_slice(out_ids_ptr, &handles) };
        Ok(())
    })
}

/// Executes coalesced `all_gather_coalesced` across `pg_id` on `tensor_ids_ptr[0..count]`, writing
/// `world_size * count` newly owned tensor handles into `out_ids_ptr` in rank-major order
/// (`out_ids_ptr[rank * count + tensor_idx]`). Returns `0` on success or `-1` on error.
///
/// # Safety
/// - `tensor_ids_ptr` must be readable for `count` `u64` handles when `count > 0`.
/// - `out_ids_ptr` must be aligned and writable for `world_size * count` `u64` handles when non-zero.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_all_gather_coalesced(
    pg_id: u64,
    tensor_ids_ptr: *const u64,
    count: usize,
    out_ids_ptr: *mut u64,
) -> i32 {
    catch_status(|| {
        let pg = get_process_group(pg_id)?;
        let ws = pg.world_size();
        let total = ws.checked_mul(count).ok_or_else(|| {
            FireError::InvalidArgument(
                "fire_w14_dist_all_gather_coalesced: world_size * count overflow".into(),
            )
        })?;
        validate_out_ptr(out_ids_ptr, total, "out_ids_ptr")?;

        let inputs = {
            // SAFETY: Caller guarantees `tensor_ids_ptr` is readable for `count` handles.
            let ids = unsafe { read_slice(tensor_ids_ptr, count, "tensor_ids_ptr")? };
            let mut list = Vec::with_capacity(ids.len());
            for &id in ids {
                list.push(get_tensor(id)?);
            }
            list
        };

        let mut output_lists: Vec<Vec<Tensor>> = Vec::with_capacity(ws);
        for _ in 0..ws {
            let mut row = Vec::with_capacity(inputs.len());
            for t in &inputs {
                row.push(Tensor::zeros(t.dims(), t.dtype(), t.device())?);
            }
            output_lists.push(row);
        }

        let _ = all_gather_coalesced(&pg, &output_lists, &inputs, false)?;
        let flat: Vec<Tensor> = output_lists.into_iter().flatten().collect();
        let handles = insert_tensors_atomic(flat)?;
        // SAFETY: `out_ids_ptr` was validated for `total == handles.len()` `u64` elements above.
        unsafe { write_out_slice(out_ids_ptr, &handles) };
        Ok(())
    })
}

/// Executes list-based `reduce_scatter_list` across `pg_id` over `input_ids_ptr[0..count]`
/// (`count == world_size`) with `reduce_op`, returning a new tensor handle containing this rank's
/// reduced slice (`0` on error).
///
/// # Safety
/// `input_ids_ptr` must be readable for `count` `u64` handles when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_reduce_scatter_list(
    pg_id: u64,
    input_ids_ptr: *const u64,
    count: usize,
    reduce_op: i32,
) -> u64 {
    catch_handle(|| {
        let pg = get_process_group(pg_id)?;
        let op = decode_dist_reduce_op(reduce_op)?;
        // SAFETY: Caller guarantees `input_ids_ptr` is readable for `count` handles.
        let ids = unsafe { read_slice(input_ids_ptr, count, "input_ids_ptr")? };
        if ids.len() != pg.world_size() {
            return Err(FireError::ShapeMismatch(format!(
                "fire_w14_dist_reduce_scatter_list: input count {} does not match world_size {}",
                ids.len(),
                pg.world_size()
            )));
        }
        let mut inputs = Vec::with_capacity(ids.len());
        for &id in ids {
            inputs.push(get_tensor(id)?);
        }
        let my_ref = &inputs[pg.rank()];
        let output = Tensor::zeros(my_ref.dims(), my_ref.dtype(), my_ref.device())?;
        let _ = reduce_scatter_list(&pg, &output, &inputs, op, false)?;
        insert_tensor(output)
    })
}

/// Executes `monitored_barrier` across `pg_id` with explicit timeout `timeout_ms` (`0` on success,
/// `-1` on timeout or error).
#[no_mangle]
pub extern "C" fn fire_w14_dist_monitored_barrier(pg_id: u64, timeout_ms: u64) -> i32 {
    catch_status(|| {
        let pg = get_process_group(pg_id)?;
        monitored_barrier(&pg, timeout_ms)
    })
}

/// Collectives-based `split_group` (`MPI_Comm_split` / `torch.distributed.split_group`).
///
/// - When `has_color != 0`: participates in the subgroup sharing `color` ordered ascending by
///   `(key, parent_rank)`, writes `1` into `*out_in_group` (when non-null), and returns the new
///   `ProcessGroup` handle (`> 0`, freed with `fire_dist_group_free`).
/// - When `has_color == 0`: excludes this rank from all subgroups, writes `0` into `*out_in_group`
///   (when non-null), and returns `0` with no error (`fire_last_error` is empty).
/// - On error: sets `fire_last_error` and returns `0`.
///
/// # Safety
/// When non-null, `out_in_group` must be aligned and writable for one `i32`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_split_group(
    pg_id: u64,
    has_color: i32,
    color: i64,
    key: i64,
    out_in_group: *mut i32,
) -> u64 {
    catch_handle(|| {
        if !out_in_group.is_null() {
            validate_out_ptr(out_in_group, 1, "out_in_group")?;
        }
        let pg = get_process_group(pg_id)?;
        let color_opt = (has_color != 0).then_some(color);
        match split_group(&pg, color_opt, key)? {
            Some(sub_pg) => {
                let handle = insert_process_group(Arc::new(sub_pg))?;
                if !out_in_group.is_null() {
                    // SAFETY: `out_in_group` was validated non-null and aligned above.
                    unsafe { write_out_scalar(out_in_group, 1) };
                }
                Ok(handle)
            }
            None => {
                if !out_in_group.is_null() {
                    // SAFETY: `out_in_group` was validated non-null and aligned above.
                    unsafe { write_out_scalar(out_in_group, 0) };
                }
                Ok(0)
            }
        }
    })
}

/// Partitions `pg_id` into contiguous subgroups of `group_size` ranks and returns a new
/// `ProcessGroup` handle containing this rank (`0` on error; free with `fire_dist_group_free`).
#[no_mangle]
pub extern "C" fn fire_w14_dist_new_subgroups(pg_id: u64, group_size: usize) -> u64 {
    catch_handle(|| {
        let pg = get_process_group(pg_id)?;
        let sub_pg = new_subgroups(&pg, group_size)?;
        insert_process_group(Arc::new(sub_pg))
    })
}

/// Broadcasts variable-length raw bytes `payload_ptr[0..payload_len]` from `src` across `pg_id`,
/// returning a heap-allocated JSON string `{"bytes_b64":"..."}` (free with `fire_string_free`).
///
/// # Safety
/// `payload_ptr` must be readable for `payload_len` bytes when `payload_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_broadcast_bytes_json(
    pg_id: u64,
    payload_ptr: *const u8,
    payload_len: usize,
    src: usize,
) -> *mut c_char {
    catch_cstring(|| {
        let pg = get_process_group(pg_id)?;
        // SAFETY: Caller guarantees `payload_ptr` is readable for `payload_len` bytes when non-zero.
        let payload = unsafe { read_slice(payload_ptr, payload_len, "payload_ptr")? };
        let received = broadcast_bytes(&pg, payload, src)?;
        Ok(json!({ "bytes_b64": b64_encode(&received) }).to_string())
    })
}

/// All-gathers variable-length raw bytes `payload_ptr[0..payload_len]` from every rank in `pg_id`,
/// returning JSON `{"items_b64":["...", ...]}` (free with `fire_string_free`).
///
/// # Safety
/// `payload_ptr` must be readable for `payload_len` bytes when `payload_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_all_gather_bytes_json(
    pg_id: u64,
    payload_ptr: *const u8,
    payload_len: usize,
) -> *mut c_char {
    catch_cstring(|| {
        let pg = get_process_group(pg_id)?;
        // SAFETY: Caller guarantees `payload_ptr` is readable for `payload_len` bytes when non-zero.
        let payload = unsafe { read_slice(payload_ptr, payload_len, "payload_ptr")? };
        let gathered = all_gather_bytes(&pg, payload)?;
        let encoded: Vec<String> = gathered.iter().map(|b| b64_encode(b)).collect();
        Ok(json!({ "items_b64": encoded }).to_string())
    })
}

/// Gathers variable-length raw bytes `payload_ptr[0..payload_len]` onto rank `dst`, returning JSON
/// `{"items_b64":["...", ...]}` on `dst` or `{"items_b64":null}` on non-destination ranks
/// (free with `fire_string_free`).
///
/// # Safety
/// `payload_ptr` must be readable for `payload_len` bytes when `payload_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_gather_bytes_json(
    pg_id: u64,
    payload_ptr: *const u8,
    payload_len: usize,
    dst: usize,
) -> *mut c_char {
    catch_cstring(|| {
        let pg = get_process_group(pg_id)?;
        // SAFETY: Caller guarantees `payload_ptr` is readable for `payload_len` bytes when non-zero.
        let payload = unsafe { read_slice(payload_ptr, payload_len, "payload_ptr")? };
        let maybe_gathered = gather_bytes(&pg, payload, dst)?;
        let items =
            maybe_gathered.map(|list| list.iter().map(|b| b64_encode(b)).collect::<Vec<String>>());
        Ok(json!({ "items_b64": items }).to_string())
    })
}

/// Scatters variable-length raw byte payloads from `src` across `pg_id`, returning JSON
/// `{"bytes_b64":"..."}` (free with `fire_string_free`).
///
/// `items_json_ptr` may be null on non-source ranks; on `src`, it must be a JSON array of base64
/// strings `["...", ...]` or an object `{"items_b64":["...", ...]}` of length `world_size`.
///
/// # Safety
/// When non-null, `items_json_ptr` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_scatter_bytes_json(
    pg_id: u64,
    items_json_ptr: *const c_char,
    src: usize,
) -> *mut c_char {
    catch_cstring(|| {
        let pg = get_process_group(pg_id)?;
        let scatter_list = if items_json_ptr.is_null() {
            None
        } else {
            // SAFETY: Caller guarantees non-null `items_json_ptr` is a valid NUL-terminated UTF-8 C string.
            let raw = unsafe { read_cstr(items_json_ptr, "items_json_ptr")? };
            parse_scatter_items_json(raw)?
        };
        let received = scatter_bytes(&pg, scatter_list.as_deref(), src)?;
        Ok(json!({ "bytes_b64": b64_encode(&received) }).to_string())
    })
}

/// Sends variable-length raw bytes `payload_ptr[0..payload_len]` point-to-point to rank `dst`
/// (`_tag` is reserved for protocol compatibility). Returns `0` on success or `-1` on error.
///
/// # Safety
/// `payload_ptr` must be readable for `payload_len` bytes when `payload_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_send_bytes(
    pg_id: u64,
    payload_ptr: *const u8,
    payload_len: usize,
    dst: usize,
    _tag: u32,
) -> i32 {
    catch_status(|| {
        let pg = get_process_group(pg_id)?;
        // SAFETY: Caller guarantees `payload_ptr` is readable for `payload_len` bytes when non-zero.
        let payload = unsafe { read_slice(payload_ptr, payload_len, "payload_ptr")? };
        send_bytes(&pg, payload, dst)
    })
}

/// Receives a variable-length raw byte payload point-to-point from rank `src` (`_tag` is reserved
/// for protocol compatibility), returning JSON `{"bytes_b64":"..."}` (free with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_w14_dist_recv_bytes_json(pg_id: u64, src: usize, _tag: u32) -> *mut c_char {
    catch_cstring(|| {
        let pg = get_process_group(pg_id)?;
        let received = recv_bytes(&pg, src)?;
        Ok(json!({ "bytes_b64": b64_encode(&received) }).to_string())
    })
}

// ===========================================================================
// 3. Zero-Bubble Pipeline Schedule Plan, FSDP2 + CPUOffloadPolicy, & DTensor
// ===========================================================================

struct InterleavedRankPlan {
    fwd_order: Vec<(usize, usize)>,
    bwd_order: Vec<(usize, usize)>,
    num_warmup: usize,
}

fn build_interleaved_rank_orders(
    num_ranks: usize,
    stages_per_rank: usize,
    rank: usize,
    num_microbatches: usize,
) -> FireResult<InterleavedRankPlan> {
    let total_steps = num_microbatches
        .checked_mul(stages_per_rank)
        .ok_or_else(|| {
            FireError::InvalidArgument(
                "fire_w14_pp_schedule_plan_json: num_microbatches * stages_per_rank overflow"
                    .into(),
            )
        })?;
    let mut fwd_order = Vec::with_capacity(total_steps);
    let mut bwd_order = Vec::with_capacity(total_steps);

    let group_size = num_ranks.max(1);
    let mut mb_start = 0usize;
    while mb_start < num_microbatches {
        let mb_end = (mb_start + group_size).min(num_microbatches);
        for v in 0..stages_per_rank {
            for mb in mb_start..mb_end {
                fwd_order.push((mb, v));
            }
        }
        for v in (0..stages_per_rank).rev() {
            for mb in mb_start..mb_end {
                bwd_order.push((mb, v));
            }
        }
        mb_start = mb_end;
    }

    let first_group_size = num_microbatches.min(group_size);
    let raw_warmup = (stages_per_rank - 1)
        .checked_mul(first_group_size)
        .and_then(|x| x.checked_add(num_ranks - 1 - rank))
        .ok_or_else(|| {
            FireError::InvalidArgument(
                "fire_w14_pp_schedule_plan_json: warmup depth overflow".into(),
            )
        })?;
    let num_warmup = raw_warmup.min(total_steps);
    Ok(InterleavedRankPlan {
        fwd_order,
        bwd_order,
        num_warmup,
    })
}

/// Computes deterministic per-rank interleaved pipeline schedule metadata and zero-bubble trace
/// statistics as a heap-allocated JSON string (free with `fire_string_free`).
///
/// `kind`: `0=Interleaved1F1B`, `1=InterleavedZeroBubble`.
#[no_mangle]
pub extern "C" fn fire_w14_pp_schedule_plan_json(
    kind: i32,
    num_ranks: usize,
    stages_per_rank: usize,
    num_microbatches: usize,
) -> *mut c_char {
    catch_cstring(|| {
        if num_ranks == 0 {
            return Err(FireError::InvalidArgument(
                "fire_w14_pp_schedule_plan_json requires num_ranks >= 1".into(),
            ));
        }
        if stages_per_rank == 0 {
            return Err(FireError::InvalidArgument(
                "fire_w14_pp_schedule_plan_json requires stages_per_rank >= 1".into(),
            ));
        }
        let kind_name = match kind {
            0 => {
                let _ = ScheduleInterleaved1F1B::new(num_microbatches)?;
                "Interleaved1F1B"
            }
            1 => {
                let _ = ScheduleInterleavedZeroBubble::new(num_microbatches)?;
                "InterleavedZeroBubble"
            }
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "fire_w14_pp_schedule_plan_json: unknown kind {kind} (expected 0=Interleaved1F1B, 1=InterleavedZeroBubble)"
                )));
            }
        };
        let total_stages = num_ranks.checked_mul(stages_per_rank).ok_or_else(|| {
            FireError::InvalidArgument(
                "fire_w14_pp_schedule_plan_json: total_stages overflow".into(),
            )
        })?;

        let mut rank_entries = Vec::with_capacity(num_ranks);
        let mut all_b_before_w_valid = true;
        let mut any_deferred_weights = false;
        let mut total_forward = 0usize;
        let mut total_backward_input = 0usize;
        let mut total_backward_weight = 0usize;

        for rank in 0..num_ranks {
            let stage_indices: Vec<usize> =
                (0..stages_per_rank).map(|v| rank + v * num_ranks).collect();
            let InterleavedRankPlan {
                fwd_order,
                bwd_order,
                num_warmup,
            } = build_interleaved_rank_orders(num_ranks, stages_per_rank, rank, num_microbatches)?;
            let total_steps = fwd_order.len();
            let num_steady = total_steps - num_warmup;
            let num_cooldown = bwd_order.len() - num_steady;

            if kind == 0 {
                let mut events = Vec::with_capacity(total_steps * 2);
                for &(mb, v) in &fwd_order[..num_warmup] {
                    events.push(json!({ "op": "F", "mb": mb, "stage": stage_indices[v] }));
                }
                for i in 0..num_steady {
                    let (f_mb, f_v) = fwd_order[num_warmup + i];
                    events.push(json!({ "op": "F", "mb": f_mb, "stage": stage_indices[f_v] }));
                    let (b_mb, b_v) = bwd_order[i];
                    events.push(json!({ "op": "B", "mb": b_mb, "stage": stage_indices[b_v] }));
                }
                for &(b_mb, b_v) in &bwd_order[num_steady..] {
                    events.push(json!({ "op": "B", "mb": b_mb, "stage": stage_indices[b_v] }));
                }
                total_forward += total_steps;
                total_backward_input += total_steps;
                rank_entries.push(json!({
                    "rank": rank,
                    "stage_indices": stage_indices,
                    "num_warmup": num_warmup,
                    "num_steady": num_steady,
                    "num_cooldown": num_cooldown,
                    "total_events": events.len(),
                    "count_forward": total_steps,
                    "count_backward_input": total_steps,
                    "count_backward_weight": 0,
                    "b_before_w_valid": true,
                    "has_deferred_weights": false,
                    "events": events,
                }));
            } else {
                // Exact event trace mirroring `ScheduleInterleavedZeroBubble::step`.
                let w_reserve = num_warmup.max(1);
                let mut w_queue: VecDeque<(usize, usize)> = VecDeque::with_capacity(w_reserve + 2);
                let mut trace = ZeroBubbleScheduleTrace::new();

                for &(mb, v) in &fwd_order[..num_warmup] {
                    trace.events.push(ZeroBubbleEvent::Forward {
                        mb,
                        stage: stage_indices[v],
                    });
                }

                let mut last_bwd_v: Option<usize> = None;
                for i in 0..num_steady {
                    let (f_mb, f_v) = fwd_order[num_warmup + i];
                    trace.events.push(ZeroBubbleEvent::Forward {
                        mb: f_mb,
                        stage: stage_indices[f_v],
                    });
                    let (b_mb, b_v) = bwd_order[i];
                    let b_stage = stage_indices[b_v];
                    trace.events.push(ZeroBubbleEvent::BackwardInput {
                        mb: b_mb,
                        stage: b_stage,
                    });
                    w_queue.push_back((b_mb, b_stage));
                    last_bwd_v = Some(b_v);

                    if w_queue.len() > w_reserve {
                        if let Some((w_mb, w_stage)) = w_queue.pop_front() {
                            trace.events.push(ZeroBubbleEvent::BackwardWeight {
                                mb: w_mb,
                                stage: w_stage,
                            });
                        }
                    }
                }

                for &(b_mb, b_v) in &bwd_order[num_steady..] {
                    if let Some(prev_v) = last_bwd_v {
                        if prev_v != b_v {
                            if let Some((w_mb, w_stage)) = w_queue.pop_front() {
                                trace.events.push(ZeroBubbleEvent::BackwardWeight {
                                    mb: w_mb,
                                    stage: w_stage,
                                });
                            }
                        }
                    }
                    let b_stage = stage_indices[b_v];
                    trace.events.push(ZeroBubbleEvent::BackwardInput {
                        mb: b_mb,
                        stage: b_stage,
                    });
                    w_queue.push_back((b_mb, b_stage));
                    last_bwd_v = Some(b_v);
                }

                while let Some((w_mb, w_stage)) = w_queue.pop_front() {
                    trace.events.push(ZeroBubbleEvent::BackwardWeight {
                        mb: w_mb,
                        stage: w_stage,
                    });
                }

                let count_f = trace.count_forward();
                let count_b = trace.count_backward_input();
                let count_w = trace.count_backward_weight();
                let valid_bw = trace.verify_b_before_w();
                let deferred_w = trace.has_deferred_weights();
                all_b_before_w_valid &= valid_bw;
                any_deferred_weights |= deferred_w;
                total_forward += count_f;
                total_backward_input += count_b;
                total_backward_weight += count_w;

                let events_json: Vec<Value> = trace
                    .events()
                    .iter()
                    .map(|ev| match *ev {
                        ZeroBubbleEvent::Forward { mb, stage } => {
                            json!({ "op": "F", "mb": mb, "stage": stage })
                        }
                        ZeroBubbleEvent::BackwardInput { mb, stage } => {
                            json!({ "op": "B", "mb": mb, "stage": stage })
                        }
                        ZeroBubbleEvent::BackwardWeight { mb, stage } => {
                            json!({ "op": "W", "mb": mb, "stage": stage })
                        }
                    })
                    .collect();

                rank_entries.push(json!({
                    "rank": rank,
                    "stage_indices": stage_indices,
                    "num_warmup": num_warmup,
                    "num_steady": num_steady,
                    "num_cooldown": num_cooldown,
                    "total_events": trace.len(),
                    "count_forward": count_f,
                    "count_backward_input": count_b,
                    "count_backward_weight": count_w,
                    "b_before_w_valid": valid_bw,
                    "has_deferred_weights": deferred_w,
                    "events": events_json,
                }));
            }
        }

        Ok(json!({
            "kind": kind_name,
            "num_ranks": num_ranks,
            "stages_per_rank": stages_per_rank,
            "total_stages": total_stages,
            "num_microbatches": num_microbatches,
            "all_b_before_w_valid": all_b_before_w_valid,
            "any_deferred_weights": any_deferred_weights,
            "total_forward": total_forward,
            "total_backward_input": total_backward_input,
            "total_backward_weight": total_backward_weight,
            "ranks": rank_entries,
        })
        .to_string())
    })
}

/// Creates a per-parameter sharded [`Fsdp2Module`] handle wrapping `param_ids_ptr[0..count]` over
/// `pg_id` with optional host-RAM CPU offloading (`offload_to_cpu != 0`, `pin_memory != 0`) and
/// optional mixed-precision unshard cast dtype (`mixed_precision_dtype < 0` disables casting).
///
/// # Safety
/// `param_ids_ptr` must be readable for `count` `u64` tensor handles when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_fsdp2_new(
    pg_id: u64,
    param_ids_ptr: *const u64,
    count: usize,
    offload_to_cpu: i32,
    pin_memory: i32,
    mixed_precision_dtype: i32,
) -> u64 {
    catch_handle(|| {
        let pg = get_process_group(pg_id)?;
        let mp_dtype = if mixed_precision_dtype < 0 {
            None
        } else {
            let dt = decode_dtype(mixed_precision_dtype)?;
            if !dt.is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "fire_w14_fsdp2_new: mixed_precision_dtype must be floating-point, got {dt}"
                )));
            }
            Some(dt)
        };
        // SAFETY: Caller guarantees `param_ids_ptr` is readable for `count` handles.
        let ids = unsafe { read_slice(param_ids_ptr, count, "param_ids_ptr")? };
        let mut named_params = Vec::with_capacity(ids.len());
        for (idx, &id) in ids.iter().enumerate() {
            named_params.push((format!("param_{idx}"), get_tensor(id)?));
        }

        let offload_policy = if offload_to_cpu != 0 {
            Some(CPUOffloadPolicy {
                pin_memory: pin_memory != 0,
            })
        } else {
            None
        };
        let cfg = Fsdp2Config {
            offload_policy,
            reshard_after_forward: true,
        };
        let module = fully_shard(FfiParamModule { named_params }, pg, cfg)?;
        insert_fsdp2(Fsdp2HandleEntry {
            module,
            mixed_precision_dtype: mp_dtype,
        })
    })
}

/// Unshards all parameters managed by `fsdp_id`, writing newly owned materialized tensor handles
/// into `out_ids_ptr[0..capacity]` and returning the parameter count (or `-1` on error).
///
/// # Safety
/// `out_ids_ptr` must be aligned and writable for `capacity` `u64` handles when non-empty.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_fsdp2_unshard_all(
    fsdp_id: u64,
    out_ids_ptr: *mut u64,
    capacity: usize,
) -> i64 {
    catch_i64(|| {
        let entry = get_fsdp2(fsdp_id)?;
        let num_shards = entry.module.shards().len();
        if num_shards > capacity {
            return Err(FireError::InvalidArgument(format!(
                "fire_w14_fsdp2_unshard_all: capacity ({capacity}) < shard count ({num_shards})"
            )));
        }
        validate_out_ptr(out_ids_ptr, num_shards, "out_ids_ptr")?;
        let unsharded = entry.module.unshard()?;
        let final_tensors = match entry.mixed_precision_dtype {
            Some(dt) => {
                let mut cast_list = Vec::with_capacity(unsharded.len());
                for t in unsharded {
                    if t.dtype() == dt {
                        cast_list.push(t);
                    } else {
                        let req = t.requires_grad();
                        let casted = no_grad(|| t.to_dtype(dt))?;
                        cast_list.push(if req {
                            casted.with_requires_grad(true)
                        } else {
                            casted
                        });
                    }
                }
                cast_list
            }
            None => unsharded,
        };
        let handles = insert_tensors_atomic(final_tensors)?;
        // SAFETY: `out_ids_ptr` was validated for `num_shards == handles.len()` `u64` elements above.
        unsafe { write_out_slice(out_ids_ptr, &handles) };
        i64::try_from(handles.len()).map_err(|_| {
            FireError::InvalidArgument("fire_w14_fsdp2_unshard_all: count overflows i64".into())
        })
    })
}

/// Releases all compute-device full parameter copies in `fsdp_id` back to zero-byte `Device::Meta`.
#[no_mangle]
pub extern "C" fn fire_w14_fsdp2_reshard_all(fsdp_id: u64) -> i32 {
    catch_status(|| {
        let entry = get_fsdp2(fsdp_id)?;
        entry.module.reshard()
    })
}

/// Attaches `grad_ids_ptr[0..count]` (`0` = `None` grad) to each parameter shard in `fsdp_id`,
/// runs `post_backward_reduce_scatter`, and writes each rank's resulting local reduced gradient
/// shard handles (`0` where gradient is `None`) into `out_ids_ptr[0..count]`.
///
/// # Safety
/// - `grad_ids_ptr` must be readable for `count` `u64` handles when `count > 0`.
/// - `out_ids_ptr` must be aligned and writable for `count` `u64` handles when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_fsdp2_reduce_scatter_grads(
    fsdp_id: u64,
    grad_ids_ptr: *const u64,
    count: usize,
    out_ids_ptr: *mut u64,
) -> i32 {
    catch_status(|| {
        let entry = get_fsdp2(fsdp_id)?;
        let shards = entry.module.shards();
        if count != shards.len() {
            return Err(FireError::ShapeMismatch(format!(
                "fire_w14_fsdp2_reduce_scatter_grads: grad count ({count}) != shard count ({})",
                shards.len()
            )));
        }
        validate_out_ptr(out_ids_ptr, count, "out_ids_ptr")?;

        let resolved_grads = {
            // SAFETY: Caller guarantees `grad_ids_ptr` is readable for `count` handles.
            let ids = unsafe { read_slice(grad_ids_ptr, count, "grad_ids_ptr")? };
            let mut list = Vec::with_capacity(ids.len());
            for &id in ids {
                if id == 0 {
                    list.push(None);
                } else {
                    list.push(Some(get_tensor(id)?));
                }
            }
            list
        };

        for (shard, opt_g) in shards.iter().zip(resolved_grads) {
            shard.param().set_grad(opt_g);
        }
        entry.module.post_backward_reduce_scatter()?;

        let grad_shards = entry.module.sharded_grads();
        let handles = insert_opt_tensors_atomic(grad_shards)?;
        // SAFETY: `out_ids_ptr` was validated for `count == handles.len()` `u64` elements above.
        unsafe { write_out_slice(out_ids_ptr, &handles) };
        Ok(())
    })
}

/// Writes handles for this rank's persistent local flat parameter shards (`[shard_len]` each) into
/// `out_ids_ptr[0..capacity]`, returning the shard count (or `-1` on error).
///
/// # Safety
/// `out_ids_ptr` must be aligned and writable for `capacity` `u64` handles when non-empty.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_fsdp2_local_shards(
    fsdp_id: u64,
    out_ids_ptr: *mut u64,
    capacity: usize,
) -> i64 {
    catch_i64(|| {
        let entry = get_fsdp2(fsdp_id)?;
        let shards = entry.module.sharded_params();
        if shards.len() > capacity {
            return Err(FireError::InvalidArgument(format!(
                "fire_w14_fsdp2_local_shards: capacity ({capacity}) < shard count ({})",
                shards.len()
            )));
        }
        validate_out_ptr(out_ids_ptr, shards.len(), "out_ids_ptr")?;
        let handles = insert_tensors_atomic(shards)?;
        // SAFETY: `out_ids_ptr` was validated for `handles.len()` `u64` elements above.
        unsafe { write_out_slice(out_ids_ptr, &handles) };
        i64::try_from(handles.len()).map_err(|_| {
            FireError::InvalidArgument("fire_w14_fsdp2_local_shards: count overflows i64".into())
        })
    })
}

/// Releases an [`Fsdp2Module`] handle from the Wave 14 FFI registry.
#[no_mangle]
pub extern "C" fn fire_w14_fsdp2_free(fsdp_id: u64) -> i32 {
    catch_status(|| remove_fsdp2(fsdp_id))
}

/// Distributes `tensor_id` across a 1D [`DeviceMesh`] built from `pg_id` according to
/// `placement_kind` (`0=Replicate`, `1=Shard(shard_dim)`), returning this rank's local tensor
/// handle (`0` on error).
#[no_mangle]
pub extern "C" fn fire_w14_distribute_tensor(
    pg_id: u64,
    tensor_id: u64,
    placement_kind: i32,
    shard_dim: usize,
) -> u64 {
    catch_handle(|| {
        let pg = get_process_group(pg_id)?;
        let tensor = get_tensor(tensor_id)?;
        let placement = match placement_kind {
            0 => Placement::Replicate,
            1 => Placement::Shard(shard_dim),
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "fire_w14_distribute_tensor: unknown placement_kind {placement_kind} (expected 0=Replicate, 1=Shard)"
                )));
            }
        };
        let mesh = DeviceMesh::new_1d(pg);
        let dt = distribute_tensor(&tensor, &mesh, &[placement])?;
        insert_tensor(dt.into_local())
    })
}

// ===========================================================================
// 4. All 24 New Wave 14 `GraphBuilder` Ops (`fire_w14_graph_*`)
// ===========================================================================

/// Appends `IrOp::GroupedMm` (`offs < 0` / `bias < 0` mean `None`) and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_grouped_mm(
    graph_id: u64,
    a: usize,
    b: usize,
    offs: i64,
    bias: i64,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.grouped_mm(a, b, decode_opt_vid(offs), decode_opt_vid(bias))? as i64)
        })
    })
}

/// Appends `IrOp::ScaledGroupedMm` (`offs < 0` / `bias < 0` mean `None`) and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_scaled_grouped_mm(
    graph_id: u64,
    a: usize,
    b: usize,
    scale_a: usize,
    scale_b: usize,
    offs: i64,
    bias: i64,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.scaled_grouped_mm(
                a,
                b,
                scale_a,
                scale_b,
                decode_opt_vid(offs),
                decode_opt_vid(bias),
            )? as i64)
        })
    })
}

/// Appends `IrOp::RoPE` (`x`, `cos`, `sin`) and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_rope(graph_id: u64, x: usize, cos: usize, sin: usize) -> i64 {
    catch_i64(|| with_graph_mut(graph_id, |g| Ok(g.rope(x, cos, sin)? as i64)))
}

/// Appends `IrOp::LinearCrossEntropy` (`bias < 0` means `None`; `has_ignore_index == 0` means `None`)
/// and returns its `ValueId`, or `-1`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_w14_graph_linear_cross_entropy(
    graph_id: u64,
    hidden: usize,
    weight: usize,
    bias: i64,
    targets: usize,
    has_ignore_index: i32,
    ignore_index: i64,
    label_smoothing: f64,
) -> i64 {
    catch_i64(|| {
        let ign = (has_ignore_index != 0).then_some(ignore_index);
        with_graph_mut(graph_id, |g| {
            Ok(g.linear_cross_entropy(
                hidden,
                weight,
                decode_opt_vid(bias),
                targets,
                ign,
                label_smoothing,
            )? as i64)
        })
    })
}

/// Appends `IrOp::FlexAttention` (`score_mod_code`: `0=Noop, 1=Causal, 2=SlidingWindow, 3=Alibi,
/// 4=Softcap, 5=SoftcapCausal`) and returns its `ValueId`, or `-1`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_w14_graph_flex_attention(
    graph_id: u64,
    q: usize,
    k: usize,
    v: usize,
    score_mod_code: u8,
    param: f64,
    window: usize,
    enable_gqa: i32,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.flex_attention(q, k, v, score_mod_code, param, window, enable_gqa != 0)? as i64)
        })
    })
}

/// Appends `IrOp::ConvTranspose1d` (`bias < 0` means `None`) and returns its `ValueId`, or `-1`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_w14_graph_conv_transpose1d(
    graph_id: u64,
    input: usize,
    weight: usize,
    bias: i64,
    stride: usize,
    padding: usize,
    output_padding: usize,
    dilation: usize,
    groups: usize,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.conv_transpose1d(
                input,
                weight,
                decode_opt_vid(bias),
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            )? as i64)
        })
    })
}

/// Appends `IrOp::ConvTranspose2d` (`bias < 0` means `None`) and returns its `ValueId`, or `-1`.
///
/// # Safety
/// `stride`, `padding`, `output_padding`, and `dilation` must each be readable for 2 `usize`s.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_w14_graph_conv_transpose2d(
    graph_id: u64,
    input: usize,
    weight: usize,
    bias: i64,
    stride: *const usize,
    padding: *const usize,
    output_padding: *const usize,
    dilation: *const usize,
    groups: usize,
) -> i64 {
    catch_i64(|| {
        // SAFETY: Caller guarantees each pointer points to 2 `usize` elements; `read_array2` validates.
        let s = unsafe { read_array2(stride, "stride")? };
        // SAFETY: See above.
        let p = unsafe { read_array2(padding, "padding")? };
        // SAFETY: See above.
        let op = unsafe { read_array2(output_padding, "output_padding")? };
        // SAFETY: See above.
        let d = unsafe { read_array2(dilation, "dilation")? };
        with_graph_mut(graph_id, |g| {
            Ok(
                g.conv_transpose2d(input, weight, decode_opt_vid(bias), s, p, op, d, groups)?
                    as i64,
            )
        })
    })
}

/// Appends `IrOp::ConvTranspose3d` (`bias < 0` means `None`) and returns its `ValueId`, or `-1`.
///
/// # Safety
/// `stride`, `padding`, `output_padding`, and `dilation` must each be readable for 3 `usize`s.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_w14_graph_conv_transpose3d(
    graph_id: u64,
    input: usize,
    weight: usize,
    bias: i64,
    stride: *const usize,
    padding: *const usize,
    output_padding: *const usize,
    dilation: *const usize,
    groups: usize,
) -> i64 {
    catch_i64(|| {
        // SAFETY: Caller guarantees each pointer points to 3 `usize` elements; `read_array3` validates.
        let s = unsafe { read_array3(stride, "stride")? };
        // SAFETY: See above.
        let p = unsafe { read_array3(padding, "padding")? };
        // SAFETY: See above.
        let op = unsafe { read_array3(output_padding, "output_padding")? };
        // SAFETY: See above.
        let d = unsafe { read_array3(dilation, "dilation")? };
        with_graph_mut(graph_id, |g| {
            Ok(
                g.conv_transpose3d(input, weight, decode_opt_vid(bias), s, p, op, d, groups)?
                    as i64,
            )
        })
    })
}

/// Appends `IrOp::InstanceNorm` (`weight < 0` / `bias < 0` mean `None`) and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_instance_norm(
    graph_id: u64,
    input: usize,
    weight: i64,
    bias: i64,
    eps: f32,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.instance_norm(input, decode_opt_vid(weight), decode_opt_vid(bias), eps)? as i64)
        })
    })
}

/// Appends `IrOp::AdaptiveMaxPool2d` targeting `[out_h, out_w]` and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_adaptive_max_pool2d(
    graph_id: u64,
    input: usize,
    out_h: usize,
    out_w: usize,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.adaptive_max_pool2d(input, [out_h, out_w])? as i64)
        })
    })
}

/// Appends `IrOp::AffineGrid` targeting `size_ptr[0..size_len]` and returns its `ValueId`, or `-1`.
///
/// # Safety
/// `size_ptr` must be readable for `size_len` `usize` elements when `size_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_graph_affine_grid(
    graph_id: u64,
    theta: usize,
    size_ptr: *const usize,
    size_len: usize,
    align_corners: i32,
) -> i64 {
    catch_i64(|| {
        // SAFETY: Caller guarantees `size_ptr` is readable for `size_len` elements when non-zero.
        let size_vec = unsafe { read_slice(size_ptr, size_len, "size_ptr")? }.to_vec();
        with_graph_mut(graph_id, |g| {
            Ok(g.affine_grid(theta, size_vec, align_corners != 0)? as i64)
        })
    })
}

/// Appends `IrOp::Cdist` pairwise `p`-norm distance and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_cdist(graph_id: u64, x1: usize, x2: usize, p: f64) -> i64 {
    catch_i64(|| with_graph_mut(graph_id, |g| Ok(g.cdist(x1, x2, p)? as i64)))
}

/// Appends `IrOp::Kron` Kronecker product and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_kron(graph_id: u64, a: usize, b: usize) -> i64 {
    catch_i64(|| with_graph_mut(graph_id, |g| Ok(g.kron(a, b)? as i64)))
}

/// Appends `IrOp::Unfold` sliding-window view and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_unfold(
    graph_id: u64,
    input: usize,
    dim: usize,
    size: usize,
    step: usize,
) -> i64 {
    catch_i64(|| with_graph_mut(graph_id, |g| Ok(g.unfold(input, dim, size, step)? as i64)))
}

/// Appends `IrOp::Cumsum` along `dim` and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_cumsum(graph_id: u64, input: usize, dim: usize) -> i64 {
    catch_i64(|| with_graph_mut(graph_id, |g| Ok(g.cumsum(input, dim)? as i64)))
}

/// Appends `IrOp::Topk` values along `dim` and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_topk(
    graph_id: u64,
    input: usize,
    k: usize,
    dim: usize,
    largest: i32,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(
            graph_id,
            |g| Ok(g.topk(input, k, dim, largest != 0)? as i64),
        )
    })
}

/// Appends `IrOp::ScatterAdd` along `dim` and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_scatter_add(
    graph_id: u64,
    input: usize,
    dim: usize,
    index: usize,
    src: usize,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.scatter_add(input, dim, index, src)? as i64)
        })
    })
}

/// Appends `IrOp::Triu` upper-triangular mask and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_triu(graph_id: u64, input: usize, diagonal: isize) -> i64 {
    catch_i64(|| with_graph_mut(graph_id, |g| Ok(g.triu(input, diagonal)? as i64)))
}

/// Appends `IrOp::Tril` lower-triangular mask and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_tril(graph_id: u64, input: usize, diagonal: isize) -> i64 {
    catch_i64(|| with_graph_mut(graph_id, |g| Ok(g.tril(input, diagonal)? as i64)))
}

/// Appends `IrOp::MaskedFill` and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_masked_fill(
    graph_id: u64,
    input: usize,
    mask: usize,
    value: f64,
) -> i64 {
    catch_i64(|| with_graph_mut(graph_id, |g| Ok(g.masked_fill(input, mask, value)? as i64)))
}

/// Appends `IrOp::Roll` circular shift along `dims_ptr[0..dims_len]` by `shifts_ptr[0..shifts_len]`
/// (pass `dims_len == 0` with `shifts_len == 1` for flat roll) and returns its `ValueId`, or `-1`.
///
/// # Safety
/// - `shifts_ptr` must be readable for `shifts_len` `isize` elements when `shifts_len > 0`.
/// - `dims_ptr` must be readable for `dims_len` `usize` elements when `dims_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_graph_roll(
    graph_id: u64,
    input: usize,
    shifts_ptr: *const isize,
    shifts_len: usize,
    dims_ptr: *const usize,
    dims_len: usize,
) -> i64 {
    catch_i64(|| {
        // SAFETY: Caller guarantees `shifts_ptr` is readable for `shifts_len` elements when non-zero.
        let shifts = unsafe { read_slice(shifts_ptr, shifts_len, "shifts_ptr")? }.to_vec();
        // SAFETY: Caller guarantees `dims_ptr` is readable for `dims_len` elements when non-zero.
        let dims = unsafe { read_slice(dims_ptr, dims_len, "dims_ptr")? }.to_vec();
        with_graph_mut(graph_id, |g| Ok(g.roll(input, shifts, dims)? as i64))
    })
}

/// Appends `IrOp::Flip` reversing elements along `dims_ptr[0..dims_len]` and returns its `ValueId`, or `-1`.
///
/// # Safety
/// `dims_ptr` must be readable for `dims_len` `usize` elements when `dims_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_graph_flip(
    graph_id: u64,
    input: usize,
    dims_ptr: *const usize,
    dims_len: usize,
) -> i64 {
    catch_i64(|| {
        // SAFETY: Caller guarantees `dims_ptr` is readable for `dims_len` elements when non-zero.
        let dims = unsafe { read_slice(dims_ptr, dims_len, "dims_ptr")? }.to_vec();
        with_graph_mut(graph_id, |g| Ok(g.flip(input, dims)? as i64))
    })
}

/// Appends `IrOp::RepeatInterleave` repeating slices `repeats` times along `dim` and returns its
/// `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_repeat_interleave(
    graph_id: u64,
    input: usize,
    repeats: usize,
    dim: usize,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.repeat_interleave(input, repeats, dim)? as i64)
        })
    })
}

/// Appends `IrOp::Addcdiv` (`input + value * tensor1 / tensor2`) and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_addcdiv(
    graph_id: u64,
    input: usize,
    tensor1: usize,
    tensor2: usize,
    value: f64,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.addcdiv(input, tensor1, tensor2, value)? as i64)
        })
    })
}

// ===========================================================================
// 5a. CUDA Introspection, Memory Telemetry, Per-GPU RNG, NVTX & NCCL Probes
// ===========================================================================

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

// ===========================================================================
// 5b. ROCm Introspection, Memory Telemetry, Per-GPU RNG, ROCTX & RCCL Probes
// ===========================================================================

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

// ===========================================================================
// Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use std::ffi::{CStr, CString};
    use std::fs;
    use std::ptr;
    use std::thread;

    use fire_backend::cuda::{
        install_mock_device_properties, install_mock_mem_info, remove_mock_device_properties,
        remove_mock_mem_info, CudaDeviceProperties,
    };
    use fire_backend::rocm::{
        install_mock_rocm_device_properties, install_mock_rocm_mem_info,
        remove_mock_rocm_device_properties, remove_mock_rocm_mem_info, RocmDeviceProperties,
    };
    use fire_types::Device;

    use super::*;
    use crate::compile_api::{
        fire_compiled_free, fire_compiled_run, fire_graph_compile, fire_graph_free,
        fire_graph_input, fire_graph_new, fire_string_free,
    };
    use crate::dist_api::{
        fire_dist_group_free, fire_dist_group_rank, fire_dist_group_world_size,
        fire_dist_init_inproc,
    };
    use crate::handles::fire_last_error;
    use crate::subsystems_api::{fire_blob_copy, fire_blob_free, fire_blob_len};

    fn cstr(s: &str) -> CString {
        CString::new(s).expect("valid CString")
    }

    fn take_cstr(ptr: *mut c_char) -> String {
        assert!(!ptr.is_null(), "expected non-null C string: {}", last_err());
        // SAFETY: `ptr` came from `catch_cstring` (`CString::into_raw`) and is freed below.
        let s = unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned();
        // SAFETY: `ptr` was returned by `catch_cstring`.
        unsafe { fire_string_free(ptr) };
        s
    }

    fn last_err() -> String {
        // SAFETY: `fire_last_error` always returns a valid NUL-terminated thread-local C string.
        unsafe { CStr::from_ptr(fire_last_error()) }
            .to_string_lossy()
            .into_owned()
    }

    fn read_blob(blob: u64) -> Vec<u8> {
        assert_ne!(blob, 0, "expected valid blob handle: {}", last_err());
        let len = fire_blob_len(blob);
        assert!(len >= 0);
        let mut buf = vec![0u8; len as usize];
        // SAFETY: `buf` is writable for `buf.len()` bytes.
        assert_eq!(
            unsafe { fire_blob_copy(blob, buf.as_mut_ptr(), buf.len()) },
            0
        );
        assert_eq!(fire_blob_free(blob), 0);
        buf
    }

    fn make_f32(vals: &[f32], shape: &[usize]) -> u64 {
        insert_tensor(Tensor::from_f32(vals, shape, Device::Cpu).expect("f32")).expect("insert")
    }

    fn make_i32(vals: &[i32], shape: &[usize]) -> u64 {
        insert_tensor(Tensor::from_i32(vals, shape, Device::Cpu).expect("i32")).expect("insert")
    }

    fn make_bool(vals: &[bool], shape: &[usize]) -> u64 {
        insert_tensor(Tensor::from_bool(vals, shape, Device::Cpu).expect("bool")).expect("insert")
    }

    #[test]
    fn base64_roundtrip_and_invalid_inputs() {
        let all_bytes: Vec<u8> = (0u8..=255).collect();
        for case in [
            &[][..],
            &[0u8][..],
            &[1u8, 2][..],
            &[1u8, 2, 3][..],
            &all_bytes[..],
        ] {
            let enc = b64_encode(case);
            let dec = b64_decode(&enc).expect("valid base64");
            assert_eq!(dec, case);
        }
        assert!(b64_decode("abc").is_err());
        assert!(b64_decode("@@@@").is_err());
        assert!(b64_decode("AA=A").is_err());
    }

    #[test]
    fn wave14_stores_in_memory_file_tcp_and_prefix_c_abi() {
        // 1. InMemoryStore + binary & empty value + add + check + wait + delete + PrefixStore
        let mem = fire_w14_store_in_memory_with_timeout_new(2_000);
        assert_ne!(mem, 0);
        assert_eq!(fire_w14_store_num_keys(mem), 0);

        let k_bin = cstr("bin_key");
        let k_empty = cstr("empty_key");
        let k_cnt = cstr("cnt");
        let payload = [0x00u8, 0xFF, 0x42, 0x00, 0x7E];
        // SAFETY: Valid CStrings and byte slices.
        unsafe {
            assert_eq!(
                fire_w14_store_set(mem, k_bin.as_ptr(), payload.as_ptr(), payload.len()),
                0
            );
            assert_eq!(fire_w14_store_set(mem, k_empty.as_ptr(), ptr::null(), 0), 0);
            let b1 = fire_w14_store_get(mem, k_bin.as_ptr());
            assert_eq!(read_blob(b1), payload);
            let b_empty = fire_w14_store_get(mem, k_empty.as_ptr());
            assert!(read_blob(b_empty).is_empty());

            let mut found = -1i32;
            let miss = fire_w14_store_try_get(mem, cstr("absent").as_ptr(), &mut found);
            assert_eq!(miss, 0);
            assert_eq!(found, 0);
            assert!(last_err().is_empty());

            assert_eq!(fire_w14_store_add(mem, k_cnt.as_ptr(), 10), 10);
            assert_eq!(fire_w14_store_add(mem, k_cnt.as_ptr(), -11), -1);
            // Non-integer add returns i64::MIN with fire_last_error set.
            assert_eq!(fire_w14_store_add(mem, k_bin.as_ptr(), 1), i64::MIN);
            assert!(!last_err().is_empty());

            let keys_ok = cstr(r#"["bin_key","empty_key","cnt"]"#);
            let keys_no = cstr(r#"["bin_key","missing"]"#);
            assert_eq!(fire_w14_store_check(mem, keys_ok.as_ptr()), 1);
            assert_eq!(fire_w14_store_check(mem, keys_no.as_ptr()), 0);
            assert_eq!(fire_w14_store_wait(mem, keys_ok.as_ptr(), 500), 0);
            assert_eq!(fire_w14_store_wait(mem, keys_no.as_ptr(), 25), -1);
            assert_eq!(fire_w14_store_num_keys(mem), 3);

            // PrefixStore over InMemoryStore
            let pfx = fire_w14_store_prefix_new(cstr("ns0").as_ptr(), mem);
            assert_ne!(pfx, 0);
            let k_sub = cstr("x");
            assert_eq!(
                fire_w14_store_set(pfx, k_sub.as_ptr(), b"hi".as_ptr(), 2),
                0
            );
            let got = read_blob(fire_w14_store_get(mem, cstr("ns0/x").as_ptr()));
            assert_eq!(got, b"hi");
            assert_eq!(fire_w14_store_delete_key(pfx, k_sub.as_ptr()), 1);
            assert_eq!(fire_w14_store_delete_key(pfx, k_sub.as_ptr()), 0);
            assert_eq!(fire_w14_store_free(pfx), 0);
        }
        assert_eq!(fire_w14_store_free(mem), 0);

        // 2. FileStore
        let tmp_dir = std::env::temp_dir().join(format!(
            "fire_ffi_w14_filestore_{}_{}",
            std::process::id(),
            next_w14_id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        let dir_c = cstr(tmp_dir.to_str().expect("utf8 path"));
        // SAFETY: `dir_c` is a valid CString.
        let fstore = unsafe { fire_w14_store_file_new(dir_c.as_ptr(), -1) };
        assert_ne!(fstore, 0, "file store failed: {}", last_err());
        // SAFETY: Valid CStrings and pointers.
        unsafe {
            assert_eq!(
                fire_w14_store_set(fstore, cstr("k").as_ptr(), b"persisted".as_ptr(), 9),
                0
            );
            assert_eq!(
                read_blob(fire_w14_store_get(fstore, cstr("k").as_ptr())),
                b"persisted"
            );
        }
        assert_eq!(fire_w14_store_free(fstore), 0);
        let _ = fs::remove_dir_all(&tmp_dir);

        // 3. TCPStore (ephemeral master + client)
        let host = cstr("127.0.0.1");
        let mut bound_port: u16 = 0;
        // SAFETY: Valid CString and writable `u16`.
        let master = unsafe { fire_w14_store_tcp_new(host.as_ptr(), 0, 1, 3_000, &mut bound_port) };
        assert_ne!(master, 0, "tcp master failed: {}", last_err());
        assert!(bound_port > 0);
        // SAFETY: Valid CString and null optional `out_port`.
        let client =
            unsafe { fire_w14_store_tcp_new(host.as_ptr(), bound_port, 0, 3_000, ptr::null_mut()) };
        assert_ne!(client, 0, "tcp client failed: {}", last_err());
        // SAFETY: Valid CStrings and byte slice.
        unsafe {
            assert_eq!(
                fire_w14_store_set(client, cstr("tcp_k").as_ptr(), b"ok_tcp".as_ptr(), 6),
                0
            );
            assert_eq!(
                read_blob(fire_w14_store_get(master, cstr("tcp_k").as_ptr())),
                b"ok_tcp"
            );
            assert_eq!(fire_w14_store_add(client, cstr("tcp_c").as_ptr(), 7), 7);
            assert_eq!(fire_w14_store_add(master, cstr("tcp_c").as_ptr(), 5), 12);
        }
        assert_eq!(fire_w14_store_free(client), 0);
        assert_eq!(fire_w14_store_free(master), 0);
    }

    #[test]
    fn wave14_extended_collectives_and_byte_collectives_c_abi() {
        let mut pgs = [0u64; 2];
        // SAFETY: `pgs` is writable for 2 `u64`s.
        assert_eq!(unsafe { fire_dist_init_inproc(2, pgs.as_mut_ptr()) }, 0);

        let handles: Vec<_> = pgs
            .iter()
            .copied()
            .map(|pg| {
                thread::spawn(move || {
                    let r = fire_dist_group_rank(pg) as usize;
                    assert_eq!(fire_w14_dist_monitored_barrier(pg, 3_000), 0);

                    // reduce to dst=0 (Sum)
                    let t = make_f32(&[(r + 1) as f32, (r + 1) as f32 * 2.0], &[2]);
                    let red = fire_w14_dist_reduce(pg, t, 0, 0);
                    assert_ne!(red, 0);
                    let red_v = get_tensor(red).expect("red").to_f32_vec().expect("v");
                    if r == 0 {
                        assert_eq!(red_v, vec![3.0, 6.0]);
                    } else {
                        assert_eq!(red_v, vec![2.0, 4.0]);
                    }

                    // all_reduce_coalesced (Sum)
                    let ta = make_f32(&[r as f32 + 1.0], &[1]);
                    let tb = make_f32(&[r as f32 + 10.0], &[1]);
                    let ins = [ta, tb];
                    let mut ar_out = [0u64; 2];
                    // SAFETY: Valid 2-element arrays.
                    assert_eq!(
                        unsafe {
                            fire_w14_dist_all_reduce_coalesced(
                                pg,
                                ins.as_ptr(),
                                2,
                                0,
                                ar_out.as_mut_ptr(),
                            )
                        },
                        0
                    );
                    assert_eq!(
                        get_tensor(ar_out[0]).expect("a0").to_f32_vec().expect("v"),
                        vec![3.0]
                    );
                    assert_eq!(
                        get_tensor(ar_out[1]).expect("a1").to_f32_vec().expect("v"),
                        vec![21.0]
                    );

                    // all_gather_coalesced: world_size(2) * count(2) = 4 outputs
                    let mut ag_out = [0u64; 4];
                    // SAFETY: `ins` has 2 elements, `ag_out` has 4 elements.
                    assert_eq!(
                        unsafe {
                            fire_w14_dist_all_gather_coalesced(
                                pg,
                                ins.as_ptr(),
                                2,
                                ag_out.as_mut_ptr(),
                            )
                        },
                        0
                    );
                    assert_eq!(
                        get_tensor(ag_out[0])
                            .expect("r0t0")
                            .to_f32_vec()
                            .expect("v"),
                        vec![1.0]
                    );
                    assert_eq!(
                        get_tensor(ag_out[3])
                            .expect("r1t1")
                            .to_f32_vec()
                            .expect("v"),
                        vec![11.0]
                    );

                    // reduce_scatter_list (Sum)
                    let rs0 = make_f32(&[(r + 1) as f32, 1.0], &[2]);
                    let rs1 = make_f32(&[(r + 1) as f32 * 5.0], &[1]);
                    let rs_in = [rs0, rs1];
                    // SAFETY: `rs_in` has 2 elements == world_size.
                    let rs_h =
                        unsafe { fire_w14_dist_reduce_scatter_list(pg, rs_in.as_ptr(), 2, 0) };
                    assert_ne!(rs_h, 0);
                    if r == 0 {
                        assert_eq!(
                            get_tensor(rs_h).expect("rs0").to_f32_vec().expect("v"),
                            vec![3.0, 2.0]
                        );
                    } else {
                        assert_eq!(
                            get_tensor(rs_h).expect("rs1").to_f32_vec().expect("v"),
                            vec![15.0]
                        );
                    }

                    // split_group (rank 0 included in color=7, rank 1 excluded)
                    let mut in_group = -1i32;
                    // SAFETY: `&mut in_group` is a valid writable `i32`.
                    let split_pg = unsafe {
                        fire_w14_dist_split_group(pg, i32::from(r == 0), 7, 0, &mut in_group)
                    };
                    if r == 0 {
                        assert_eq!(in_group, 1);
                        assert_ne!(split_pg, 0);
                        assert_eq!(fire_dist_group_world_size(split_pg), 1);
                        assert_eq!(fire_dist_group_free(split_pg), 0);
                    } else {
                        assert_eq!(in_group, 0);
                        assert_eq!(split_pg, 0);
                        assert!(last_err().is_empty());
                    }

                    // new_subgroups(group_size = 1)
                    let sub_pg = fire_w14_dist_new_subgroups(pg, 1);
                    assert_ne!(sub_pg, 0);
                    assert_eq!(fire_dist_group_world_size(sub_pg), 1);
                    assert_eq!(fire_dist_group_free(sub_pg), 0);

                    // Byte collectives: broadcast, all_gather, gather, scatter, send/recv
                    let msg = format!("rank_{r}_msg");
                    // SAFETY: Valid slice pointers.
                    let bc_json = take_cstr(unsafe {
                        fire_w14_dist_broadcast_bytes_json(pg, msg.as_ptr(), msg.len(), 1)
                    });
                    let bc_val: Value = serde_json::from_str(&bc_json).expect("json");
                    assert_eq!(
                        b64_decode(bc_val["bytes_b64"].as_str().expect("b64")).expect("dec"),
                        b"rank_1_msg"
                    );

                    // SAFETY: Valid slice pointers.
                    let ag_json = take_cstr(unsafe {
                        fire_w14_dist_all_gather_bytes_json(pg, msg.as_ptr(), msg.len())
                    });
                    let ag_val: Value = serde_json::from_str(&ag_json).expect("json");
                    let ag_arr = ag_val["items_b64"].as_array().expect("arr");
                    assert_eq!(ag_arr.len(), 2);
                    assert_eq!(
                        b64_decode(ag_arr[0].as_str().expect("s")).expect("dec"),
                        b"rank_0_msg"
                    );
                    assert_eq!(
                        b64_decode(ag_arr[1].as_str().expect("s")).expect("dec"),
                        b"rank_1_msg"
                    );

                    // SAFETY: Valid slice pointers.
                    let g_json = take_cstr(unsafe {
                        fire_w14_dist_gather_bytes_json(pg, msg.as_ptr(), msg.len(), 0)
                    });
                    let g_val: Value = serde_json::from_str(&g_json).expect("json");
                    if r == 0 {
                        assert_eq!(g_val["items_b64"].as_array().expect("arr").len(), 2);
                    } else {
                        assert!(g_val["items_b64"].is_null());
                    }

                    let sc_items =
                        cstr(&json!([b64_encode(b"to_r0"), b64_encode(b"to_r1")]).to_string());
                    // SAFETY: Valid CString on rank 0, null on rank 1.
                    let sc_json = take_cstr(unsafe {
                        fire_w14_dist_scatter_bytes_json(
                            pg,
                            if r == 0 {
                                sc_items.as_ptr()
                            } else {
                                ptr::null()
                            },
                            0,
                        )
                    });
                    let sc_val: Value = serde_json::from_str(&sc_json).expect("json");
                    let expected_sc = if r == 0 { b"to_r0" } else { b"to_r1" };
                    assert_eq!(
                        b64_decode(sc_val["bytes_b64"].as_str().expect("s")).expect("dec"),
                        expected_sc
                    );

                    if r == 0 {
                        let p2p = b"p2p_payload";
                        // SAFETY: Valid slice pointer.
                        assert_eq!(
                            unsafe { fire_w14_dist_send_bytes(pg, p2p.as_ptr(), p2p.len(), 1, 0) },
                            0
                        );
                    } else {
                        let r_json = take_cstr(fire_w14_dist_recv_bytes_json(pg, 0, 0));
                        let r_val: Value = serde_json::from_str(&r_json).expect("json");
                        assert_eq!(
                            b64_decode(r_val["bytes_b64"].as_str().expect("s")).expect("dec"),
                            b"p2p_payload"
                        );
                    }

                    for h in [
                        t, red, ta, tb, ar_out[0], ar_out[1], ag_out[0], ag_out[1], ag_out[2],
                        ag_out[3], rs0, rs1, rs_h,
                    ] {
                        let _ = remove_tensor(h);
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().expect("rank thread panicked");
        }
        for pg in pgs {
            assert_eq!(fire_dist_group_free(pg), 0);
        }
    }

    #[test]
    fn wave14_pp_schedule_fsdp2_and_distribute_tensor_c_abi() {
        // 1. PP schedule plans (Interleaved1F1B & InterleavedZeroBubble)
        let p1f1b = take_cstr(fire_w14_pp_schedule_plan_json(0, 2, 2, 4));
        let v0: Value = serde_json::from_str(&p1f1b).expect("1f1b json");
        assert_eq!(v0["kind"].as_str(), Some("Interleaved1F1B"));
        assert_eq!(v0["total_stages"].as_u64(), Some(4));
        assert_eq!(v0["total_forward"].as_u64(), Some(16));
        assert_eq!(v0["total_backward_weight"].as_u64(), Some(0));

        let pzb = take_cstr(fire_w14_pp_schedule_plan_json(1, 2, 2, 4));
        let v1: Value = serde_json::from_str(&pzb).expect("zb json");
        assert_eq!(v1["kind"].as_str(), Some("InterleavedZeroBubble"));
        assert_eq!(v1["all_b_before_w_valid"].as_bool(), Some(true));
        assert_eq!(v1["any_deferred_weights"].as_bool(), Some(true));
        assert_eq!(v1["total_forward"].as_u64(), Some(16));
        assert_eq!(v1["total_backward_input"].as_u64(), Some(16));
        assert_eq!(v1["total_backward_weight"].as_u64(), Some(16));

        // 2. FSDP2 with pinned CPU offload + distribute_tensor across 2 inproc ranks
        let mut pgs = [0u64; 2];
        // SAFETY: `pgs` is writable for 2 `u64`s.
        assert_eq!(unsafe { fire_dist_init_inproc(2, pgs.as_mut_ptr()) }, 0);

        let workers: Vec<_> = pgs
            .iter()
            .copied()
            .map(|pg| {
                thread::spawn(move || {
                    let r = fire_dist_group_rank(pg) as usize;
                    let p0 = if r == 0 {
                        make_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2])
                    } else {
                        make_f32(&[-9.0, -9.0, -9.0, -9.0], &[2, 2])
                    };
                    let p1 = make_f32(&[5.0, 6.0], &[2]);
                    let params = [p0, p1];
                    // SAFETY: `params` is readable for 2 handles.
                    let fsdp = unsafe { fire_w14_fsdp2_new(pg, params.as_ptr(), 2, 1, 1, -1) };
                    assert_ne!(fsdp, 0, "fsdp2_new failed: {}", last_err());

                    let mut shards = [0u64; 2];
                    // SAFETY: `shards` is writable for 2 handles.
                    assert_eq!(
                        unsafe { fire_w14_fsdp2_local_shards(fsdp, shards.as_mut_ptr(), 2) },
                        2
                    );
                    assert!(get_tensor(shards[0]).expect("s0").is_pinned());
                    assert_eq!(get_tensor(shards[0]).expect("s0").dims(), &[2]);
                    assert_eq!(get_tensor(shards[1]).expect("s1").dims(), &[1]);

                    let mut unsharded = [0u64; 2];
                    // SAFETY: `unsharded` is writable for 2 handles.
                    assert_eq!(
                        unsafe { fire_w14_fsdp2_unshard_all(fsdp, unsharded.as_mut_ptr(), 2) },
                        2
                    );
                    assert_eq!(
                        get_tensor(unsharded[0])
                            .expect("u0")
                            .to_f32_vec()
                            .expect("v"),
                        vec![1.0, 2.0, 3.0, 4.0]
                    );

                    // Reduce-scatter gradients across 2 ranks (Avg)
                    let g0 = make_f32(&[(r + 1) as f32; 4], &[2, 2]);
                    let g1 = make_f32(&[2.0 * (r + 1) as f32; 2], &[2]);
                    let grads = [g0, g1];
                    let mut out_g = [0u64; 2];
                    // SAFETY: `grads` and `out_g` are valid 2-element arrays.
                    assert_eq!(
                        unsafe {
                            fire_w14_fsdp2_reduce_scatter_grads(
                                fsdp,
                                grads.as_ptr(),
                                2,
                                out_g.as_mut_ptr(),
                            )
                        },
                        0
                    );
                    assert_eq!(
                        get_tensor(out_g[0]).expect("og0").to_f32_vec().expect("v"),
                        vec![1.5, 1.5]
                    );
                    assert_eq!(
                        get_tensor(out_g[1]).expect("og1").to_f32_vec().expect("v"),
                        vec![3.0]
                    );
                    assert_eq!(fire_w14_fsdp2_reshard_all(fsdp), 0);
                    assert_eq!(fire_w14_fsdp2_free(fsdp), 0);

                    // distribute_tensor: Replicate and Shard(1)
                    let full = make_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 4]);
                    let rep = fire_w14_distribute_tensor(pg, full, 0, 0);
                    assert_eq!(get_tensor(rep).expect("rep").dims(), &[2, 4]);
                    let shd = fire_w14_distribute_tensor(pg, full, 1, 1);
                    assert_eq!(get_tensor(shd).expect("shd").dims(), &[2, 2]);
                    let expected_shd = if r == 0 {
                        vec![1.0, 2.0, 5.0, 6.0]
                    } else {
                        vec![3.0, 4.0, 7.0, 8.0]
                    };
                    assert_eq!(
                        get_tensor(shd).expect("shd").to_f32_vec().expect("v"),
                        expected_shd
                    );

                    for h in [
                        p0,
                        p1,
                        shards[0],
                        shards[1],
                        unsharded[0],
                        unsharded[1],
                        g0,
                        g1,
                        out_g[0],
                        out_g[1],
                        full,
                        rep,
                        shd,
                    ] {
                        let _ = remove_tensor(h);
                    }
                })
            })
            .collect();

        for w in workers {
            w.join().expect("fsdp2 thread panicked");
        }
        for pg in pgs {
            assert_eq!(fire_dist_group_free(pg), 0);
        }
    }

    #[test]
    fn wave14_all_24_graph_ops_c_abi() {
        // Group A: executable chain exercising cumsum, triu, tril, masked_fill, roll, flip,
        // repeat_interleave, topk, scatter_add, addcdiv, unfold, cdist, kron.
        let g = fire_graph_new();
        assert_ne!(g, 0);
        let sh22 = [2usize, 2];
        // SAFETY: Valid stack shape slices.
        let (x, y, mask, idx) = unsafe {
            (
                fire_graph_input(g, sh22.as_ptr(), 2, 0),
                fire_graph_input(g, sh22.as_ptr(), 2, 0),
                fire_graph_input(g, sh22.as_ptr(), 2, 6), // Bool
                fire_graph_input(g, sh22.as_ptr(), 2, 3), // I32
            )
        };
        assert!(x >= 0 && y >= 0 && mask >= 0 && idx >= 0);

        let cs = fire_w14_graph_cumsum(g, x as usize, 1);
        let tu = fire_w14_graph_triu(g, cs as usize, 0);
        let tl = fire_w14_graph_tril(g, tu as usize, 0);
        let mf = fire_w14_graph_masked_fill(g, tl as usize, mask as usize, 0.5);
        let shifts = [1isize];
        let rdims = [1usize];
        // SAFETY: Valid 1-element stack arrays.
        let rl =
            unsafe { fire_w14_graph_roll(g, mf as usize, shifts.as_ptr(), 1, rdims.as_ptr(), 1) };
        // SAFETY: Valid 1-element stack array.
        let fl = unsafe { fire_w14_graph_flip(g, rl as usize, rdims.as_ptr(), 1) };
        let sa = fire_w14_graph_scatter_add(g, fl as usize, 1, idx as usize, y as usize);
        let acd = fire_w14_graph_addcdiv(g, sa as usize, x as usize, y as usize, 0.5);
        let ri = fire_w14_graph_repeat_interleave(g, acd as usize, 2, 0);
        let tk = fire_w14_graph_topk(g, ri as usize, 1, 1, 1);
        let uf = fire_w14_graph_unfold(g, ri as usize, 0, 2, 1);
        let cd = fire_w14_graph_cdist(g, x as usize, y as usize, 2.0);
        let kr = fire_w14_graph_kron(g, cd as usize, y as usize);
        for v in [cs, tu, tl, mf, rl, fl, sa, acd, ri, tk, uf, cd, kr] {
            assert!(v >= 0, "graph op failed: {}", last_err());
        }

        let compiled = fire_graph_compile(g, kr as usize, 0);
        assert_ne!(compiled, 0, "compile failed: {}", last_err());
        let tx = make_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let ty = make_f32(&[2.0, 2.0, 2.0, 2.0], &[2, 2]);
        let tm = make_bool(&[false, true, false, false], &[2, 2]);
        let ti = make_i32(&[0, 1, 1, 0], &[2, 2]);
        let run_in = [tx, ty, tm, ti];
        // SAFETY: `run_in` has 4 valid tensor handles.
        let out = unsafe { fire_compiled_run(compiled, run_in.as_ptr(), run_in.len()) };
        assert_ne!(out, 0, "compiled run failed: {}", last_err());
        assert_eq!(get_tensor(out).expect("out").dims(), &[4, 4]);
        assert_eq!(fire_compiled_free(compiled), 0);
        for h in [tx, ty, tm, ti, out] {
            let _ = remove_tensor(h);
        }

        // Group B: remaining 11 Wave 14 IR ops (grouped_mm, scaled_grouped_mm, rope,
        // linear_cross_entropy, flex_attention, conv_transpose1d/2d/3d, instance_norm,
        // adaptive_max_pool2d, affine_grid).
        let g2 = fire_graph_new();
        let sh_a3 = [2usize, 2, 4];
        let sh_b3 = [2usize, 4, 3];
        let sh_sc = [2usize, 1, 1];
        let sh_rope = [1usize, 2, 2, 4];
        let sh_cs = [2usize, 2];
        let sh_h = [2usize, 4];
        let sh_w = [5usize, 4];
        let sh_t = [2usize];
        let sh_qkv = [1usize, 2, 3, 4];
        let sh_ct1_x = [1usize, 2, 4];
        let sh_ct1_w = [2usize, 2, 3];
        let sh_ct2_x = [1usize, 2, 4, 4];
        let sh_ct2_w = [2usize, 2, 3, 3];
        let sh_ct3_x = [1usize, 2, 3, 3, 3];
        let sh_ct3_w = [2usize, 2, 2, 2, 2];
        let sh_theta = [1usize, 2, 3];
        // SAFETY: Valid stack shape arrays.
        let (
            ia3,
            ib3,
            isa,
            isb,
            irope,
            icos,
            isin,
            ih,
            iw,
            itgt,
            iq,
            ict1x,
            ict1w,
            ict2x,
            ict2w,
            ict3x,
            ict3w,
            itheta,
        ) = unsafe {
            (
                fire_graph_input(g2, sh_a3.as_ptr(), 3, 0),
                fire_graph_input(g2, sh_b3.as_ptr(), 3, 0),
                fire_graph_input(g2, sh_sc.as_ptr(), 3, 0),
                fire_graph_input(g2, sh_sc.as_ptr(), 3, 0),
                fire_graph_input(g2, sh_rope.as_ptr(), 4, 0),
                fire_graph_input(g2, sh_cs.as_ptr(), 2, 0),
                fire_graph_input(g2, sh_cs.as_ptr(), 2, 0),
                fire_graph_input(g2, sh_h.as_ptr(), 2, 0),
                fire_graph_input(g2, sh_w.as_ptr(), 2, 0),
                fire_graph_input(g2, sh_t.as_ptr(), 1, 7), // I64
                fire_graph_input(g2, sh_qkv.as_ptr(), 4, 0),
                fire_graph_input(g2, sh_ct1_x.as_ptr(), 3, 0),
                fire_graph_input(g2, sh_ct1_w.as_ptr(), 3, 0),
                fire_graph_input(g2, sh_ct2_x.as_ptr(), 4, 0),
                fire_graph_input(g2, sh_ct2_w.as_ptr(), 4, 0),
                fire_graph_input(g2, sh_ct3_x.as_ptr(), 5, 0),
                fire_graph_input(g2, sh_ct3_w.as_ptr(), 5, 0),
                fire_graph_input(g2, sh_theta.as_ptr(), 3, 0),
            )
        };
        let ones2 = [1usize, 1];
        let zeros2 = [0usize, 0];
        let ones3 = [1usize, 1, 1];
        let zeros3 = [0usize, 0, 0];
        let ag_size = [1usize, 2, 4, 4];

        let v_gmm = fire_w14_graph_grouped_mm(g2, ia3 as usize, ib3 as usize, -1, -1);
        let v_sgmm = fire_w14_graph_scaled_grouped_mm(
            g2,
            ia3 as usize,
            ib3 as usize,
            isa as usize,
            isb as usize,
            -1,
            -1,
        );
        let v_rope = fire_w14_graph_rope(g2, irope as usize, icos as usize, isin as usize);
        let v_lce = fire_w14_graph_linear_cross_entropy(
            g2,
            ih as usize,
            iw as usize,
            -1,
            itgt as usize,
            1,
            -100,
            0.0,
        );
        let v_flex =
            fire_w14_graph_flex_attention(g2, iq as usize, iq as usize, iq as usize, 1, 0.0, 0, 0);
        let v_ct1 =
            fire_w14_graph_conv_transpose1d(g2, ict1x as usize, ict1w as usize, -1, 1, 0, 0, 1, 1);
        // SAFETY: Valid 2-element stack arrays.
        let v_ct2 = unsafe {
            fire_w14_graph_conv_transpose2d(
                g2,
                ict2x as usize,
                ict2w as usize,
                -1,
                ones2.as_ptr(),
                zeros2.as_ptr(),
                zeros2.as_ptr(),
                ones2.as_ptr(),
                1,
            )
        };
        // SAFETY: Valid 3-element stack arrays.
        let v_ct3 = unsafe {
            fire_w14_graph_conv_transpose3d(
                g2,
                ict3x as usize,
                ict3w as usize,
                -1,
                ones3.as_ptr(),
                zeros3.as_ptr(),
                zeros3.as_ptr(),
                ones3.as_ptr(),
                1,
            )
        };
        let v_inorm = fire_w14_graph_instance_norm(g2, ict2x as usize, -1, -1, 1e-5);
        let v_amp2 = fire_w14_graph_adaptive_max_pool2d(g2, ict2x as usize, 2, 2);
        // SAFETY: `ag_size` has 4 elements.
        let v_ag = unsafe {
            fire_w14_graph_affine_grid(g2, itheta as usize, ag_size.as_ptr(), ag_size.len(), 0)
        };

        for v in [
            v_gmm, v_sgmm, v_rope, v_lce, v_flex, v_ct1, v_ct2, v_ct3, v_inorm, v_amp2, v_ag,
        ] {
            assert!(v >= 0, "graph op failed: {}", last_err());
        }
        assert_eq!(fire_graph_free(g2), 0);
    }

    #[test]
    fn wave14_cuda_and_rocm_introspect_rng_tx_and_comm_probes_c_abi() {
        // High synthetic ordinals avoid clashing with ordinal 0 in parallel tests.
        let cuda_ord = 711usize;
        let rocm_ord = 712usize;

        // CUDA mock device properties & mem_get_info
        install_mock_device_properties(CudaDeviceProperties::new(
            cuda_ord,
            "FFI Mock CUDA GPU",
            9,
            0,
            80u64 << 30,
            132,
            1024,
            32,
        ));
        install_mock_mem_info(cuda_ord, 70u64 << 30, 80u64 << 30);

        let cprops: Value =
            serde_json::from_str(&take_cstr(fire_w14_cuda_device_properties_json(cuda_ord)))
                .expect("cuda props json");
        assert_eq!(cprops["name"].as_str(), Some("FFI Mock CUDA GPU"));
        assert_eq!(cprops["major"].as_i64(), Some(9));
        assert_eq!(cprops["warp_size"].as_i64(), Some(32));

        let mut c_free = 0u64;
        let mut c_total = 0u64;
        // SAFETY: Distinct stack `u64` locals.
        assert_eq!(
            unsafe { fire_w14_cuda_mem_get_info(cuda_ord, &mut c_free, &mut c_total) },
            0
        );
        assert_eq!((c_free, c_total), (70u64 << 30, 80u64 << 30));
        // Aliased output pointers must be rejected.
        // SAFETY: Testing runtime rejection of aliased pointers before any write.
        assert_eq!(
            unsafe { fire_w14_cuda_mem_get_info(cuda_ord, &mut c_free, &mut c_free) },
            -1
        );
        remove_mock_device_properties(cuda_ord);
        remove_mock_mem_info(cuda_ord);

        let cstats: Value =
            serde_json::from_str(&take_cstr(fire_w14_cuda_memory_stats_json(cuda_ord)))
                .expect("cuda stats");
        assert_eq!(cstats["allocated_bytes_current"].as_u64(), Some(0));
        let csum = take_cstr(fire_w14_cuda_memory_summary(cuda_ord));
        assert!(csum.contains("CUDA Memory Summary"));
        assert_eq!(fire_w14_cuda_reset_peak_memory_stats(cuda_ord), 0);

        // CUDA RNG roundtrip
        assert_eq!(fire_w14_cuda_manual_seed(cuda_ord, 2026), 0);
        assert_eq!(fire_w14_cuda_initial_seed(cuda_ord), 2026);
        let crng: Value =
            serde_json::from_str(&take_cstr(fire_w14_cuda_get_rng_state_json(cuda_ord)))
                .expect("cuda rng");
        let cbytes = b64_decode(crng["bytes_b64"].as_str().expect("b64")).expect("dec");
        assert_eq!(cbytes.len(), 16);
        assert_eq!(fire_w14_cuda_manual_seed(cuda_ord, 9999), 0);
        assert_eq!(fire_w14_cuda_initial_seed(cuda_ord), 9999);
        // SAFETY: `cbytes` is readable for 16 bytes.
        assert_eq!(
            unsafe { fire_w14_cuda_set_rng_state(cuda_ord, cbytes.as_ptr(), cbytes.len()) },
            0
        );
        assert_eq!(fire_w14_cuda_initial_seed(cuda_ord), 2026);
        let crng_all = take_cstr(fire_w14_cuda_get_rng_state_all_json());
        let crng_all_c = cstr(&crng_all);
        // SAFETY: Valid CString.
        assert_eq!(
            unsafe { fire_w14_cuda_set_rng_state_all_json(crng_all_c.as_ptr()) },
            0
        );
        assert_eq!(fire_w14_cuda_manual_seed_all(42), 0);

        // NVTX & NCCL probe
        let range_msg = cstr("ffi_w14_range");
        // SAFETY: Valid CString.
        let depth = unsafe { fire_w14_cuda_nvtx_range_push(range_msg.as_ptr()) };
        assert!(depth >= 0);
        // SAFETY: Valid CString.
        assert_eq!(unsafe { fire_w14_cuda_nvtx_mark(range_msg.as_ptr()) }, 0);
        assert_eq!(fire_w14_cuda_nvtx_range_pop(), depth);
        let nccl_info: Value =
            serde_json::from_str(&take_cstr(fire_w14_cuda_nccl_info_json())).expect("nccl json");
        assert!(nccl_info["available"].is_boolean());

        // ROCm mock device properties & mem_get_info
        install_mock_rocm_device_properties(RocmDeviceProperties::new(
            rocm_ord,
            "FFI Mock ROCm GPU",
            9,
            4,
            192u64 << 30,
            304,
            1024,
            64,
        ));
        install_mock_rocm_mem_info(rocm_ord, 180u64 << 30, 192u64 << 30);

        let rprops: Value =
            serde_json::from_str(&take_cstr(fire_w14_rocm_device_properties_json(rocm_ord)))
                .expect("rocm props json");
        assert_eq!(rprops["name"].as_str(), Some("FFI Mock ROCm GPU"));
        assert_eq!(rprops["warp_size"].as_i64(), Some(64));

        let mut r_free = 0u64;
        let mut r_total = 0u64;
        // SAFETY: Distinct stack `u64` locals.
        assert_eq!(
            unsafe { fire_w14_rocm_mem_get_info(rocm_ord, &mut r_free, &mut r_total) },
            0
        );
        assert_eq!((r_free, r_total), (180u64 << 30, 192u64 << 30));
        remove_mock_rocm_device_properties(rocm_ord);
        remove_mock_rocm_mem_info(rocm_ord);

        let rstats: Value =
            serde_json::from_str(&take_cstr(fire_w14_rocm_memory_stats_json(rocm_ord)))
                .expect("rocm stats");
        assert_eq!(rstats["allocated_bytes_current"].as_u64(), Some(0));
        let rsum = take_cstr(fire_w14_rocm_memory_summary(rocm_ord));
        assert!(rsum.contains("ROCm Memory Summary"));
        assert_eq!(fire_w14_rocm_reset_peak_memory_stats(rocm_ord), 0);

        // ROCm RNG roundtrip
        assert_eq!(fire_w14_rocm_manual_seed(rocm_ord, 7777), 0);
        assert_eq!(fire_w14_rocm_initial_seed(rocm_ord), 7777);
        let rrng: Value =
            serde_json::from_str(&take_cstr(fire_w14_rocm_get_rng_state_json(rocm_ord)))
                .expect("rocm rng");
        let rbytes = b64_decode(rrng["bytes_b64"].as_str().expect("b64")).expect("dec");
        assert_eq!(rbytes.len(), 16);
        assert_eq!(fire_w14_rocm_manual_seed(rocm_ord, 1234), 0);
        // SAFETY: `rbytes` is readable for 16 bytes.
        assert_eq!(
            unsafe { fire_w14_rocm_set_rng_state(rocm_ord, rbytes.as_ptr(), rbytes.len()) },
            0
        );
        assert_eq!(fire_w14_rocm_initial_seed(rocm_ord), 7777);
        let rrng_all = take_cstr(fire_w14_rocm_get_rng_state_all_json());
        let rrng_all_c = cstr(&rrng_all);
        // SAFETY: Valid CString.
        assert_eq!(
            unsafe { fire_w14_rocm_set_rng_state_all_json(rrng_all_c.as_ptr()) },
            0
        );
        assert_eq!(fire_w14_rocm_manual_seed_all(84), 0);

        // ROCTX & RCCL probe
        // SAFETY: Valid CString.
        let rdepth = unsafe { fire_w14_rocm_roctx_range_push(range_msg.as_ptr()) };
        assert!(rdepth >= 0);
        // SAFETY: Valid CString.
        assert_eq!(unsafe { fire_w14_rocm_roctx_mark(range_msg.as_ptr()) }, 0);
        assert_eq!(fire_w14_rocm_roctx_range_pop(), rdepth);
        let rccl_info: Value =
            serde_json::from_str(&take_cstr(fire_w14_rocm_rccl_info_json())).expect("rccl json");
        assert!(rccl_info["available"].is_boolean());
    }

    #[test]
    fn wave14_edge_cases_null_ptrs_mixed_precision_fsdp2_and_live_zb_trace_parity() {
        // Default InMemoryStore constructor + null-pointer / invalid-handle rejections.
        let s = fire_w14_store_in_memory_new();
        assert_ne!(s, 0);
        // SAFETY: Testing runtime rejection of null pointers before any dereference.
        unsafe {
            assert_eq!(fire_w14_store_set(s, ptr::null(), ptr::null(), 0), -1);
            assert_eq!(fire_w14_store_get(s, ptr::null()), 0);
            assert_eq!(fire_w14_store_add(s, ptr::null(), 1), i64::MIN);
            assert_eq!(fire_w14_store_check(s, ptr::null()), -1);
            assert_eq!(fire_w14_store_wait(s, ptr::null(), 10), -1);
            assert_eq!(fire_w14_store_delete_key(s, ptr::null()), -1);
            assert_eq!(fire_w14_store_file_new(ptr::null(), -1), 0);
            assert_eq!(fire_w14_store_file_new(cstr("x").as_ptr(), -2), 0);
            assert_eq!(fire_w14_store_prefix_new(ptr::null(), s), 0);
            assert_eq!(fire_w14_cuda_nvtx_range_push(ptr::null()), -1);
            assert_eq!(fire_w14_cuda_nvtx_mark(ptr::null()), -1);
            assert_eq!(fire_w14_rocm_roctx_range_push(ptr::null()), -1);
            assert_eq!(fire_w14_rocm_roctx_mark(ptr::null()), -1);
            assert_eq!(fire_w14_cuda_set_rng_state(0, ptr::null(), 4), -1);
            assert_eq!(fire_w14_rocm_set_rng_state(0, ptr::null(), 4), -1);
        }
        assert_eq!(fire_w14_store_free(s), 0);
        assert_eq!(fire_w14_store_free(0), 0);
        assert_eq!(fire_w14_fsdp2_free(0), 0);
        assert!(fire_w14_pp_schedule_plan_json(99, 2, 2, 4).is_null());
        assert!(fire_w14_pp_schedule_plan_json(1, 0, 2, 4).is_null());
        assert!(fire_w14_pp_schedule_plan_json(1, 2, 0, 4).is_null());
        assert!(fire_w14_pp_schedule_plan_json(1, 2, 2, 0).is_null());

        // Single-rank FSDP2 with BF16 mixed-precision unshard cast & F32 grad shard reduce-scatter.
        let mut pg1 = [0u64; 1];
        // SAFETY: `pg1` is writable for 1 `u64`.
        assert_eq!(unsafe { fire_dist_init_inproc(1, pg1.as_mut_ptr()) }, 0);
        let p = make_f32(&[1.0, 2.0, 3.0, 4.0], &[4]);
        // SAFETY: `&p` is readable for 1 handle; dtype 2 = BF16.
        let fsdp_bf16 = unsafe { fire_w14_fsdp2_new(pg1[0], &p, 1, 0, 0, 2) };
        assert_ne!(fsdp_bf16, 0, "bf16 fsdp2 failed: {}", last_err());
        let mut unsh = [0u64; 1];
        // SAFETY: `unsh` is writable for 1 handle.
        assert_eq!(
            unsafe { fire_w14_fsdp2_unshard_all(fsdp_bf16, unsh.as_mut_ptr(), 1) },
            1
        );
        assert_eq!(get_tensor(unsh[0]).expect("unsh").dtype(), DType::BF16);
        // Pass BF16 gradient and verify reduced local shard is F32.
        let g_bf16 = insert_tensor(
            Tensor::from_f32(&[0.5, 1.5, 2.5, 3.5], &[4], Device::Cpu)
                .expect("f32")
                .to_dtype(DType::BF16)
                .expect("bf16"),
        )
        .expect("insert");
        let mut out_g = [0u64; 1];
        // SAFETY: Valid 1-element pointers.
        assert_eq!(
            unsafe {
                fire_w14_fsdp2_reduce_scatter_grads(fsdp_bf16, &g_bf16, 1, out_g.as_mut_ptr())
            },
            0
        );
        assert_eq!(get_tensor(out_g[0]).expect("og").dtype(), DType::F32);
        assert_eq!(fire_w14_fsdp2_free(fsdp_bf16), 0);
        assert_eq!(fire_dist_group_free(pg1[0]), 0);
        for h in [p, unsh[0], g_bf16, out_g[0]] {
            let _ = remove_tensor(h);
        }

        // Verify `fire_w14_pp_schedule_plan_json(1, 2, 2, 4)` matches a real live
        // `ScheduleInterleavedZeroBubble::step` event trace on both ranks.
        let plan_val: Value =
            serde_json::from_str(&take_cstr(fire_w14_pp_schedule_plan_json(1, 2, 2, 4)))
                .expect("plan json");
        let groups = fire_distributed::ProcessGroup::init_inproc(2).expect("inproc");
        let live_traces: Vec<ZeroBubbleScheduleTrace> = groups
            .into_iter()
            .map(|pg| {
                thread::spawn(move || {
                    let s0 = fire_nn::Linear::new(2, 2, false, 11, Device::Cpu).expect("lin0");
                    let s1 = fire_nn::Linear::new(2, 2, false, 12, Device::Cpu).expect("lin1");
                    let istage =
                        fire_distributed::InterleavedStage::new(vec![s0, s1], pg).expect("istage");
                    let mbs: Vec<Tensor> = (0..4)
                        .map(|_| Tensor::ones(&[1, 2], DType::F32, Device::Cpu).expect("ones"))
                        .collect();
                    let inps = istage.has_first_stage().then_some(mbs.as_slice());
                    let tgts = istage.has_last_stage().then_some(mbs.as_slice());
                    let act_shapes: [&[usize]; 1] = [&[1, 2]];
                    let out = ScheduleInterleavedZeroBubble::new(4)
                        .expect("sched")
                        .step(
                            &istage,
                            inps,
                            tgts,
                            &act_shapes,
                            DType::F32,
                            Device::Cpu,
                            |p, t| {
                                let d = p.sub(t)?;
                                d.mul(&d)?.mean_dims(&[], false)
                            },
                        )
                        .expect("zb step");
                    out.trace
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().expect("zb thread"))
            .collect();

        for (rank, live_trace) in live_traces.iter().enumerate() {
            let planned_events = plan_val["ranks"][rank]["events"]
                .as_array()
                .expect("events");
            assert_eq!(planned_events.len(), live_trace.events().len());
            for (pe, le) in planned_events.iter().zip(live_trace.events()) {
                let (op, mb, stage) = match *le {
                    ZeroBubbleEvent::Forward { mb, stage } => ("F", mb, stage),
                    ZeroBubbleEvent::BackwardInput { mb, stage } => ("B", mb, stage),
                    ZeroBubbleEvent::BackwardWeight { mb, stage } => ("W", mb, stage),
                };
                assert_eq!(pe["op"].as_str(), Some(op));
                assert_eq!(pe["mb"].as_u64(), Some(mb as u64));
                assert_eq!(pe["stage"].as_u64(), Some(stage as u64));
            }
        }
    }
}
