//! Distributed coordination stores (`InMemoryStore`, `FileStore`, `TCPStore`, `PrefixStore`).

use std::collections::HashMap;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, OnceLock};

use fire_distributed::{
    DistStore, FileStore, InMemoryStore, PrefixStore, TCPStore, DEFAULT_STORE_TIMEOUT_MS,
};
use fire_types::{FireError, FireResult};

use super::next_w14_id;
use crate::handles::{
    catch_handle, catch_i32, catch_i64, catch_status, clear_last_error, insert_blob, read_cstr,
    read_slice, set_last_error, set_last_error_raw, validate_out_ptr, write_out_scalar,
};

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

fn parse_keys_json(raw: &str, ctx: &str) -> FireResult<Vec<String>> {
    serde_json::from_str::<Vec<String>>(raw)
        .map_err(|e| FireError::InvalidArgument(format!("{ctx}: invalid keys JSON array: {e}")))
}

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
