//! Thread-local FFI error diagnostics, panic-boundary catchers, and raw pointer helpers.

use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};

use fire_types::{DType, Device, FireError, FireResult};

static EMPTY_CSTR: &[u8] = b"\0";

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
    static LAST_ERROR_CODE: RefCell<CString> = RefCell::new(CString::default());
}

fn sanitize_cstring(msg: &str) -> CString {
    let clean = msg.replace('\0', " ");
    CString::new(clean).unwrap_or_default()
}

pub(crate) fn clear_last_error() {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut() {
            *guard = CString::default();
        }
    });
    let _ = LAST_ERROR_CODE.try_with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut() {
            *guard = CString::default();
        }
    });
}

pub(crate) fn set_last_error(err: &FireError) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let code = err.error_code();
        let msg = format!("{code}: {err}");
        let msg_c = sanitize_cstring(&msg);
        let code_c = sanitize_cstring(code);
        let _ = LAST_ERROR.try_with(|slot| {
            if let Ok(mut guard) = slot.try_borrow_mut() {
                *guard = msg_c;
            }
        });
        let _ = LAST_ERROR_CODE.try_with(|slot| {
            if let Ok(mut guard) = slot.try_borrow_mut() {
                *guard = code_c;
            }
        });
    }));
}

pub(crate) fn set_last_error_raw(code: &str, msg: &str) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let full = format!("{code}: {msg}");
        let full_c = sanitize_cstring(&full);
        let code_c = sanitize_cstring(code);
        let _ = LAST_ERROR.try_with(|slot| {
            if let Ok(mut guard) = slot.try_borrow_mut() {
                *guard = full_c;
            }
        });
        let _ = LAST_ERROR_CODE.try_with(|slot| {
            if let Ok(mut guard) = slot.try_borrow_mut() {
                *guard = code_c;
            }
        });
    }));
}

/// Returns the thread-local error message from the most recent failed FFI call (or empty string).
#[no_mangle]
pub extern "C" fn fire_last_error() -> *const c_char {
    catch_unwind(AssertUnwindSafe(|| {
        LAST_ERROR
            .try_with(|slot| {
                slot.try_borrow()
                    .map(|guard| guard.as_ptr())
                    .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast::<c_char>())
            })
            .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast::<c_char>())
    }))
    .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast::<c_char>())
}

/// Returns the canonical machine-readable error code from the most recent failed FFI call.
#[no_mangle]
pub extern "C" fn fire_last_error_code() -> *const c_char {
    catch_unwind(AssertUnwindSafe(|| {
        LAST_ERROR_CODE
            .try_with(|slot| {
                slot.try_borrow()
                    .map(|guard| guard.as_ptr())
                    .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast::<c_char>())
            })
            .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast::<c_char>())
    }))
    .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast::<c_char>())
}

/// Executes a fallible FFI closure inside `catch_unwind`, returning `0` on error.
pub(crate) fn catch_handle<F>(f: F) -> u64
where
    F: FnOnce() -> FireResult<u64>,
{
    match catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        f()
    })) {
        Ok(Ok(h)) => h,
        Ok(Err(err)) => {
            set_last_error(&err);
            0
        }
        Err(_) => {
            set_last_error_raw("BACKEND_ERROR", "Internal panic caught at FFI boundary");
            0
        }
    }
}

/// Executes a fallible FFI closure inside `catch_unwind`, returning `0` on success or `-1` on error.
pub(crate) fn catch_status<F>(f: F) -> i32
where
    F: FnOnce() -> FireResult<()>,
{
    match catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        f()
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(err)) => {
            set_last_error(&err);
            -1
        }
        Err(_) => {
            set_last_error_raw("BACKEND_ERROR", "Internal panic caught at FFI boundary");
            -1
        }
    }
}

/// Executes a fallible FFI closure returning `i64`, returning `-1` on error.
pub(crate) fn catch_i64<F>(f: F) -> i64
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
            -1
        }
        Err(_) => {
            set_last_error_raw("BACKEND_ERROR", "Internal panic caught at FFI boundary");
            -1
        }
    }
}

/// Executes a fallible FFI closure returning `i32`, returning `-1` on error.
pub(crate) fn catch_i32<F>(f: F) -> i32
where
    F: FnOnce() -> FireResult<i32>,
{
    match catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        f()
    })) {
        Ok(Ok(v)) => v,
        Ok(Err(err)) => {
            set_last_error(&err);
            -1
        }
        Err(_) => {
            set_last_error_raw("BACKEND_ERROR", "Internal panic caught at FFI boundary");
            -1
        }
    }
}

/// Executes a fallible FFI closure returning `isize`, returning `-1` on error.
pub(crate) fn catch_isize<F>(f: F) -> isize
where
    F: FnOnce() -> FireResult<isize>,
{
    match catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        f()
    })) {
        Ok(Ok(v)) => v,
        Ok(Err(err)) => {
            set_last_error(&err);
            -1
        }
        Err(_) => {
            set_last_error_raw("BACKEND_ERROR", "Internal panic caught at FFI boundary");
            -1
        }
    }
}

/// Executes a fallible FFI closure returning an owned heap C string (null on error).
pub(crate) fn catch_cstring<F>(f: F) -> *mut c_char
where
    F: FnOnce() -> FireResult<String>,
{
    match catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        f().map(|s| sanitize_cstring(&s).into_raw())
    })) {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(err)) => {
            set_last_error(&err);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last_error_raw("BACKEND_ERROR", "Internal panic caught at FFI boundary");
            std::ptr::null_mut()
        }
    }
}

/// Executes a fallible FFI closure returning a raw pointer (null on error).
pub(crate) fn catch_ptr<T, F>(f: F) -> *mut T
where
    F: FnOnce() -> FireResult<*mut T>,
{
    match catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        f()
    })) {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(err)) => {
            set_last_error(&err);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last_error_raw("BACKEND_ERROR", "Internal panic caught at FFI boundary");
            std::ptr::null_mut()
        }
    }
}

pub(crate) fn decode_device(code: i32) -> FireResult<Device> {
    match code {
        0 => Ok(Device::Cpu),
        1 => Ok(Device::Igpu),
        2 => Ok(Device::Meta),
        3 => Ok(Device::Cuda(0)),
        4 => Ok(Device::Rocm(0)),
        1000..=2023 => Ok(Device::Cuda((code - 1000) as usize)),
        2024..=3047 => Ok(Device::Rocm((code - 2024) as usize)),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown device code {code}"
        ))),
    }
}

pub(crate) fn encode_device(device: Device) -> i32 {
    match device {
        Device::Cpu => 0,
        Device::Igpu => 1,
        Device::Meta => 2,
        Device::Cuda(0) => 3,
        Device::Cuda(ord) if ord < 1024 => 1000 + ord as i32,
        Device::Cuda(_) => 3,
        Device::Rocm(0) => 4,
        Device::Rocm(ord) if ord < 1024 => 2024 + ord as i32,
        Device::Rocm(_) => 4,
    }
}

pub(crate) fn decode_dtype(code: i32) -> FireResult<DType> {
    match code {
        0 => Ok(DType::F32),
        1 => Ok(DType::F16),
        2 => Ok(DType::BF16),
        3 => Ok(DType::I32),
        4 => Ok(DType::I8),
        5 => Ok(DType::U8),
        6 => Ok(DType::Bool),
        7 => Ok(DType::I64),
        8 => Ok(DType::F64),
        9 => Ok(DType::F8E4M3Fn),
        10 => Ok(DType::F8E5M2),
        11 => Ok(DType::Complex64),
        12 => Ok(DType::Complex128),
        13 => Ok(DType::I16),
        14 => Ok(DType::U16),
        15 => Ok(DType::U32),
        16 => Ok(DType::U64),
        _ => Err(FireError::DTypeMismatch(format!(
            "Unknown dtype code {code}"
        ))),
    }
}

#[allow(dead_code)]
pub(crate) fn encode_dtype(dtype: DType) -> i32 {
    dtype as i32
}

/// Safely reads a C pointer + length into an immutable Rust slice (handling 0-length null safely).
///
/// # Safety
/// When `len > 0`, `ptr` must point to `len` properly initialized, consecutively stored values of
/// `T` valid for reads for the entire lifetime `'a`, and the underlying memory must not be mutated
/// for the duration of `'a`.
pub(crate) unsafe fn read_slice<'a, T>(
    ptr: *const T,
    len: usize,
    name: &str,
) -> FireResult<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(FireError::InvalidArgument(format!(
            "Null pointer for '{name}' with len {len}"
        )));
    }
    let align = std::mem::align_of::<T>();
    if !(ptr as usize).is_multiple_of(align) {
        return Err(FireError::InvalidArgument(format!(
            "Unaligned pointer {:p} for '{name}' (required alignment {align})",
            ptr
        )));
    }
    let elem_size = std::mem::size_of::<T>();
    let byte_len = len
        .checked_mul(elem_size)
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "Slice byte length overflow for '{name}' (len={len}, elem_size={elem_size})"
            ))
        })?;
    if (ptr as usize).checked_add(byte_len).is_none() {
        return Err(FireError::InvalidArgument(format!(
            "Slice address overflow for '{name}'"
        )));
    }
    // SAFETY: `ptr` was validated non-null, aligned, `len * size_of::<T>() <= isize::MAX`, and
    // non-wrapping; caller guarantees `ptr` points to `len` initialized `T`s valid for `'a`.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// Safely creates a mutable Rust slice from a C pointer + length (handling 0-length null safely).
///
/// # Safety
/// When `len > 0`, `ptr` must point to `len` properly initialized, consecutively stored values of
/// `T` valid for reads and writes for the entire lifetime `'a`, with exclusive access (no aliasing
/// pointers). Prefer [`validate_out_ptr`] + [`write_out_scalar`] / [`write_out_slice`] when the
/// caller buffer may be uninitialized.
pub(crate) unsafe fn write_slice<'a, T>(
    ptr: *mut T,
    len: usize,
    name: &str,
) -> FireResult<&'a mut [T]> {
    if len == 0 {
        return Ok(&mut []);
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
                "Output slice byte length overflow for '{name}' (len={len}, elem_size={elem_size})"
            ))
        })?;
    if (ptr as usize).checked_add(byte_len).is_none() {
        return Err(FireError::InvalidArgument(format!(
            "Output slice address overflow for '{name}'"
        )));
    }
    // SAFETY: `ptr` was validated non-null, aligned, `len * size_of::<T>() <= isize::MAX`, and
    // non-wrapping; caller guarantees exclusive access to `len` initialized `T`s valid for `'a`.
    Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

/// Validates a raw C output buffer pointer for `len` elements of `T` (non-null, aligned,
/// `len * size_of::<T>() <= isize::MAX`, and non-wrapping address range) without forming `&mut [T]`.
/// Returns the validated byte length (`0` when `len == 0`).
pub(crate) fn validate_out_ptr<T>(ptr: *mut T, len: usize, name: &str) -> FireResult<usize> {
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

/// Writes a single value to a pre-validated output pointer without reading uninitialized memory.
///
/// # Safety
/// `dst` must be non-null, aligned, non-wrapping, and writable for one `T`.
#[inline]
pub(crate) unsafe fn write_out_scalar<T>(dst: *mut T, val: T) {
    // SAFETY: Caller validated `dst` is non-null, aligned, non-wrapping, and writable for one `T`.
    unsafe {
        std::ptr::write(dst, val);
    }
}

/// Copies `src` into a pre-validated raw output buffer without forming `&mut [T]` over
/// potentially uninitialized memory.
///
/// # Safety
/// When `!src.is_empty()`, `dst` must be non-null, aligned, non-wrapping, writable for
/// `src.len()` elements of `T`, and non-overlapping with `src`.
#[inline]
pub(crate) unsafe fn write_out_slice<T: Copy>(dst: *mut T, src: &[T]) {
    if !src.is_empty() {
        // SAFETY: Caller validated `dst` is non-null, aligned, writable for `src.len()` elements
        // of `T`, and non-overlapping with `src`.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
        }
    }
}

/// Safely decodes a NUL-terminated UTF-8 C string pointer.
///
/// # Safety
/// When non-null, `ptr` must point to a valid, immutable NUL-terminated C string whose bytes up
/// to and including the terminating NUL remain live and readable for lifetime `'a`.
pub(crate) unsafe fn read_cstr<'a>(ptr: *const c_char, name: &str) -> FireResult<&'a str> {
    if ptr.is_null() {
        return Err(FireError::InvalidArgument(format!(
            "Null string pointer for '{name}'"
        )));
    }
    // SAFETY: `ptr` was checked non-null; caller guarantees a valid NUL-terminated string for `'a`.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| FireError::InvalidArgument(format!("Invalid UTF-8 in '{name}': {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_read_and_write_slice_reject_address_wraparound() {
        let near_max = (usize::MAX - 7) as *const u64;
        // SAFETY: `read_slice` validates bounds and returns `Err` before dereferencing `near_max`.
        let read_res = unsafe { read_slice(near_max, 2, "wrap_read") };
        assert!(read_res.is_err());

        let near_max_mut = (usize::MAX - 7) as *mut u64;
        // SAFETY: `write_slice` validates bounds and returns `Err` before dereferencing `near_max_mut`.
        let write_res = unsafe { write_slice(near_max_mut, 2, "wrap_write") };
        assert!(write_res.is_err());
    }

    #[test]
    fn test_last_error_tls_safe_under_active_borrow_and_thread_exit() {
        set_last_error_raw("INVALID_ARGUMENT", "boom");
        // SAFETY: `fire_last_error` / `fire_last_error_code` always return valid NUL-terminated C strings.
        let msg = unsafe { CStr::from_ptr(fire_last_error()) }
            .to_str()
            .expect("utf8");
        // SAFETY: See above.
        let code = unsafe { CStr::from_ptr(fire_last_error_code()) }
            .to_str()
            .expect("utf8");
        assert!(msg.contains("boom"));
        assert_eq!(code, "INVALID_ARGUMENT");

        // Simulating a reentrant call while TLS `RefCell` is already mutably borrowed must not panic.
        LAST_ERROR.with(|slot| {
            let _borrow = slot.borrow_mut();
            clear_last_error();
            set_last_error_raw("BACKEND_ERROR", "ignored");
            // SAFETY: `fire_last_error` falls back to static `EMPTY_CSTR` on borrow conflict.
            let fallback = unsafe { CStr::from_ptr(fire_last_error()) }
                .to_str()
                .expect("utf8");
            assert_eq!(fallback, "");
        });

        // Calling TLS error helpers during thread-local destruction must not panic or abort.
        struct TlsExitProbe;
        impl Drop for TlsExitProbe {
            fn drop(&mut self) {
                clear_last_error();
                set_last_error_raw("BACKEND_ERROR", "teardown");
                // SAFETY: Always returns a valid NUL-terminated C string (`EMPTY_CSTR` if TLS gone).
                let _ = unsafe { CStr::from_ptr(fire_last_error()) };
                // SAFETY: See above.
                let _ = unsafe { CStr::from_ptr(fire_last_error_code()) };
            }
        }
        thread_local! {
            static EXIT_PROBE: TlsExitProbe = const { TlsExitProbe };
        }
        let handle = std::thread::spawn(|| {
            EXIT_PROBE.with(|_| {});
            set_last_error_raw("INVALID_ARGUMENT", "before_exit");
        });
        assert!(handle.join().is_ok());
    }
}
