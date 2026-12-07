//! Thread-safe opaque handle registry, FFI panic boundary, and thread-local error state.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use fire_backend::{CudaEvent, CudaGraph, CudaStream, HipGraph, RocmEvent, RocmStream};
use fire_compile::{CompiledGraph, CompiledTrainingGraph, GraphBuilder};
use fire_data::{DistributedSampler, TokenBatchLoader, WeightedRandomSampler};
use fire_distributed::group::{ProcessGroup, WorkHandle};
use fire_distributions::{AnyDistribution, AnyTransform};
use fire_export::{ExportedProgram, ProfileSession};
use fire_nn::fp8_linear::Float8Linear;
use fire_nn::{Int4Linear, Int8Linear, KVCache, Nf4Linear};
use fire_optim::{
    Adadelta, Adafactor, Adagrad, Adam, AdamW, AdamW8bit, Adamax, AveragedModel, Muon, NAdam,
    RAdam, RMSprop, Rprop, Sgd, SparseAdam, ASGD,
};
use fire_sparse::{NestedTensor, SparseCooTensor, SparseCscTensor, SparseCsrTensor};
use fire_tensor::hooks::HookHandle;
use fire_tensor::{GradScaler, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) struct GradScalerEntry {
    pub scaler: GradScaler,
    pub found_inf: bool,
}

pub(crate) struct JointGraphEntry {
    pub graph: CompiledTrainingGraph,
    pub requested_slots: Vec<usize>,
    pub device: Device,
}

#[derive(Clone)]
pub(crate) enum GpuStreamHandle {
    Cuda(CudaStream),
    Rocm(RocmStream),
}

#[derive(Clone)]
pub(crate) enum GpuEventHandle {
    Cuda(CudaEvent),
    Rocm(RocmEvent),
}

#[derive(Clone)]
pub(crate) enum GpuGraphHandle {
    Cuda(Arc<CudaGraph>),
    Rocm(Arc<HipGraph>),
}

struct Registry {
    tensors: Mutex<HashMap<u64, Tensor>>,
    graphs: Mutex<HashMap<u64, GraphBuilder>>,
    compiled: Mutex<HashMap<u64, CompiledGraph>>,
    int8_linears: Mutex<HashMap<u64, Int8Linear>>,
    adamw: Mutex<HashMap<u64, AdamW>>,
    adamw8bit: Mutex<HashMap<u64, AdamW8bit>>,
    sgd: Mutex<HashMap<u64, Sgd>>,
    muon: Mutex<HashMap<u64, Muon>>,
    generators: Mutex<HashMap<u64, Generator>>,
    grad_scalers: Mutex<HashMap<u64, GradScalerEntry>>,
    kv_caches: Mutex<HashMap<u64, KVCache>>,
    data_loaders: Mutex<HashMap<u64, TokenBatchLoader>>,
    joint_graphs: Mutex<HashMap<u64, JointGraphEntry>>,
    hooks: Mutex<HashMap<u64, HookHandle>>,
    process_groups: Mutex<HashMap<u64, Arc<ProcessGroup>>>,
    dist_works: Mutex<HashMap<u64, Arc<WorkHandle>>>,
    float8_linears: Mutex<HashMap<u64, Float8Linear>>,
    adam: Mutex<HashMap<u64, Adam>>,
    rmsprop: Mutex<HashMap<u64, RMSprop>>,
    adagrad: Mutex<HashMap<u64, Adagrad>>,
    adadelta: Mutex<HashMap<u64, Adadelta>>,
    nadam: Mutex<HashMap<u64, NAdam>>,
    radam: Mutex<HashMap<u64, RAdam>>,
    adafactor: Mutex<HashMap<u64, Adafactor>>,
    averaged_models: Mutex<HashMap<u64, AveragedModel>>,
    distributions: Mutex<HashMap<u64, AnyDistribution>>,
    sparse_coo: Mutex<HashMap<u64, SparseCooTensor>>,
    sparse_csr: Mutex<HashMap<u64, SparseCsrTensor>>,
    nested_tensors: Mutex<HashMap<u64, NestedTensor>>,
    profiler_sessions: Mutex<HashMap<u64, ProfileSession>>,
    exported_programs: Mutex<HashMap<u64, ExportedProgram>>,
    blobs: Mutex<HashMap<u64, Vec<u8>>>,
    int4_linears: Mutex<HashMap<u64, Int4Linear>>,
    nf4_linears: Mutex<HashMap<u64, Nf4Linear>>,
    sparse_csc: Mutex<HashMap<u64, SparseCscTensor>>,
    adamax: Mutex<HashMap<u64, Adamax>>,
    asgd: Mutex<HashMap<u64, ASGD>>,
    rprop: Mutex<HashMap<u64, Rprop>>,
    sparse_adam: Mutex<HashMap<u64, SparseAdam>>,
    transforms: Mutex<HashMap<u64, AnyTransform>>,
    dist_samplers: Mutex<HashMap<u64, DistributedSampler>>,
    weighted_samplers: Mutex<HashMap<u64, WeightedRandomSampler>>,
    gpu_streams: Mutex<HashMap<u64, GpuStreamHandle>>,
    gpu_events: Mutex<HashMap<u64, GpuEventHandle>>,
    gpu_graphs: Mutex<HashMap<u64, GpuGraphHandle>>,
}

static REGISTRY: OnceLock<Registry> = OnceLock::new();

fn registry() -> &'static Registry {
    REGISTRY.get_or_init(|| Registry {
        tensors: Mutex::new(HashMap::new()),
        graphs: Mutex::new(HashMap::new()),
        compiled: Mutex::new(HashMap::new()),
        int8_linears: Mutex::new(HashMap::new()),
        adamw: Mutex::new(HashMap::new()),
        adamw8bit: Mutex::new(HashMap::new()),
        sgd: Mutex::new(HashMap::new()),
        muon: Mutex::new(HashMap::new()),
        generators: Mutex::new(HashMap::new()),
        grad_scalers: Mutex::new(HashMap::new()),
        kv_caches: Mutex::new(HashMap::new()),
        data_loaders: Mutex::new(HashMap::new()),
        joint_graphs: Mutex::new(HashMap::new()),
        hooks: Mutex::new(HashMap::new()),
        process_groups: Mutex::new(HashMap::new()),
        dist_works: Mutex::new(HashMap::new()),
        float8_linears: Mutex::new(HashMap::new()),
        adam: Mutex::new(HashMap::new()),
        rmsprop: Mutex::new(HashMap::new()),
        adagrad: Mutex::new(HashMap::new()),
        adadelta: Mutex::new(HashMap::new()),
        nadam: Mutex::new(HashMap::new()),
        radam: Mutex::new(HashMap::new()),
        adafactor: Mutex::new(HashMap::new()),
        averaged_models: Mutex::new(HashMap::new()),
        distributions: Mutex::new(HashMap::new()),
        sparse_coo: Mutex::new(HashMap::new()),
        sparse_csr: Mutex::new(HashMap::new()),
        nested_tensors: Mutex::new(HashMap::new()),
        profiler_sessions: Mutex::new(HashMap::new()),
        exported_programs: Mutex::new(HashMap::new()),
        blobs: Mutex::new(HashMap::new()),
        int4_linears: Mutex::new(HashMap::new()),
        nf4_linears: Mutex::new(HashMap::new()),
        sparse_csc: Mutex::new(HashMap::new()),
        adamax: Mutex::new(HashMap::new()),
        asgd: Mutex::new(HashMap::new()),
        rprop: Mutex::new(HashMap::new()),
        sparse_adam: Mutex::new(HashMap::new()),
        transforms: Mutex::new(HashMap::new()),
        dist_samplers: Mutex::new(HashMap::new()),
        weighted_samplers: Mutex::new(HashMap::new()),
        gpu_streams: Mutex::new(HashMap::new()),
        gpu_events: Mutex::new(HashMap::new()),
        gpu_graphs: Mutex::new(HashMap::new()),
    })
}

fn next_handle() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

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

fn lock_err(kind: &str) -> FireError {
    FireError::BackendError(format!("Poisoned FFI {kind} registry lock"))
}

pub(crate) fn insert_tensor(t: Tensor) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .tensors
            .lock()
            .map_err(|_| lock_err("tensor"))?
            .insert(id, t)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn get_tensor(id: u64) -> FireResult<Tensor> {
    if id == 0 {
        return Err(FireError::InvalidArgument("Null tensor handle (0)".into()));
    }
    registry()
        .tensors
        .lock()
        .map_err(|_| lock_err("tensor"))?
        .get(&id)
        .cloned()
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown tensor handle {id}")))
}

pub(crate) fn replace_tensor(id: u64, t: Tensor) -> FireResult<()> {
    if id == 0 {
        return Err(FireError::InvalidArgument("Null tensor handle (0)".into()));
    }
    let old = {
        let mut map = registry().tensors.lock().map_err(|_| lock_err("tensor"))?;
        let slot = map
            .get_mut(&id)
            .ok_or_else(|| FireError::InvalidArgument(format!("Unknown tensor handle {id}")))?;
        std::mem::replace(slot, t)
    };
    drop(old);
    Ok(())
}

/// Atomically updates tensor handle `id` under `registry().tensors` lock (eliminating TOCTOU
/// races) and drops the previous `Tensor` value only AFTER releasing the registry mutex.
pub(crate) fn update_tensor<F>(id: u64, f: F) -> FireResult<()>
where
    F: FnOnce(&mut Tensor) -> FireResult<()>,
{
    if id == 0 {
        return Err(FireError::InvalidArgument("Null tensor handle (0)".into()));
    }
    let (res, deferred_drop) = {
        let mut map = registry().tensors.lock().map_err(|_| lock_err("tensor"))?;
        match map.get_mut(&id) {
            Some(slot) => {
                let mut next = slot.clone();
                match f(&mut next) {
                    Ok(()) => {
                        let old = std::mem::replace(slot, next);
                        (Ok(()), Some(old))
                    }
                    Err(err) => (Err(err), Some(next)),
                }
            }
            None => (
                Err(FireError::InvalidArgument(format!(
                    "Unknown tensor handle {id}"
                ))),
                None,
            ),
        }
    };
    drop(deferred_drop);
    res
}

pub(crate) fn take_tensor(id: u64) -> FireResult<Tensor> {
    if id == 0 {
        return Err(FireError::InvalidArgument("Null tensor handle (0)".into()));
    }
    let removed = {
        registry()
            .tensors
            .lock()
            .map_err(|_| lock_err("tensor"))?
            .remove(&id)
    };
    removed.ok_or_else(|| FireError::InvalidArgument(format!("Unknown tensor handle {id}")))
}

pub(crate) fn remove_tensor(id: u64) -> FireResult<()> {
    if id == 0 {
        return Ok(());
    }
    let removed = {
        registry()
            .tensors
            .lock()
            .map_err(|_| lock_err("tensor"))?
            .remove(&id)
    };
    drop(removed);
    Ok(())
}

pub(crate) fn insert_graph(g: GraphBuilder) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .graphs
            .lock()
            .map_err(|_| lock_err("graph"))?
            .insert(id, g)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_graph_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut GraphBuilder) -> FireResult<R>,
{
    let mut map = registry().graphs.lock().map_err(|_| lock_err("graph"))?;
    let g = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown graph handle {id}")))?;
    f(g)
}

pub(crate) fn take_graph(id: u64) -> FireResult<GraphBuilder> {
    let removed = {
        registry()
            .graphs
            .lock()
            .map_err(|_| lock_err("graph"))?
            .remove(&id)
    };
    removed.ok_or_else(|| FireError::InvalidArgument(format!("Unknown graph handle {id}")))
}

pub(crate) fn insert_compiled(c: CompiledGraph) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .compiled
            .lock()
            .map_err(|_| lock_err("compiled"))?
            .insert(id, c)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_compiled<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&CompiledGraph) -> FireResult<R>,
{
    let map = registry()
        .compiled
        .lock()
        .map_err(|_| lock_err("compiled"))?;
    let c = map
        .get(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown compiled graph handle {id}")))?;
    f(c)
}

pub(crate) fn remove_compiled(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .compiled
                .lock()
                .map_err(|_| lock_err("compiled"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_int8_linear(lin: Int8Linear) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .int8_linears
            .lock()
            .map_err(|_| lock_err("int8_linear"))?
            .insert(id, lin)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_int8_linear<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&Int8Linear) -> FireResult<R>,
{
    let map = registry()
        .int8_linears
        .lock()
        .map_err(|_| lock_err("int8_linear"))?;
    let lin = map
        .get(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown Int8Linear handle {id}")))?;
    f(lin)
}

pub(crate) fn remove_int8_linear(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .int8_linears
                .lock()
                .map_err(|_| lock_err("int8_linear"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_adamw(opt: AdamW) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .adamw
            .lock()
            .map_err(|_| lock_err("adamw"))?
            .insert(id, opt)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_adamw_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut AdamW) -> FireResult<R>,
{
    let mut map = registry().adamw.lock().map_err(|_| lock_err("adamw"))?;
    let opt = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown AdamW handle {id}")))?;
    f(opt)
}

pub(crate) fn remove_adamw(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .adamw
                .lock()
                .map_err(|_| lock_err("adamw"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_adamw8bit(opt: AdamW8bit) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .adamw8bit
            .lock()
            .map_err(|_| lock_err("adamw8bit"))?
            .insert(id, opt)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_adamw8bit_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut AdamW8bit) -> FireResult<R>,
{
    let mut map = registry()
        .adamw8bit
        .lock()
        .map_err(|_| lock_err("adamw8bit"))?;
    let opt = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown AdamW8bit handle {id}")))?;
    f(opt)
}

pub(crate) fn remove_adamw8bit(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .adamw8bit
                .lock()
                .map_err(|_| lock_err("adamw8bit"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_sgd(opt: Sgd) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .sgd
            .lock()
            .map_err(|_| lock_err("sgd"))?
            .insert(id, opt)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_sgd_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut Sgd) -> FireResult<R>,
{
    let mut map = registry().sgd.lock().map_err(|_| lock_err("sgd"))?;
    let opt = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown Sgd handle {id}")))?;
    f(opt)
}

pub(crate) fn remove_sgd(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .sgd
                .lock()
                .map_err(|_| lock_err("sgd"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_generator(g: Generator) -> FireResult<u64> {
    let id = next_handle();
    let _prev = {
        registry()
            .generators
            .lock()
            .map_err(|_| lock_err("generator"))?
            .insert(id, g)
    };
    Ok(id)
}

pub(crate) fn with_generator_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut Generator) -> FireResult<R>,
{
    if id == 0 {
        return Err(FireError::InvalidArgument(
            "Null generator handle (0)".into(),
        ));
    }
    let mut map = registry()
        .generators
        .lock()
        .map_err(|_| lock_err("generator"))?;
    let g = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown Generator handle {id}")))?;
    f(g)
}

pub(crate) fn remove_generator(id: u64) -> FireResult<()> {
    if id != 0 {
        let _removed = {
            registry()
                .generators
                .lock()
                .map_err(|_| lock_err("generator"))?
                .remove(&id)
        };
    }
    Ok(())
}

pub(crate) fn insert_muon(opt: Muon) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .muon
            .lock()
            .map_err(|_| lock_err("muon"))?
            .insert(id, opt)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_muon_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut Muon) -> FireResult<R>,
{
    let mut map = registry().muon.lock().map_err(|_| lock_err("muon"))?;
    let opt = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown Muon handle {id}")))?;
    f(opt)
}

pub(crate) fn remove_muon(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .muon
                .lock()
                .map_err(|_| lock_err("muon"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_grad_scaler(s: GradScaler) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .grad_scalers
            .lock()
            .map_err(|_| lock_err("grad_scaler"))?
            .insert(
                id,
                GradScalerEntry {
                    scaler: s,
                    found_inf: false,
                },
            )
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_grad_scaler_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut GradScalerEntry) -> FireResult<R>,
{
    let mut map = registry()
        .grad_scalers
        .lock()
        .map_err(|_| lock_err("grad_scaler"))?;
    let s = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown GradScaler handle {id}")))?;
    f(s)
}

pub(crate) fn remove_grad_scaler(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .grad_scalers
                .lock()
                .map_err(|_| lock_err("grad_scaler"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_kv_cache(c: KVCache) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .kv_caches
            .lock()
            .map_err(|_| lock_err("kv_cache"))?
            .insert(id, c)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_kv_cache_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut KVCache) -> FireResult<R>,
{
    let mut map = registry()
        .kv_caches
        .lock()
        .map_err(|_| lock_err("kv_cache"))?;
    let c = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown KVCache handle {id}")))?;
    f(c)
}

pub(crate) fn remove_kv_cache(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .kv_caches
                .lock()
                .map_err(|_| lock_err("kv_cache"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_data_loader(loader: TokenBatchLoader) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .data_loaders
            .lock()
            .map_err(|_| lock_err("data_loader"))?
            .insert(id, loader)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_data_loader_mut<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut TokenBatchLoader) -> FireResult<R>,
{
    let mut map = registry()
        .data_loaders
        .lock()
        .map_err(|_| lock_err("data_loader"))?;
    let loader = map
        .get_mut(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown DataLoader handle {id}")))?;
    f(loader)
}

pub(crate) fn remove_data_loader(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .data_loaders
                .lock()
                .map_err(|_| lock_err("data_loader"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_joint_graph(entry: JointGraphEntry) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .joint_graphs
            .lock()
            .map_err(|_| lock_err("joint_graph"))?
            .insert(id, entry)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_joint_graph<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&JointGraphEntry) -> FireResult<R>,
{
    let map = registry()
        .joint_graphs
        .lock()
        .map_err(|_| lock_err("joint_graph"))?;
    let entry = map.get(&id).ok_or_else(|| {
        FireError::InvalidArgument(format!("Unknown CompiledTrainingGraph handle {id}"))
    })?;
    f(entry)
}

pub(crate) fn remove_joint_graph(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .joint_graphs
                .lock()
                .map_err(|_| lock_err("joint_graph"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_hook(h: HookHandle) -> FireResult<u64> {
    let id = next_handle();
    let _prev = {
        registry()
            .hooks
            .lock()
            .map_err(|_| lock_err("hook"))?
            .insert(id, h)
    };
    Ok(id)
}

pub(crate) fn take_hook(id: u64) -> FireResult<Option<HookHandle>> {
    if id == 0 {
        return Ok(None);
    }
    let removed = {
        registry()
            .hooks
            .lock()
            .map_err(|_| lock_err("hook"))?
            .remove(&id)
    };
    Ok(removed)
}

pub(crate) fn insert_process_group(pg: Arc<ProcessGroup>) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .process_groups
            .lock()
            .map_err(|_| lock_err("process_group"))?
            .insert(id, pg)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn get_process_group(id: u64) -> FireResult<Arc<ProcessGroup>> {
    if id == 0 {
        return Err(FireError::InvalidArgument(
            "Null ProcessGroup handle (0)".into(),
        ));
    }
    registry()
        .process_groups
        .lock()
        .map_err(|_| lock_err("process_group"))?
        .get(&id)
        .cloned()
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown ProcessGroup handle {id}")))
}

pub(crate) fn remove_process_group(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .process_groups
                .lock()
                .map_err(|_| lock_err("process_group"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_dist_work(w: WorkHandle) -> FireResult<u64> {
    insert_dist_work_arc(Arc::new(w))
}

pub(crate) fn insert_dist_work_arc(w: Arc<WorkHandle>) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .dist_works
            .lock()
            .map_err(|_| lock_err("dist_work"))?
            .insert(id, w)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn get_dist_work(id: u64) -> FireResult<Arc<WorkHandle>> {
    if id == 0 {
        return Err(FireError::InvalidArgument(
            "Null WorkHandle handle (0)".into(),
        ));
    }
    registry()
        .dist_works
        .lock()
        .map_err(|_| lock_err("dist_work"))?
        .get(&id)
        .cloned()
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown WorkHandle handle {id}")))
}

pub(crate) fn remove_dist_work(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .dist_works
                .lock()
                .map_err(|_| lock_err("dist_work"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

pub(crate) fn insert_float8_linear(fl: Float8Linear) -> FireResult<u64> {
    let id = next_handle();
    let prev = {
        registry()
            .float8_linears
            .lock()
            .map_err(|_| lock_err("float8_linear"))?
            .insert(id, fl)
    };
    drop(prev);
    Ok(id)
}

pub(crate) fn with_float8_linear<F, R>(id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&Float8Linear) -> FireResult<R>,
{
    if id == 0 {
        return Err(FireError::InvalidArgument(
            "Null Float8Linear handle (0)".into(),
        ));
    }
    let map = registry()
        .float8_linears
        .lock()
        .map_err(|_| lock_err("float8_linear"))?;
    let fl = map
        .get(&id)
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown Float8Linear handle {id}")))?;
    f(fl)
}

pub(crate) fn remove_float8_linear(id: u64) -> FireResult<()> {
    if id != 0 {
        let removed = {
            registry()
                .float8_linears
                .lock()
                .map_err(|_| lock_err("float8_linear"))?
                .remove(&id)
        };
        drop(removed);
    }
    Ok(())
}

macro_rules! define_handle_ops {
    (
        field: $field:ident,
        ty: $ty:ty,
        label: $label:expr,
        lock_name: $lock_name:expr,
        insert: $insert_fn:ident,
        with: $with_fn:ident,
        with_mut: $with_mut_fn:ident,
        remove: $remove_fn:ident $(,)?
    ) => {
        #[allow(dead_code)]
        pub(crate) fn $insert_fn(val: $ty) -> FireResult<u64> {
            let id = next_handle();
            let prev = {
                registry()
                    .$field
                    .lock()
                    .map_err(|_| lock_err($lock_name))?
                    .insert(id, val)
            };
            #[allow(clippy::drop_non_drop)]
            drop(prev);
            Ok(id)
        }

        #[allow(dead_code)]
        pub(crate) fn $with_fn<F, R>(id: u64, f: F) -> FireResult<R>
        where
            F: FnOnce(&$ty) -> FireResult<R>,
        {
            if id == 0 {
                return Err(FireError::InvalidArgument(format!(
                    "Null {} handle (0)",
                    $label
                )));
            }
            let map = registry().$field.lock().map_err(|_| lock_err($lock_name))?;
            let item = map.get(&id).ok_or_else(|| {
                FireError::InvalidArgument(format!("Unknown {} handle {id}", $label))
            })?;
            f(item)
        }

        #[allow(dead_code)]
        pub(crate) fn $with_mut_fn<F, R>(id: u64, f: F) -> FireResult<R>
        where
            F: FnOnce(&mut $ty) -> FireResult<R>,
        {
            if id == 0 {
                return Err(FireError::InvalidArgument(format!(
                    "Null {} handle (0)",
                    $label
                )));
            }
            let mut map = registry().$field.lock().map_err(|_| lock_err($lock_name))?;
            let item = map.get_mut(&id).ok_or_else(|| {
                FireError::InvalidArgument(format!("Unknown {} handle {id}", $label))
            })?;
            f(item)
        }

        #[allow(dead_code)]
        pub(crate) fn $remove_fn(id: u64) -> FireResult<()> {
            if id != 0 {
                let removed = {
                    registry()
                        .$field
                        .lock()
                        .map_err(|_| lock_err($lock_name))?
                        .remove(&id)
                };
                #[allow(clippy::drop_non_drop)]
                drop(removed);
            }
            Ok(())
        }
    };
}

define_handle_ops! {
    field: adam,
    ty: Adam,
    label: "Adam",
    lock_name: "adam",
    insert: insert_adam,
    with: with_adam,
    with_mut: with_adam_mut,
    remove: remove_adam,
}

define_handle_ops! {
    field: rmsprop,
    ty: RMSprop,
    label: "RMSprop",
    lock_name: "rmsprop",
    insert: insert_rmsprop,
    with: with_rmsprop,
    with_mut: with_rmsprop_mut,
    remove: remove_rmsprop,
}

define_handle_ops! {
    field: adagrad,
    ty: Adagrad,
    label: "Adagrad",
    lock_name: "adagrad",
    insert: insert_adagrad,
    with: with_adagrad,
    with_mut: with_adagrad_mut,
    remove: remove_adagrad,
}

define_handle_ops! {
    field: adadelta,
    ty: Adadelta,
    label: "Adadelta",
    lock_name: "adadelta",
    insert: insert_adadelta,
    with: with_adadelta,
    with_mut: with_adadelta_mut,
    remove: remove_adadelta,
}

define_handle_ops! {
    field: nadam,
    ty: NAdam,
    label: "NAdam",
    lock_name: "nadam",
    insert: insert_nadam,
    with: with_nadam,
    with_mut: with_nadam_mut,
    remove: remove_nadam,
}

define_handle_ops! {
    field: radam,
    ty: RAdam,
    label: "RAdam",
    lock_name: "radam",
    insert: insert_radam,
    with: with_radam,
    with_mut: with_radam_mut,
    remove: remove_radam,
}

define_handle_ops! {
    field: adafactor,
    ty: Adafactor,
    label: "Adafactor",
    lock_name: "adafactor",
    insert: insert_adafactor,
    with: with_adafactor,
    with_mut: with_adafactor_mut,
    remove: remove_adafactor,
}

define_handle_ops! {
    field: averaged_models,
    ty: AveragedModel,
    label: "AveragedModel",
    lock_name: "averaged_model",
    insert: insert_averaged_model,
    with: with_averaged_model,
    with_mut: with_averaged_model_mut,
    remove: remove_averaged_model,
}

define_handle_ops! {
    field: distributions,
    ty: AnyDistribution,
    label: "Distribution",
    lock_name: "distribution",
    insert: insert_distribution,
    with: with_distribution,
    with_mut: with_distribution_mut,
    remove: remove_distribution,
}

define_handle_ops! {
    field: sparse_coo,
    ty: SparseCooTensor,
    label: "SparseCooTensor",
    lock_name: "sparse_coo",
    insert: insert_sparse_coo,
    with: with_sparse_coo,
    with_mut: with_sparse_coo_mut,
    remove: remove_sparse_coo,
}

define_handle_ops! {
    field: sparse_csr,
    ty: SparseCsrTensor,
    label: "SparseCsrTensor",
    lock_name: "sparse_csr",
    insert: insert_sparse_csr,
    with: with_sparse_csr,
    with_mut: with_sparse_csr_mut,
    remove: remove_sparse_csr,
}

define_handle_ops! {
    field: nested_tensors,
    ty: NestedTensor,
    label: "NestedTensor",
    lock_name: "nested_tensor",
    insert: insert_nested_tensor,
    with: with_nested_tensor,
    with_mut: with_nested_tensor_mut,
    remove: remove_nested_tensor,
}

define_handle_ops! {
    field: profiler_sessions,
    ty: ProfileSession,
    label: "ProfileSession",
    lock_name: "profiler_session",
    insert: insert_profiler_session,
    with: with_profiler_session,
    with_mut: with_profiler_session_mut,
    remove: remove_profiler_session,
}

define_handle_ops! {
    field: exported_programs,
    ty: ExportedProgram,
    label: "ExportedProgram",
    lock_name: "exported_program",
    insert: insert_exported_program,
    with: with_exported_program,
    with_mut: with_exported_program_mut,
    remove: remove_exported_program,
}

define_handle_ops! {
    field: blobs,
    ty: Vec<u8>,
    label: "Blob",
    lock_name: "blob",
    insert: insert_blob,
    with: with_blob,
    with_mut: with_blob_mut,
    remove: remove_blob,
}

define_handle_ops! {
    field: int4_linears,
    ty: Int4Linear,
    label: "Int4Linear",
    lock_name: "int4_linear",
    insert: insert_int4_linear,
    with: with_int4_linear,
    with_mut: with_int4_linear_mut,
    remove: remove_int4_linear,
}

define_handle_ops! {
    field: nf4_linears,
    ty: Nf4Linear,
    label: "Nf4Linear",
    lock_name: "nf4_linear",
    insert: insert_nf4_linear,
    with: with_nf4_linear,
    with_mut: with_nf4_linear_mut,
    remove: remove_nf4_linear,
}

define_handle_ops! {
    field: sparse_csc,
    ty: SparseCscTensor,
    label: "SparseCscTensor",
    lock_name: "sparse_csc",
    insert: insert_sparse_csc,
    with: with_sparse_csc,
    with_mut: with_sparse_csc_mut,
    remove: remove_sparse_csc,
}

define_handle_ops! {
    field: adamax,
    ty: Adamax,
    label: "Adamax",
    lock_name: "adamax",
    insert: insert_adamax,
    with: with_adamax,
    with_mut: with_adamax_mut,
    remove: remove_adamax,
}

define_handle_ops! {
    field: asgd,
    ty: ASGD,
    label: "ASGD",
    lock_name: "asgd",
    insert: insert_asgd,
    with: with_asgd,
    with_mut: with_asgd_mut,
    remove: remove_asgd,
}

define_handle_ops! {
    field: rprop,
    ty: Rprop,
    label: "Rprop",
    lock_name: "rprop",
    insert: insert_rprop,
    with: with_rprop,
    with_mut: with_rprop_mut,
    remove: remove_rprop,
}

define_handle_ops! {
    field: sparse_adam,
    ty: SparseAdam,
    label: "SparseAdam",
    lock_name: "sparse_adam",
    insert: insert_sparse_adam,
    with: with_sparse_adam,
    with_mut: with_sparse_adam_mut,
    remove: remove_sparse_adam,
}

define_handle_ops! {
    field: transforms,
    ty: AnyTransform,
    label: "Transform",
    lock_name: "transform",
    insert: insert_transform,
    with: with_transform,
    with_mut: with_transform_mut,
    remove: remove_transform,
}

define_handle_ops! {
    field: dist_samplers,
    ty: DistributedSampler,
    label: "DistributedSampler",
    lock_name: "dist_sampler",
    insert: insert_dist_sampler,
    with: with_dist_sampler,
    with_mut: with_dist_sampler_mut,
    remove: free_dist_sampler,
}

define_handle_ops! {
    field: weighted_samplers,
    ty: WeightedRandomSampler,
    label: "WeightedRandomSampler",
    lock_name: "weighted_sampler",
    insert: insert_weighted_sampler,
    with: with_weighted_sampler,
    with_mut: with_weighted_sampler_mut,
    remove: free_weighted_sampler,
}

define_handle_ops! {
    field: gpu_streams,
    ty: GpuStreamHandle,
    label: "GpuStream",
    lock_name: "gpu_stream",
    insert: insert_gpu_stream,
    with: with_gpu_stream,
    with_mut: with_gpu_stream_mut,
    remove: free_gpu_stream,
}

define_handle_ops! {
    field: gpu_events,
    ty: GpuEventHandle,
    label: "GpuEvent",
    lock_name: "gpu_event",
    insert: insert_gpu_event,
    with: with_gpu_event,
    with_mut: with_gpu_event_mut,
    remove: free_gpu_event,
}

define_handle_ops! {
    field: gpu_graphs,
    ty: GpuGraphHandle,
    label: "GpuGraph",
    lock_name: "gpu_graph",
    insert: insert_gpu_graph,
    with: with_gpu_graph,
    with_mut: with_gpu_graph_mut,
    remove: free_gpu_graph,
}

pub(crate) fn get_gpu_stream(id: u64) -> FireResult<GpuStreamHandle> {
    if id == 0 {
        return Err(FireError::InvalidArgument(
            "Null GpuStream handle (0)".into(),
        ));
    }
    registry()
        .gpu_streams
        .lock()
        .map_err(|_| lock_err("gpu_stream"))?
        .get(&id)
        .cloned()
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown GpuStream handle {id}")))
}

pub(crate) fn get_gpu_event(id: u64) -> FireResult<GpuEventHandle> {
    if id == 0 {
        return Err(FireError::InvalidArgument(
            "Null GpuEvent handle (0)".into(),
        ));
    }
    registry()
        .gpu_events
        .lock()
        .map_err(|_| lock_err("gpu_event"))?
        .get(&id)
        .cloned()
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown GpuEvent handle {id}")))
}

pub(crate) fn get_gpu_graph(id: u64) -> FireResult<GpuGraphHandle> {
    if id == 0 {
        return Err(FireError::InvalidArgument(
            "Null GpuGraph handle (0)".into(),
        ));
    }
    registry()
        .gpu_graphs
        .lock()
        .map_err(|_| lock_err("gpu_graph"))?
        .get(&id)
        .cloned()
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown GpuGraph handle {id}")))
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
