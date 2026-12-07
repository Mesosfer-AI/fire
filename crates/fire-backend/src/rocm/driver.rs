//! Runtime-loaded AMD ROCm HIP Runtime API (`amdhip64.dll` / `amdhip64_6.dll` /
//! `libamdhip64.so.6` / `libamdhip64.so`) and optional hipBLAS (`hipblas.dll` /
//! `libhipblas.so.2` / `libhipblas.so`) FFI bindings via `libloading` with zero
//! compile-time ROCm/HIP SDK dependencies.

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::fmt;
use std::ptr;

use fire_types::{FireError, FireResult};
use libloading::Library;

/// ROCm HIP runtime status code (`hipError_t`); `0` (`hipSuccess`) indicates success.
pub type HipError = c_int;

/// HIP device memory pointer (`hipDeviceptr_t`, defined as `void*` in AMD HIP).
pub type HipDevicePtr = *mut c_void;

/// Opaque HIP stream handle (`hipStream_t`).
pub type HipStream = *mut c_void;

/// Opaque HIP event handle (`hipEvent_t`).
pub type HipEvent = *mut c_void;

/// Opaque HIP graph handle (`hipGraph_t`).
pub type HipGraphRaw = *mut c_void;

/// Opaque HIP executable graph handle (`hipGraphExec_t`).
pub type HipGraphExecRaw = *mut c_void;

/// HIP stream capture mode enum (`hipStreamCaptureMode`).
pub type HipStreamCaptureMode = c_int;

/// Opaque HIP loaded module handle (`hipModule_t`).
pub type HipModule = *mut c_void;

/// Opaque HIP kernel function handle (`hipFunction_t`).
pub type HipFunction = *mut c_void;

/// hipBLAS status code (`hipblasStatus_t`); `0` (`HIPBLAS_STATUS_SUCCESS`) indicates success.
pub type HipblasStatus = c_int;

/// Opaque hipBLAS library handle (`hipblasHandle_t`).
pub type HipblasHandle = *mut c_void;

/// hipBLAS matrix transpose operation enum (`hipblasOperation_t`).
pub type HipblasOperation = c_int;

/// HIP success status (`hipSuccess`).
pub const HIP_SUCCESS: HipError = 0;

/// HIP error `hipErrorNotInitialized`.
pub const HIP_ERROR_NOT_INITIALIZED: HipError = 3;

/// HIP error `hipErrorNoDevice`.
pub const HIP_ERROR_NO_DEVICE: HipError = 100;

/// HIP error `hipErrorInvalidDevice`.
pub const HIP_ERROR_INVALID_DEVICE: HipError = 101;

/// HIP error `hipErrorNotReady` (asynchronous stream or event work has not yet completed).
pub const HIP_ERROR_NOT_READY: HipError = 600;

/// Default HIP stream creation flag (`hipStreamDefault`).
pub const HIP_STREAM_DEFAULT: c_uint = 0x00;

/// Non-blocking HIP stream creation flag (`hipStreamNonBlocking`).
pub const HIP_STREAM_NON_BLOCKING: c_uint = 0x01;

/// Default HIP event creation flag with timing enabled (`hipEventDefault`).
pub const HIP_EVENT_DEFAULT: c_uint = 0x00;

/// Blocking-sync HIP event creation flag (`hipEventBlockingSync`).
pub const HIP_EVENT_BLOCKING_SYNC: c_uint = 0x01;

/// Timing-disabled HIP event creation flag (`hipEventDisableTiming`).
pub const HIP_EVENT_DISABLE_TIMING: c_uint = 0x02;

/// Default pinned host memory allocation flag (`hipHostMallocDefault`).
pub const HIP_HOST_MALLOC_DEFAULT: c_uint = 0x00;

/// Global HIP stream capture mode (`hipStreamCaptureModeGlobal`).
pub const HIP_STREAM_CAPTURE_MODE_GLOBAL: HipStreamCaptureMode = 0;

/// Thread-local HIP stream capture mode (`hipStreamCaptureModeThreadLocal`).
pub const HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL: HipStreamCaptureMode = 1;

/// Relaxed HIP stream capture mode (`hipStreamCaptureModeRelaxed`).
pub const HIP_STREAM_CAPTURE_MODE_RELAXED: HipStreamCaptureMode = 2;

/// hipBLAS success status (`HIPBLAS_STATUS_SUCCESS`).
pub const HIPBLAS_STATUS_SUCCESS: HipblasStatus = 0;

/// hipBLAS non-transposed matrix operation (`HIPBLAS_OP_N`, matches rocBLAS `111`).
pub const HIPBLAS_OP_N: HipblasOperation = 111;

/// hipBLAS transposed matrix operation (`HIPBLAS_OP_T`, matches rocBLAS `112`).
pub const HIPBLAS_OP_T: HipblasOperation = 112;

/// hipBLAS conjugate-transposed matrix operation (`HIPBLAS_OP_C`, matches rocBLAS `113`).
pub const HIPBLAS_OP_C: HipblasOperation = 113;

// --- AMD HIP Runtime API function pointer signatures ---

pub type FnHipInit = unsafe extern "C" fn(flags: c_uint) -> HipError;
pub type FnHipGetDeviceCount = unsafe extern "C" fn(count: *mut c_int) -> HipError;
pub type FnHipSetDevice = unsafe extern "C" fn(device_id: c_int) -> HipError;
pub type FnHipDeviceGetName =
    unsafe extern "C" fn(name: *mut c_char, len: c_int, device: c_int) -> HipError;
pub type FnHipGetDeviceProperties =
    unsafe extern "C" fn(prop: *mut c_void, device_id: c_int) -> HipError;
pub type FnHipDriverGetVersion = unsafe extern "C" fn(driver_version: *mut c_int) -> HipError;
pub type FnHipMemGetInfo = unsafe extern "C" fn(free: *mut usize, total: *mut usize) -> HipError;

pub type FnHipMalloc = unsafe extern "C" fn(ptr: *mut HipDevicePtr, size: usize) -> HipError;
pub type FnHipFree = unsafe extern "C" fn(ptr: HipDevicePtr) -> HipError;
pub type FnHipMemcpyHtoDAsync = unsafe extern "C" fn(
    dst_device: HipDevicePtr,
    src_host: *const c_void,
    size_bytes: usize,
    stream: HipStream,
) -> HipError;
pub type FnHipMemcpyDtoHAsync = unsafe extern "C" fn(
    dst_host: *mut c_void,
    src_device: HipDevicePtr,
    size_bytes: usize,
    stream: HipStream,
) -> HipError;
pub type FnHipMemcpyDtoDAsync = unsafe extern "C" fn(
    dst_device: HipDevicePtr,
    src_device: HipDevicePtr,
    size_bytes: usize,
    stream: HipStream,
) -> HipError;
pub type FnHipMemsetD8Async = unsafe extern "C" fn(
    dst_device: HipDevicePtr,
    value: u8,
    count: usize,
    stream: HipStream,
) -> HipError;

pub type FnHipStreamCreate = unsafe extern "C" fn(stream: *mut HipStream) -> HipError;
pub type FnHipStreamCreateWithFlags =
    unsafe extern "C" fn(stream: *mut HipStream, flags: c_uint) -> HipError;
pub type FnHipStreamCreateWithPriority =
    unsafe extern "C" fn(stream: *mut HipStream, flags: c_uint, priority: c_int) -> HipError;
pub type FnHipStreamDestroy = unsafe extern "C" fn(stream: HipStream) -> HipError;
pub type FnHipStreamSynchronize = unsafe extern "C" fn(stream: HipStream) -> HipError;
pub type FnHipStreamQuery = unsafe extern "C" fn(stream: HipStream) -> HipError;
pub type FnHipStreamWaitEvent =
    unsafe extern "C" fn(stream: HipStream, event: HipEvent, flags: c_uint) -> HipError;

pub type FnHipEventCreateWithFlags =
    unsafe extern "C" fn(event: *mut HipEvent, flags: c_uint) -> HipError;
pub type FnHipEventDestroy = unsafe extern "C" fn(event: HipEvent) -> HipError;
pub type FnHipEventRecord = unsafe extern "C" fn(event: HipEvent, stream: HipStream) -> HipError;
pub type FnHipEventSynchronize = unsafe extern "C" fn(event: HipEvent) -> HipError;
pub type FnHipEventQuery = unsafe extern "C" fn(event: HipEvent) -> HipError;
pub type FnHipEventElapsedTime =
    unsafe extern "C" fn(ms: *mut f32, start: HipEvent, stop: HipEvent) -> HipError;

pub type FnHipHostMalloc =
    unsafe extern "C" fn(ptr: *mut *mut c_void, size: usize, flags: c_uint) -> HipError;
pub type FnHipHostFree = unsafe extern "C" fn(ptr: *mut c_void) -> HipError;

pub type FnHipStreamBeginCapture =
    unsafe extern "C" fn(stream: HipStream, mode: HipStreamCaptureMode) -> HipError;
pub type FnHipStreamEndCapture =
    unsafe extern "C" fn(stream: HipStream, p_graph: *mut HipGraphRaw) -> HipError;
pub type FnHipGraphInstantiate = unsafe extern "C" fn(
    p_graph_exec: *mut HipGraphExecRaw,
    graph: HipGraphRaw,
    p_error_node: *mut *mut c_void,
    p_log_buffer: *mut c_char,
    buffer_size: usize,
) -> HipError;
pub type FnHipGraphLaunch =
    unsafe extern "C" fn(graph_exec: HipGraphExecRaw, stream: HipStream) -> HipError;
pub type FnHipGraphDestroy = unsafe extern "C" fn(graph: HipGraphRaw) -> HipError;
pub type FnHipGraphExecDestroy = unsafe extern "C" fn(graph_exec: HipGraphExecRaw) -> HipError;

pub type FnHipModuleLoadData =
    unsafe extern "C" fn(module: *mut HipModule, image: *const c_void) -> HipError;
pub type FnHipModuleUnload = unsafe extern "C" fn(module: HipModule) -> HipError;
pub type FnHipModuleGetFunction = unsafe extern "C" fn(
    function: *mut HipFunction,
    module: HipModule,
    name: *const c_char,
) -> HipError;
pub type FnHipModuleLaunchKernel = unsafe extern "C" fn(
    f: HipFunction,
    grid_dim_x: c_uint,
    grid_dim_y: c_uint,
    grid_dim_z: c_uint,
    block_dim_x: c_uint,
    block_dim_y: c_uint,
    block_dim_z: c_uint,
    shared_mem_bytes: c_uint,
    stream: HipStream,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> HipError;

// --- Optional hipBLAS function pointer signatures ---

pub type FnHipblasCreate = unsafe extern "C" fn(handle: *mut HipblasHandle) -> HipblasStatus;
pub type FnHipblasDestroy = unsafe extern "C" fn(handle: HipblasHandle) -> HipblasStatus;
pub type FnHipblasSetStream =
    unsafe extern "C" fn(handle: HipblasHandle, stream_id: HipStream) -> HipblasStatus;
pub type FnHipblasSgemm = unsafe extern "C" fn(
    handle: HipblasHandle,
    transa: HipblasOperation,
    transb: HipblasOperation,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const f32,
    a: *const f32,
    lda: c_int,
    b: *const f32,
    ldb: c_int,
    beta: *const f32,
    c: *mut f32,
    ldc: c_int,
) -> HipblasStatus;

/// Complete AMD ROCm HIP runtime discovery + execution function pointer table.
///
/// Exposed publicly with plain C-ABI function pointers so unit tests on hosts without AMD ROCm
/// hardware can inject deterministic mock tables without loading `amdhip64.dll` / `libamdhip64.so`.
#[derive(Clone, Copy)]
pub struct HipRuntimeSymbols {
    // Initialization & device queries
    pub hip_init: FnHipInit,
    pub hip_get_device_count: FnHipGetDeviceCount,
    pub hip_set_device: FnHipSetDevice,
    pub hip_device_get_name: Option<FnHipDeviceGetName>,
    pub hip_get_device_properties: Option<FnHipGetDeviceProperties>,
    pub hip_driver_get_version: Option<FnHipDriverGetVersion>,
    pub hip_mem_get_info: Option<FnHipMemGetInfo>,
    // Device memory & async transfers
    pub hip_malloc: FnHipMalloc,
    pub hip_free: FnHipFree,
    pub hip_memcpy_htod_async: FnHipMemcpyHtoDAsync,
    pub hip_memcpy_dtoh_async: FnHipMemcpyDtoHAsync,
    pub hip_memcpy_dtod_async: FnHipMemcpyDtoDAsync,
    pub hip_memset_d8_async: FnHipMemsetD8Async,
    // Streams & synchronization
    pub hip_stream_create: FnHipStreamCreate,
    pub hip_stream_destroy: FnHipStreamDestroy,
    pub hip_stream_synchronize: FnHipStreamSynchronize,
    // Module loading & kernel launch
    pub hip_module_load_data: FnHipModuleLoadData,
    pub hip_module_unload: FnHipModuleUnload,
    pub hip_module_get_function: FnHipModuleGetFunction,
    pub hip_module_launch_kernel: FnHipModuleLaunchKernel,
}

impl fmt::Debug for HipRuntimeSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipRuntimeSymbols")
            .field("has_device_get_name", &self.hip_device_get_name.is_some())
            .field(
                "has_device_properties",
                &self.hip_get_device_properties.is_some(),
            )
            .field("has_driver_version", &self.hip_driver_get_version.is_some())
            .field("has_mem_get_info", &self.hip_mem_get_info.is_some())
            .finish()
    }
}

/// Optional dynamically-loaded AMD HIP async stream, event, pinned host memory, async memcpy,
/// and HIP Graph function pointers.
#[derive(Clone, Copy, Default)]
pub struct HipAsyncSymbols {
    // Streams
    pub hip_stream_create_with_flags: Option<FnHipStreamCreateWithFlags>,
    pub hip_stream_create_with_priority: Option<FnHipStreamCreateWithPriority>,
    pub hip_stream_destroy: Option<FnHipStreamDestroy>,
    pub hip_stream_synchronize: Option<FnHipStreamSynchronize>,
    pub hip_stream_query: Option<FnHipStreamQuery>,
    pub hip_stream_wait_event: Option<FnHipStreamWaitEvent>,
    // Events
    pub hip_event_create_with_flags: Option<FnHipEventCreateWithFlags>,
    pub hip_event_destroy: Option<FnHipEventDestroy>,
    pub hip_event_record: Option<FnHipEventRecord>,
    pub hip_event_synchronize: Option<FnHipEventSynchronize>,
    pub hip_event_query: Option<FnHipEventQuery>,
    pub hip_event_elapsed_time: Option<FnHipEventElapsedTime>,
    // Pinned host memory & async memcpy
    pub hip_host_malloc: Option<FnHipHostMalloc>,
    pub hip_host_free: Option<FnHipHostFree>,
    pub hip_memcpy_htod_async: Option<FnHipMemcpyHtoDAsync>,
    pub hip_memcpy_dtoh_async: Option<FnHipMemcpyDtoHAsync>,
    // HIP Graphs
    pub hip_stream_begin_capture: Option<FnHipStreamBeginCapture>,
    pub hip_stream_end_capture: Option<FnHipStreamEndCapture>,
    pub hip_graph_instantiate: Option<FnHipGraphInstantiate>,
    pub hip_graph_launch: Option<FnHipGraphLaunch>,
    pub hip_graph_destroy: Option<FnHipGraphDestroy>,
    pub hip_graph_exec_destroy: Option<FnHipGraphExecDestroy>,
}

impl fmt::Debug for HipAsyncSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipAsyncSymbols")
            .field(
                "has_stream_create_with_flags",
                &self.hip_stream_create_with_flags.is_some(),
            )
            .field(
                "has_stream_create_with_priority",
                &self.hip_stream_create_with_priority.is_some(),
            )
            .field("has_stream_query", &self.hip_stream_query.is_some())
            .field("has_events", &self.hip_event_create_with_flags.is_some())
            .field(
                "has_pinned_host",
                &(self.hip_host_malloc.is_some() && self.hip_host_free.is_some()),
            )
            .field(
                "has_graphs",
                &(self.hip_stream_begin_capture.is_some()
                    && self.hip_stream_end_capture.is_some()
                    && self.hip_graph_instantiate.is_some()
                    && self.hip_graph_launch.is_some()),
            )
            .finish()
    }
}

/// Owned AMD HIP runtime library handle keeping the dynamically loaded shared library alive for
/// the lifetime of all resolved function pointers in [`HipRuntimeSymbols`] and [`HipAsyncSymbols`].
pub struct LoadedHipDriver {
    pub symbols: HipRuntimeSymbols,
    pub async_symbols: HipAsyncSymbols,
    _lib: Option<Library>,
}

/// Alias for [`LoadedHipDriver`] providing ergonomic ROCm driver naming across async runtime callers.
pub type RocmDriver = LoadedHipDriver;

impl fmt::Debug for LoadedHipDriver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedHipDriver")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .field("symbols", &self.symbols)
            .field("async_symbols", &self.async_symbols)
            .finish()
    }
}

/// Optional hipBLAS C-ABI function table (`hipblasCreate`, `hipblasDestroy`, optional
/// `hipblasSetStream`, `hipblasSgemm`).
#[derive(Clone, Copy)]
pub struct HipblasSymbols {
    pub hipblas_create: FnHipblasCreate,
    pub hipblas_destroy: FnHipblasDestroy,
    pub hipblas_set_stream: Option<FnHipblasSetStream>,
    pub hipblas_sgemm: FnHipblasSgemm,
}

impl fmt::Debug for HipblasSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipblasSymbols")
            .field("has_set_stream", &self.hipblas_set_stream.is_some())
            .finish()
    }
}

/// Owned optional hipBLAS shared library handle paired with its resolved function table.
pub struct LoadedHipblas {
    pub symbols: HipblasSymbols,
    _lib: Option<Library>,
}

impl fmt::Debug for LoadedHipblas {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedHipblas")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .finish()
    }
}

/// Returns platform-standard AMD HIP runtime shared library filenames.
pub fn hip_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["amdhip64.dll", "amdhip64_6.dll"]
    }
    #[cfg(target_os = "linux")]
    {
        &["libamdhip64.so.6", "libamdhip64.so"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        &["libamdhip64.so.6", "libamdhip64.so"]
    }
}

/// Returns platform-standard AMD hipBLAS shared library filenames.
pub fn hipblas_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["hipblas.dll", "libhipblas.dll"]
    }
    #[cfg(target_os = "linux")]
    {
        &["libhipblas.so.2", "libhipblas.so.1", "libhipblas.so"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        &["libhipblas.so.2", "libhipblas.so"]
    }
}

macro_rules! load_hip_sym_opt {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: `$name` is a NUL-terminated HIP C symbol matching signature `$ty`.
        // Loading as `Option<$ty>` + `lift_option` safely rejects null addresses.
        unsafe { $lib.get::<Option<$ty>>($name) }
            .ok()
            .and_then(libloading::Symbol::lift_option)
            .map(|sym| *sym)
    }};
}

macro_rules! load_hip_sym_req {
    ($lib:expr, $name:literal, $ty:ty) => {{
        load_hip_sym_opt!($lib, $name, $ty).ok_or_else(|| {
            FireError::BackendUnavailable(format!(
                "Required AMD HIP symbol '{}' is missing",
                String::from_utf8_lossy($name).trim_end_matches('\0')
            ))
        })?
    }};
}

impl LoadedHipDriver {
    /// Dynamically loads the platform AMD HIP runtime shared library and resolves all symbols.
    pub fn load() -> FireResult<Self> {
        Self::load_from_candidates(hip_library_candidates())
    }

    /// Dynamically loads an AMD HIP runtime shared library from `candidates` and resolves symbols.
    pub fn load_from_candidates(candidates: &[&str]) -> FireResult<Self> {
        let mut loaded = None;
        for name in candidates {
            // SAFETY: Loading standard AMD HIP shared library by filename; failure returns
            // `BackendUnavailable` cleanly.
            if let Ok(lib) = unsafe { Library::new(name) } {
                loaded = Some(lib);
                break;
            }
        }
        let Some(lib) = loaded else {
            return Err(FireError::BackendUnavailable(
                "AMD ROCm HIP library (amdhip64.dll / amdhip64_6.dll / libamdhip64.so.6 / libamdhip64.so) is not available on this host"
                    .into(),
            ));
        };

        let symbols = HipRuntimeSymbols {
            hip_init: load_hip_sym_req!(lib, b"hipInit\0", FnHipInit),
            hip_get_device_count: load_hip_sym_req!(
                lib,
                b"hipGetDeviceCount\0",
                FnHipGetDeviceCount
            ),
            hip_set_device: load_hip_sym_req!(lib, b"hipSetDevice\0", FnHipSetDevice),
            hip_device_get_name: load_hip_sym_opt!(lib, b"hipDeviceGetName\0", FnHipDeviceGetName),
            hip_get_device_properties: load_hip_sym_opt!(
                lib,
                b"hipGetDevicePropertiesR0600\0",
                FnHipGetDeviceProperties
            )
            .or_else(|| {
                load_hip_sym_opt!(lib, b"hipGetDeviceProperties\0", FnHipGetDeviceProperties)
            }),
            hip_driver_get_version: load_hip_sym_opt!(
                lib,
                b"hipDriverGetVersion\0",
                FnHipDriverGetVersion
            ),
            hip_mem_get_info: load_hip_sym_opt!(lib, b"hipMemGetInfo\0", FnHipMemGetInfo),
            hip_malloc: load_hip_sym_req!(lib, b"hipMalloc\0", FnHipMalloc),
            hip_free: load_hip_sym_req!(lib, b"hipFree\0", FnHipFree),
            hip_memcpy_htod_async: load_hip_sym_req!(
                lib,
                b"hipMemcpyHtoDAsync\0",
                FnHipMemcpyHtoDAsync
            ),
            hip_memcpy_dtoh_async: load_hip_sym_req!(
                lib,
                b"hipMemcpyDtoHAsync\0",
                FnHipMemcpyDtoHAsync
            ),
            hip_memcpy_dtod_async: load_hip_sym_req!(
                lib,
                b"hipMemcpyDtoDAsync\0",
                FnHipMemcpyDtoDAsync
            ),
            hip_memset_d8_async: load_hip_sym_req!(lib, b"hipMemsetD8Async\0", FnHipMemsetD8Async),
            hip_stream_create: load_hip_sym_req!(lib, b"hipStreamCreate\0", FnHipStreamCreate),
            hip_stream_destroy: load_hip_sym_req!(lib, b"hipStreamDestroy\0", FnHipStreamDestroy),
            hip_stream_synchronize: load_hip_sym_req!(
                lib,
                b"hipStreamSynchronize\0",
                FnHipStreamSynchronize
            ),
            hip_module_load_data: load_hip_sym_req!(
                lib,
                b"hipModuleLoadData\0",
                FnHipModuleLoadData
            ),
            hip_module_unload: load_hip_sym_req!(lib, b"hipModuleUnload\0", FnHipModuleUnload),
            hip_module_get_function: load_hip_sym_req!(
                lib,
                b"hipModuleGetFunction\0",
                FnHipModuleGetFunction
            ),
            hip_module_launch_kernel: load_hip_sym_req!(
                lib,
                b"hipModuleLaunchKernel\0",
                FnHipModuleLaunchKernel
            ),
        };

        let async_symbols = HipAsyncSymbols {
            hip_stream_create_with_flags: load_hip_sym_opt!(
                lib,
                b"hipStreamCreateWithFlags\0",
                FnHipStreamCreateWithFlags
            ),
            hip_stream_create_with_priority: load_hip_sym_opt!(
                lib,
                b"hipStreamCreateWithPriority\0",
                FnHipStreamCreateWithPriority
            ),
            hip_stream_destroy: Some(symbols.hip_stream_destroy),
            hip_stream_synchronize: Some(symbols.hip_stream_synchronize),
            hip_stream_query: load_hip_sym_opt!(lib, b"hipStreamQuery\0", FnHipStreamQuery),
            hip_stream_wait_event: load_hip_sym_opt!(
                lib,
                b"hipStreamWaitEvent\0",
                FnHipStreamWaitEvent
            ),
            hip_event_create_with_flags: load_hip_sym_opt!(
                lib,
                b"hipEventCreateWithFlags\0",
                FnHipEventCreateWithFlags
            ),
            hip_event_destroy: load_hip_sym_opt!(lib, b"hipEventDestroy\0", FnHipEventDestroy),
            hip_event_record: load_hip_sym_opt!(lib, b"hipEventRecord\0", FnHipEventRecord),
            hip_event_synchronize: load_hip_sym_opt!(
                lib,
                b"hipEventSynchronize\0",
                FnHipEventSynchronize
            ),
            hip_event_query: load_hip_sym_opt!(lib, b"hipEventQuery\0", FnHipEventQuery),
            hip_event_elapsed_time: load_hip_sym_opt!(
                lib,
                b"hipEventElapsedTime\0",
                FnHipEventElapsedTime
            ),
            hip_host_malloc: load_hip_sym_opt!(lib, b"hipHostMalloc\0", FnHipHostMalloc),
            hip_host_free: load_hip_sym_opt!(lib, b"hipHostFree\0", FnHipHostFree),
            hip_memcpy_htod_async: Some(symbols.hip_memcpy_htod_async),
            hip_memcpy_dtoh_async: Some(symbols.hip_memcpy_dtoh_async),
            hip_stream_begin_capture: load_hip_sym_opt!(
                lib,
                b"hipStreamBeginCapture\0",
                FnHipStreamBeginCapture
            ),
            hip_stream_end_capture: load_hip_sym_opt!(
                lib,
                b"hipStreamEndCapture\0",
                FnHipStreamEndCapture
            ),
            hip_graph_instantiate: load_hip_sym_opt!(
                lib,
                b"hipGraphInstantiate\0",
                FnHipGraphInstantiate
            ),
            hip_graph_launch: load_hip_sym_opt!(lib, b"hipGraphLaunch\0", FnHipGraphLaunch),
            hip_graph_destroy: load_hip_sym_opt!(lib, b"hipGraphDestroy\0", FnHipGraphDestroy),
            hip_graph_exec_destroy: load_hip_sym_opt!(
                lib,
                b"hipGraphExecDestroy\0",
                FnHipGraphExecDestroy
            ),
        };

        Ok(Self {
            symbols,
            async_symbols,
            _lib: Some(lib),
        })
    }

    /// Constructs a [`LoadedHipDriver`] from an injected [`HipRuntimeSymbols`] table (for unit tests).
    pub fn from_symbols(symbols: HipRuntimeSymbols) -> Self {
        let async_symbols = HipAsyncSymbols {
            hip_stream_destroy: Some(symbols.hip_stream_destroy),
            hip_stream_synchronize: Some(symbols.hip_stream_synchronize),
            hip_memcpy_htod_async: Some(symbols.hip_memcpy_htod_async),
            hip_memcpy_dtoh_async: Some(symbols.hip_memcpy_dtoh_async),
            ..HipAsyncSymbols::default()
        };
        Self {
            symbols,
            async_symbols,
            _lib: None,
        }
    }

    /// Constructs a [`LoadedHipDriver`] from injected [`HipRuntimeSymbols`] and [`HipAsyncSymbols`]
    /// tables (for deterministic async/event/pinned/graph unit tests without AMD hardware).
    pub fn from_symbols_with_async(
        symbols: HipRuntimeSymbols,
        async_symbols: HipAsyncSymbols,
    ) -> Self {
        Self {
            symbols,
            async_symbols,
            _lib: None,
        }
    }

    /// Replaces the optional [`HipAsyncSymbols`] table on this driver handle.
    pub fn with_async_symbols(mut self, async_symbols: HipAsyncSymbols) -> Self {
        self.async_symbols = async_symbols;
        self
    }

    /// Binds `rocm:<ordinal>` as the calling thread's active HIP device (`hipSetDevice`).
    pub fn set_device(&self, ordinal: usize) -> FireResult<()> {
        let device_id = c_int::try_from(ordinal).map_err(|_| {
            FireError::InvalidArgument(format!("ROCm device ordinal {ordinal} overflows c_int"))
        })?;
        // SAFETY: `hip_set_device` is a valid entry point kept alive by `self`.
        let res = unsafe { (self.symbols.hip_set_device)(device_id) };
        hip_check(res, "hipSetDevice")
    }

    /// Creates a HIP stream with explicit `flags` (`hipStreamCreateWithFlags`).
    pub fn stream_create_with_flags(&self, flags: c_uint) -> FireResult<HipStream> {
        let f = self
            .async_symbols
            .hip_stream_create_with_flags
            .ok_or_else(|| missing_hip_symbol("hipStreamCreateWithFlags"))?;
        let mut stream: HipStream = ptr::null_mut();
        // SAFETY: `f` is a resolved `hipStreamCreateWithFlags` entry point and `&mut stream` is valid.
        let res = unsafe { f(&mut stream, flags) };
        hip_check(res, "hipStreamCreateWithFlags")?;
        if stream.is_null() {
            return Err(FireError::BackendError(
                "hipStreamCreateWithFlags returned null hipStream_t".into(),
            ));
        }
        Ok(stream)
    }

    /// Creates a HIP stream with explicit `flags` and `priority` (`hipStreamCreateWithPriority`).
    pub fn stream_create_with_priority(
        &self,
        flags: c_uint,
        priority: c_int,
    ) -> FireResult<HipStream> {
        let f = self
            .async_symbols
            .hip_stream_create_with_priority
            .ok_or_else(|| missing_hip_symbol("hipStreamCreateWithPriority"))?;
        let mut stream: HipStream = ptr::null_mut();
        // SAFETY: `f` is a resolved `hipStreamCreateWithPriority` entry point and `&mut stream` is valid.
        let res = unsafe { f(&mut stream, flags, priority) };
        hip_check(res, "hipStreamCreateWithPriority")?;
        if stream.is_null() {
            return Err(FireError::BackendError(
                "hipStreamCreateWithPriority returned null hipStream_t".into(),
            ));
        }
        Ok(stream)
    }

    /// Destroys a non-null HIP stream (`hipStreamDestroy`).
    ///
    /// # Safety
    /// `stream` must be null or a valid, live `hipStream_t` owned by the caller that has not
    /// already been destroyed and has no remaining callers after this call.
    pub(crate) unsafe fn stream_destroy(&self, stream: HipStream) -> FireResult<()> {
        let f = self
            .async_symbols
            .hip_stream_destroy
            .ok_or_else(|| missing_hip_symbol("hipStreamDestroy"))?;
        if stream.is_null() {
            return Ok(());
        }
        // SAFETY: Caller guarantees `stream` is a valid non-null `hipStream_t` handle owned by it.
        let res = unsafe { f(stream) };
        hip_check(res, "hipStreamDestroy")
    }

    /// Blocks until all work submitted to `stream` completes (`hipStreamSynchronize`).
    ///
    /// # Safety
    /// `stream` must be null (HIP default stream) or a valid, live `hipStream_t` on the active device.
    pub(crate) unsafe fn stream_synchronize(&self, stream: HipStream) -> FireResult<()> {
        let f = self
            .async_symbols
            .hip_stream_synchronize
            .ok_or_else(|| missing_hip_symbol("hipStreamSynchronize"))?;
        // SAFETY: Caller guarantees `stream` is valid or null (HIP default stream).
        let res = unsafe { f(stream) };
        hip_check(res, "hipStreamSynchronize")
    }

    /// Queries whether all operations on `stream` have completed (`hipStreamQuery`).
    ///
    /// Returns `Ok(true)` on `hipSuccess`, `Ok(false)` on `hipErrorNotReady`, and `Err` otherwise.
    ///
    /// # Safety
    /// `stream` must be null (HIP default stream) or a valid, live `hipStream_t` on the active device.
    pub(crate) unsafe fn stream_query(&self, stream: HipStream) -> FireResult<bool> {
        let f = self
            .async_symbols
            .hip_stream_query
            .ok_or_else(|| missing_hip_symbol("hipStreamQuery"))?;
        // SAFETY: Caller guarantees `stream` is valid or null (HIP default stream).
        let res = unsafe { f(stream) };
        if res == HIP_SUCCESS {
            Ok(true)
        } else if res == HIP_ERROR_NOT_READY {
            Ok(false)
        } else {
            hip_check(res, "hipStreamQuery").map(|()| false)
        }
    }

    /// Makes future work submitted to `stream` wait for `event` (`hipStreamWaitEvent`).
    ///
    /// # Safety
    /// `stream` must be null or a valid, live `hipStream_t`, and `event` must be a valid, live
    /// non-null `hipEvent_t`.
    pub(crate) unsafe fn stream_wait_event(
        &self,
        stream: HipStream,
        event: HipEvent,
        flags: c_uint,
    ) -> FireResult<()> {
        let f = self
            .async_symbols
            .hip_stream_wait_event
            .ok_or_else(|| missing_hip_symbol("hipStreamWaitEvent"))?;
        if event.is_null() {
            return Err(FireError::InvalidArgument(
                "hipStreamWaitEvent received null hipEvent_t".into(),
            ));
        }
        // SAFETY: Caller guarantees `event` is a valid non-null `hipEvent_t` and `stream` is valid or null.
        let res = unsafe { f(stream, event, flags) };
        hip_check(res, "hipStreamWaitEvent")
    }

    /// Creates a HIP event with explicit `flags` (`hipEventCreateWithFlags`).
    pub fn event_create_with_flags(&self, flags: c_uint) -> FireResult<HipEvent> {
        let f = self
            .async_symbols
            .hip_event_create_with_flags
            .ok_or_else(|| missing_hip_symbol("hipEventCreateWithFlags"))?;
        let mut event: HipEvent = ptr::null_mut();
        // SAFETY: `f` is a resolved `hipEventCreateWithFlags` entry point and `&mut event` is valid.
        let res = unsafe { f(&mut event, flags) };
        hip_check(res, "hipEventCreateWithFlags")?;
        if event.is_null() {
            return Err(FireError::BackendError(
                "hipEventCreateWithFlags returned null hipEvent_t".into(),
            ));
        }
        Ok(event)
    }

    /// Destroys a non-null HIP event (`hipEventDestroy`).
    ///
    /// # Safety
    /// `event` must be null or a valid, live `hipEvent_t` owned by the caller that is not used
    /// after destruction.
    pub(crate) unsafe fn event_destroy(&self, event: HipEvent) -> FireResult<()> {
        let f = self
            .async_symbols
            .hip_event_destroy
            .ok_or_else(|| missing_hip_symbol("hipEventDestroy"))?;
        if event.is_null() {
            return Ok(());
        }
        // SAFETY: Caller guarantees `event` is a valid non-null `hipEvent_t` handle owned by it.
        let res = unsafe { f(event) };
        hip_check(res, "hipEventDestroy")
    }

    /// Records `event` on `stream` (`hipEventRecord`).
    ///
    /// # Safety
    /// `event` must be a valid, live non-null `hipEvent_t` and `stream` must be null or a valid,
    /// live `hipStream_t` on the same device.
    pub(crate) unsafe fn event_record(&self, event: HipEvent, stream: HipStream) -> FireResult<()> {
        let f = self
            .async_symbols
            .hip_event_record
            .ok_or_else(|| missing_hip_symbol("hipEventRecord"))?;
        if event.is_null() {
            return Err(FireError::InvalidArgument(
                "hipEventRecord received null hipEvent_t".into(),
            ));
        }
        // SAFETY: Caller guarantees `event` is valid non-null and `stream` is valid or null.
        let res = unsafe { f(event, stream) };
        hip_check(res, "hipEventRecord")
    }

    /// Blocks until `event` has completed (`hipEventSynchronize`).
    ///
    /// # Safety
    /// `event` must be a valid, live non-null `hipEvent_t`.
    pub(crate) unsafe fn event_synchronize(&self, event: HipEvent) -> FireResult<()> {
        let f = self
            .async_symbols
            .hip_event_synchronize
            .ok_or_else(|| missing_hip_symbol("hipEventSynchronize"))?;
        if event.is_null() {
            return Err(FireError::InvalidArgument(
                "hipEventSynchronize received null hipEvent_t".into(),
            ));
        }
        // SAFETY: Caller guarantees `event` is a valid non-null `hipEvent_t`.
        let res = unsafe { f(event) };
        hip_check(res, "hipEventSynchronize")
    }

    /// Queries whether `event` has completed (`hipEventQuery`).
    ///
    /// Returns `Ok(true)` on `hipSuccess`, `Ok(false)` on `hipErrorNotReady`, and `Err` otherwise.
    ///
    /// # Safety
    /// `event` must be a valid, live non-null `hipEvent_t`.
    pub(crate) unsafe fn event_query(&self, event: HipEvent) -> FireResult<bool> {
        let f = self
            .async_symbols
            .hip_event_query
            .ok_or_else(|| missing_hip_symbol("hipEventQuery"))?;
        if event.is_null() {
            return Err(FireError::InvalidArgument(
                "hipEventQuery received null hipEvent_t".into(),
            ));
        }
        // SAFETY: Caller guarantees `event` is a valid non-null `hipEvent_t`.
        let res = unsafe { f(event) };
        if res == HIP_SUCCESS {
            Ok(true)
        } else if res == HIP_ERROR_NOT_READY {
            Ok(false)
        } else {
            hip_check(res, "hipEventQuery").map(|()| false)
        }
    }

    /// Computes elapsed milliseconds between two recorded timing-enabled HIP events (`hipEventElapsedTime`).
    ///
    /// # Safety
    /// Both `start` and `stop` must be valid, live, timing-enabled `hipEvent_t` handles recorded
    /// on the active device.
    pub(crate) unsafe fn event_elapsed_time(
        &self,
        start: HipEvent,
        stop: HipEvent,
    ) -> FireResult<f32> {
        let f = self
            .async_symbols
            .hip_event_elapsed_time
            .ok_or_else(|| missing_hip_symbol("hipEventElapsedTime"))?;
        if start.is_null() || stop.is_null() {
            return Err(FireError::InvalidArgument(
                "hipEventElapsedTime received null hipEvent_t".into(),
            ));
        }
        let mut ms: f32 = 0.0;
        // SAFETY: Caller guarantees `start` and `stop` are valid non-null `hipEvent_t` handles
        // and `&mut ms` is valid.
        let res = unsafe { f(&mut ms, start, stop) };
        hip_check(res, "hipEventElapsedTime")?;
        Ok(ms)
    }

    /// Allocates `size` bytes of page-locked (pinned) host memory (`hipHostMalloc`).
    pub fn host_malloc(&self, size: usize, flags: c_uint) -> FireResult<*mut c_void> {
        let f = self
            .async_symbols
            .hip_host_malloc
            .ok_or_else(|| missing_hip_symbol("hipHostMalloc"))?;
        if size == 0 {
            return Ok(ptr::null_mut());
        }
        let mut raw_ptr: *mut c_void = ptr::null_mut();
        // SAFETY: `f` is a resolved `hipHostMalloc` entry point and `&mut raw_ptr` is valid.
        let res = unsafe { f(&mut raw_ptr, size, flags) };
        hip_check(res, "hipHostMalloc")?;
        if raw_ptr.is_null() {
            return Err(FireError::BackendError(
                "hipHostMalloc returned null host pointer".into(),
            ));
        }
        Ok(raw_ptr)
    }

    /// Frees page-locked (pinned) host memory previously allocated by `hipHostMalloc` (`hipHostFree`).
    ///
    /// # Safety
    /// `ptr` must be null or a valid host pointer allocated by `hipHostMalloc` on this runtime
    /// that has not yet been freed and will not be dereferenced again.
    pub(crate) unsafe fn host_free(&self, ptr: *mut c_void) -> FireResult<()> {
        let f = self
            .async_symbols
            .hip_host_free
            .ok_or_else(|| missing_hip_symbol("hipHostFree"))?;
        if ptr.is_null() {
            return Ok(());
        }
        // SAFETY: Caller guarantees `ptr` was allocated by `hipHostMalloc` and is freed once here.
        let res = unsafe { f(ptr) };
        hip_check(res, "hipHostFree")
    }

    /// Enqueues an asynchronous host-to-device byte copy on `stream` (`hipMemcpyHtoDAsync`).
    ///
    /// # Safety
    /// `dst_device` must be a valid HIP device allocation with at least `src_host.len()` writable
    /// bytes, `stream` must be null or a valid `hipStream_t`, and both `src_host` and `dst_device`
    /// must remain valid and unaliased until `stream` completes.
    #[allow(dead_code)]
    pub(crate) unsafe fn memcpy_htod_async(
        &self,
        dst_device: HipDevicePtr,
        src_host: &[u8],
        stream: HipStream,
    ) -> FireResult<()> {
        let f = self
            .async_symbols
            .hip_memcpy_htod_async
            .ok_or_else(|| missing_hip_symbol("hipMemcpyHtoDAsync"))?;
        if src_host.is_empty() {
            return Ok(());
        }
        if dst_device.is_null() {
            return Err(FireError::InvalidArgument(
                "hipMemcpyHtoDAsync received null destination device pointer".into(),
            ));
        }
        // SAFETY: Caller guarantees `dst_device`, `src_host`, and `stream` lifetimes and bounds.
        let res = unsafe { f(dst_device, src_host.as_ptr().cast(), src_host.len(), stream) };
        hip_check(res, "hipMemcpyHtoDAsync")
    }

    /// Enqueues an asynchronous device-to-host byte copy on `stream` (`hipMemcpyDtoHAsync`).
    ///
    /// # Safety
    /// `src_device` must be a valid HIP device allocation with at least `dst_host.len()` readable
    /// bytes, `stream` must be null or a valid `hipStream_t`, and both `dst_host` and `src_device`
    /// must remain valid and exclusively reserved until `stream` completes.
    #[allow(dead_code)]
    pub(crate) unsafe fn memcpy_dtoh_async(
        &self,
        dst_host: &mut [u8],
        src_device: HipDevicePtr,
        stream: HipStream,
    ) -> FireResult<()> {
        let f = self
            .async_symbols
            .hip_memcpy_dtoh_async
            .ok_or_else(|| missing_hip_symbol("hipMemcpyDtoHAsync"))?;
        if dst_host.is_empty() {
            return Ok(());
        }
        if src_device.is_null() {
            return Err(FireError::InvalidArgument(
                "hipMemcpyDtoHAsync received null source device pointer".into(),
            ));
        }
        // SAFETY: Caller guarantees `src_device`, `dst_host`, and `stream` lifetimes and bounds.
        let res = unsafe {
            f(
                dst_host.as_mut_ptr().cast(),
                src_device,
                dst_host.len(),
                stream,
            )
        };
        hip_check(res, "hipMemcpyDtoHAsync")
    }

    /// Begins HIP graph capture on `stream` (`hipStreamBeginCapture`).
    ///
    /// # Safety
    /// `stream` must be a valid, live non-default `hipStream_t` on the active device.
    pub(crate) unsafe fn stream_begin_capture(
        &self,
        stream: HipStream,
        mode: HipStreamCaptureMode,
    ) -> FireResult<()> {
        let f = self
            .async_symbols
            .hip_stream_begin_capture
            .ok_or_else(|| missing_hip_symbol("hipStreamBeginCapture"))?;
        // SAFETY: Caller guarantees `stream` is a valid `hipStream_t` and `mode` is valid.
        let res = unsafe { f(stream, mode) };
        hip_check(res, "hipStreamBeginCapture")
    }

    /// Ends HIP graph capture on `stream` and returns the captured `hipGraph_t` (`hipStreamEndCapture`).
    ///
    /// # Safety
    /// `stream` must be a valid, live `hipStream_t` currently in graph capture mode.
    pub(crate) unsafe fn stream_end_capture(&self, stream: HipStream) -> FireResult<HipGraphRaw> {
        let f = self
            .async_symbols
            .hip_stream_end_capture
            .ok_or_else(|| missing_hip_symbol("hipStreamEndCapture"))?;
        let mut graph: HipGraphRaw = ptr::null_mut();
        // SAFETY: Caller guarantees `stream` is a valid capturing `hipStream_t` and `&mut graph` is valid.
        let res = unsafe { f(stream, &mut graph) };
        hip_check(res, "hipStreamEndCapture")?;
        if graph.is_null() {
            return Err(FireError::BackendError(
                "hipStreamEndCapture returned null hipGraph_t".into(),
            ));
        }
        Ok(graph)
    }

    /// Instantiates a captured `hipGraph_t` into an executable `hipGraphExec_t` (`hipGraphInstantiate`).
    ///
    /// # Safety
    /// `graph` must be a valid, live non-null `hipGraph_t` created by `hipStreamEndCapture`.
    pub(crate) unsafe fn graph_instantiate(
        &self,
        graph: HipGraphRaw,
    ) -> FireResult<HipGraphExecRaw> {
        let f = self
            .async_symbols
            .hip_graph_instantiate
            .ok_or_else(|| missing_hip_symbol("hipGraphInstantiate"))?;
        if graph.is_null() {
            return Err(FireError::InvalidArgument(
                "hipGraphInstantiate received null hipGraph_t".into(),
            ));
        }
        let mut graph_exec: HipGraphExecRaw = ptr::null_mut();
        // SAFETY: Caller guarantees `graph` is a valid non-null `hipGraph_t`; null error-node
        // and log pointers are explicitly permitted by the AMD HIP `hipGraphInstantiate` C API.
        let res = unsafe { f(&mut graph_exec, graph, ptr::null_mut(), ptr::null_mut(), 0) };
        hip_check(res, "hipGraphInstantiate")?;
        if graph_exec.is_null() {
            return Err(FireError::BackendError(
                "hipGraphInstantiate returned null hipGraphExec_t".into(),
            ));
        }
        Ok(graph_exec)
    }

    /// Launches an instantiated `hipGraphExec_t` on `stream` (`hipGraphLaunch`).
    ///
    /// # Safety
    /// `graph_exec` must be a valid, live non-null `hipGraphExec_t` and `stream` must be null or a
    /// valid, live `hipStream_t` on the active device.
    pub(crate) unsafe fn graph_launch(
        &self,
        graph_exec: HipGraphExecRaw,
        stream: HipStream,
    ) -> FireResult<()> {
        let f = self
            .async_symbols
            .hip_graph_launch
            .ok_or_else(|| missing_hip_symbol("hipGraphLaunch"))?;
        if graph_exec.is_null() {
            return Err(FireError::InvalidArgument(
                "hipGraphLaunch received null hipGraphExec_t".into(),
            ));
        }
        // SAFETY: Caller guarantees `graph_exec` is valid non-null and `stream` is valid or null.
        let res = unsafe { f(graph_exec, stream) };
        hip_check(res, "hipGraphLaunch")
    }

    /// Destroys a non-null `hipGraph_t` (`hipGraphDestroy`).
    ///
    /// # Safety
    /// `graph` must be null or a valid, live `hipGraph_t` owned by the caller and unused thereafter.
    pub(crate) unsafe fn graph_destroy(&self, graph: HipGraphRaw) -> FireResult<()> {
        let f = self
            .async_symbols
            .hip_graph_destroy
            .ok_or_else(|| missing_hip_symbol("hipGraphDestroy"))?;
        if graph.is_null() {
            return Ok(());
        }
        // SAFETY: Caller guarantees `graph` is a valid non-null `hipGraph_t` owned by it.
        let res = unsafe { f(graph) };
        hip_check(res, "hipGraphDestroy")
    }

    /// Destroys a non-null `hipGraphExec_t` (`hipGraphExecDestroy`).
    ///
    /// # Safety
    /// `graph_exec` must be null or a valid, live `hipGraphExec_t` owned by the caller and unused
    /// thereafter.
    pub(crate) unsafe fn graph_exec_destroy(&self, graph_exec: HipGraphExecRaw) -> FireResult<()> {
        let f = self
            .async_symbols
            .hip_graph_exec_destroy
            .ok_or_else(|| missing_hip_symbol("hipGraphExecDestroy"))?;
        if graph_exec.is_null() {
            return Ok(());
        }
        // SAFETY: Caller guarantees `graph_exec` is a valid non-null `hipGraphExec_t` owned by it.
        let res = unsafe { f(graph_exec) };
        hip_check(res, "hipGraphExecDestroy")
    }
}

#[inline]
fn missing_hip_symbol(sym: &str) -> FireError {
    FireError::BackendUnavailable(format!("AMD HIP symbol '{sym}' is not available"))
}

impl LoadedHipblas {
    /// Attempts to dynamically load AMD hipBLAS (`hipblas.dll` / `libhipblas.so.2`).
    pub fn try_load() -> Option<Self> {
        Self::try_load_from_candidates(hipblas_library_candidates())
    }

    /// Attempts to dynamically load hipBLAS from `candidates` and resolve required symbols.
    pub fn try_load_from_candidates(candidates: &[&str]) -> Option<Self> {
        for name in candidates {
            // SAFETY: Loading optional AMD hipBLAS shared library by standard filename.
            let Ok(lib) = (unsafe { Library::new(name) }) else {
                continue;
            };
            let Some(hipblas_create) = load_hip_sym_opt!(lib, b"hipblasCreate\0", FnHipblasCreate)
            else {
                continue;
            };
            let Some(hipblas_destroy) =
                load_hip_sym_opt!(lib, b"hipblasDestroy\0", FnHipblasDestroy)
            else {
                continue;
            };
            let hipblas_set_stream =
                load_hip_sym_opt!(lib, b"hipblasSetStream\0", FnHipblasSetStream);
            let Some(hipblas_sgemm) = load_hip_sym_opt!(lib, b"hipblasSgemm\0", FnHipblasSgemm)
            else {
                continue;
            };
            return Some(Self {
                symbols: HipblasSymbols {
                    hipblas_create,
                    hipblas_destroy,
                    hipblas_set_stream,
                    hipblas_sgemm,
                },
                _lib: Some(lib),
            });
        }
        None
    }

    /// Constructs a [`LoadedHipblas`] from an injected [`HipblasSymbols`] table (for unit tests).
    pub fn from_symbols(symbols: HipblasSymbols) -> Self {
        Self {
            symbols,
            _lib: None,
        }
    }
}

/// Converts a ROCm HIP `hipError_t` status code into `FireResult<()>`.
#[inline]
pub fn hip_check(res: HipError, op: &str) -> FireResult<()> {
    if res == HIP_SUCCESS {
        Ok(())
    } else if res == HIP_ERROR_NO_DEVICE
        || res == HIP_ERROR_NOT_INITIALIZED
        || res == HIP_ERROR_INVALID_DEVICE
    {
        Err(FireError::BackendUnavailable(format!(
            "ROCm HIP '{op}' unavailable (hipError_t {res})"
        )))
    } else {
        Err(FireError::BackendError(format!(
            "ROCm HIP '{op}' failed with hipError_t {res}"
        )))
    }
}

/// Converts an AMD hipBLAS `hipblasStatus_t` status code into `FireResult<()>`.
#[inline]
pub fn hipblas_check(res: HipblasStatus, op: &str) -> FireResult<()> {
    if res == HIPBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(FireError::BackendError(format!(
            "hipBLAS '{op}' failed with hipblasStatus_t {res}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static MOCK_HIPBLAS_CREATE_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_HIPBLAS_SET_STREAM_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_HIPBLAS_SGEMM_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_HIPBLAS_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn mock_hipblas_create(handle: *mut HipblasHandle) -> HipblasStatus {
        if handle.is_null() {
            return 1;
        }
        MOCK_HIPBLAS_CREATE_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Checked non-null; caller provides a valid mutable `HipblasHandle` slot.
        unsafe { *handle = 0x2468usize as HipblasHandle };
        HIPBLAS_STATUS_SUCCESS
    }

    unsafe extern "C" fn mock_hipblas_destroy(handle: HipblasHandle) -> HipblasStatus {
        if handle.is_null() {
            return 1;
        }
        MOCK_HIPBLAS_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        HIPBLAS_STATUS_SUCCESS
    }

    unsafe extern "C" fn mock_hipblas_set_stream(
        handle: HipblasHandle,
        _stream: HipStream,
    ) -> HipblasStatus {
        if handle.is_null() {
            return 1;
        }
        MOCK_HIPBLAS_SET_STREAM_CALLS.fetch_add(1, Ordering::Relaxed);
        HIPBLAS_STATUS_SUCCESS
    }

    unsafe extern "C" fn mock_hipblas_sgemm(
        handle: HipblasHandle,
        transa: HipblasOperation,
        transb: HipblasOperation,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const f32,
        _a: *const f32,
        _lda: c_int,
        _b: *const f32,
        _ldb: c_int,
        beta: *const f32,
        _c: *mut f32,
        _ldc: c_int,
    ) -> HipblasStatus {
        if handle.is_null()
            || alpha.is_null()
            || beta.is_null()
            || m <= 0
            || n <= 0
            || k <= 0
            || (transa != HIPBLAS_OP_N && transa != HIPBLAS_OP_T && transa != HIPBLAS_OP_C)
            || (transb != HIPBLAS_OP_N && transb != HIPBLAS_OP_T && transb != HIPBLAS_OP_C)
        {
            return 4;
        }
        MOCK_HIPBLAS_SGEMM_CALLS.fetch_add(1, Ordering::Relaxed);
        HIPBLAS_STATUS_SUCCESS
    }

    #[test]
    fn missing_hip_and_hipblas_candidates_return_clean_unavailable() {
        let drv = LoadedHipDriver::load_from_candidates(&[
            "__fire_missing_amdhip64_0__.dll",
            "__fire_missing_libamdhip64_1__.so.6",
        ]);
        assert!(matches!(drv, Err(FireError::BackendUnavailable(_))));

        let hipblas = LoadedHipblas::try_load_from_candidates(&[
            "__fire_missing_hipblas_0__.dll",
            "__fire_missing_libhipblas_1__.so.2",
        ]);
        assert!(hipblas.is_none());
    }

    #[test]
    fn hip_check_and_hipblas_check_map_error_codes() {
        assert!(hip_check(HIP_SUCCESS, "hipInit").is_ok());
        assert!(matches!(
            hip_check(HIP_ERROR_NO_DEVICE, "hipGetDeviceCount"),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            hip_check(HIP_ERROR_NOT_INITIALIZED, "hipSetDevice"),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            hip_check(HIP_ERROR_INVALID_DEVICE, "hipSetDevice"),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            hip_check(2, "hipMalloc"),
            Err(FireError::BackendError(_))
        ));

        assert!(hipblas_check(HIPBLAS_STATUS_SUCCESS, "hipblasSgemm").is_ok());
        assert!(matches!(
            hipblas_check(4, "hipblasSgemm"),
            Err(FireError::BackendError(_))
        ));
    }

    #[test]
    fn injectable_mock_hipblas_symbols_roundtrip() {
        let before_create = MOCK_HIPBLAS_CREATE_CALLS.load(Ordering::Relaxed);
        let before_set_stream = MOCK_HIPBLAS_SET_STREAM_CALLS.load(Ordering::Relaxed);
        let before_sgemm = MOCK_HIPBLAS_SGEMM_CALLS.load(Ordering::Relaxed);
        let before_destroy = MOCK_HIPBLAS_DESTROY_CALLS.load(Ordering::Relaxed);

        let hipblas = LoadedHipblas::from_symbols(HipblasSymbols {
            hipblas_create: mock_hipblas_create,
            hipblas_destroy: mock_hipblas_destroy,
            hipblas_set_stream: Some(mock_hipblas_set_stream),
            hipblas_sgemm: mock_hipblas_sgemm,
        });

        let mut handle: HipblasHandle = std::ptr::null_mut();
        // SAFETY: Valid mock hipBLAS function pointers matching C ABI.
        let st_create = unsafe { (hipblas.symbols.hipblas_create)(&mut handle) };
        assert!(hipblas_check(st_create, "hipblasCreate").is_ok());
        assert!(!handle.is_null());

        if let Some(set_stream) = hipblas.symbols.hipblas_set_stream {
            // SAFETY: Valid mock handle returned by `mock_hipblas_create`.
            let st_stream = unsafe { set_stream(handle, 0xABCDusize as HipStream) };
            assert!(hipblas_check(st_stream, "hipblasSetStream").is_ok());
        }

        let alpha = 1.0f32;
        let beta = 0.0f32;
        // SAFETY: Valid mock handle and host scalar pointers.
        let st_gemm = unsafe {
            (hipblas.symbols.hipblas_sgemm)(
                handle,
                HIPBLAS_OP_N,
                HIPBLAS_OP_N,
                4,
                4,
                4,
                &alpha,
                std::ptr::null(),
                4,
                std::ptr::null(),
                4,
                &beta,
                std::ptr::null_mut(),
                4,
            )
        };
        assert!(hipblas_check(st_gemm, "hipblasSgemm").is_ok());

        // SAFETY: Valid mock handle returned by `mock_hipblas_create`.
        let st_destroy = unsafe { (hipblas.symbols.hipblas_destroy)(handle) };
        assert!(hipblas_check(st_destroy, "hipblasDestroy").is_ok());

        assert_eq!(
            MOCK_HIPBLAS_CREATE_CALLS.load(Ordering::Relaxed),
            before_create + 1
        );
        assert_eq!(
            MOCK_HIPBLAS_SET_STREAM_CALLS.load(Ordering::Relaxed),
            before_set_stream + 1
        );
        assert_eq!(
            MOCK_HIPBLAS_SGEMM_CALLS.load(Ordering::Relaxed),
            before_sgemm + 1
        );
        assert_eq!(
            MOCK_HIPBLAS_DESTROY_CALLS.load(Ordering::Relaxed),
            before_destroy + 1
        );
    }

    #[test]
    fn missing_async_symbols_return_backend_unavailable() {
        use crate::rocm::pool::mock_vram::mock_runtime_symbols;

        let drv = LoadedHipDriver::from_symbols(mock_runtime_symbols());
        assert!(matches!(
            drv.stream_create_with_flags(HIP_STREAM_NON_BLOCKING),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            drv.stream_create_with_priority(HIP_STREAM_NON_BLOCKING, -1),
            Err(FireError::BackendUnavailable(_))
        ));
        // SAFETY: All optional async symbols below are `None`, so no raw handle is dereferenced.
        unsafe {
            assert!(matches!(
                drv.stream_query(ptr::null_mut()),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                drv.stream_wait_event(ptr::null_mut(), 0x10usize as HipEvent, 0),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                drv.event_create_with_flags(HIP_EVENT_DEFAULT),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                drv.event_destroy(0x10usize as HipEvent),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                drv.event_record(0x10usize as HipEvent, ptr::null_mut()),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                drv.event_synchronize(0x10usize as HipEvent),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                drv.event_query(0x10usize as HipEvent),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                drv.event_elapsed_time(0x10usize as HipEvent, 0x20usize as HipEvent),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                drv.host_malloc(64, HIP_HOST_MALLOC_DEFAULT),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                drv.host_free(0x10usize as *mut c_void),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                drv.stream_begin_capture(ptr::null_mut(), HIP_STREAM_CAPTURE_MODE_GLOBAL),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                drv.stream_end_capture(ptr::null_mut()),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                drv.graph_instantiate(0x10usize as HipGraphRaw),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                drv.graph_launch(0x10usize as HipGraphExecRaw, ptr::null_mut()),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                drv.graph_destroy(0x10usize as HipGraphRaw),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                drv.graph_exec_destroy(0x10usize as HipGraphExecRaw),
                Err(FireError::BackendUnavailable(_))
            ));
        }
    }

    #[test]
    fn async_query_maps_not_ready_and_success() {
        use crate::rocm::pool::mock_vram::mock_runtime_symbols;

        unsafe extern "C" fn mock_stream_not_ready(_stream: HipStream) -> HipError {
            HIP_ERROR_NOT_READY
        }
        unsafe extern "C" fn mock_event_ready(_event: HipEvent) -> HipError {
            HIP_SUCCESS
        }

        let drv = LoadedHipDriver::from_symbols(mock_runtime_symbols()).with_async_symbols(
            HipAsyncSymbols {
                hip_stream_query: Some(mock_stream_not_ready),
                hip_event_query: Some(mock_event_ready),
                ..HipAsyncSymbols::default()
            },
        );
        // SAFETY: Mock query callbacks ignore pointer values and never dereference them.
        unsafe {
            assert!(!drv.stream_query(ptr::null_mut()).expect("not ready"));
            assert!(drv.event_query(0x42usize as HipEvent).expect("event ready"));
            assert!(matches!(
                drv.event_query(ptr::null_mut()),
                Err(FireError::InvalidArgument(_))
            ));
        }
    }
}
