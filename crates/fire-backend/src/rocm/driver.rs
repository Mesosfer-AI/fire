//! Runtime-loaded AMD ROCm HIP Runtime API (`amdhip64.dll` / `amdhip64_6.dll` /
//! `libamdhip64.so.6` / `libamdhip64.so`) and optional hipBLAS (`hipblas.dll` /
//! `libhipblas.so.2` / `libhipblas.so`) FFI bindings via `libloading` with zero
//! compile-time ROCm/HIP SDK dependencies.

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::fmt;

use fire_types::{FireError, FireResult};
use libloading::Library;

/// ROCm HIP runtime status code (`hipError_t`); `0` (`hipSuccess`) indicates success.
pub type HipError = c_int;

/// HIP device memory pointer (`hipDeviceptr_t`, defined as `void*` in AMD HIP).
pub type HipDevicePtr = *mut c_void;

/// Opaque HIP stream handle (`hipStream_t`).
pub type HipStream = *mut c_void;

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
pub type FnHipStreamDestroy = unsafe extern "C" fn(stream: HipStream) -> HipError;
pub type FnHipStreamSynchronize = unsafe extern "C" fn(stream: HipStream) -> HipError;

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

/// Owned AMD HIP runtime library handle keeping the dynamically loaded shared library alive for
/// the lifetime of all resolved function pointers in [`HipRuntimeSymbols`].
pub struct LoadedHipDriver {
    pub symbols: HipRuntimeSymbols,
    _lib: Option<Library>,
}

impl fmt::Debug for LoadedHipDriver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedHipDriver")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .field("symbols", &self.symbols)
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

        Ok(Self {
            symbols,
            _lib: Some(lib),
        })
    }

    /// Constructs a [`LoadedHipDriver`] from an injected [`HipRuntimeSymbols`] table (for unit tests).
    pub fn from_symbols(symbols: HipRuntimeSymbols) -> Self {
        Self {
            symbols,
            _lib: None,
        }
    }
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
}
