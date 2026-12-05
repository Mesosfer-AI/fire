//! Runtime-loaded CUDA Driver API (`nvcuda.dll` / `libcuda.so.1` / `libcuda.dylib`) and optional
//! cuBLAS (`cublas64_12.dll` / `libcublas.so.12`) FFI bindings via `libloading` with zero
//! compile-time CUDA SDK dependencies.

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::fmt;

use fire_types::{FireError, FireResult};
use libloading::Library;

/// CUDA Driver API status code (`CUresult`); `0` (`CUDA_SUCCESS`) indicates success.
pub type CuResult = c_int;

/// CUDA Driver API device handle (`CUdevice`, C `int`).
pub type CuDevice = c_int;

/// CUDA 64-bit device memory pointer (`CUdeviceptr_v2`).
pub type CuDevicePtr = u64;

/// Opaque CUDA Driver API context handle (`CUcontext`).
pub type CuContext = *mut c_void;

/// Opaque CUDA Driver API module handle (`CUmodule`).
pub type CuModule = *mut c_void;

/// Opaque CUDA Driver API kernel function handle (`CUfunction`).
pub type CuFunction = *mut c_void;

/// Opaque CUDA Driver API stream handle (`CUstream`).
pub type CuStream = *mut c_void;

/// cuBLAS status code (`cublasStatus_t`); `0` (`CUBLAS_STATUS_SUCCESS`) indicates success.
pub type CublasStatus = c_int;

/// Opaque cuBLAS library handle (`cublasHandle_t`).
pub type CublasHandle = *mut c_void;

/// cuBLAS matrix transpose operation enum (`cublasOperation_t`).
pub type CublasOperation = c_int;

/// CUDA Driver API success status (`CUDA_SUCCESS`).
pub const CUDA_SUCCESS: CuResult = 0;

/// CUDA Driver API `CUDA_ERROR_NOT_INITIALIZED`.
pub const CUDA_ERROR_NOT_INITIALIZED: CuResult = 3;

/// CUDA Driver API `CUDA_ERROR_NO_DEVICE`.
pub const CUDA_ERROR_NO_DEVICE: CuResult = 100;

/// Default automatic scheduling flag for `cuCtxCreate_v2`.
pub const CU_CTX_SCHED_AUTO: c_uint = 0;

/// Default stream creation flag (`CU_STREAM_DEFAULT`).
pub const CU_STREAM_DEFAULT: c_uint = 0;

/// Non-blocking stream creation flag (`CU_STREAM_NON_BLOCKING`).
pub const CU_STREAM_NON_BLOCKING: c_uint = 1;

/// cuBLAS success status (`CUBLAS_STATUS_SUCCESS`).
pub const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;

/// cuBLAS non-transposed matrix operation (`CUBLAS_OP_N`).
pub const CUBLAS_OP_N: CublasOperation = 0;

/// cuBLAS transposed matrix operation (`CUBLAS_OP_T`).
pub const CUBLAS_OP_T: CublasOperation = 1;

/// cuBLAS conjugate-transposed matrix operation (`CUBLAS_OP_C`).
pub const CUBLAS_OP_C: CublasOperation = 2;

// --- CUDA Driver API discovery function pointer signatures ---

pub type FnCuInit = unsafe extern "system" fn(flags: c_uint) -> CuResult;
pub type FnCuDriverGetVersion = unsafe extern "system" fn(driver_version: *mut c_int) -> CuResult;
pub type FnCuDeviceGetCount = unsafe extern "system" fn(count: *mut c_int) -> CuResult;
pub type FnCuDeviceGet =
    unsafe extern "system" fn(device: *mut CuDevice, ordinal: c_int) -> CuResult;
pub type FnCuDeviceGetName =
    unsafe extern "system" fn(name: *mut c_char, len: c_int, dev: CuDevice) -> CuResult;
pub type FnCuDeviceTotalMemV2 =
    unsafe extern "system" fn(bytes: *mut usize, dev: CuDevice) -> CuResult;
pub type FnCuDeviceTotalMemV1 =
    unsafe extern "system" fn(bytes: *mut c_uint, dev: CuDevice) -> CuResult;

// --- CUDA Driver API runtime execution function pointer signatures ---

pub type FnCuCtxCreate =
    unsafe extern "system" fn(pctx: *mut CuContext, flags: c_uint, dev: CuDevice) -> CuResult;
pub type FnCuCtxDestroy = unsafe extern "system" fn(ctx: CuContext) -> CuResult;
pub type FnCuCtxSetCurrent = unsafe extern "system" fn(ctx: CuContext) -> CuResult;
pub type FnCuMemAlloc =
    unsafe extern "system" fn(dptr: *mut CuDevicePtr, bytesize: usize) -> CuResult;
pub type FnCuMemFree = unsafe extern "system" fn(dptr: CuDevicePtr) -> CuResult;
pub type FnCuMemcpyHtoD = unsafe extern "system" fn(
    dst_device: CuDevicePtr,
    src_host: *const c_void,
    byte_count: usize,
) -> CuResult;
pub type FnCuMemcpyDtoH = unsafe extern "system" fn(
    dst_host: *mut c_void,
    src_device: CuDevicePtr,
    byte_count: usize,
) -> CuResult;
pub type FnCuMemcpyDtoD = unsafe extern "system" fn(
    dst_device: CuDevicePtr,
    src_device: CuDevicePtr,
    byte_count: usize,
) -> CuResult;
pub type FnCuMemsetD8 =
    unsafe extern "system" fn(dst_device: CuDevicePtr, uc: u8, n: usize) -> CuResult;
pub type FnCuModuleLoadData =
    unsafe extern "system" fn(module: *mut CuModule, image: *const c_void) -> CuResult;
pub type FnCuModuleUnload = unsafe extern "system" fn(hmod: CuModule) -> CuResult;
pub type FnCuModuleGetFunction = unsafe extern "system" fn(
    hfunc: *mut CuFunction,
    hmod: CuModule,
    name: *const c_char,
) -> CuResult;
pub type FnCuLaunchKernel = unsafe extern "system" fn(
    f: CuFunction,
    grid_dim_x: c_uint,
    grid_dim_y: c_uint,
    grid_dim_z: c_uint,
    block_dim_x: c_uint,
    block_dim_y: c_uint,
    block_dim_z: c_uint,
    shared_mem_bytes: c_uint,
    h_stream: CuStream,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> CuResult;
pub type FnCuStreamCreate =
    unsafe extern "system" fn(ph_stream: *mut CuStream, flags: c_uint) -> CuResult;
pub type FnCuStreamDestroy = unsafe extern "system" fn(h_stream: CuStream) -> CuResult;
pub type FnCuStreamSynchronize = unsafe extern "system" fn(h_stream: CuStream) -> CuResult;
pub type FnCuCtxSynchronize = unsafe extern "system" fn() -> CuResult;

// --- Optional cuBLAS function pointer signatures ---

pub type FnCublasCreate = unsafe extern "system" fn(handle: *mut CublasHandle) -> CublasStatus;
pub type FnCublasDestroy = unsafe extern "system" fn(handle: CublasHandle) -> CublasStatus;
pub type FnCublasSetStream =
    unsafe extern "system" fn(handle: CublasHandle, stream_id: CuStream) -> CublasStatus;
pub type FnCublasSgemm = unsafe extern "system" fn(
    handle: CublasHandle,
    transa: CublasOperation,
    transb: CublasOperation,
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
) -> CublasStatus;

/// Version-dispatched `cuDeviceTotalMem_v2` / `cuDeviceTotalMem` entry point.
#[derive(Clone, Copy)]
pub enum TotalMemFn {
    V2(FnCuDeviceTotalMemV2),
    V1(FnCuDeviceTotalMemV1),
}

impl TotalMemFn {
    /// Queries total global device memory in bytes for a valid `CUdevice` handle.
    ///
    /// # Safety
    /// `dev` must be a valid `CUdevice` obtained from `cuDeviceGet` on the same loaded driver.
    pub unsafe fn query(self, dev: CuDevice) -> Option<usize> {
        match self {
            Self::V2(f) => {
                let mut bytes: usize = 0;
                // SAFETY: Caller guarantees `dev` is a valid CUDA device handle and `&mut bytes`
                // is a valid, properly aligned pointer to `size_t` (`usize`).
                let res = unsafe { f(&mut bytes, dev) };
                (res == CUDA_SUCCESS).then_some(bytes)
            }
            Self::V1(f) => {
                let mut bytes: c_uint = 0;
                // SAFETY: Caller guarantees `dev` is a valid CUDA device handle and `&mut bytes`
                // is a valid, properly aligned pointer to `unsigned int` (`c_uint`).
                let res = unsafe { f(&mut bytes, dev) };
                (res == CUDA_SUCCESS).then_some(bytes as usize)
            }
        }
    }
}

/// Complete CUDA Driver API discovery + runtime execution function table.
///
/// Exposed publicly with plain function pointer fields so unit tests on non-NVIDIA hosts can
/// inject deterministic mock C-ABI tables without loading `nvcuda.dll` or `libcuda.so.1`.
#[derive(Clone, Copy)]
pub struct CudaRuntimeSymbols {
    // Discovery
    pub cu_init: FnCuInit,
    pub cu_driver_get_version: Option<FnCuDriverGetVersion>,
    pub cu_device_get_count: FnCuDeviceGetCount,
    pub cu_device_get: FnCuDeviceGet,
    pub cu_device_get_name: FnCuDeviceGetName,
    pub cu_device_total_mem: Option<TotalMemFn>,
    // Context management
    pub cu_ctx_create: FnCuCtxCreate,
    pub cu_ctx_destroy: FnCuCtxDestroy,
    pub cu_ctx_set_current: FnCuCtxSetCurrent,
    // Device memory & transfers
    pub cu_mem_alloc: FnCuMemAlloc,
    pub cu_mem_free: FnCuMemFree,
    pub cu_memcpy_htod: FnCuMemcpyHtoD,
    pub cu_memcpy_dtoh: FnCuMemcpyDtoH,
    pub cu_memcpy_dtod: FnCuMemcpyDtoD,
    pub cu_memset_d8: FnCuMemsetD8,
    // Module & kernel launch
    pub cu_module_load_data: FnCuModuleLoadData,
    pub cu_module_unload: FnCuModuleUnload,
    pub cu_module_get_function: FnCuModuleGetFunction,
    pub cu_launch_kernel: FnCuLaunchKernel,
    // Streams & synchronization
    pub cu_stream_create: FnCuStreamCreate,
    pub cu_stream_destroy: FnCuStreamDestroy,
    pub cu_stream_synchronize: FnCuStreamSynchronize,
    pub cu_ctx_synchronize: FnCuCtxSynchronize,
}

impl fmt::Debug for CudaRuntimeSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaRuntimeSymbols")
            .field("has_driver_version", &self.cu_driver_get_version.is_some())
            .field("has_total_mem", &self.cu_device_total_mem.is_some())
            .finish()
    }
}

/// Owned CUDA Driver API handle keeping the dynamically loaded shared library alive for the
/// lifetime of all function pointers in [`CudaRuntimeSymbols`].
pub struct LoadedCudaDriver {
    pub symbols: CudaRuntimeSymbols,
    _lib: Option<Library>,
}

impl fmt::Debug for LoadedCudaDriver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedCudaDriver")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .field("symbols", &self.symbols)
            .finish()
    }
}

/// Optional cuBLAS function pointer table (`cublasCreate_v2`, `cublasDestroy_v2`,
/// optional `cublasSetStream_v2`, `cublasSgemm_v2`).
#[derive(Clone, Copy)]
pub struct CublasSymbols {
    pub cublas_create: FnCublasCreate,
    pub cublas_destroy: FnCublasDestroy,
    pub cublas_set_stream: Option<FnCublasSetStream>,
    pub cublas_sgemm: FnCublasSgemm,
}

impl fmt::Debug for CublasSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CublasSymbols")
            .field("has_set_stream", &self.cublas_set_stream.is_some())
            .finish()
    }
}

/// Owned cuBLAS shared library handle paired with its resolved function table.
pub struct LoadedCublas {
    pub symbols: CublasSymbols,
    _lib: Option<Library>,
}

impl fmt::Debug for LoadedCublas {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedCublas")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .finish()
    }
}

/// Returns platform-standard NVIDIA CUDA Driver API shared library filenames.
pub fn driver_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["nvcuda.dll"]
    }
    #[cfg(target_os = "linux")]
    {
        &["libcuda.so.1", "libcuda.so"]
    }
    #[cfg(target_os = "macos")]
    {
        &["/usr/local/cuda/lib/libcuda.dylib", "libcuda.dylib"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        &["libcuda.so.1", "libcuda.so"]
    }
}

/// Returns platform-standard NVIDIA cuBLAS shared library filenames.
pub fn cublas_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["cublas64_12.dll", "cublas64_13.dll", "cublas64_11.dll"]
    }
    #[cfg(target_os = "linux")]
    {
        &[
            "libcublas.so.12",
            "libcublas.so.13",
            "libcublas.so.11",
            "libcublas.so",
        ]
    }
    #[cfg(target_os = "macos")]
    {
        &["libcublas.dylib"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        &["libcublas.so.12", "libcublas.so"]
    }
}

macro_rules! load_sym_opt {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: `$name` is a NUL-terminated C symbol name matching ABI `$ty`.
        // `Option<$ty>` + `lift_option` safely rejects null symbol addresses.
        unsafe { $lib.get::<Option<$ty>>($name) }
            .ok()
            .and_then(libloading::Symbol::lift_option)
            .map(|sym| *sym)
    }};
}

macro_rules! load_sym_req {
    ($lib:expr, $primary:literal, $ty:ty) => {{
        load_sym_opt!($lib, $primary, $ty).ok_or_else(|| {
            FireError::BackendUnavailable(format!(
                "Required CUDA Driver symbol '{}' is missing",
                String::from_utf8_lossy($primary).trim_end_matches('\0')
            ))
        })?
    }};
    ($lib:expr, $primary:literal, $fallback:literal, $ty:ty) => {{
        load_sym_opt!($lib, $primary, $ty)
            .or_else(|| load_sym_opt!($lib, $fallback, $ty))
            .ok_or_else(|| {
                FireError::BackendUnavailable(format!(
                    "Required CUDA Driver symbol '{}'/'{}' is missing",
                    String::from_utf8_lossy($primary).trim_end_matches('\0'),
                    String::from_utf8_lossy($fallback).trim_end_matches('\0')
                ))
            })?
    }};
}

impl LoadedCudaDriver {
    /// Dynamically loads the platform CUDA Driver API shared library and resolves all symbols.
    pub fn load() -> FireResult<Self> {
        Self::load_from_candidates(driver_library_candidates())
    }

    /// Dynamically loads a CUDA Driver shared library from `candidates` and resolves all symbols.
    pub fn load_from_candidates(candidates: &[&str]) -> FireResult<Self> {
        let mut loaded = None;
        for name in candidates {
            // SAFETY: Loading standard CUDA Driver shared library by name; failure returns
            // `BackendUnavailable` cleanly.
            if let Ok(lib) = unsafe { Library::new(name) } {
                loaded = Some(lib);
                break;
            }
        }
        let Some(lib) = loaded else {
            return Err(FireError::BackendUnavailable(
                "CUDA Driver library (nvcuda.dll / libcuda.so.1) is not available on this host"
                    .into(),
            ));
        };

        let symbols = CudaRuntimeSymbols {
            cu_init: load_sym_req!(lib, b"cuInit\0", FnCuInit),
            cu_driver_get_version: load_sym_opt!(
                lib,
                b"cuDriverGetVersion\0",
                FnCuDriverGetVersion
            ),
            cu_device_get_count: load_sym_req!(lib, b"cuDeviceGetCount\0", FnCuDeviceGetCount),
            cu_device_get: load_sym_req!(lib, b"cuDeviceGet\0", FnCuDeviceGet),
            cu_device_get_name: load_sym_req!(lib, b"cuDeviceGetName\0", FnCuDeviceGetName),
            cu_device_total_mem: load_sym_opt!(lib, b"cuDeviceTotalMem_v2\0", FnCuDeviceTotalMemV2)
                .map(TotalMemFn::V2)
                .or_else(|| {
                    load_sym_opt!(lib, b"cuDeviceTotalMem\0", FnCuDeviceTotalMemV1)
                        .map(TotalMemFn::V1)
                }),
            cu_ctx_create: load_sym_req!(lib, b"cuCtxCreate_v2\0", b"cuCtxCreate\0", FnCuCtxCreate),
            cu_ctx_destroy: load_sym_req!(
                lib,
                b"cuCtxDestroy_v2\0",
                b"cuCtxDestroy\0",
                FnCuCtxDestroy
            ),
            cu_ctx_set_current: load_sym_req!(lib, b"cuCtxSetCurrent\0", FnCuCtxSetCurrent),
            cu_mem_alloc: load_sym_req!(lib, b"cuMemAlloc_v2\0", b"cuMemAlloc\0", FnCuMemAlloc),
            cu_mem_free: load_sym_req!(lib, b"cuMemFree_v2\0", b"cuMemFree\0", FnCuMemFree),
            cu_memcpy_htod: load_sym_req!(
                lib,
                b"cuMemcpyHtoD_v2\0",
                b"cuMemcpyHtoD\0",
                FnCuMemcpyHtoD
            ),
            cu_memcpy_dtoh: load_sym_req!(
                lib,
                b"cuMemcpyDtoH_v2\0",
                b"cuMemcpyDtoH\0",
                FnCuMemcpyDtoH
            ),
            cu_memcpy_dtod: load_sym_req!(
                lib,
                b"cuMemcpyDtoD_v2\0",
                b"cuMemcpyDtoD\0",
                FnCuMemcpyDtoD
            ),
            cu_memset_d8: load_sym_req!(lib, b"cuMemsetD8_v2\0", b"cuMemsetD8\0", FnCuMemsetD8),
            cu_module_load_data: load_sym_req!(lib, b"cuModuleLoadData\0", FnCuModuleLoadData),
            cu_module_unload: load_sym_req!(lib, b"cuModuleUnload\0", FnCuModuleUnload),
            cu_module_get_function: load_sym_req!(
                lib,
                b"cuModuleGetFunction\0",
                FnCuModuleGetFunction
            ),
            cu_launch_kernel: load_sym_req!(lib, b"cuLaunchKernel\0", FnCuLaunchKernel),
            cu_stream_create: load_sym_req!(lib, b"cuStreamCreate\0", FnCuStreamCreate),
            cu_stream_destroy: load_sym_req!(
                lib,
                b"cuStreamDestroy_v2\0",
                b"cuStreamDestroy\0",
                FnCuStreamDestroy
            ),
            cu_stream_synchronize: load_sym_req!(
                lib,
                b"cuStreamSynchronize\0",
                FnCuStreamSynchronize
            ),
            cu_ctx_synchronize: load_sym_req!(lib, b"cuCtxSynchronize\0", FnCuCtxSynchronize),
        };

        Ok(Self {
            symbols,
            _lib: Some(lib),
        })
    }

    /// Constructs a `LoadedCudaDriver` from an injected function pointer table (for unit tests).
    pub fn from_symbols(symbols: CudaRuntimeSymbols) -> Self {
        Self {
            symbols,
            _lib: None,
        }
    }
}

impl LoadedCublas {
    /// Attempts to dynamically load cuBLAS (`cublas64_12.dll` / `libcublas.so.12`).
    pub fn try_load() -> Option<Self> {
        Self::try_load_from_candidates(cublas_library_candidates())
    }

    /// Attempts to dynamically load cuBLAS from `candidates` and resolve required symbols.
    pub fn try_load_from_candidates(candidates: &[&str]) -> Option<Self> {
        let mut loaded = None;
        for name in candidates {
            // SAFETY: Loading optional NVIDIA cuBLAS shared library by standard filename.
            if let Ok(lib) = unsafe { Library::new(name) } {
                loaded = Some(lib);
                break;
            }
        }
        let lib = loaded?;
        let cublas_create = load_sym_opt!(lib, b"cublasCreate_v2\0", FnCublasCreate)?;
        let cublas_destroy = load_sym_opt!(lib, b"cublasDestroy_v2\0", FnCublasDestroy)?;
        let cublas_set_stream = load_sym_opt!(lib, b"cublasSetStream_v2\0", FnCublasSetStream);
        let cublas_sgemm = load_sym_opt!(lib, b"cublasSgemm_v2\0", FnCublasSgemm)?;
        Some(Self {
            symbols: CublasSymbols {
                cublas_create,
                cublas_destroy,
                cublas_set_stream,
                cublas_sgemm,
            },
            _lib: Some(lib),
        })
    }

    /// Constructs a `LoadedCublas` from an injected function pointer table (for unit tests).
    pub fn from_symbols(symbols: CublasSymbols) -> Self {
        Self {
            symbols,
            _lib: None,
        }
    }
}

/// Converts a CUDA Driver API `CUresult` into `FireResult<()>`.
#[inline]
pub fn cu_check(res: CuResult, op: &str) -> FireResult<()> {
    if res == CUDA_SUCCESS {
        Ok(())
    } else if res == CUDA_ERROR_NO_DEVICE || res == CUDA_ERROR_NOT_INITIALIZED {
        Err(FireError::BackendUnavailable(format!(
            "CUDA Driver '{op}' unavailable (CUresult {res})"
        )))
    } else {
        Err(FireError::BackendError(format!(
            "CUDA Driver '{op}' failed with CUresult {res}"
        )))
    }
}

/// Converts a cuBLAS `cublasStatus_t` into `FireResult<()>`.
#[inline]
pub fn cublas_check(res: CublasStatus, op: &str) -> FireResult<()> {
    if res == CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(FireError::BackendError(format!(
            "cuBLAS '{op}' failed with cublasStatus_t {res}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static MOCK_CUBLAS_CREATE_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_CUBLAS_SET_STREAM_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_CUBLAS_SGEMM_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_CUBLAS_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn mock_cublas_create(handle: *mut CublasHandle) -> CublasStatus {
        if handle.is_null() {
            return 1;
        }
        MOCK_CUBLAS_CREATE_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Checked non-null; test caller passes a valid mutable `CublasHandle` slot.
        unsafe { *handle = 0x1234usize as CublasHandle };
        CUBLAS_STATUS_SUCCESS
    }

    unsafe extern "system" fn mock_cublas_destroy(handle: CublasHandle) -> CublasStatus {
        if handle.is_null() {
            return 1;
        }
        MOCK_CUBLAS_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        CUBLAS_STATUS_SUCCESS
    }

    unsafe extern "system" fn mock_cublas_set_stream(
        handle: CublasHandle,
        _stream: CuStream,
    ) -> CublasStatus {
        if handle.is_null() {
            return 1;
        }
        MOCK_CUBLAS_SET_STREAM_CALLS.fetch_add(1, Ordering::Relaxed);
        CUBLAS_STATUS_SUCCESS
    }

    unsafe extern "system" fn mock_cublas_sgemm(
        handle: CublasHandle,
        _transa: CublasOperation,
        _transb: CublasOperation,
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
    ) -> CublasStatus {
        if handle.is_null() || alpha.is_null() || beta.is_null() || m <= 0 || n <= 0 || k <= 0 {
            return 7;
        }
        MOCK_CUBLAS_SGEMM_CALLS.fetch_add(1, Ordering::Relaxed);
        CUBLAS_STATUS_SUCCESS
    }

    #[test]
    fn missing_driver_and_cublas_candidates_return_clean_unavailable() {
        let drv = LoadedCudaDriver::load_from_candidates(&[
            "__fire_missing_nvcuda_0__.dll",
            "__fire_missing_libcuda_1__.so.1",
        ]);
        assert!(matches!(drv, Err(FireError::BackendUnavailable(_))));

        let cublas = LoadedCublas::try_load_from_candidates(&[
            "__fire_missing_cublas_0__.dll",
            "__fire_missing_libcublas_1__.so.12",
        ]);
        assert!(cublas.is_none());
    }

    #[test]
    fn cu_check_and_cublas_check_map_error_codes() {
        assert!(cu_check(CUDA_SUCCESS, "cuInit").is_ok());
        assert!(matches!(
            cu_check(CUDA_ERROR_NO_DEVICE, "cuDeviceGetCount"),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            cu_check(CUDA_ERROR_NOT_INITIALIZED, "cuCtxCreate"),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            cu_check(2, "cuMemAlloc_v2"),
            Err(FireError::BackendError(_))
        ));

        assert!(cublas_check(CUBLAS_STATUS_SUCCESS, "cublasSgemm_v2").is_ok());
        assert!(matches!(
            cublas_check(7, "cublasSgemm_v2"),
            Err(FireError::BackendError(_))
        ));
    }

    #[test]
    fn injectable_mock_cublas_symbols_roundtrip() {
        let before_create = MOCK_CUBLAS_CREATE_CALLS.load(Ordering::Relaxed);
        let before_set_stream = MOCK_CUBLAS_SET_STREAM_CALLS.load(Ordering::Relaxed);
        let before_sgemm = MOCK_CUBLAS_SGEMM_CALLS.load(Ordering::Relaxed);
        let before_destroy = MOCK_CUBLAS_DESTROY_CALLS.load(Ordering::Relaxed);

        let cublas = LoadedCublas::from_symbols(CublasSymbols {
            cublas_create: mock_cublas_create,
            cublas_destroy: mock_cublas_destroy,
            cublas_set_stream: Some(mock_cublas_set_stream),
            cublas_sgemm: mock_cublas_sgemm,
        });

        let mut handle: CublasHandle = std::ptr::null_mut();
        // SAFETY: Mock cuBLAS symbols are valid local functions matching C ABI.
        let st_create = unsafe { (cublas.symbols.cublas_create)(&mut handle) };
        assert!(cublas_check(st_create, "cublasCreate_v2").is_ok());
        assert!(!handle.is_null());

        if let Some(set_stream) = cublas.symbols.cublas_set_stream {
            // SAFETY: Valid mock handle returned by `mock_cublas_create`.
            let st_stream = unsafe { set_stream(handle, 0x5678usize as CuStream) };
            assert!(cublas_check(st_stream, "cublasSetStream_v2").is_ok());
        }

        let alpha = 1.0f32;
        let beta = 0.0f32;
        // SAFETY: Valid mock handle and host scalar pointers.
        let st_gemm = unsafe {
            (cublas.symbols.cublas_sgemm)(
                handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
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
        assert!(cublas_check(st_gemm, "cublasSgemm_v2").is_ok());

        // SAFETY: Valid mock handle returned by `mock_cublas_create`.
        let st_destroy = unsafe { (cublas.symbols.cublas_destroy)(handle) };
        assert!(cublas_check(st_destroy, "cublasDestroy_v2").is_ok());

        assert_eq!(
            MOCK_CUBLAS_CREATE_CALLS.load(Ordering::Relaxed),
            before_create + 1
        );
        assert_eq!(
            MOCK_CUBLAS_SET_STREAM_CALLS.load(Ordering::Relaxed),
            before_set_stream + 1
        );
        assert_eq!(
            MOCK_CUBLAS_SGEMM_CALLS.load(Ordering::Relaxed),
            before_sgemm + 1
        );
        assert_eq!(
            MOCK_CUBLAS_DESTROY_CALLS.load(Ordering::Relaxed),
            before_destroy + 1
        );
    }
}
