//! Optional runtime dynamic CUDA Driver API probing (`nvcuda.dll` / `libcuda.so.1`),
//! NVRTC PTX compilation + 2-tier disk cache, `CudaSlabPool` VRAM allocator, and `CudaContext`
//! execution runtime with zero compile-time CUDA SDK dependencies.

pub mod async_rt;
pub mod cusolver;
pub mod driver;
pub mod introspect_nccl;
pub mod kernels;
pub mod kernels_nanochat;
pub mod kernels_p2;
pub mod kernels_wave10;
pub mod kernels_wave12;
pub mod kernels_wave13;
pub mod kernels_wave14;
pub mod nvrtc;
pub mod ops_dispatch;
pub mod ops_dispatch_nanochat;
pub mod ops_dispatch_p2;
pub mod ops_dispatch_wave12;
pub mod ops_dispatch_wave13;
pub mod ops_dispatch_wave14;
pub mod pool;

pub use driver::{
    CublasGemmExFn, CublasGemmStridedBatchedExFn, CublasSgemmStridedBatchedFn, CublasSymbols,
    CudaRuntimeSymbols, LoadedCublas, LoadedCudaDriver, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP, CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_16BF, CUDA_R_16F, CUDA_R_32F,
};
pub use introspect_nccl::{
    cuda_get_device_properties, cuda_get_rng_state, cuda_get_rng_state_all, cuda_initial_seed,
    cuda_manual_seed, cuda_manual_seed_all, cuda_mem_get_info, cuda_memory_stats,
    cuda_memory_summary, cuda_reset_peak_memory_stats, cuda_set_rng_state, cuda_set_rng_state_all,
    install_mock_device_properties, install_mock_mem_info, loaded_nccl, nccl_capabilities,
    nccl_check, nccl_is_available, nccl_library_candidates, nccl_version, nvtx_current_depth,
    nvtx_is_available, nvtx_library_candidates, nvtx_mark, nvtx_range_pop, nvtx_range_push,
    remove_mock_device_properties, remove_mock_mem_info, with_cuda_rng, CudaDeviceProperties,
    CudaIntrospectSymbols, CudaMemoryStats, LoadedNvtx, NcclCapabilities, NcclComm, NcclLib,
    NcclResult, NcclSymbols, NcclUniqueId, NvtxSymbols,
};
pub use kernels_wave10::{
    cuda_int_dtype_code, cuda_kernel_names, extended_kernel_catalog, full_kernel_catalog,
    CudaBitwiseOp, CudaMaskedReduceOp, CudaReduceOp, CudaSpecialBinaryOp, CudaSpecialUnaryOp,
};
pub use kernels_wave13::wave13_cuda_kernel_catalog;
pub use kernels_wave14::{
    wave14_cuda_kernel_catalog, CudaFlexScoreMod, CudaRreluThresholdMode, WAVE14_CUDA_KERNELS,
};
pub use nvrtc::{NvrtcCompiler, NvrtcSymbols, PtxCache, PtxCacheHit};
pub use ops_dispatch::{cuda_context_for_ordinal, existing_cuda_context, existing_cuda_contexts};
pub use ops_dispatch_wave14::FlexAttentionCudaParams;
pub use pool::{CudaBuffer, CudaSlabPool};

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::fmt;
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use fire_alloc::MemoryStatsSnapshot;
use fire_types::{DType, FireError, FireResult};
use libloading::Library;

use crate::cuda::driver::{
    cu_check, cublas_check, driver_library_candidates, CuContext, CuDevice, CuFunction, CuModule,
    CuStream, CublasHandle, CublasStatus, FnCuDeviceGet, FnCuDeviceGetCount, FnCuDeviceGetName,
    FnCuDeviceTotalMemV1, FnCuDeviceTotalMemV2, FnCuDriverGetVersion, FnCuInit, TotalMemFn,
    CUBLAS_STATUS_SUCCESS, CUDA_SUCCESS, CU_CTX_SCHED_AUTO, CU_STREAM_DEFAULT,
};
use crate::cuda::kernels_wave13::{cuda_wave13_dtype17_code, CUDA_WAVE13_RENORM_LP_SRC};
use crate::cuda::pool::CudaRuntimeHandle;

/// Returns the complete catalog of all 80 standalone NVRTC CUDA C++ `(entry_symbol, source)`
/// kernels across core (`7`), extended (`31`), Wave 12 (`18`), Wave 13 (`12`), and Wave 14 (`12`).
pub fn cuda_full_kernel_catalog() -> Vec<(&'static str, &'static str)> {
    let mut catalog = kernels_wave10::full_kernel_catalog();
    catalog.extend(kernels_wave13::wave13_cuda_kernel_catalog());
    catalog.extend(kernels_wave14::wave14_cuda_kernel_catalog());
    catalog
}

/// Returns the total number of unique standalone NVRTC kernels in [`cuda_full_kernel_catalog`] (`80`).
#[inline]
pub fn cuda_kernel_catalog_count() -> usize {
    cuda_full_kernel_catalog().len()
}

/// Fixed stack buffer size for `cuDeviceGetName` (matches NVIDIA `cudaDeviceProp.name[256]`).
const CUDA_DEVICE_NAME_BUF_LEN: usize = 256;

/// Defensive upper bound on enumerated devices to guard against malformed driver responses.
const MAX_CUDA_DEVICES: usize = 1024;

/// Metadata for a discovered NVIDIA CUDA GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    /// Zero-based CUDA device ordinal (`cuda:<ordinal>`).
    pub ordinal: usize,
    /// Human-readable GPU product name reported by `cuDeviceGetName`.
    pub name: String,
    /// Total global device memory in bytes reported by `cuDeviceTotalMem_v2` / `cuDeviceTotalMem`.
    pub total_mem_bytes: usize,
}

struct CudaDiscovery {
    initialized: bool,
    driver_version: Option<i32>,
    devices: Vec<CudaDeviceInfo>,
    /// Retained when `cuInit(0)` succeeds so the initialized CUDA driver stays loaded cleanly.
    _lib: Option<Library>,
}

impl CudaDiscovery {
    fn unavailable() -> Self {
        Self {
            initialized: false,
            driver_version: None,
            devices: Vec::new(),
            _lib: None,
        }
    }

    fn device_count(&self) -> usize {
        self.devices.len()
    }

    fn is_available(&self) -> bool {
        !self.devices.is_empty()
    }

    fn driver_version(&self) -> Option<i32> {
        self.driver_version
    }

    fn device_info(&self, ordinal: usize) -> Option<CudaDeviceInfo> {
        self.devices
            .iter()
            .find(|info| info.ordinal == ordinal)
            .cloned()
    }

    fn device_name(&self, ordinal: usize) -> String {
        self.devices
            .iter()
            .find(|info| info.ordinal == ordinal)
            .map_or_else(
                || format!("cuda:{ordinal} (unavailable)"),
                |info| info.name.clone(),
            )
    }
}

impl fmt::Debug for CudaDiscovery {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaDiscovery")
            .field("driver_version", &self.driver_version)
            .field("devices", &self.devices)
            .finish()
    }
}

struct CudaDriverSymbols {
    cu_init: FnCuInit,
    cu_driver_get_version: Option<FnCuDriverGetVersion>,
    cu_device_get_count: FnCuDeviceGetCount,
    cu_device_get: FnCuDeviceGet,
    cu_device_get_name: FnCuDeviceGetName,
    cu_device_total_mem: Option<TotalMemFn>,
}

static CUDA_DISCOVERY: OnceLock<CudaDiscovery> = OnceLock::new();

#[inline]
fn discovery() -> &'static CudaDiscovery {
    CUDA_DISCOVERY.get_or_init(|| probe_cuda_from_candidates(driver_library_candidates()))
}

macro_rules! load_cuda_sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: `$name` is a NUL-terminated CUDA Driver API symbol matching C signature `$ty`.
        // Loading as `Option<$ty>` and calling `lift_option` safely rejects null symbol addresses.
        unsafe { $lib.get::<Option<$ty>>($name) }
            .ok()
            .and_then(libloading::Symbol::lift_option)
            .map(|sym| *sym)
    }};
}

fn probe_cuda_from_candidates(candidates: &[&str]) -> CudaDiscovery {
    let mut loaded: Option<Library> = None;
    for name in candidates {
        // SAFETY: Attempting to load the platform NVIDIA CUDA driver shared library by standard
        // filename; failure is handled gracefully as CUDA unavailable.
        if let Ok(lib) = unsafe { Library::new(name) } {
            loaded = Some(lib);
            break;
        }
    }
    let Some(lib) = loaded else {
        return CudaDiscovery::unavailable();
    };

    let Some(cu_init) = load_cuda_sym!(lib, b"cuInit\0", FnCuInit) else {
        return CudaDiscovery::unavailable();
    };
    let Some(cu_device_get_count) = load_cuda_sym!(lib, b"cuDeviceGetCount\0", FnCuDeviceGetCount)
    else {
        return CudaDiscovery::unavailable();
    };
    let Some(cu_device_get) = load_cuda_sym!(lib, b"cuDeviceGet\0", FnCuDeviceGet) else {
        return CudaDiscovery::unavailable();
    };
    let Some(cu_device_get_name) = load_cuda_sym!(lib, b"cuDeviceGetName\0", FnCuDeviceGetName)
    else {
        return CudaDiscovery::unavailable();
    };
    let cu_driver_get_version = load_cuda_sym!(lib, b"cuDriverGetVersion\0", FnCuDriverGetVersion);
    let cu_device_total_mem = load_cuda_sym!(lib, b"cuDeviceTotalMem_v2\0", FnCuDeviceTotalMemV2)
        .map(TotalMemFn::V2)
        .or_else(|| {
            load_cuda_sym!(lib, b"cuDeviceTotalMem\0", FnCuDeviceTotalMemV1).map(TotalMemFn::V1)
        });

    let symbols = CudaDriverSymbols {
        cu_init,
        cu_driver_get_version,
        cu_device_get_count,
        cu_device_get,
        cu_device_get_name,
        cu_device_total_mem,
    };

    // SAFETY: All function pointers in `symbols` were resolved non-null from `lib`, which stays
    // alive throughout `probe_cuda_with_symbols` and is kept in `result._lib` whenever `cuInit(0)` succeeds.
    let mut result = unsafe { probe_cuda_with_symbols(&symbols) };
    if result.initialized {
        result._lib = Some(lib);
    }
    result
}

/// Probes CUDA driver version and device metadata using pre-resolved CUDA Driver API symbols.
///
/// # Safety
/// Every function pointer in `symbols` must be a valid entry point adhering to the CUDA Driver API
/// ABI for the duration of this call.
unsafe fn probe_cuda_with_symbols(symbols: &CudaDriverSymbols) -> CudaDiscovery {
    // SAFETY: `cu_init` is a valid non-null `cuInit` function pointer; `0` is the only valid flag.
    let init_res = unsafe { (symbols.cu_init)(0) };
    if init_res != CUDA_SUCCESS {
        return CudaDiscovery::unavailable();
    }

    let driver_version = symbols.cu_driver_get_version.and_then(|get_ver| {
        let mut raw_ver: c_int = 0;
        // SAFETY: `get_ver` is a valid `cuDriverGetVersion` pointer and `&mut raw_ver` is valid.
        let res = unsafe { get_ver(&mut raw_ver) };
        if res == CUDA_SUCCESS && raw_ver > 0 {
            Some(raw_ver)
        } else {
            None
        }
    });

    let mut raw_count: c_int = 0;
    // SAFETY: `cu_device_get_count` is valid and `&mut raw_count` is a valid `c_int` pointer.
    let count_res = unsafe { (symbols.cu_device_get_count)(&mut raw_count) };
    if count_res != CUDA_SUCCESS || raw_count <= 0 {
        return CudaDiscovery {
            initialized: true,
            driver_version,
            devices: Vec::new(),
            _lib: None,
        };
    }

    let count = usize::try_from(raw_count)
        .unwrap_or(0)
        .min(MAX_CUDA_DEVICES);
    let mut devices = Vec::with_capacity(count);

    for ordinal in 0..count {
        let Ok(ordinal_i32) = c_int::try_from(ordinal) else {
            break;
        };
        let mut dev: CuDevice = 0;
        // SAFETY: `cu_device_get` is valid, `&mut dev` is valid, and `ordinal_i32` is in `0..count`.
        let dev_res = unsafe { (symbols.cu_device_get)(&mut dev, ordinal_i32) };
        if dev_res != CUDA_SUCCESS {
            continue;
        }

        let mut name_buf = [0u8; CUDA_DEVICE_NAME_BUF_LEN];
        // SAFETY: `name_buf` is a valid writable 256-byte buffer; `dev` came from `cuDeviceGet`.
        let name_res = unsafe {
            (symbols.cu_device_get_name)(
                name_buf.as_mut_ptr().cast::<c_char>(),
                CUDA_DEVICE_NAME_BUF_LEN as c_int,
                dev,
            )
        };
        let name = if name_res == CUDA_SUCCESS {
            decode_c_device_name(&name_buf).unwrap_or_else(|| format!("cuda:{ordinal}"))
        } else {
            format!("cuda:{ordinal}")
        };

        let total_mem_bytes = symbols
            .cu_device_total_mem
            .and_then(|total_mem| {
                // SAFETY: `dev` is a valid `CUdevice` returned by `cuDeviceGet` on the same driver.
                unsafe { total_mem.query(dev) }
            })
            .unwrap_or(0);

        devices.push(CudaDeviceInfo {
            ordinal,
            name,
            total_mem_bytes,
        });
    }

    CudaDiscovery {
        initialized: true,
        driver_version,
        devices,
        _lib: None,
    }
}

fn decode_c_device_name(buf: &[u8]) -> Option<String> {
    let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let decoded = String::from_utf8_lossy(&buf[..nul_pos]).trim().to_string();
    if decoded.is_empty() {
        None
    } else {
        Some(decoded)
    }
}

/// Returns the number of discovered CUDA GPUs via dynamic runtime driver probing (`0` if unavailable).
pub fn cuda_device_count() -> usize {
    discovery().device_count()
}

/// Returns `true` if a live CUDA driver and at least one CUDA device were discovered.
pub fn cuda_is_available() -> bool {
    discovery().is_available()
}

/// Returns the CUDA driver version reported by `cuDriverGetVersion` (e.g. `12040` for CUDA 12.4),
/// or `None` if no CUDA driver was initialized.
pub fn cuda_driver_version() -> Option<i32> {
    discovery().driver_version()
}

/// Returns metadata for the discovered CUDA device at `ordinal`, or `None` if unavailable.
pub fn cuda_device_info(ordinal: usize) -> Option<CudaDeviceInfo> {
    discovery().device_info(ordinal)
}

/// Returns the human-readable name for `cuda:<ordinal>`, or `"cuda:<ordinal> (unavailable)"`.
pub fn cuda_device_name(ordinal: usize) -> String {
    discovery().device_name(ordinal)
}

// ============================================================================
// Runtime Execution Context (`CudaContext`)
// ============================================================================

struct LoadedModule {
    module: CuModule,
    function: CuFunction,
}

type FastModuleKey = (usize, usize, usize, usize);

const MAX_FAST_MODULES: usize = 256;

struct FastModuleEntry {
    function: CuFunction,
    name: String,
    source: String,
}

struct CublasState {
    lib: LoadedCublas,
    handle: CublasHandle,
}

// SAFETY: `CublasHandle` access is strictly serialized via `Mutex<CublasState>`.
unsafe impl Send for CublasState {}

impl Drop for CublasState {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was created by `cublasCreate_v2` and is destroyed once here.
            unsafe {
                let _ = (self.lib.symbols.cublas_destroy)(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

/// Row-major (optionally batched and/or transposed) GEMM descriptor for
/// [`CudaContext::cublas_gemm_row_major`]:
/// `C[b] = alpha * opA(A[b]) @ opB(B[b]) + beta * C[b]` for `b in 0..batch_count`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CublasGemmParams {
    pub batch_count: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub a_offset: usize,
    pub b_offset: usize,
    pub c_offset: usize,
    pub trans_a: bool,
    pub trans_b: bool,
    /// Row-major leading dimension of `A`: `>= k` if `!trans_a`, `>= m` if `trans_a`.
    pub lda: usize,
    /// Row-major leading dimension of `B`: `>= n` if `!trans_b`, `>= k` if `trans_b`.
    pub ldb: usize,
    /// Row-major leading dimension of `C`: `>= n`.
    pub ldc: usize,
    /// Batch stride of `A` in elements (`0` broadcasts a single matrix across all batches).
    pub stride_a: i64,
    /// Batch stride of `B` in elements (`0` broadcasts a single matrix across all batches).
    pub stride_b: i64,
    /// Batch stride of `C` in elements (must be `>= m * ldc` when `batch_count > 1`).
    pub stride_c: i64,
    pub alpha: f32,
    pub beta: f32,
    /// Matrix element dtype (`DType::F32`, `DType::F16`, or `DType::BF16`).
    pub dtype: DType,
}

#[allow(clippy::too_many_arguments)]
fn checked_batched_matrix_span(
    batch_count: usize,
    rows: usize,
    cols: usize,
    ld: usize,
    offset: usize,
    stride: i64,
    elem_bytes: usize,
    buf_len: usize,
    label: &str,
) -> FireResult<usize> {
    let stride_u = usize::try_from(stride).map_err(|_| {
        FireError::InvalidArgument(format!(
            "cublas_gemm_row_major invalid negative or out-of-range stride_{label}={stride}"
        ))
    })?;
    if batch_count == 0 || rows == 0 || cols == 0 {
        return Ok(0);
    }
    if ld < cols {
        return Err(FireError::InvalidArgument(format!(
            "cublas_gemm_row_major leading dimension for {label} too small: ld={ld} < cols={cols}"
        )));
    }
    let single_span = (rows - 1)
        .checked_mul(ld)
        .and_then(|v| v.checked_add(cols))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "cublas_gemm_row_major {label} matrix span overflows usize ({rows}x{cols}, ld={ld})"
            ))
        })?;
    let batch_span = (batch_count - 1)
        .checked_mul(stride_u)
        .and_then(|v| v.checked_add(single_span))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "cublas_gemm_row_major {label} batched span overflows usize (batch={batch_count}, stride={stride})"
            ))
        })?;
    let end_elem = offset.checked_add(batch_span).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "cublas_gemm_row_major {label} end element overflows usize (offset={offset}, span={batch_span})"
        ))
    })?;
    let req_bytes = end_elem.checked_mul(elem_bytes).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "cublas_gemm_row_major {label} byte size overflows usize ({end_elem} * {elem_bytes})"
        ))
    })?;
    if buf_len < req_bytes {
        return Err(FireError::ShapeMismatch(format!(
            "cublas_gemm_row_major buffer {label} too small: got {buf_len} bytes, need {req_bytes} bytes"
        )));
    }
    Ok(batch_span)
}

fn checked_device_ptr_at(
    base: u64,
    elem_offset: usize,
    elem_bytes: usize,
    label: &str,
) -> FireResult<u64> {
    if base == 0 {
        return Err(FireError::InvalidArgument(format!(
            "cublas_gemm_row_major received null device pointer for {label}"
        )));
    }
    let byte_off = elem_offset
        .checked_mul(elem_bytes)
        .and_then(|b| u64::try_from(b).ok())
        .ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "cublas_gemm_row_major byte offset overflows u64 for {label}"
            ))
        })?;
    base.checked_add(byte_off).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "cublas_gemm_row_major device pointer overflows u64 for {label}"
        ))
    })
}

/// Thread-safe CUDA device execution context owning the shared [`CudaRuntimeHandle`],
/// [`CudaSlabPool`] VRAM allocator, NVRTC PTX cache, loaded `CUmodule`s, and optional cuBLAS handle.
///
/// Lock order invariant: always acquire `handle.stream` BEFORE `modules`, `ptx_cache`, or `cublas`.
pub struct CudaContext {
    ordinal: usize,
    device_name: String,
    driver_version: Option<i32>,
    total_mem_bytes: usize,
    handle: Arc<CudaRuntimeHandle>,
    pool: Arc<CudaSlabPool>,
    nvrtc: Option<NvrtcCompiler>,
    ptx_cache: Mutex<PtxCache>,
    modules: Mutex<HashMap<(u64, String), LoadedModule>>,
    fast_modules: Mutex<HashMap<FastModuleKey, FastModuleEntry>>,
    cublas: Option<Mutex<CublasState>>,
    bf16_gemm_ex_unsupported: std::sync::atomic::AtomicBool,
}

// SAFETY: CUDA Driver API contexts are safe to share across threads when made current via
// `cuCtxSetCurrent` before calls; mutable handles (`handle.stream`, `ptx_cache`, `modules`,
// `cublas`) are individually synchronized with `Mutex`.
unsafe impl Send for CudaContext {}
// SAFETY: All interior state mutation is protected by `Mutex` or `Arc<CudaSlabPool>`.
unsafe impl Sync for CudaContext {}

impl CudaContext {
    /// Initializes a live CUDA execution context on `cuda:<ordinal>`.
    ///
    /// Returns `Err(FireError::BackendUnavailable(...))` cleanly whenever no NVIDIA CUDA driver
    /// is installed or `ordinal` is out of range on the current host.
    pub fn try_new(ordinal: usize) -> FireResult<Arc<Self>> {
        let driver = Arc::new(LoadedCudaDriver::load()?);
        let nvrtc = NvrtcCompiler::try_load().ok();
        let cublas = LoadedCublas::try_load();
        Self::init_with_parts(ordinal, driver, nvrtc, cublas, None)
    }

    /// Initializes a [`CudaContext`] from injected driver, NVRTC, cuBLAS, and PTX cache directory
    /// components (enables full runtime lifecycle testing on non-NVIDIA hosts).
    pub fn from_parts(
        ordinal: usize,
        driver: Arc<LoadedCudaDriver>,
        nvrtc: Option<NvrtcCompiler>,
        cublas: Option<LoadedCublas>,
        ptx_cache_dir: Option<std::path::PathBuf>,
    ) -> FireResult<Arc<Self>> {
        Self::init_with_parts(ordinal, driver, nvrtc, cublas, ptx_cache_dir)
    }

    fn init_with_parts(
        ordinal: usize,
        driver: Arc<LoadedCudaDriver>,
        nvrtc: Option<NvrtcCompiler>,
        cublas_lib: Option<LoadedCublas>,
        ptx_cache_dir: Option<std::path::PathBuf>,
    ) -> FireResult<Arc<Self>> {
        let syms = &driver.symbols;

        // SAFETY: `cu_init` is a valid non-null CUDA Driver API symbol; `0` is the only valid flag.
        let init_res = unsafe { (syms.cu_init)(0) };
        if init_res != CUDA_SUCCESS {
            return Err(FireError::BackendUnavailable(format!(
                "CUDA cuInit(0) failed with CUresult {init_res}"
            )));
        }

        let driver_version = syms.cu_driver_get_version.and_then(|get_ver| {
            let mut raw: c_int = 0;
            // SAFETY: Valid `cuDriverGetVersion` pointer and aligned `&mut raw`.
            let res = unsafe { get_ver(&mut raw) };
            (res == CUDA_SUCCESS && raw > 0).then_some(raw)
        });

        let mut raw_count: c_int = 0;
        // SAFETY: Valid `cuDeviceGetCount` pointer and aligned `&mut raw_count`.
        let count_res = unsafe { (syms.cu_device_get_count)(&mut raw_count) };
        if count_res != CUDA_SUCCESS || raw_count <= 0 {
            return Err(FireError::BackendUnavailable(
                "No CUDA GPUs discovered on this host".into(),
            ));
        }

        let count = usize::try_from(raw_count)
            .unwrap_or(0)
            .min(MAX_CUDA_DEVICES);
        if ordinal >= count {
            return Err(FireError::BackendUnavailable(format!(
                "CUDA device ordinal {ordinal} out of range (discovered {count} device(s))"
            )));
        }
        let ordinal_i32 = c_int::try_from(ordinal).map_err(|_| {
            FireError::BackendUnavailable(format!("Invalid CUDA ordinal {ordinal}"))
        })?;

        let mut dev: CuDevice = 0;
        // SAFETY: `ordinal_i32` is within `0..count` and `&mut dev` is valid.
        let dev_res = unsafe { (syms.cu_device_get)(&mut dev, ordinal_i32) };
        if dev_res != CUDA_SUCCESS {
            return Err(FireError::BackendUnavailable(format!(
                "cuDeviceGet({ordinal}) failed with CUresult {dev_res}"
            )));
        }

        let mut name_buf = [0u8; CUDA_DEVICE_NAME_BUF_LEN];
        // SAFETY: `name_buf` is a valid 256-byte writable buffer and `dev` is valid.
        let name_res = unsafe {
            (syms.cu_device_get_name)(
                name_buf.as_mut_ptr().cast::<c_char>(),
                CUDA_DEVICE_NAME_BUF_LEN as c_int,
                dev,
            )
        };
        let device_name = if name_res == CUDA_SUCCESS {
            decode_c_device_name(&name_buf).unwrap_or_else(|| format!("cuda:{ordinal}"))
        } else {
            format!("cuda:{ordinal}")
        };

        let total_mem_bytes = syms
            .cu_device_total_mem
            .and_then(|f| {
                // SAFETY: `dev` came from `cuDeviceGet` on this driver.
                unsafe { f.query(dev) }
            })
            .unwrap_or(0);

        let mut context: CuContext = ptr::null_mut();
        // SAFETY: `dev` is a valid `CUdevice` and `&mut context` is a valid output handle slot.
        let ctx_res = unsafe { (syms.cu_ctx_create)(&mut context, CU_CTX_SCHED_AUTO, dev) };
        if ctx_res != CUDA_SUCCESS || context.is_null() {
            return Err(FireError::BackendUnavailable(format!(
                "cuCtxCreate_v2 on cuda:{ordinal} failed with CUresult {ctx_res}"
            )));
        }

        let mut stream: CuStream = ptr::null_mut();
        // Use default blocking stream (`CU_STREAM_DEFAULT = 0`) so stream-0 driver transfers
        // (`cuMemsetD8_v2`, `cuMemcpy*`) and kernel/cuBLAS launches have strict total ordering.
        // SAFETY: Context was just created and made current; `&mut stream` is valid.
        let stream_res = unsafe { (syms.cu_stream_create)(&mut stream, CU_STREAM_DEFAULT) };
        if stream_res != CUDA_SUCCESS || stream.is_null() {
            // SAFETY: Clean up newly created context on stream creation failure.
            unsafe {
                let _ = (syms.cu_ctx_destroy)(context);
            }
            return Err(FireError::BackendError(format!(
                "cuStreamCreate on cuda:{ordinal} failed with CUresult {stream_res}"
            )));
        }

        let handle = CudaRuntimeHandle::new(ordinal, driver, context, stream);

        let cublas = cublas_lib.and_then(|lib| {
            let mut cublas_handle: CublasHandle = ptr::null_mut();
            // SAFETY: Valid cuBLAS library and output handle pointer on active CUDA context.
            let st = unsafe { (lib.symbols.cublas_create)(&mut cublas_handle) };
            if st == crate::cuda::driver::CUBLAS_STATUS_SUCCESS && !cublas_handle.is_null() {
                Some(Mutex::new(CublasState {
                    lib,
                    handle: cublas_handle,
                }))
            } else {
                None
            }
        });

        let fingerprint = format!(
            "{}|{}|cuda{}",
            device_name,
            driver_version.unwrap_or(0),
            ordinal
        );
        let ptx_cache = match ptx_cache_dir {
            Some(dir) => PtxCache::with_dir(dir, fingerprint),
            None => PtxCache::new(fingerprint),
        };

        let pool = CudaSlabPool::new(Arc::clone(&handle));

        Ok(Arc::new(Self {
            ordinal,
            device_name,
            driver_version,
            total_mem_bytes,
            handle,
            pool,
            nvrtc,
            ptx_cache: Mutex::new(ptx_cache),
            modules: Mutex::new(HashMap::new()),
            fast_modules: Mutex::new(HashMap::new()),
            cublas,
            bf16_gemm_ex_unsupported: std::sync::atomic::AtomicBool::new(false),
        }))
    }

    #[inline]
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    #[inline]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    #[inline]
    pub fn driver_version(&self) -> Option<i32> {
        self.driver_version
    }

    #[inline]
    pub fn total_mem_bytes(&self) -> usize {
        self.total_mem_bytes
    }

    #[inline]
    pub fn has_nvrtc(&self) -> bool {
        self.nvrtc.is_some()
    }

    #[inline]
    pub fn has_cublas(&self) -> bool {
        self.cublas.is_some()
    }

    /// Allocates an uninitialized VRAM buffer from this context's [`CudaSlabPool`].
    pub fn alloc_uninit(&self, bytes: usize) -> FireResult<CudaBuffer> {
        self.pool.alloc_uninit(bytes)
    }

    /// Allocates a zero-initialized VRAM buffer from this context's [`CudaSlabPool`].
    pub fn alloc_zeroed(&self, bytes: usize) -> FireResult<CudaBuffer> {
        self.pool.alloc_zeroed(bytes)
    }

    /// Allocates a VRAM buffer initialized from host bytes via `cuMemcpyHtoD_v2`.
    pub fn alloc_from_bytes(&self, data: &[u8]) -> FireResult<CudaBuffer> {
        self.pool.alloc_from_bytes(data)
    }

    /// Asynchronously uploads host bytes into CUDA VRAM through page-locked/pinned host memory
    /// on the active thread-local [`async_rt::CudaStream`] (`async_rt::current_cuda_stream`).
    pub fn upload_pinned_async(&self, src: &[u8]) -> FireResult<CudaBuffer> {
        if src.is_empty() {
            return self.pool.alloc_uninit(0);
        }
        let pinned = match async_rt::try_alloc_cuda_pinned_host(src) {
            Some(buf) => buf,
            None => crate::cpu_pool().alloc_pinned_from_bytes(src)?,
        };
        let mut dst = self.pool.alloc_uninit(src.len())?;
        let cur = async_rt::current_cuda_stream(self.ordinal);
        let raw_stream = cur.raw_handle();
        // SAFETY: `raw_stream` is either null (selecting `self`'s context stream) or kept live by
        // `cur` for `self.ordinal`, `dst` is uniquely owned here, and we synchronize the target
        // stream immediately below before `pinned` drops or `dst` is returned.
        unsafe {
            dst.write_from_host_async(pinned.as_slice(), raw_stream)?;
        }
        // Synchronize the target stream BEFORE `pinned` drops so the DMA source remains live.
        if !cur.is_default() && !raw_stream.is_null() {
            cur.synchronize()?;
        } else {
            self.synchronize()?;
        }
        Ok(dst)
    }

    /// Asynchronously downloads CUDA VRAM bytes into a pinned [`fire_alloc::PooledCpuBuffer`]
    /// on the active thread-local [`async_rt::CudaStream`] (`async_rt::current_cuda_stream`).
    pub fn download_pinned_async(
        &self,
        buf: &CudaBuffer,
    ) -> FireResult<fire_alloc::PooledCpuBuffer> {
        if !buf.belongs_to_pool(&self.pool) {
            return Err(FireError::DeviceMismatch(format!(
                "download_pinned_async requires buffer to belong to cuda:{}'s pool",
                self.ordinal
            )));
        }
        if buf.is_empty() {
            return crate::cpu_pool().alloc_pinned_zeroed(0);
        }
        let mut pinned = match async_rt::try_alloc_cuda_pinned_host_zeroed(buf.len()) {
            Some(b) => b,
            None => crate::cpu_pool().alloc_pinned_zeroed(buf.len())?,
        };
        let cur = async_rt::current_cuda_stream(self.ordinal);
        let raw_stream = cur.raw_handle();
        // SAFETY: `raw_stream` is either null (selecting `self`'s context stream) or kept live by
        // `cur` for `self.ordinal`, `pinned` is uniquely owned here, and we synchronize the target
        // stream immediately below before returning `pinned` to the caller.
        unsafe {
            buf.read_to_host_async(pinned.as_mut_slice(), raw_stream)?;
        }
        // Synchronize the target stream BEFORE returning so all DMA writes are visible on host.
        if !cur.is_default() && !raw_stream.is_null() {
            cur.synchronize()?;
        } else {
            self.synchronize()?;
        }
        Ok(pinned)
    }

    /// Returns VRAM slab-pool statistics for this CUDA device.
    pub fn memory_stats(&self) -> MemoryStatsSnapshot {
        self.pool.stats()
    }

    /// Resets peak active VRAM byte telemetry to the current active byte count.
    pub fn reset_peak_memory(&self) {
        self.pool.reset_peak();
    }

    /// Frees all idle cached VRAM slabs back to the CUDA Driver.
    pub fn empty_cache(&self) {
        self.pool.empty_cache();
    }

    /// Unloads all cached CUDA modules and evicts memory + disk `.fire_cache/cuda/` PTX files.
    ///
    /// Acquires locks in strict `stream -> modules -> ptx_cache` order and synchronizes the stream
    /// before unloading any `CUmodule`, making concurrent launch/unload UAF impossible.
    pub fn clear_kernel_cache(&self) {
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self.handle.bind_context();
        if !stream_guard.is_null() {
            // SAFETY: Context is bound and stream is serialized by `stream_guard`.
            unsafe {
                let _ = (self.handle.driver.symbols.cu_stream_synchronize)(*stream_guard);
                let _ = (self.handle.driver.symbols.cu_ctx_synchronize)();
            }
        }
        let mut mods = self.modules.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut fast = self.fast_modules.lock().unwrap_or_else(|e| e.into_inner());
            fast.clear();
        }
        let drained = std::mem::take(&mut *mods);
        for (_, loaded) in drained {
            if !loaded.module.is_null() {
                // SAFETY: `loaded.module` was created via `cuModuleLoadData` on this context and
                // stream work has completed under `stream_guard`.
                unsafe {
                    let _ = (self.handle.driver.symbols.cu_module_unload)(loaded.module);
                }
            }
        }
        let mut ptx = self.ptx_cache.lock().unwrap_or_else(|e| e.into_inner());
        ptx.clear();
    }

    /// Synchronizes this context's stream (`cuStreamSynchronize`).
    pub fn synchronize(&self) -> FireResult<()> {
        let guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.bind_context()?;
        let stream = *guard;
        // SAFETY: `stream` is a valid `CUstream` owned by `self.handle` on the bound CUDA context.
        let res = unsafe { (self.handle.driver.symbols.cu_stream_synchronize)(stream) };
        drop(guard);
        cu_check(res, "cuStreamSynchronize")
    }

    /// Loads a PTX image into a `(CUmodule, CUfunction)` on the currently bound context.
    fn load_module_and_function(&self, ptx: &[u8], kernel_name: &str) -> FireResult<LoadedModule> {
        let mut module: CuModule = ptr::null_mut();
        // SAFETY: `ptx` is NUL-terminated PTX bytes valid across `cuModuleLoadData` on bound context.
        let mod_res = unsafe {
            (self.handle.driver.symbols.cu_module_load_data)(&mut module, ptx.as_ptr().cast())
        };
        cu_check(mod_res, "cuModuleLoadData")?;
        if module.is_null() {
            return Err(FireError::BackendError(format!(
                "cuModuleLoadData('{kernel_name}') returned null CUmodule"
            )));
        }

        let c_name = CString::new(kernel_name).map_err(|e| {
            // SAFETY: Unloading module created just above before returning error.
            unsafe {
                let _ = (self.handle.driver.symbols.cu_module_unload)(module);
            }
            FireError::InvalidArgument(format!("Invalid CUDA kernel name '{kernel_name}': {e}"))
        })?;
        let mut func: CuFunction = ptr::null_mut();
        // SAFETY: `module` is valid and `c_name` is a NUL-terminated ASCII C string.
        let fn_res = unsafe {
            (self.handle.driver.symbols.cu_module_get_function)(&mut func, module, c_name.as_ptr())
        };
        if let Err(err) = cu_check(fn_res, "cuModuleGetFunction") {
            // SAFETY: Unloading module on lookup failure.
            unsafe {
                let _ = (self.handle.driver.symbols.cu_module_unload)(module);
            }
            return Err(err);
        }
        if func.is_null() {
            // SAFETY: Unloading module when driver returns null function handle.
            unsafe {
                let _ = (self.handle.driver.symbols.cu_module_unload)(module);
            }
            return Err(FireError::BackendError(format!(
                "cuModuleGetFunction('{kernel_name}') returned null CUfunction"
            )));
        }

        Ok(LoadedModule {
            module,
            function: func,
        })
    }

    /// Compiles (or fetches from cache), loads, and launches a CUDA kernel while holding locks in
    /// strict `stream -> modules -> (fast_modules | ptx_cache)` order.
    ///
    /// Default-stream launches execute asynchronously on `*self.handle.stream` without per-launch
    /// host stalls: `cuLaunchKernel` copies `kernelParams` before returning, and
    /// `clear_kernel_cache()` synchronizes both stream and context before unloading any `CUmodule`.
    /// Non-default user streams (when not capturing a CUDA Graph) still synchronize before release
    /// to prevent cross-stream slab reuse races. If loading a cached disk `.ptx` fails, the corrupt
    /// disk entry is automatically evicted, recompiled via NVRTC, atomically rewritten to disk, and
    /// loaded.
    ///
    /// # Safety
    /// Every pointer in `args` must match the compiled CUDA kernel's parameter layout and remain
    /// valid until this call returns.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_cached_kernel(
        &self,
        kernel_name: &str,
        source: &str,
        options: &[&str],
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        args: &mut [*mut c_void],
    ) -> FireResult<PtxCacheHit> {
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        let mut mods = self.modules.lock().unwrap_or_else(|e| e.into_inner());

        self.handle.bind_context()?;

        let use_fast = options.is_empty() && !kernel_name.contains("fused");
        let fast_key: FastModuleKey = (
            kernel_name.as_ptr() as usize,
            kernel_name.len(),
            source.as_ptr() as usize,
            source.len(),
        );
        let fast_hit = if use_fast {
            let fast = self.fast_modules.lock().unwrap_or_else(|e| e.into_inner());
            fast.get(&fast_key)
                .filter(|e| e.name == kernel_name && e.source == source)
                .map(|e| e.function)
        } else {
            None
        };

        let (func, tier) = if let Some(func) = fast_hit {
            (func, PtxCacheHit::Memory)
        } else {
            // A/B control is fixed for the process. Include the define in the
            // PTX cache key without disabling the hot module lookup.
            static SOFT_FP16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let mut control;
            let options = if *SOFT_FP16.get_or_init(|| {
                std::env::var_os("FIRE_CUDA_NATIVE_FP16").as_deref()
                    == Some(std::ffi::OsStr::new("0"))
            }) {
                control = options.to_vec();
                control.push("-DFIRE_SOFT_FP16=1");
                &control[..]
            } else {
                options
            };
            let ptx_hash = {
                let cache = self.ptx_cache.lock().unwrap_or_else(|e| e.into_inner());
                cache.cache_key(kernel_name, source, options)
            };
            let mod_key = (ptx_hash, kernel_name.to_string());

            let (func, tier) = if let Some(loaded) = mods.get(&mod_key) {
                (loaded.function, PtxCacheHit::Memory)
            } else {
                let compiler = self.nvrtc.as_ref().ok_or_else(|| {
                    FireError::BackendUnavailable(
                        "NVRTC runtime library is not available to compile CUDA kernels".into(),
                    )
                })?;
                let mut cache = self.ptx_cache.lock().unwrap_or_else(|e| e.into_inner());
                let (ptx, _compile_us, mut tier) =
                    cache.get_or_compile(compiler, kernel_name, source, options)?;

                let loaded = match self.load_module_and_function(&ptx, kernel_name) {
                    Ok(m) => m,
                    Err(_) if tier == PtxCacheHit::Disk => {
                        // Corrupt or incompatible persisted `.ptx` on disk: evict, recompile atomically, and retry.
                        let (fresh_ptx, _, fresh_tier) =
                            cache.recompile_and_store(compiler, kernel_name, source, options)?;
                        tier = fresh_tier;
                        self.load_module_and_function(&fresh_ptx, kernel_name)?
                    }
                    Err(err) => return Err(err),
                };
                drop(cache);

                let func = loaded.function;
                mods.insert(mod_key, loaded);
                (func, tier)
            };

            if use_fast {
                let mut fast = self.fast_modules.lock().unwrap_or_else(|e| e.into_inner());
                if fast.len() < MAX_FAST_MODULES || fast.contains_key(&fast_key) {
                    fast.insert(
                        fast_key,
                        FastModuleEntry {
                            function: func,
                            name: kernel_name.to_string(),
                            source: source.to_string(),
                        },
                    );
                }
            }
            (func, tier)
        };

        let cur = async_rt::current_cuda_stream(self.ordinal);
        let cur_raw = cur.raw_handle();
        let launch_stream = if !cur.is_default() && !cur_raw.is_null() {
            cur_raw
        } else {
            *stream_guard
        };
        let is_capturing = cur.is_capturing();

        let params_ptr = if args.is_empty() {
            ptr::null_mut()
        } else {
            args.as_mut_ptr()
        };
        // SAFETY: Caller upholds `args` ABI contract; context is bound, `mods` keeps the owning
        // `CUmodule` alive, `cur` retains any non-default `CUstream` handle across the launch, and
        // `stream_guard` serializes context stream execution.
        let launch_res = unsafe {
            (self.handle.driver.symbols.cu_launch_kernel)(
                func,
                grid[0] as c_uint,
                grid[1] as c_uint,
                grid[2] as c_uint,
                block[0] as c_uint,
                block[1] as c_uint,
                block[2] as c_uint,
                shared_mem_bytes as c_uint,
                launch_stream,
                params_ptr,
                ptr::null_mut(),
            )
        };
        cu_check(launch_res, "cuLaunchKernel")?;

        // Default-stream launches pipeline asynchronously on `*stream_guard`; non-default streams
        // (when not capturing a CUDA Graph) synchronize so cross-stream slab reuse stays race-free.
        if !cur.is_default() && !is_capturing {
            // SAFETY: `launch_stream` is a valid live `CUstream` on the bound context.
            let sync_res =
                unsafe { (self.handle.driver.symbols.cu_stream_synchronize)(launch_stream) };
            cu_check(sync_res, "cuStreamSynchronize")?;
        }
        Ok(tier)
    }

    fn cast_buffer_slice_into_ptr(
        &self,
        src: &CudaBuffer,
        mut dst_ptr: u64,
        src_offset_elems: usize,
        count_elems: usize,
        src_dtype: DType,
        dst_dtype: DType,
    ) -> FireResult<()> {
        if count_elems == 0 {
            return Ok(());
        }
        let mut src_ptr = src.device_ptr();
        let mut meta_ptr = 0u64;
        let mut src_off = u64::try_from(src_offset_elems).map_err(|_| {
            FireError::InvalidArgument("cast_buffer_slice_into_ptr offset overflows u64".into())
        })?;
        let mut n_u64 = u64::try_from(count_elems).map_err(|_| {
            FireError::InvalidArgument("cast_buffer_slice_into_ptr count overflows u64".into())
        })?;
        let mut rank_u32 = 1u32;
        let mut contig_i32 = 1i32;
        let mut src_dt = cuda_wave13_dtype17_code(src_dtype);
        let mut dst_dt = cuda_wave13_dtype17_code(dst_dtype);
        let grid_x = count_elems.div_ceil(256).clamp(1, 65_535) as u32;
        let mut args: [*mut c_void; 9] = [
            (&mut src_ptr as *mut u64).cast(),
            (&mut dst_ptr as *mut u64).cast(),
            (&mut meta_ptr as *mut u64).cast(),
            (&mut src_off as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut rank_u32 as *mut u32).cast(),
            (&mut contig_i32 as *mut i32).cast(),
            (&mut src_dt as *mut i32).cast(),
            (&mut dst_dt as *mut i32).cast(),
        ];
        // SAFETY: `src_ptr` and `dst_ptr` are validated live device addresses in `self.pool`,
        // `is_contig == 1` never dereferences `meta_ptr`, and `args` matches `cast_17dtype_kernel`.
        unsafe {
            self.launch_cached_kernel(
                "cast_17dtype_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                [grid_x, 1, 1],
                [256, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(())
    }

    pub(crate) fn cast_buffer_slice_on_device(
        &self,
        src: &CudaBuffer,
        src_offset_elems: usize,
        count_elems: usize,
        src_dtype: DType,
        dst_dtype: DType,
    ) -> FireResult<CudaBuffer> {
        let out_bytes = count_elems
            .checked_mul(dst_dtype.byte_size())
            .ok_or_else(|| {
                FireError::InvalidArgument(
                    "cublas_gemm_row_major cast buffer size overflows usize".into(),
                )
            })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        self.cast_buffer_slice_into_ptr(
            src,
            out.device_ptr(),
            src_offset_elems,
            count_elems,
            src_dtype,
            dst_dtype,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn cublas_gemm_f16_bf16_device_fallback(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        c: &mut CudaBuffer,
        p: CublasGemmParams,
        c_dtype: DType,
        a_span: usize,
        b_span: usize,
        c_span: usize,
    ) -> FireResult<()> {
        let a_f32 = self.cast_buffer_slice_on_device(a, p.a_offset, a_span, p.dtype, DType::F32)?;
        let same_ab =
            a.device_ptr() == b.device_ptr() && p.a_offset == p.b_offset && a_span == b_span;
        let b_f32_owned = if same_ab {
            None
        } else {
            Some(self.cast_buffer_slice_on_device(b, p.b_offset, b_span, p.dtype, DType::F32)?)
        };
        let b_f32_ref = b_f32_owned.as_ref().unwrap_or(&a_f32);

        if c_dtype == DType::F32 {
            return self.cublas_gemm_row_major(
                &a_f32,
                b_f32_ref,
                c,
                CublasGemmParams {
                    a_offset: 0,
                    b_offset: 0,
                    dtype: DType::F32,
                    ..p
                },
            );
        }

        if p.c_offset == 0 || self.handle.driver.is_live_library() {
            let c_dense_span = p.ldc == p.n
                && (p.batch_count == 1
                    || usize::try_from(p.stride_c).ok() == p.m.checked_mul(p.ldc));
            let mut c_f32 = if p.beta == 0.0 && c_dense_span {
                let bytes = c_span.checked_mul(4).ok_or_else(|| {
                    FireError::InvalidArgument(
                        "cublas_gemm_row_major fallback C size overflows usize".into(),
                    )
                })?;
                self.pool.alloc_uninit(bytes)?
            } else {
                self.cast_buffer_slice_on_device(c, p.c_offset, c_span, p.dtype, DType::F32)?
            };
            self.cublas_gemm_row_major(
                &a_f32,
                b_f32_ref,
                &mut c_f32,
                CublasGemmParams {
                    a_offset: 0,
                    b_offset: 0,
                    c_offset: 0,
                    dtype: DType::F32,
                    ..p
                },
            )?;
            let dst_c_ptr =
                checked_device_ptr_at(c.device_ptr(), p.c_offset, p.dtype.byte_size(), "C")?;
            self.cast_buffer_slice_into_ptr(&c_f32, dst_c_ptr, 0, c_span, DType::F32, p.dtype)
        } else {
            // Mock drivers address VRAM allocations by base pointer in `cast_17dtype_kernel`;
            // cast `0..c_offset+c_span` to preserve prefix elements without touching host memory.
            let c_end = p.c_offset.checked_add(c_span).ok_or_else(|| {
                FireError::InvalidArgument(
                    "cublas_gemm_row_major fallback C end overflows usize".into(),
                )
            })?;
            let mut c_f32 = self.cast_buffer_slice_on_device(c, 0, c_end, p.dtype, DType::F32)?;
            self.cublas_gemm_row_major(
                &a_f32,
                b_f32_ref,
                &mut c_f32,
                CublasGemmParams {
                    a_offset: 0,
                    b_offset: 0,
                    c_offset: p.c_offset,
                    dtype: DType::F32,
                    ..p
                },
            )?;
            self.cast_buffer_slice_into_ptr(&c_f32, c.device_ptr(), 0, c_end, DType::F32, p.dtype)
        }
    }

    /// Computes row-major (optionally batched and/or transposed) GEMM via cuBLAS:
    /// `C[b] = alpha * opA(A[b]) @ opB(B[b]) + beta * C[b]` for `b in 0..p.batch_count`.
    ///
    /// Supports `DType::F32`, `DType::F16`, and `DType::BF16`. When `GemmEx` /
    /// `GemmStridedBatchedEx` is unavailable or rejects a half/bfloat16 compute mode (e.g., `BF16`
    /// on `sm_75`), transparently falls back on-device via `cast_17dtype_kernel` + `F32` cuBLAS.
    pub fn cublas_gemm_row_major(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        c: &mut CudaBuffer,
        p: CublasGemmParams,
    ) -> FireResult<()> {
        self.cublas_gemm_row_major_mixed_c(a, b, c, p, p.dtype)
    }

    /// Computes row-major GEMM with an explicit output buffer dtype `c_dtype` (either `p.dtype` or
    /// `DType::F32` when `p.dtype` is `F16`/`BF16`, enabling native Tensor-Core `F16 -> F32`
    /// outputs without intermediate overflow/underflow).
    pub fn cublas_gemm_row_major_mixed_c(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        c: &mut CudaBuffer,
        p: CublasGemmParams,
        c_dtype: DType,
    ) -> FireResult<()> {
        let Some(cublas_mutex) = &self.cublas else {
            return Err(FireError::BackendUnavailable(
                "cuBLAS library is not loaded on this host".into(),
            ));
        };

        if !a.belongs_to_pool(&self.pool)
            || !b.belongs_to_pool(&self.pool)
            || !c.belongs_to_pool(&self.pool)
        {
            return Err(FireError::DeviceMismatch(format!(
                "cublas_gemm_row_major requires all buffers to belong to cuda:{}'s pool/context",
                self.ordinal
            )));
        }

        let cuda_dtype = match p.dtype {
            DType::F32 => CUDA_R_32F,
            DType::F16 => CUDA_R_16F,
            DType::BF16 => CUDA_R_16BF,
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "cublas_gemm_row_major supports F32, F16, and BF16; got {other}"
                )));
            }
        };
        if c_dtype != p.dtype
            && !(matches!(p.dtype, DType::F16 | DType::BF16) && c_dtype == DType::F32)
        {
            return Err(FireError::DTypeMismatch(format!(
                "cublas_gemm_row_major_mixed_c does not support A/B={} with C={}",
                p.dtype, c_dtype
            )));
        }
        let c_cuda_dtype = match c_dtype {
            DType::F32 => CUDA_R_32F,
            DType::F16 => CUDA_R_16F,
            DType::BF16 => CUDA_R_16BF,
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "cublas_gemm_row_major supports F32, F16, and BF16; got {other}"
                )));
            }
        };
        let elem_bytes = p.dtype.byte_size();
        let c_elem_bytes = c_dtype.byte_size();

        if p.stride_a < 0 || p.stride_b < 0 || p.stride_c < 0 {
            return Err(FireError::InvalidArgument(format!(
                "cublas_gemm_row_major requires non-negative batch strides, got stride_a={}, stride_b={}, stride_c={}",
                p.stride_a, p.stride_b, p.stride_c
            )));
        }

        if p.batch_count == 0 || p.m == 0 || p.n == 0 {
            return Ok(());
        }

        if p.batch_count > 1 {
            let min_stride_c = p.m.checked_mul(p.ldc).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "cublas_gemm_row_major m * ldc overflows usize ({} * {})",
                    p.m, p.ldc
                ))
            })?;
            let stride_c_u = usize::try_from(p.stride_c).map_err(|_| {
                FireError::InvalidArgument(format!(
                    "cublas_gemm_row_major stride_c={} overflows usize",
                    p.stride_c
                ))
            })?;
            if stride_c_u < min_stride_c {
                return Err(FireError::InvalidArgument(format!(
                    "cublas_gemm_row_major stride_c ({stride_c_u}) must be >= m * ldc ({min_stride_c}) when batch_count > 1"
                )));
            }
        }

        let (a_rows, a_cols) = if p.trans_a { (p.k, p.m) } else { (p.m, p.k) };
        let (b_rows, b_cols) = if p.trans_b { (p.n, p.k) } else { (p.k, p.n) };

        let a_span = checked_batched_matrix_span(
            p.batch_count,
            a_rows,
            a_cols,
            p.lda,
            p.a_offset,
            p.stride_a,
            elem_bytes,
            a.len(),
            "A",
        )?;
        let b_span = checked_batched_matrix_span(
            p.batch_count,
            b_rows,
            b_cols,
            p.ldb,
            p.b_offset,
            p.stride_b,
            elem_bytes,
            b.len(),
            "B",
        )?;
        let c_span = checked_batched_matrix_span(
            p.batch_count,
            p.m,
            p.n,
            p.ldc,
            p.c_offset,
            p.stride_c,
            c_elem_bytes,
            c.len(),
            "C",
        )?;

        if p.k == 0 {
            if c.device_ptr() == 0 {
                return Err(FireError::InvalidArgument(
                    "cublas_gemm_row_major received null device pointer for C".into(),
                ));
            }
            if p.beta == 1.0 {
                return self.synchronize();
            }
            let c_dense_from_zero = p.c_offset == 0
                && p.ldc == p.n
                && (p.batch_count == 1 || usize::try_from(p.stride_c).ok() == p.m.checked_mul(p.n));
            if p.beta == 0.0 && c_dense_from_zero {
                let c_bytes = c_span.checked_mul(c_elem_bytes).ok_or_else(|| {
                    FireError::InvalidArgument("cublas_gemm_row_major C bytes overflow".into())
                })?;
                return self.pool.memset_zero(c.device_ptr(), c_bytes);
            }
            let c_end_bytes = p
                .c_offset
                .checked_add(c_span)
                .and_then(|elems| elems.checked_mul(c_elem_bytes))
                .ok_or_else(|| {
                    FireError::InvalidArgument("cublas_gemm_row_major C end bytes overflow".into())
                })?;
            let stride_c_u = usize::try_from(p.stride_c).map_err(|_| {
                FireError::InvalidArgument("cublas_gemm_row_major stride_c overflows usize".into())
            })?;
            let mut bytes = self.pool.read_dtoh(c.device_ptr(), c_end_bytes)?;
            for bi in 0..p.batch_count {
                let batch_base = p.c_offset + bi * stride_c_u;
                for r in 0..p.m {
                    let row_base = batch_base + r * p.ldc;
                    for col in 0..p.n {
                        let byte_off = (row_base + col) * c_elem_bytes;
                        match c_dtype {
                            DType::F32 => {
                                let dst = &mut bytes[byte_off..byte_off + 4];
                                let out_v = if p.beta == 0.0 {
                                    0.0f32
                                } else {
                                    let arr: [u8; 4] = [dst[0], dst[1], dst[2], dst[3]];
                                    f32::from_le_bytes(arr) * p.beta
                                };
                                dst.copy_from_slice(&out_v.to_le_bytes());
                            }
                            DType::F16 => {
                                let dst = &mut bytes[byte_off..byte_off + 2];
                                let bits = if p.beta == 0.0 {
                                    0u16
                                } else {
                                    let v = DType::f16_bits_to_f32(u16::from_le_bytes([
                                        dst[0], dst[1],
                                    ]));
                                    DType::f32_to_f16_bits(v * p.beta)
                                };
                                dst.copy_from_slice(&bits.to_le_bytes());
                            }
                            DType::BF16 => {
                                let dst = &mut bytes[byte_off..byte_off + 2];
                                let bits = if p.beta == 0.0 {
                                    0u16
                                } else {
                                    let v = DType::bf16_bits_to_f32(u16::from_le_bytes([
                                        dst[0], dst[1],
                                    ]));
                                    DType::f32_to_bf16_bits(v * p.beta)
                                };
                                dst.copy_from_slice(&bits.to_le_bytes());
                            }
                            _ => unreachable!("dtype validated above"),
                        }
                    }
                }
            }
            return self.pool.write_htod(c.device_ptr(), &bytes);
        }

        if p.dtype == DType::BF16
            && self.nvrtc.is_some()
            && self
                .bf16_gemm_ex_unsupported
                .load(std::sync::atomic::Ordering::Relaxed)
        {
            return self
                .cublas_gemm_f16_bf16_device_fallback(a, b, c, p, c_dtype, a_span, b_span, c_span);
        }

        let a_ptr = checked_device_ptr_at(a.device_ptr(), p.a_offset, elem_bytes, "A")?;
        let b_ptr = checked_device_ptr_at(b.device_ptr(), p.b_offset, elem_bytes, "B")?;
        let c_ptr = checked_device_ptr_at(c.device_ptr(), p.c_offset, c_elem_bytes, "C")?;

        let m_i = c_int::try_from(p.m)
            .map_err(|_| FireError::InvalidArgument("cuBLAS m overflows c_int".into()))?;
        let n_i = c_int::try_from(p.n)
            .map_err(|_| FireError::InvalidArgument("cuBLAS n overflows c_int".into()))?;
        let k_i = c_int::try_from(p.k)
            .map_err(|_| FireError::InvalidArgument("cuBLAS k overflows c_int".into()))?;
        let lda_i = c_int::try_from(p.lda.max(1))
            .map_err(|_| FireError::InvalidArgument("cuBLAS lda overflows c_int".into()))?;
        let ldb_i = c_int::try_from(p.ldb.max(1))
            .map_err(|_| FireError::InvalidArgument("cuBLAS ldb overflows c_int".into()))?;
        let ldc_i = c_int::try_from(p.ldc.max(1))
            .map_err(|_| FireError::InvalidArgument("cuBLAS ldc overflows c_int".into()))?;
        let batch_i = c_int::try_from(p.batch_count)
            .map_err(|_| FireError::InvalidArgument("cuBLAS batch_count overflows c_int".into()))?;

        // Row-major `C[M, N] = alpha * opA(A)[M, K] @ opB(B)[K, N] + beta * C[M, N]` equals
        // column-major `C_col[N, M] = alpha * op_first(B_col) @ op_second(A_col) + beta * C_col`.
        let op_first = if p.trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let op_second = if p.trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let m_col = n_i;
        let n_col = m_i;
        let k_col = k_i;
        let ld_first = ldb_i;
        let stride_first = p.stride_b;
        let ld_second = lda_i;
        let stride_second = p.stride_a;
        let ldc_col = ldc_i;
        let stride_c = p.stride_c;

        const EX_ATTEMPTS: [(c_int, c_int); 4] = [
            (CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            (CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
            (CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            (CUDA_R_32F, CUBLAS_GEMM_DEFAULT),
        ];

        // Lock order: `stream` -> `cublas`, synchronizing stream/context so cuBLAS is strictly
        // ordered against driver transfers and custom kernels.
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        let state = cublas_mutex.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.bind_context()?;

        let cur = async_rt::current_cuda_stream(self.ordinal);
        let cur_raw = cur.raw_handle();
        let launch_stream = if !cur.is_default() && !cur_raw.is_null() {
            cur_raw
        } else {
            *stream_guard
        };
        let is_capturing = cur.is_capturing();

        if let Some(set_stream) = state.lib.symbols.cublas_set_stream {
            // SAFETY: Valid cuBLAS handle and live stream (`cur` retains any non-default `CUstream`
            // across this call, otherwise `*stream_guard` is owned by `self.handle`).
            let st_stream = unsafe { set_stream(state.handle, launch_stream) };
            cublas_check(st_stream, "cublasSetStream_v2")?;
        } else if !is_capturing {
            // Without `cublasSetStream_v2`, cuBLAS runs on stream 0; drain target stream first.
            // SAFETY: `launch_stream` is valid on the bound context.
            let pre_sync =
                unsafe { (self.handle.driver.symbols.cu_stream_synchronize)(launch_stream) };
            cu_check(pre_sync, "cuStreamSynchronize")?;
        }

        let syms = state.lib.symbols;
        let mut need_f32_fallback: Option<Option<CublasStatus>> = None;

        if p.dtype == DType::F32 {
            if p.batch_count == 1 {
                // SAFETY: Valid cuBLAS handle on bound context; device pointers and bounds checked.
                let status = unsafe {
                    (syms.cublas_sgemm)(
                        state.handle,
                        op_first,
                        op_second,
                        m_col,
                        n_col,
                        k_col,
                        &p.alpha,
                        b_ptr as *const f32,
                        ld_first,
                        a_ptr as *const f32,
                        ld_second,
                        &p.beta,
                        c_ptr as *mut f32,
                        ldc_col,
                    )
                };
                cublas_check(status, "cublasSgemm_v2")?;
            } else if let Some(sgemm_sb) = syms.cublas_sgemm_strided_batched {
                // SAFETY: Valid cuBLAS handle on bound context; all batched bounds validated above.
                let status = unsafe {
                    sgemm_sb(
                        state.handle,
                        op_first,
                        op_second,
                        m_col,
                        n_col,
                        k_col,
                        &p.alpha,
                        b_ptr as *const f32,
                        ld_first,
                        stride_first,
                        a_ptr as *const f32,
                        ld_second,
                        stride_second,
                        &p.beta,
                        c_ptr as *mut f32,
                        ldc_col,
                        stride_c,
                        batch_i,
                    )
                };
                cublas_check(status, "cublasSgemmStridedBatched")?;
            } else {
                let mut ex_done = false;
                if let Some(gemm_sb_ex) = syms.cublas_gemm_strided_batched_ex {
                    for (compute_type, algo) in [
                        (CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                        (CUDA_R_32F, CUBLAS_GEMM_DEFAULT),
                    ] {
                        // SAFETY: Valid cuBLAS handle; FP32 scale pointers match FP32 compute type.
                        let status = unsafe {
                            gemm_sb_ex(
                                state.handle,
                                op_first,
                                op_second,
                                m_col,
                                n_col,
                                k_col,
                                (&p.alpha as *const f32).cast::<c_void>(),
                                b_ptr as *const c_void,
                                CUDA_R_32F,
                                ld_first,
                                stride_first,
                                a_ptr as *const c_void,
                                CUDA_R_32F,
                                ld_second,
                                stride_second,
                                (&p.beta as *const f32).cast::<c_void>(),
                                c_ptr as *mut c_void,
                                CUDA_R_32F,
                                ldc_col,
                                stride_c,
                                batch_i,
                                compute_type,
                                algo,
                            )
                        };
                        if status == CUBLAS_STATUS_SUCCESS {
                            ex_done = true;
                            break;
                        }
                    }
                }
                if !ex_done {
                    let stride_a_u = usize::try_from(p.stride_a).map_err(|_| {
                        FireError::InvalidArgument("cuBLAS stride_a overflows usize".into())
                    })?;
                    let stride_b_u = usize::try_from(p.stride_b).map_err(|_| {
                        FireError::InvalidArgument("cuBLAS stride_b overflows usize".into())
                    })?;
                    let stride_c_u = usize::try_from(p.stride_c).map_err(|_| {
                        FireError::InvalidArgument("cuBLAS stride_c overflows usize".into())
                    })?;
                    for bi in 0..p.batch_count {
                        let a_bi = checked_device_ptr_at(
                            a.device_ptr(),
                            p.a_offset + bi * stride_a_u,
                            elem_bytes,
                            "A",
                        )?;
                        let b_bi = checked_device_ptr_at(
                            b.device_ptr(),
                            p.b_offset + bi * stride_b_u,
                            elem_bytes,
                            "B",
                        )?;
                        let c_bi = checked_device_ptr_at(
                            c.device_ptr(),
                            p.c_offset + bi * stride_c_u,
                            elem_bytes,
                            "C",
                        )?;
                        // SAFETY: Valid cuBLAS handle and validated per-batch device addresses.
                        let status = unsafe {
                            (syms.cublas_sgemm)(
                                state.handle,
                                op_first,
                                op_second,
                                m_col,
                                n_col,
                                k_col,
                                &p.alpha,
                                b_bi as *const f32,
                                ld_first,
                                a_bi as *const f32,
                                ld_second,
                                &p.beta,
                                c_bi as *mut f32,
                                ldc_col,
                            )
                        };
                        cublas_check(status, "cublasSgemm_v2")?;
                    }
                }
            }
        } else {
            let mut succeeded = false;
            let mut last_status: Option<CublasStatus> = None;
            let alpha_ptr = (&p.alpha as *const f32).cast::<c_void>();
            let beta_ptr = (&p.beta as *const f32).cast::<c_void>();

            if p.batch_count == 1 {
                if let Some(gemm_ex) = syms.cublas_gemm_ex {
                    for (compute_type, algo) in EX_ATTEMPTS {
                        // SAFETY: Valid cuBLAS handle; FP32 scale pointers match FP32 compute type.
                        let status = unsafe {
                            gemm_ex(
                                state.handle,
                                op_first,
                                op_second,
                                m_col,
                                n_col,
                                k_col,
                                alpha_ptr,
                                b_ptr as *const c_void,
                                cuda_dtype,
                                ld_first,
                                a_ptr as *const c_void,
                                cuda_dtype,
                                ld_second,
                                beta_ptr,
                                c_ptr as *mut c_void,
                                c_cuda_dtype,
                                ldc_col,
                                compute_type,
                                algo,
                            )
                        };
                        if status == CUBLAS_STATUS_SUCCESS {
                            succeeded = true;
                            break;
                        }
                        last_status = Some(status);
                    }
                } else if let Some(gemm_sb_ex) = syms.cublas_gemm_strided_batched_ex {
                    for (compute_type, algo) in EX_ATTEMPTS {
                        // SAFETY: Valid cuBLAS handle; FP32 scale pointers match FP32 compute type.
                        let status = unsafe {
                            gemm_sb_ex(
                                state.handle,
                                op_first,
                                op_second,
                                m_col,
                                n_col,
                                k_col,
                                alpha_ptr,
                                b_ptr as *const c_void,
                                cuda_dtype,
                                ld_first,
                                0,
                                a_ptr as *const c_void,
                                cuda_dtype,
                                ld_second,
                                0,
                                beta_ptr,
                                c_ptr as *mut c_void,
                                c_cuda_dtype,
                                ldc_col,
                                0,
                                1,
                                compute_type,
                                algo,
                            )
                        };
                        if status == CUBLAS_STATUS_SUCCESS {
                            succeeded = true;
                            break;
                        }
                        last_status = Some(status);
                    }
                }
            } else if let Some(gemm_sb_ex) = syms.cublas_gemm_strided_batched_ex {
                for (compute_type, algo) in EX_ATTEMPTS {
                    // SAFETY: Valid cuBLAS handle; all batched bounds and FP32 scales validated.
                    let status = unsafe {
                        gemm_sb_ex(
                            state.handle,
                            op_first,
                            op_second,
                            m_col,
                            n_col,
                            k_col,
                            alpha_ptr,
                            b_ptr as *const c_void,
                            cuda_dtype,
                            ld_first,
                            stride_first,
                            a_ptr as *const c_void,
                            cuda_dtype,
                            ld_second,
                            stride_second,
                            beta_ptr,
                            c_ptr as *mut c_void,
                            c_cuda_dtype,
                            ldc_col,
                            stride_c,
                            batch_i,
                            compute_type,
                            algo,
                        )
                    };
                    if status == CUBLAS_STATUS_SUCCESS {
                        succeeded = true;
                        break;
                    }
                    last_status = Some(status);
                }
            } else if let Some(gemm_ex) = syms.cublas_gemm_ex {
                let mut winning_mode: Option<(c_int, c_int)> = None;
                for (compute_type, algo) in EX_ATTEMPTS {
                    // SAFETY: Valid cuBLAS handle and validated batch-0 pointers.
                    let status = unsafe {
                        gemm_ex(
                            state.handle,
                            op_first,
                            op_second,
                            m_col,
                            n_col,
                            k_col,
                            alpha_ptr,
                            b_ptr as *const c_void,
                            cuda_dtype,
                            ld_first,
                            a_ptr as *const c_void,
                            cuda_dtype,
                            ld_second,
                            beta_ptr,
                            c_ptr as *mut c_void,
                            c_cuda_dtype,
                            ldc_col,
                            compute_type,
                            algo,
                        )
                    };
                    if status == CUBLAS_STATUS_SUCCESS {
                        winning_mode = Some((compute_type, algo));
                        break;
                    }
                    last_status = Some(status);
                }
                if let Some((compute_type, algo)) = winning_mode {
                    let stride_a_u = usize::try_from(p.stride_a).map_err(|_| {
                        FireError::InvalidArgument("cuBLAS stride_a overflows usize".into())
                    })?;
                    let stride_b_u = usize::try_from(p.stride_b).map_err(|_| {
                        FireError::InvalidArgument("cuBLAS stride_b overflows usize".into())
                    })?;
                    let stride_c_u = usize::try_from(p.stride_c).map_err(|_| {
                        FireError::InvalidArgument("cuBLAS stride_c overflows usize".into())
                    })?;
                    for bi in 1..p.batch_count {
                        let a_bi = checked_device_ptr_at(
                            a.device_ptr(),
                            p.a_offset + bi * stride_a_u,
                            elem_bytes,
                            "A",
                        )?;
                        let b_bi = checked_device_ptr_at(
                            b.device_ptr(),
                            p.b_offset + bi * stride_b_u,
                            elem_bytes,
                            "B",
                        )?;
                        let c_bi = checked_device_ptr_at(
                            c.device_ptr(),
                            p.c_offset + bi * stride_c_u,
                            c_elem_bytes,
                            "C",
                        )?;
                        // SAFETY: Valid cuBLAS handle and validated per-batch device addresses.
                        let status = unsafe {
                            gemm_ex(
                                state.handle,
                                op_first,
                                op_second,
                                m_col,
                                n_col,
                                k_col,
                                alpha_ptr,
                                b_bi as *const c_void,
                                cuda_dtype,
                                ld_first,
                                a_bi as *const c_void,
                                cuda_dtype,
                                ld_second,
                                beta_ptr,
                                c_bi as *mut c_void,
                                c_cuda_dtype,
                                ldc_col,
                                compute_type,
                                algo,
                            )
                        };
                        cublas_check(status, "cublasGemmEx")?;
                    }
                    succeeded = true;
                }
            }

            if !succeeded {
                need_f32_fallback = Some(last_status);
            }
        }

        if let Some(last_status) = need_f32_fallback {
            // Release cuBLAS and stream locks BEFORE launching on-device cast + F32 GEMM fallback.
            drop(state);
            drop(stream_guard);
            if self.nvrtc.is_some() {
                // Only latch on missing GemmEx or arch/dtype rejection (`ARCH_MISMATCH=8`,
                // `NOT_SUPPORTED=15`) so transient errors on `sm_80+` never disable native BF16.
                if p.dtype == DType::BF16
                    && c_dtype == DType::BF16
                    && matches!(last_status, None | Some(8) | Some(15))
                {
                    self.bf16_gemm_ex_unsupported
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                }
                return self.cublas_gemm_f16_bf16_device_fallback(
                    a, b, c, p, c_dtype, a_span, b_span, c_span,
                );
            }
            if let Some(st) = last_status {
                return cublas_check(st, "cublasGemmEx");
            }
            return Err(FireError::BackendUnavailable(
                "cuBLAS GemmEx symbol is not available and NVRTC is unavailable for on-device F32 fallback"
                    .into(),
            ));
        }

        if is_capturing {
            Ok(())
        } else if syms.cublas_set_stream.is_some() {
            if cur.is_default() {
                // Default-stream cuBLAS shares `*stream_guard` in strict FIFO order with kernels.
                Ok(())
            } else {
                // SAFETY: Non-default user stream synchronizes before releasing locks.
                let post_sync =
                    unsafe { (self.handle.driver.symbols.cu_stream_synchronize)(launch_stream) };
                cu_check(post_sync, "cuStreamSynchronize")
            }
        } else {
            // SAFETY: cuBLAS executed on stream 0; synchronize context before releasing locks.
            let post_sync = unsafe { (self.handle.driver.symbols.cu_ctx_synchronize)() };
            cu_check(post_sync, "cuCtxSynchronize")
        }
    }

    /// Computes row-major `C [m, n] = alpha * (A [m, k] @ B [k, n]) + beta * C` via `cublasSgemm_v2`.
    #[allow(clippy::too_many_arguments)]
    pub fn cublas_sgemm_row_major(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        c: &mut CudaBuffer,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> FireResult<()> {
        self.cublas_gemm_row_major(
            a,
            b,
            c,
            CublasGemmParams {
                batch_count: 1,
                m,
                n,
                k,
                a_offset: 0,
                b_offset: 0,
                c_offset: 0,
                trans_a: false,
                trans_b: false,
                lda: k,
                ldb: n,
                ldc: n,
                stride_a: 0,
                stride_b: 0,
                stride_c: 0,
                alpha,
                beta,
                dtype: DType::F32,
            },
        )
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        {
            let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
            let _ = self.handle.bind_context();
            if !stream_guard.is_null() {
                // SAFETY: Context is bound; drain all pending work before unloading modules / cuBLAS.
                unsafe {
                    let _ = (self.handle.driver.symbols.cu_stream_synchronize)(*stream_guard);
                    let _ = (self.handle.driver.symbols.cu_ctx_synchronize)();
                }
            }
            let mut mods = self.modules.lock().unwrap_or_else(|e| e.into_inner());
            for (_, loaded) in std::mem::take(&mut *mods) {
                if !loaded.module.is_null() {
                    // SAFETY: `loaded.module` belongs to this context and stream work has completed.
                    unsafe {
                        let _ = (self.handle.driver.symbols.cu_module_unload)(loaded.module);
                    }
                }
            }
            // Drop cuBLAS handle while CUDA context is bound and stream is synchronized.
            let _ = self.cublas.take();
        }
        // Release idle pooled VRAM slabs while `self.handle` keeps context & stream alive.
        // Live `CudaBuffer`s still hold `Arc<CudaSlabPool>` -> `Arc<CudaRuntimeHandle>`, so
        // `cuStreamDestroy_v2` / `cuCtxDestroy_v2` defer until the very last buffer drops.
        self.pool.empty_cache();
    }
}

impl fmt::Debug for CudaContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaContext")
            .field("ordinal", &self.ordinal)
            .field("device_name", &self.device_name)
            .field("driver_version", &self.driver_version)
            .field("total_mem_bytes", &self.total_mem_bytes)
            .field("has_nvrtc", &self.nvrtc.is_some())
            .field("has_cublas", &self.cublas.is_some())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::driver::CuResult;
    use crate::cuda::pool::mock_vram::{mock_driver, mock_runtime_symbols};
    use std::sync::atomic::{AtomicUsize, Ordering};

    unsafe extern "system" fn mock_cu_init_ok(_flags: c_uint) -> CuResult {
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_init_fail(_flags: c_uint) -> CuResult {
        100
    }

    unsafe extern "system" fn mock_cu_driver_ver_ok(ver: *mut c_int) -> CuResult {
        if ver.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null; test caller passes a valid mutable `c_int` pointer.
        unsafe { *ver = 12040 };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_driver_ver_zero(ver: *mut c_int) -> CuResult {
        if ver.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null; test caller passes a valid mutable `c_int` pointer.
        unsafe { *ver = 0 };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_driver_ver_fail(_ver: *mut c_int) -> CuResult {
        3
    }

    unsafe extern "system" fn mock_cu_count_two(count: *mut c_int) -> CuResult {
        if count.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null; test caller passes a valid mutable `c_int` pointer.
        unsafe { *count = 2 };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_count_negative(count: *mut c_int) -> CuResult {
        if count.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null; test caller passes a valid mutable `c_int` pointer.
        unsafe { *count = -5 };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_count_fail(_count: *mut c_int) -> CuResult {
        100
    }

    unsafe extern "system" fn mock_cu_device_get_ok(
        dev: *mut CuDevice,
        ordinal: c_int,
    ) -> CuResult {
        if dev.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null; test caller passes a valid mutable `CuDevice` pointer.
        unsafe { *dev = ordinal + 10 };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_device_get_skip_zero(
        dev: *mut CuDevice,
        ordinal: c_int,
    ) -> CuResult {
        if dev.is_null() || ordinal == 0 {
            return 101;
        }
        // SAFETY: Checked non-null; test caller passes a valid mutable `CuDevice` pointer.
        unsafe { *dev = ordinal + 10 };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_device_name_ok(
        name: *mut c_char,
        len: c_int,
        dev: CuDevice,
    ) -> CuResult {
        if name.is_null() || len <= 0 {
            return 1;
        }
        let label: &[u8] = if dev == 10 {
            b"Mock RTX 4090\0"
        } else {
            b"Mock H100\0"
        };
        let copy_len = label.len().min(len as usize);
        // SAFETY: `name` is non-null with at least `len` writable bytes; `copy_len <= len`.
        unsafe {
            std::ptr::copy_nonoverlapping(label.as_ptr(), name.cast::<u8>(), copy_len);
        }
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_device_name_fail(
        _name: *mut c_char,
        _len: c_int,
        _dev: CuDevice,
    ) -> CuResult {
        101
    }

    unsafe extern "system" fn mock_cu_total_mem_v2_ok(
        bytes: *mut usize,
        dev: CuDevice,
    ) -> CuResult {
        if bytes.is_null() {
            return 1;
        }
        let mem = if dev == 10 {
            512 * 1024 * 1024
        } else {
            1024 * 1024 * 1024
        };
        // SAFETY: Checked non-null; test caller passes a valid mutable `usize` pointer.
        unsafe { *bytes = mem };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_total_mem_v1_ok(
        bytes: *mut c_uint,
        _dev: CuDevice,
    ) -> CuResult {
        if bytes.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null; test caller passes a valid mutable `c_uint` pointer.
        unsafe { *bytes = 256 * 1024 * 1024 };
        CUDA_SUCCESS
    }

    #[test]
    fn live_host_cuda_probe_is_safe_and_consistent() {
        let count = cuda_device_count();
        let avail = cuda_is_available();
        let version = cuda_driver_version();

        // Cached OnceLock results must be idempotent across repeated calls.
        assert_eq!(avail, count > 0);
        assert_eq!(cuda_device_count(), count);
        assert_eq!(cuda_is_available(), avail);
        assert_eq!(cuda_driver_version(), version);

        for ordinal in 0..count {
            let info = cuda_device_info(ordinal).expect("discovered device must return Some");
            assert_eq!(info.ordinal, ordinal);
            assert!(!info.name.is_empty());
            assert_eq!(cuda_device_name(ordinal), info.name);
        }

        // Out-of-range ordinals must gracefully report unavailable without panicking.
        let oob = count.saturating_add(999);
        assert_eq!(cuda_device_info(oob), None);
        assert_eq!(cuda_device_name(oob), format!("cuda:{oob} (unavailable)"));
        assert_eq!(cuda_device_info(usize::MAX), None);
        assert_eq!(
            cuda_device_name(usize::MAX),
            format!("cuda:{} (unavailable)", usize::MAX)
        );

        if !avail {
            assert_eq!(count, 0);
            assert_eq!(cuda_device_info(0), None);
            assert_eq!(cuda_device_name(0), "cuda:0 (unavailable)");
            assert!(matches!(
                CudaContext::try_new(0),
                Err(FireError::BackendUnavailable(_))
            ));
        }
    }

    #[test]
    fn missing_driver_library_returns_unavailable() {
        let d = probe_cuda_from_candidates(&[
            "__fire_nonexistent_cuda_driver_0__.dll",
            "__fire_nonexistent_cuda_driver_1__.so.1",
        ]);
        assert!(!d.is_available());
        assert_eq!(d.device_count(), 0);
        assert_eq!(d.driver_version(), None);
        assert_eq!(d.device_info(0), None);
        assert_eq!(d.device_name(0), "cuda:0 (unavailable)");
        assert_eq!(d.device_name(7), "cuda:7 (unavailable)");
    }

    #[test]
    fn nonzero_curesult_and_negative_count_handled_safely() {
        let init_fail = CudaDriverSymbols {
            cu_init: mock_cu_init_fail,
            cu_driver_get_version: Some(mock_cu_driver_ver_ok),
            cu_device_get_count: mock_cu_count_two,
            cu_device_get: mock_cu_device_get_ok,
            cu_device_get_name: mock_cu_device_name_ok,
            cu_device_total_mem: Some(TotalMemFn::V2(mock_cu_total_mem_v2_ok)),
        };
        // SAFETY: All pointers in `init_fail` are valid local mock functions matching CUDA ABI.
        let d_init_fail = unsafe { probe_cuda_with_symbols(&init_fail) };
        assert!(!d_init_fail.is_available());
        assert_eq!(d_init_fail.device_count(), 0);
        assert_eq!(d_init_fail.driver_version(), None);

        let count_fail = CudaDriverSymbols {
            cu_init: mock_cu_init_ok,
            cu_driver_get_version: Some(mock_cu_driver_ver_fail),
            cu_device_get_count: mock_cu_count_fail,
            cu_device_get: mock_cu_device_get_ok,
            cu_device_get_name: mock_cu_device_name_ok,
            cu_device_total_mem: None,
        };
        // SAFETY: All pointers in `count_fail` are valid local mock functions matching CUDA ABI.
        let d_count_fail = unsafe { probe_cuda_with_symbols(&count_fail) };
        assert!(!d_count_fail.is_available());
        assert_eq!(d_count_fail.device_count(), 0);
        assert_eq!(d_count_fail.driver_version(), None);

        let neg_count = CudaDriverSymbols {
            cu_init: mock_cu_init_ok,
            cu_driver_get_version: Some(mock_cu_driver_ver_zero),
            cu_device_get_count: mock_cu_count_negative,
            cu_device_get: mock_cu_device_get_ok,
            cu_device_get_name: mock_cu_device_name_ok,
            cu_device_total_mem: None,
        };
        // SAFETY: All pointers in `neg_count` are valid local mock functions matching CUDA ABI.
        let d_neg = unsafe { probe_cuda_with_symbols(&neg_count) };
        assert!(!d_neg.is_available());
        assert_eq!(d_neg.device_count(), 0);
        assert_eq!(d_neg.driver_version(), None);
    }

    #[test]
    fn v2_and_v1_total_mem_and_partial_device_failures() {
        let v2_syms = CudaDriverSymbols {
            cu_init: mock_cu_init_ok,
            cu_driver_get_version: Some(mock_cu_driver_ver_ok),
            cu_device_get_count: mock_cu_count_two,
            cu_device_get: mock_cu_device_get_ok,
            cu_device_get_name: mock_cu_device_name_ok,
            cu_device_total_mem: Some(TotalMemFn::V2(mock_cu_total_mem_v2_ok)),
        };
        // SAFETY: All pointers in `v2_syms` are valid local mock functions matching CUDA ABI.
        let d_v2 = unsafe { probe_cuda_with_symbols(&v2_syms) };
        assert!(d_v2.is_available());
        assert_eq!(d_v2.device_count(), 2);
        assert_eq!(d_v2.driver_version(), Some(12040));
        assert_eq!(
            d_v2.device_info(0),
            Some(CudaDeviceInfo {
                ordinal: 0,
                name: String::from("Mock RTX 4090"),
                total_mem_bytes: 512 * 1024 * 1024,
            })
        );
        assert_eq!(
            d_v2.device_info(1),
            Some(CudaDeviceInfo {
                ordinal: 1,
                name: String::from("Mock H100"),
                total_mem_bytes: 1024 * 1024 * 1024,
            })
        );
        assert_eq!(d_v2.device_name(0), "Mock RTX 4090");
        assert_eq!(d_v2.device_name(2), "cuda:2 (unavailable)");

        let v1_partial = CudaDriverSymbols {
            cu_init: mock_cu_init_ok,
            cu_driver_get_version: None,
            cu_device_get_count: mock_cu_count_two,
            cu_device_get: mock_cu_device_get_skip_zero,
            cu_device_get_name: mock_cu_device_name_fail,
            cu_device_total_mem: Some(TotalMemFn::V1(mock_cu_total_mem_v1_ok)),
        };
        // SAFETY: All pointers in `v1_partial` are valid local mock functions matching CUDA ABI.
        let d_v1 = unsafe { probe_cuda_with_symbols(&v1_partial) };
        assert!(d_v1.is_available());
        assert_eq!(d_v1.device_count(), 1);
        assert_eq!(d_v1.driver_version(), None);
        assert_eq!(d_v1.device_info(0), None);
        assert_eq!(d_v1.device_name(0), "cuda:0 (unavailable)");
        assert_eq!(
            d_v1.device_info(1),
            Some(CudaDeviceInfo {
                ordinal: 1,
                name: String::from("cuda:1"),
                total_mem_bytes: 256 * 1024 * 1024,
            })
        );
        assert_eq!(d_v1.device_name(1), "cuda:1");
    }

    #[test]
    fn decode_c_device_name_edge_cases() {
        assert_eq!(
            decode_c_device_name(b"NVIDIA RTX 4090\0trailing"),
            Some(String::from("NVIDIA RTX 4090"))
        );
        assert_eq!(
            decode_c_device_name(b"  Tesla T4  \0"),
            Some(String::from("Tesla T4"))
        );
        assert_eq!(decode_c_device_name(b"\0\0\0"), None);
        assert_eq!(decode_c_device_name(b"   \0"), None);
        assert_eq!(
            decode_c_device_name(b"NoNullTerminator"),
            Some(String::from("NoNullTerminator"))
        );
        let invalid_utf8 = [0xFFu8, b'G', b'P', b'U', 0];
        let decoded = decode_c_device_name(&invalid_utf8).expect("lossy UTF-8 should decode");
        assert!(decoded.ends_with("GPU"));
    }

    unsafe extern "C" fn ctx_mock_nvrtc_create(
        prog: *mut nvrtc::NvrtcProgram,
        _src: *const c_char,
        _name: *const c_char,
        _nh: c_int,
        _h: *const *const c_char,
        _inc: *const *const c_char,
    ) -> nvrtc::NvrtcResult {
        // SAFETY: Caller passes valid output pointer.
        unsafe { *prog = 0x42usize as nvrtc::NvrtcProgram };
        nvrtc::NVRTC_SUCCESS
    }

    unsafe extern "C" fn ctx_mock_nvrtc_compile(
        _prog: nvrtc::NvrtcProgram,
        _n: c_int,
        _opts: *const *const c_char,
    ) -> nvrtc::NvrtcResult {
        nvrtc::NVRTC_SUCCESS
    }

    unsafe extern "C" fn ctx_mock_nvrtc_ptx_size(
        _prog: nvrtc::NvrtcProgram,
        sz: *mut usize,
    ) -> nvrtc::NvrtcResult {
        // SAFETY: Caller passes valid output pointer.
        unsafe { *sz = 12 };
        nvrtc::NVRTC_SUCCESS
    }

    unsafe extern "C" fn ctx_mock_nvrtc_ptx(
        _prog: nvrtc::NvrtcProgram,
        buf: *mut c_char,
    ) -> nvrtc::NvrtcResult {
        let ptx = b".version 8\n\0";
        // SAFETY: Caller allocated 12 bytes matching `ctx_mock_nvrtc_ptx_size`.
        unsafe {
            ptr::copy_nonoverlapping(ptx.as_ptr(), buf.cast::<u8>(), ptx.len());
        }
        nvrtc::NVRTC_SUCCESS
    }

    unsafe extern "C" fn ctx_mock_nvrtc_log_size(
        _prog: nvrtc::NvrtcProgram,
        sz: *mut usize,
    ) -> nvrtc::NvrtcResult {
        // SAFETY: Caller passes valid output pointer.
        unsafe { *sz = 0 };
        nvrtc::NVRTC_SUCCESS
    }

    unsafe extern "C" fn ctx_mock_nvrtc_log(
        _prog: nvrtc::NvrtcProgram,
        _buf: *mut c_char,
    ) -> nvrtc::NvrtcResult {
        nvrtc::NVRTC_SUCCESS
    }

    unsafe extern "C" fn ctx_mock_nvrtc_destroy(
        prog: *mut nvrtc::NvrtcProgram,
    ) -> nvrtc::NvrtcResult {
        // SAFETY: Caller passes valid pointer.
        unsafe { *prog = ptr::null_mut() };
        nvrtc::NVRTC_SUCCESS
    }

    fn make_mock_nvrtc() -> NvrtcCompiler {
        NvrtcCompiler::from_symbols(NvrtcSymbols {
            nvrtc_create_program: ctx_mock_nvrtc_create,
            nvrtc_compile_program: ctx_mock_nvrtc_compile,
            nvrtc_get_ptx_size: ctx_mock_nvrtc_ptx_size,
            nvrtc_get_ptx: ctx_mock_nvrtc_ptx,
            nvrtc_get_program_log_size: ctx_mock_nvrtc_log_size,
            nvrtc_get_program_log: ctx_mock_nvrtc_log,
            nvrtc_destroy_program: ctx_mock_nvrtc_destroy,
        })
    }

    #[test]
    fn mock_cuda_context_full_lifecycle_compile_launch_sync_and_drop() {
        static LOCAL_LAUNCHES: AtomicUsize = AtomicUsize::new(0);
        static LOCAL_SYNCS: AtomicUsize = AtomicUsize::new(0);
        static LOCAL_UNLOADS: AtomicUsize = AtomicUsize::new(0);
        static LOCAL_DESTROYS: AtomicUsize = AtomicUsize::new(0);
        static LOCAL_STREAM_FLAGS: AtomicUsize = AtomicUsize::new(999);

        unsafe extern "system" fn count_launch(
            f: CuFunction,
            gx: c_uint,
            gy: c_uint,
            gz: c_uint,
            bx: c_uint,
            by: c_uint,
            bz: c_uint,
            sm: c_uint,
            st: CuStream,
            p: *mut *mut c_void,
            e: *mut *mut c_void,
        ) -> CuResult {
            LOCAL_LAUNCHES.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe {
                (mock_runtime_symbols().cu_launch_kernel)(f, gx, gy, gz, bx, by, bz, sm, st, p, e)
            }
        }

        unsafe extern "system" fn count_sync(st: CuStream) -> CuResult {
            LOCAL_SYNCS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_runtime_symbols().cu_stream_synchronize)(st) }
        }

        unsafe extern "system" fn count_unload(m: CuModule) -> CuResult {
            LOCAL_UNLOADS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_runtime_symbols().cu_module_unload)(m) }
        }

        unsafe extern "system" fn count_destroy(c: CuContext) -> CuResult {
            LOCAL_DESTROYS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_runtime_symbols().cu_ctx_destroy)(c) }
        }

        unsafe extern "system" fn capture_stream_create(
            ph: *mut CuStream,
            flags: c_uint,
        ) -> CuResult {
            LOCAL_STREAM_FLAGS.store(flags as usize, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_runtime_symbols().cu_stream_create)(ph, flags) }
        }

        let mut syms = mock_runtime_symbols();
        syms.cu_launch_kernel = count_launch;
        syms.cu_stream_synchronize = count_sync;
        syms.cu_module_unload = count_unload;
        syms.cu_ctx_destroy = count_destroy;
        syms.cu_stream_create = capture_stream_create;
        let drv = Arc::new(LoadedCudaDriver::from_symbols(syms));

        // Out-of-range ordinal returns BackendUnavailable cleanly.
        assert!(matches!(
            CudaContext::from_parts(5, Arc::clone(&drv), None, None, None),
            Err(FireError::BackendUnavailable(_))
        ));

        let cache_dir =
            std::env::temp_dir().join(format!("fire_cuda_ctx_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache_dir);

        {
            let ctx = CudaContext::from_parts(
                0,
                drv,
                Some(make_mock_nvrtc()),
                None,
                Some(cache_dir.clone()),
            )
            .expect("mock CudaContext must initialize");
            assert_eq!(
                LOCAL_STREAM_FLAGS.load(Ordering::Relaxed),
                CU_STREAM_DEFAULT as usize,
                "CudaContext stream must use CU_STREAM_DEFAULT (0) to avoid stream-0 races"
            );
            assert_eq!(ctx.ordinal(), 0);
            assert_eq!(ctx.device_name(), "Mock CUDA RTX 5090");
            assert_eq!(ctx.driver_version(), Some(12060));
            assert_eq!(ctx.total_mem_bytes(), 24 * 1024 * 1024 * 1024);
            assert!(ctx.has_nvrtc());
            assert!(!ctx.has_cublas());

            // Allocate and round-trip bytes through the context's slab pool.
            let buf = ctx.alloc_from_bytes(&[10, 20, 30, 40]).expect("alloc");
            assert_eq!(buf.read_to_host_bytes().expect("d2h"), vec![10, 20, 30, 40]);

            // Compile + load + launch + sync in a single lock-ordered call, then hit cache.
            let mut dptr = buf.device_ptr();
            let mut params: [*mut c_void; 1] = [(&mut dptr as *mut u64).cast()];
            // SAFETY: Mock kernel and valid stack argument pointer.
            let tier1 = unsafe {
                ctx.launch_cached_kernel(
                    "fire_cuda_unary",
                    kernels::CUDA_UNARY_SRC,
                    &[],
                    [1, 1, 1],
                    [64, 1, 1],
                    0,
                    &mut params,
                )
                .expect("launch_cached_kernel cold")
            };
            assert_eq!(tier1, PtxCacheHit::Compiled);

            // SAFETY: Mock kernel and valid stack argument pointer.
            let tier2 = unsafe {
                ctx.launch_cached_kernel(
                    "fire_cuda_unary",
                    kernels::CUDA_UNARY_SRC,
                    &[],
                    [1, 1, 1],
                    [64, 1, 1],
                    0,
                    &mut params,
                )
                .expect("launch_cached_kernel cached")
            };
            assert_eq!(tier2, PtxCacheHit::Memory);

            let syncs_before_explicit = LOCAL_SYNCS.load(Ordering::Relaxed);
            ctx.synchronize().expect("synchronize");
            assert_eq!(LOCAL_LAUNCHES.load(Ordering::Relaxed), 2);
            assert!(LOCAL_SYNCS.load(Ordering::Relaxed) > syncs_before_explicit);
        }

        // Dropping CudaContext unloads loaded modules and destroys CUDA context cleanly.
        assert_eq!(LOCAL_UNLOADS.load(Ordering::Relaxed), 1);
        assert_eq!(LOCAL_DESTROYS.load(Ordering::Relaxed), 1);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn cuda_buffer_keeps_context_alive_until_last_buffer_drops() {
        static LIVE_CTX_DESTROYS: AtomicUsize = AtomicUsize::new(0);
        static LIVE_STREAM_DESTROYS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "system" fn track_ctx_destroy(c: CuContext) -> CuResult {
            LIVE_CTX_DESTROYS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_runtime_symbols().cu_ctx_destroy)(c) }
        }

        unsafe extern "system" fn track_stream_destroy(s: CuStream) -> CuResult {
            LIVE_STREAM_DESTROYS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_runtime_symbols().cu_stream_destroy)(s) }
        }

        let mut syms = mock_runtime_symbols();
        syms.cu_ctx_destroy = track_ctx_destroy;
        syms.cu_stream_destroy = track_stream_destroy;
        let drv = Arc::new(LoadedCudaDriver::from_symbols(syms));

        let ctx = CudaContext::from_parts(0, drv, None, None, None).expect("init ctx");
        let buf1 = ctx.alloc_from_bytes(&[1, 2, 3, 4]).expect("buf1");
        let buf2 = ctx.alloc_from_bytes(&[5, 6, 7, 8]).expect("buf2");

        // Dropping CudaContext while buffers remain alive must NOT destroy context or stream!
        drop(ctx);
        assert_eq!(
            LIVE_CTX_DESTROYS.load(Ordering::Relaxed),
            0,
            "cuCtxDestroy_v2 must NOT run while CudaBuffer handles are still alive"
        );
        assert_eq!(
            LIVE_STREAM_DESTROYS.load(Ordering::Relaxed),
            0,
            "cuStreamDestroy_v2 must NOT run while CudaBuffer handles are still alive"
        );

        // Surviving buffers remain fully usable after CudaContext drop.
        assert_eq!(
            buf1.read_to_host_bytes().expect("d2h buf1"),
            vec![1, 2, 3, 4]
        );
        assert_eq!(
            buf2.read_to_host_bytes().expect("d2h buf2"),
            vec![5, 6, 7, 8]
        );

        drop(buf1);
        assert_eq!(
            LIVE_CTX_DESTROYS.load(Ordering::Relaxed),
            0,
            "cuCtxDestroy_v2 must still wait for the last CudaBuffer"
        );

        // Dropping the final CudaBuffer tears down pool -> stream -> context.
        drop(buf2);
        assert_eq!(LIVE_STREAM_DESTROYS.load(Ordering::Relaxed), 1);
        assert_eq!(LIVE_CTX_DESTROYS.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn cuda_module_cache_key_prevents_same_name_different_source_collision() {
        static MOD_LOADS: AtomicUsize = AtomicUsize::new(0);
        static MOD_UNLOADS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "system" fn track_load(m: *mut CuModule, img: *const c_void) -> CuResult {
            MOD_LOADS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_runtime_symbols().cu_module_load_data)(m, img) }
        }

        unsafe extern "system" fn track_unload(m: CuModule) -> CuResult {
            MOD_UNLOADS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_runtime_symbols().cu_module_unload)(m) }
        }

        let mut syms = mock_runtime_symbols();
        syms.cu_module_load_data = track_load;
        syms.cu_module_unload = track_unload;
        let drv = Arc::new(LoadedCudaDriver::from_symbols(syms));

        let cache_dir = std::env::temp_dir().join(format!(
            "fire_cuda_mod_collision_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cache_dir);

        {
            let ctx = CudaContext::from_parts(
                0,
                drv,
                Some(make_mock_nvrtc()),
                None,
                Some(cache_dir.clone()),
            )
            .expect("init ctx");

            let src_a = r#"extern "C" __global__ void same_sym(float* x) { x[0] = 1.0f; }"#;
            let src_b = r#"extern "C" __global__ void same_sym(float* x) { x[0] = 2.0f; }"#;

            // SAFETY: Mock driver with empty kernel args.
            let t1 = unsafe {
                ctx.launch_cached_kernel("same_sym", src_a, &[], [1, 1, 1], [1, 1, 1], 0, &mut [])
                    .expect("launch src_a")
            };
            assert_eq!(t1, PtxCacheHit::Compiled);
            assert_eq!(MOD_LOADS.load(Ordering::Relaxed), 1);

            // Different source under the exact same kernel_name must NOT collide!
            // SAFETY: Mock driver with empty kernel args.
            let t2 = unsafe {
                ctx.launch_cached_kernel("same_sym", src_b, &[], [1, 1, 1], [1, 1, 1], 0, &mut [])
                    .expect("launch src_b")
            };
            assert_eq!(t2, PtxCacheHit::Compiled);
            assert_eq!(
                MOD_LOADS.load(Ordering::Relaxed),
                2,
                "distinct sources with the same symbol name must load two distinct CUmodules"
            );

            // Re-launching src_a hits the module cache without reloading.
            // SAFETY: Mock driver with empty kernel args.
            let t3 = unsafe {
                ctx.launch_cached_kernel("same_sym", src_a, &[], [1, 1, 1], [1, 1, 1], 0, &mut [])
                    .expect("launch src_a cached")
            };
            assert_eq!(t3, PtxCacheHit::Memory);
            assert_eq!(MOD_LOADS.load(Ordering::Relaxed), 2);
        }

        assert_eq!(MOD_UNLOADS.load(Ordering::Relaxed), 2);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn cublas_sgemm_and_copy_validate_pools_sizes_and_zero_dims() {
        static SGEMM_CALLS: AtomicUsize = AtomicUsize::new(0);
        static SET_STREAM_CALLS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "system" fn mock_create(
            h: *mut CublasHandle,
        ) -> crate::cuda::driver::CublasStatus {
            // SAFETY: Valid output pointer.
            unsafe { *h = 0x9999usize as CublasHandle };
            crate::cuda::driver::CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn mock_destroy(
            _h: CublasHandle,
        ) -> crate::cuda::driver::CublasStatus {
            crate::cuda::driver::CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn mock_set_stream(
            h: CublasHandle,
            st: CuStream,
        ) -> crate::cuda::driver::CublasStatus {
            if h.is_null() || st.is_null() {
                return 1;
            }
            SET_STREAM_CALLS.fetch_add(1, Ordering::Relaxed);
            crate::cuda::driver::CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn mock_sgemm(
            h: CublasHandle,
            _ta: crate::cuda::driver::CublasOperation,
            _tb: crate::cuda::driver::CublasOperation,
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
        ) -> crate::cuda::driver::CublasStatus {
            if h.is_null()
                || alpha.is_null()
                || beta.is_null()
                || a.is_null()
                || b.is_null()
                || c.is_null()
                || m <= 0
                || n <= 0
                || k <= 0
                || lda <= 0
                || ldb <= 0
                || ldc <= 0
            {
                return 7;
            }
            SGEMM_CALLS.fetch_add(1, Ordering::Relaxed);
            crate::cuda::driver::CUBLAS_STATUS_SUCCESS
        }

        let drv = mock_driver();
        let cublas_with_stream = LoadedCublas::from_symbols(CublasSymbols {
            cublas_create: mock_create,
            cublas_destroy: mock_destroy,
            cublas_set_stream: Some(mock_set_stream),
            cublas_sgemm: mock_sgemm,
            cublas_sgemm_strided_batched: None,
            cublas_gemm_ex: None,
            cublas_gemm_strided_batched_ex: None,
        });
        let cublas_no_stream = LoadedCublas::from_symbols(CublasSymbols {
            cublas_create: mock_create,
            cublas_destroy: mock_destroy,
            cublas_set_stream: None,
            cublas_sgemm: mock_sgemm,
            cublas_sgemm_strided_batched: None,
            cublas_gemm_ex: None,
            cublas_gemm_strided_batched_ex: None,
        });

        let ctx_a =
            CudaContext::from_parts(0, Arc::clone(&drv), None, Some(cublas_with_stream), None)
                .expect("ctx_a");
        let ctx_b =
            CudaContext::from_parts(0, drv, None, Some(cublas_no_stream), None).expect("ctx_b");

        let a = ctx_a.alloc_zeroed(2 * 3 * 4).expect("a");
        let b = ctx_a.alloc_zeroed(3 * 4 * 4).expect("b");
        let mut c = ctx_a.alloc_zeroed(2 * 4 * 4).expect("c");

        // Distinct contexts on the SAME ordinal 0 must fail copy_from_device!
        let mut other_c = ctx_b.alloc_zeroed(2 * 4 * 4).expect("other_c");
        assert!(matches!(
            other_c.copy_from_device(&c),
            Err(FireError::DeviceMismatch(_))
        ));

        // Mismatched pool in cublas_sgemm_row_major must return DeviceMismatch.
        assert!(matches!(
            ctx_a.cublas_sgemm_row_major(&a, &b, &mut other_c, 2, 4, 3, 1.0, 0.0),
            Err(FireError::DeviceMismatch(_))
        ));

        // Undersized buffers must return ShapeMismatch (never UB in cuBLAS).
        let tiny = ctx_a.alloc_zeroed(4).expect("tiny");
        assert!(matches!(
            ctx_a.cublas_sgemm_row_major(&tiny, &b, &mut c, 2, 4, 3, 1.0, 0.0),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            ctx_a.cublas_sgemm_row_major(&a, &tiny, &mut c, 2, 4, 3, 1.0, 0.0),
            Err(FireError::ShapeMismatch(_))
        ));
        let mut tiny_c = ctx_a.alloc_zeroed(4).expect("tiny_c");
        assert!(matches!(
            ctx_a.cublas_sgemm_row_major(&a, &b, &mut tiny_c, 2, 4, 3, 1.0, 0.0),
            Err(FireError::ShapeMismatch(_))
        ));

        // Overflowing byte size must return InvalidArgument.
        assert!(matches!(
            ctx_a.cublas_sgemm_row_major(&a, &b, &mut c, usize::MAX, 2, 1, 1.0, 0.0),
            Err(FireError::InvalidArgument(_))
        ));

        // m == 0 or n == 0 returns Ok(()) cleanly without calling cuBLAS.
        let empty = ctx_a.alloc_zeroed(0).expect("empty");
        let mut empty_c = ctx_a.alloc_zeroed(0).expect("empty_c");
        ctx_a
            .cublas_sgemm_row_major(&empty, &b, &mut empty_c, 0, 4, 3, 1.0, 0.0)
            .expect("m == 0");
        ctx_a
            .cublas_sgemm_row_major(&a, &empty, &mut empty_c, 2, 0, 3, 1.0, 0.0)
            .expect("n == 0");
        assert_eq!(SGEMM_CALLS.load(Ordering::Relaxed), 0);

        // k == 0 handles beta == 0 (zero), beta == 1 (preserve), and beta == 2.5 (scale) safely.
        let init_vals = [1.0f32, -2.0, 3.0, 4.0];
        let mut init_bytes = Vec::with_capacity(16);
        for v in init_vals {
            init_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut c_k0 = ctx_a.alloc_from_bytes(&init_bytes).expect("c_k0");
        ctx_a
            .cublas_sgemm_row_major(&empty, &empty, &mut c_k0, 2, 2, 0, 1.0, 2.5)
            .expect("k == 0 beta=2.5");
        let raw_scaled = c_k0.read_to_host_bytes().expect("d2h");
        let scaled: Vec<f32> = raw_scaled
            .as_chunks::<4>()
            .0
            .iter()
            .map(|ch| f32::from_le_bytes(*ch))
            .collect();
        assert_eq!(scaled, vec![2.5, -5.0, 7.5, 10.0]);
        ctx_a
            .cublas_sgemm_row_major(&empty, &empty, &mut c_k0, 2, 2, 0, 1.0, 0.0)
            .expect("k == 0 beta=0");
        assert!(c_k0
            .read_to_host_bytes()
            .expect("d2h zero")
            .iter()
            .all(|&byte| byte == 0));
        assert_eq!(SGEMM_CALLS.load(Ordering::Relaxed), 0);

        // Valid GEMM with cublasSetStream_v2 binds stream and executes cuBLAS.
        ctx_a
            .cublas_sgemm_row_major(&a, &b, &mut c, 2, 4, 3, 1.0, 0.0)
            .expect("valid sgemm with set_stream");
        assert_eq!(SET_STREAM_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(SGEMM_CALLS.load(Ordering::Relaxed), 1);

        // Valid GEMM without cublasSetStream_v2 syncs stream/context and executes cuBLAS.
        let a2 = ctx_b.alloc_zeroed(2 * 3 * 4).expect("a2");
        let b2 = ctx_b.alloc_zeroed(3 * 4 * 4).expect("b2");
        let mut c2 = ctx_b.alloc_zeroed(2 * 4 * 4).expect("c2");
        ctx_b
            .cublas_sgemm_row_major(&a2, &b2, &mut c2, 2, 4, 3, 1.0, 0.0)
            .expect("valid sgemm without set_stream");
        assert_eq!(SGEMM_CALLS.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn corrupt_disk_ptx_automatically_recompiles_and_succeeds() {
        static NVRTC_COMPILES: AtomicUsize = AtomicUsize::new(0);
        static MOD_LOAD_ATTEMPTS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn track_nvrtc_compile(
            _prog: nvrtc::NvrtcProgram,
            _n: c_int,
            _opts: *const *const c_char,
        ) -> nvrtc::NvrtcResult {
            NVRTC_COMPILES.fetch_add(1, Ordering::Relaxed);
            nvrtc::NVRTC_SUCCESS
        }

        unsafe extern "system" fn reject_corrupt_ptx_load(
            module: *mut CuModule,
            image: *const c_void,
        ) -> CuResult {
            MOD_LOAD_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
            if module.is_null() || image.is_null() {
                return 1;
            }
            // Reject any image starting with "CORRUPT", accept valid ".version" PTX.
            // SAFETY: Caller passes a NUL-terminated PTX byte buffer.
            let cstr = unsafe { std::ffi::CStr::from_ptr(image.cast::<c_char>()) };
            if cstr.to_bytes().starts_with(b"CORRUPT") {
                return 209; // CUDA_ERROR_NO_BINARY_FOR_GPU / invalid PTX
            }
            // SAFETY: Forwarding valid PTX to baseline mock loader.
            unsafe { (mock_runtime_symbols().cu_module_load_data)(module, image) }
        }

        let mut syms = mock_runtime_symbols();
        syms.cu_module_load_data = reject_corrupt_ptx_load;
        let drv = Arc::new(LoadedCudaDriver::from_symbols(syms));

        let nvrtc = NvrtcCompiler::from_symbols(NvrtcSymbols {
            nvrtc_create_program: ctx_mock_nvrtc_create,
            nvrtc_compile_program: track_nvrtc_compile,
            nvrtc_get_ptx_size: ctx_mock_nvrtc_ptx_size,
            nvrtc_get_ptx: ctx_mock_nvrtc_ptx,
            nvrtc_get_program_log_size: ctx_mock_nvrtc_log_size,
            nvrtc_get_program_log: ctx_mock_nvrtc_log,
            nvrtc_destroy_program: ctx_mock_nvrtc_destroy,
        });

        let cache_dir =
            std::env::temp_dir().join(format!("fire_cuda_corrupt_ptx_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache_dir);
        std::fs::create_dir_all(&cache_dir).expect("mkdir");

        let src = r#"extern "C" __global__ void recover_kern() {}"#;
        let ctx = CudaContext::from_parts(0, drv, Some(nvrtc), None, Some(cache_dir.clone()))
            .expect("ctx");

        // Pre-seed a corrupt `.ptx` file at the exact disk cache key path.
        let disk_path = {
            let cache = ctx.ptx_cache.lock().unwrap_or_else(|e| e.into_inner());
            let key = cache.cache_key("recover_kern", src, &[]);
            cache.disk_path_for_key(key)
        };
        std::fs::write(&disk_path, b"CORRUPT_GARBAGE_PTX\0").expect("seed corrupt ptx");

        // Launching hits Disk -> cuModuleLoadData fails -> auto-evicts -> NVRTC recompiles -> loads!
        // SAFETY: Mock driver with empty kernel args.
        let tier = unsafe {
            ctx.launch_cached_kernel("recover_kern", src, &[], [1, 1, 1], [1, 1, 1], 0, &mut [])
                .expect("corrupt disk PTX must auto-heal via NVRTC recompile")
        };
        assert_eq!(tier, PtxCacheHit::Compiled);
        assert_eq!(MOD_LOAD_ATTEMPTS.load(Ordering::Relaxed), 2);
        assert_eq!(NVRTC_COMPILES.load(Ordering::Relaxed), 1);

        // Disk cache file must now contain the freshly recompiled valid PTX!
        let healed_bytes = std::fs::read(&disk_path).expect("read healed ptx");
        assert!(
            healed_bytes.starts_with(b".version 8"),
            "healed disk PTX must be overwritten atomically with fresh PTX"
        );

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn wave14_catalog_reaches_80_and_pinned_async_transfers_roundtrip() {
        assert_eq!(cuda_kernel_catalog_count(), 80);
        assert_eq!(cuda_full_kernel_catalog().len(), 80);

        let ctx = ops_dispatch::new_mock_cuda_context(0).expect("mock cuda ctx");
        let payload: Vec<u8> = (0u8..64u8).collect();
        let dev_buf = ctx
            .upload_pinned_async(&payload)
            .expect("upload_pinned_async");
        assert_eq!(dev_buf.len(), payload.len());
        let host_buf = ctx
            .download_pinned_async(&dev_buf)
            .expect("download_pinned_async");
        assert!(host_buf.is_pinned(), "downloaded buffer must be pinned");
        assert_eq!(host_buf.as_slice(), payload.as_slice());

        let empty_dev = ctx.upload_pinned_async(&[]).expect("empty upload");
        assert!(empty_dev.is_empty());
        let empty_host = ctx
            .download_pinned_async(&empty_dev)
            .expect("empty download");
        assert!(empty_host.is_empty());
        assert!(empty_host.is_pinned());
    }

    #[test]
    fn kernel_and_cublas_honor_current_tls_stream_and_skip_sync_during_graph_capture() {
        use crate::cuda::pool::mock_vram::{mock_async_symbols, MOCK_ASYNC_TEST_LOCK};

        static LAST_LAUNCH_STREAM: AtomicUsize = AtomicUsize::new(0);
        static LAST_CUBLAS_STREAM: AtomicUsize = AtomicUsize::new(0);
        static TRACKED_STREAM_SYNCS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "system" fn record_launch(
            f: CuFunction,
            gx: c_uint,
            gy: c_uint,
            gz: c_uint,
            bx: c_uint,
            by: c_uint,
            bz: c_uint,
            sm: c_uint,
            st: CuStream,
            p: *mut *mut c_void,
            e: *mut *mut c_void,
        ) -> CuResult {
            LAST_LAUNCH_STREAM.store(st as usize, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe {
                (mock_runtime_symbols().cu_launch_kernel)(f, gx, gy, gz, bx, by, bz, sm, st, p, e)
            }
        }

        unsafe extern "system" fn record_sync(st: CuStream) -> CuResult {
            TRACKED_STREAM_SYNCS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_runtime_symbols().cu_stream_synchronize)(st) }
        }

        unsafe extern "system" fn mock_cublas_create_ok(
            h: *mut CublasHandle,
        ) -> crate::cuda::driver::CublasStatus {
            // SAFETY: Caller passes valid output pointer.
            unsafe { *h = 0x8888usize as CublasHandle };
            crate::cuda::driver::CUBLAS_STATUS_SUCCESS
        }

        unsafe extern "system" fn mock_cublas_destroy_ok(
            _h: CublasHandle,
        ) -> crate::cuda::driver::CublasStatus {
            crate::cuda::driver::CUBLAS_STATUS_SUCCESS
        }

        unsafe extern "system" fn record_cublas_stream(
            h: CublasHandle,
            st: CuStream,
        ) -> crate::cuda::driver::CublasStatus {
            if h.is_null() || st.is_null() {
                return 1;
            }
            LAST_CUBLAS_STREAM.store(st as usize, Ordering::Relaxed);
            crate::cuda::driver::CUBLAS_STATUS_SUCCESS
        }

        unsafe extern "system" fn mock_cublas_sgemm_ok(
            h: CublasHandle,
            _ta: crate::cuda::driver::CublasOperation,
            _tb: crate::cuda::driver::CublasOperation,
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
        ) -> crate::cuda::driver::CublasStatus {
            if h.is_null() || alpha.is_null() || beta.is_null() || m <= 0 || n <= 0 || k <= 0 {
                return 7;
            }
            crate::cuda::driver::CUBLAS_STATUS_SUCCESS
        }

        let _test_guard = MOCK_ASYNC_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let mut syms = mock_runtime_symbols();
        syms.cu_launch_kernel = record_launch;
        syms.cu_stream_synchronize = record_sync;
        let drv = Arc::new(LoadedCudaDriver::from_symbols_with_async(
            syms,
            mock_async_symbols(),
        ));
        let cublas = LoadedCublas::from_symbols(CublasSymbols {
            cublas_create: mock_cublas_create_ok,
            cublas_destroy: mock_cublas_destroy_ok,
            cublas_set_stream: Some(record_cublas_stream),
            cublas_sgemm: mock_cublas_sgemm_ok,
            cublas_sgemm_strided_batched: None,
            cublas_gemm_ex: None,
            cublas_gemm_strided_batched_ex: None,
        });
        let cache_dir =
            std::env::temp_dir().join(format!("fire_cuda_tls_stream_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache_dir);

        let ctx = CudaContext::from_parts(
            0,
            Arc::clone(&drv),
            Some(make_mock_nvrtc()),
            Some(cublas),
            Some(cache_dir.clone()),
        )
        .expect("ctx");

        let a = ctx.alloc_zeroed(4 * 4).expect("a");
        let b = ctx.alloc_zeroed(4 * 4).expect("b");
        let mut c = ctx.alloc_zeroed(4 * 4).expect("c");

        let prev_tls = async_rt::set_current_cuda_stream(async_rt::CudaStream::default_for(0));
        let graph = async_rt::CudaGraph::new_with_driver(0, Arc::clone(&drv));
        graph.capture_begin(None).expect("capture_begin(None)");
        let cap_stream = async_rt::current_cuda_stream(0);
        assert!(cap_stream.is_capturing());
        let cap_raw = cap_stream.raw_handle() as usize;
        assert_ne!(cap_raw, 0);

        let syncs_before_capture_ops = TRACKED_STREAM_SYNCS.load(Ordering::Relaxed);
        // SAFETY: Mock driver with empty kernel args.
        unsafe {
            ctx.launch_cached_kernel(
                "cap_kern",
                r#"extern "C" __global__ void cap_kern() {}"#,
                &[],
                [1, 1, 1],
                [1, 1, 1],
                0,
                &mut [],
            )
            .expect("launch while capturing");
        }
        ctx.cublas_sgemm_row_major(&a, &b, &mut c, 2, 2, 2, 1.0, 0.0)
            .expect("sgemm while capturing");

        assert_eq!(LAST_LAUNCH_STREAM.load(Ordering::Relaxed), cap_raw);
        assert_eq!(LAST_CUBLAS_STREAM.load(Ordering::Relaxed), cap_raw);
        assert_eq!(
            TRACKED_STREAM_SYNCS.load(Ordering::Relaxed),
            syncs_before_capture_ops,
            "cuStreamSynchronize must be skipped while capturing a CUDA Graph"
        );

        graph.capture_end().expect("capture_end");
        assert!(async_rt::current_cuda_stream(0).is_default());

        // Non-capturing custom TLS stream launches onto `custom_raw` AND synchronizes.
        let custom = async_rt::CudaStream::new_with_driver(0, 0, Arc::clone(&drv)).expect("custom");
        let custom_raw = custom.raw_handle() as usize;
        let _ = async_rt::set_current_cuda_stream(custom);
        let syncs_before_normal = TRACKED_STREAM_SYNCS.load(Ordering::Relaxed);
        // SAFETY: Mock driver with empty kernel args.
        unsafe {
            ctx.launch_cached_kernel(
                "cap_kern",
                r#"extern "C" __global__ void cap_kern() {}"#,
                &[],
                [1, 1, 1],
                [1, 1, 1],
                0,
                &mut [],
            )
            .expect("launch on custom stream");
        }
        ctx.cublas_sgemm_row_major(&a, &b, &mut c, 2, 2, 2, 1.0, 0.0)
            .expect("sgemm on custom stream");
        assert_eq!(LAST_LAUNCH_STREAM.load(Ordering::Relaxed), custom_raw);
        assert_eq!(LAST_CUBLAS_STREAM.load(Ordering::Relaxed), custom_raw);
        assert_eq!(
            TRACKED_STREAM_SYNCS.load(Ordering::Relaxed),
            syncs_before_normal + 2
        );

        let _ = async_rt::set_current_cuda_stream(prev_tls);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    fn encode_elems(vals: &[f32], dtype: DType) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * dtype.byte_size());
        for &v in vals {
            match dtype {
                DType::F32 => out.extend_from_slice(&v.to_le_bytes()),
                DType::F16 => out.extend_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes()),
                DType::BF16 => out.extend_from_slice(&DType::f32_to_bf16_bits(v).to_le_bytes()),
                other => panic!("unsupported test dtype {other}"),
            }
        }
        out
    }

    fn decode_elems(bytes: &[u8], dtype: DType) -> Vec<f32> {
        match dtype {
            DType::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            DType::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| DType::f16_bits_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            DType::BF16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| DType::bf16_bits_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            other => panic!("unsupported test dtype {other}"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_gemm_row_major(a: &[f32], b: &[f32], c_init: &[f32], p: CublasGemmParams) -> Vec<f32> {
        let mut out = c_init.to_vec();
        let sa = p.stride_a as usize;
        let sb = p.stride_b as usize;
        let sc = p.stride_c as usize;
        for bi in 0..p.batch_count {
            for r in 0..p.m {
                for col in 0..p.n {
                    let mut acc = 0.0f32;
                    for kk in 0..p.k {
                        let av = if p.trans_a {
                            a[p.a_offset + bi * sa + kk * p.lda + r]
                        } else {
                            a[p.a_offset + bi * sa + r * p.lda + kk]
                        };
                        let bv = if p.trans_b {
                            b[p.b_offset + bi * sb + col * p.ldb + kk]
                        } else {
                            b[p.b_offset + bi * sb + kk * p.ldb + col]
                        };
                        acc += av * bv;
                    }
                    let c_idx = p.c_offset + bi * sc + r * p.ldc + col;
                    let val = if p.beta == 0.0 {
                        p.alpha * acc
                    } else {
                        p.alpha * acc + p.beta * out[c_idx]
                    };
                    out[c_idx] = match p.dtype {
                        DType::F32 => val,
                        DType::F16 => DType::f16_bits_to_f32(DType::f32_to_f16_bits(val)),
                        DType::BF16 => DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(val)),
                        other => panic!("unsupported test dtype {other}"),
                    };
                }
            }
        }
        out
    }

    #[test]
    fn cublas_gemm_row_major_f32_2d_all_transposes_offsets_and_beta() {
        let ctx = ops_dispatch::new_mock_cuda_context(0).expect("mock cuda ctx");
        let m = 3;
        let n = 4;
        let k = 2;

        for (trans_a, trans_b) in [(false, false), (false, true), (true, false), (true, true)] {
            let lda = if trans_a { m + 1 } else { k + 1 };
            let ldb = if trans_b { k + 2 } else { n + 1 };
            let ldc = n + 2;
            let a_offset = 3;
            let b_offset = 2;
            let c_offset = 4;

            let a_rows = if trans_a { k } else { m };
            let b_rows = if trans_b { n } else { k };
            let a_host: Vec<f32> = (0..(a_offset + a_rows * lda + 2))
                .map(|i| ((i as f32) * 0.5) - 3.25)
                .collect();
            let b_host: Vec<f32> = (0..(b_offset + b_rows * ldb + 3))
                .map(|i| ((i as f32) * 0.25) - 1.5)
                .collect();
            let c_init: Vec<f32> = (0..(c_offset + m * ldc + 2))
                .map(|i| 100.0 + (i as f32) * 0.5)
                .collect();

            let params = CublasGemmParams {
                batch_count: 1,
                m,
                n,
                k,
                a_offset,
                b_offset,
                c_offset,
                trans_a,
                trans_b,
                lda,
                ldb,
                ldc,
                stride_a: 0,
                stride_b: 0,
                stride_c: 0,
                alpha: 1.5,
                beta: -0.5,
                dtype: DType::F32,
            };

            let a_buf = ctx
                .alloc_from_bytes(&encode_elems(&a_host, DType::F32))
                .expect("a");
            let b_buf = ctx
                .alloc_from_bytes(&encode_elems(&b_host, DType::F32))
                .expect("b");
            let mut c_buf = ctx
                .alloc_from_bytes(&encode_elems(&c_init, DType::F32))
                .expect("c");

            ctx.cublas_gemm_row_major(&a_buf, &b_buf, &mut c_buf, params)
                .expect("f32 2d gemm");

            let got = decode_elems(&c_buf.read_to_host_bytes().expect("d2h"), DType::F32);
            let expected = ref_gemm_row_major(&a_host, &b_host, &c_init, params);
            assert_eq!(got.len(), expected.len());
            for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (g - e).abs() < 1e-4,
                    "F32 ({trans_a}, {trans_b}) mismatch at {idx}: got {g}, expected {e}"
                );
            }
        }
    }

    #[test]
    fn cublas_gemm_row_major_f32_3d_strided_batched_and_broadcast_b() {
        let ctx = ops_dispatch::new_mock_cuda_context(0).expect("mock cuda ctx");
        let batch_count = 3;
        let m = 2;
        let n = 3;
        let k = 4;

        // 1) Broadcast B (stride_b = 0) with trans_b = true and non-zero offsets.
        let a_offset = 2;
        let b_offset = 1;
        let c_offset = 3;
        let stride_a = (m * k + 2) as i64;
        let stride_c = (m * n + 1) as i64;
        let a_host: Vec<f32> = (0..(a_offset + batch_count * (stride_a as usize)))
            .map(|i| ((i % 9) as f32) * 0.5 - 2.0)
            .collect();
        let b_host: Vec<f32> = (0..(b_offset + n * k + 2))
            .map(|i| ((i % 7) as f32) * 0.25 - 0.75)
            .collect();
        let c_init: Vec<f32> = (0..(c_offset + batch_count * (stride_c as usize)))
            .map(|i| 10.0 + (i as f32) * 0.25)
            .collect();

        let params = CublasGemmParams {
            batch_count,
            m,
            n,
            k,
            a_offset,
            b_offset,
            c_offset,
            trans_a: false,
            trans_b: true,
            lda: k,
            ldb: k,
            ldc: n,
            stride_a,
            stride_b: 0,
            stride_c,
            alpha: 2.0,
            beta: 0.5,
            dtype: DType::F32,
        };

        let a_buf = ctx
            .alloc_from_bytes(&encode_elems(&a_host, DType::F32))
            .expect("a");
        let b_buf = ctx
            .alloc_from_bytes(&encode_elems(&b_host, DType::F32))
            .expect("b");
        let mut c_buf = ctx
            .alloc_from_bytes(&encode_elems(&c_init, DType::F32))
            .expect("c");

        ctx.cublas_gemm_row_major(&a_buf, &b_buf, &mut c_buf, params)
            .expect("f32 3d broadcast b gemm");
        let got = decode_elems(&c_buf.read_to_host_bytes().expect("d2h"), DType::F32);
        let expected = ref_gemm_row_major(&a_host, &b_host, &c_init, params);
        for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (g - e).abs() < 1e-4,
                "F32 3D broadcast B mismatch at {idx}: got {g}, expected {e}"
            );
        }

        // 2) Non-zero stride_b with trans_a = true, trans_b = true, beta = 0.0.
        let stride_a_t = (k * m) as i64;
        let stride_b_t = (n * k) as i64;
        let stride_c_t = (m * n) as i64;
        let a_t_host: Vec<f32> = (0..(batch_count * k * m))
            .map(|i| ((i % 5) as f32) - 1.5)
            .collect();
        let b_t_host: Vec<f32> = (0..(batch_count * n * k))
            .map(|i| ((i % 6) as f32) * 0.5 - 1.0)
            .collect();
        let c_t_init = vec![99.0f32; batch_count * m * n];
        let params_t = CublasGemmParams {
            batch_count,
            m,
            n,
            k,
            a_offset: 0,
            b_offset: 0,
            c_offset: 0,
            trans_a: true,
            trans_b: true,
            lda: m,
            ldb: k,
            ldc: n,
            stride_a: stride_a_t,
            stride_b: stride_b_t,
            stride_c: stride_c_t,
            alpha: 1.0,
            beta: 0.0,
            dtype: DType::F32,
        };
        let a_t_buf = ctx
            .alloc_from_bytes(&encode_elems(&a_t_host, DType::F32))
            .expect("a_t");
        let b_t_buf = ctx
            .alloc_from_bytes(&encode_elems(&b_t_host, DType::F32))
            .expect("b_t");
        let mut c_t_buf = ctx
            .alloc_from_bytes(&encode_elems(&c_t_init, DType::F32))
            .expect("c_t");
        ctx.cublas_gemm_row_major(&a_t_buf, &b_t_buf, &mut c_t_buf, params_t)
            .expect("f32 3d TT gemm");
        let got_t = decode_elems(&c_t_buf.read_to_host_bytes().expect("d2h"), DType::F32);
        let expected_t = ref_gemm_row_major(&a_t_host, &b_t_host, &c_t_init, params_t);
        for (idx, (&g, &e)) in got_t.iter().zip(expected_t.iter()).enumerate() {
            assert!(
                (g - e).abs() < 1e-4,
                "F32 3D TT mismatch at {idx}: got {g}, expected {e}"
            );
        }
    }

    #[test]
    fn cublas_gemm_row_major_f16_and_bf16_2d_and_3d_nt_and_tn() {
        let ctx = ops_dispatch::new_mock_cuda_context(0).expect("mock cuda ctx");

        for dtype in [DType::F16, DType::BF16] {
            for &(batch_count, trans_a, trans_b, stride_b_zero) in &[
                (1usize, false, true, false),
                (1usize, true, false, false),
                (3usize, false, true, true),
                (3usize, true, false, false),
            ] {
                let m = 2;
                let n = 3;
                let k = 4;
                let a_offset = 2;
                let b_offset = 1;
                let c_offset = 2;
                let lda = if trans_a { m } else { k };
                let ldb = if trans_b { k } else { n };
                let ldc = n;
                let stride_a = if batch_count > 1 { (m * k) as i64 } else { 0 };
                let stride_b = if batch_count > 1 && !stride_b_zero {
                    (k * n) as i64
                } else {
                    0
                };
                let stride_c = if batch_count > 1 { (m * n) as i64 } else { 0 };

                let a_raw: Vec<f32> = (0..(a_offset + batch_count * m * k))
                    .map(|i| ((i % 7) as f32) * 0.5 - 1.5)
                    .collect();
                let b_batches = if stride_b == 0 { 1 } else { batch_count };
                let b_raw: Vec<f32> = (0..(b_offset + b_batches * k * n))
                    .map(|i| ((i % 5) as f32) * 0.5 - 1.0)
                    .collect();
                let c_raw: Vec<f32> = (0..(c_offset + batch_count * m * n))
                    .map(|i| ((i % 4) as f32) * 0.25 + 0.5)
                    .collect();

                // Quantize inputs to target dtype so reference matches exact stored operands.
                let a_bytes = encode_elems(&a_raw, dtype);
                let b_bytes = encode_elems(&b_raw, dtype);
                let c_bytes = encode_elems(&c_raw, dtype);
                let a_q = decode_elems(&a_bytes, dtype);
                let b_q = decode_elems(&b_bytes, dtype);
                let c_q = decode_elems(&c_bytes, dtype);

                let params = CublasGemmParams {
                    batch_count,
                    m,
                    n,
                    k,
                    a_offset,
                    b_offset,
                    c_offset,
                    trans_a,
                    trans_b,
                    lda,
                    ldb,
                    ldc,
                    stride_a,
                    stride_b,
                    stride_c,
                    alpha: 1.0,
                    beta: 0.5,
                    dtype,
                };

                let a_buf = ctx.alloc_from_bytes(&a_bytes).expect("a");
                let b_buf = ctx.alloc_from_bytes(&b_bytes).expect("b");
                let mut c_buf = ctx.alloc_from_bytes(&c_bytes).expect("c");

                ctx.cublas_gemm_row_major(&a_buf, &b_buf, &mut c_buf, params)
                    .expect("half/bf16 gemm_ex");

                let got = decode_elems(&c_buf.read_to_host_bytes().expect("d2h"), dtype);
                let expected = ref_gemm_row_major(&a_q, &b_q, &c_q, params);
                let tol = if dtype == DType::BF16 { 0.05 } else { 0.01 };
                for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                    assert!(
                        (g - e).abs() <= tol,
                        "{dtype} batch={batch_count} ({trans_a},{trans_b}) mismatch at {idx}: got {g}, expected {e}"
                    );
                }
            }
        }
    }

    #[test]
    fn cublas_gemm_row_major_bf16_falls_back_on_device_when_gemm_ex_unsupported() {
        // Clone the real-math mock context's driver & NVRTC, but replace `cublas_gemm_ex` and
        // `cublas_gemm_strided_batched_ex` with stubs returning `CUBLAS_STATUS_NOT_SUPPORTED (15)`
        // to simulate `sm_75` (Tesla T4) lacking BF16 Tensor Cores.
        static EX_FAIL_CALLS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "system" fn fail_gemm_ex(
            _h: CublasHandle,
            _ta: c_int,
            _tb: c_int,
            _m: c_int,
            _n: c_int,
            _k: c_int,
            _alpha: *const c_void,
            _a: *const c_void,
            _at: c_int,
            _lda: c_int,
            _b: *const c_void,
            _bt: c_int,
            _ldb: c_int,
            _beta: *const c_void,
            _c: *mut c_void,
            _ct: c_int,
            _ldc: c_int,
            _compute: c_int,
            _algo: c_int,
        ) -> CublasStatus {
            EX_FAIL_CALLS.fetch_add(1, Ordering::Relaxed);
            15
        }

        let base_ctx = ops_dispatch::new_mock_cuda_context(0).expect("base mock ctx");
        let base_syms = base_ctx
            .cublas
            .as_ref()
            .expect("cublas present")
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .lib
            .symbols;
        let fallback_cublas = LoadedCublas::from_symbols(CublasSymbols {
            cublas_gemm_ex: Some(fail_gemm_ex),
            cublas_gemm_strided_batched_ex: None,
            ..base_syms
        });
        let nvrtc = NvrtcCompiler::from_symbols(NvrtcSymbols {
            nvrtc_create_program: ctx_mock_nvrtc_create,
            nvrtc_compile_program: ctx_mock_nvrtc_compile,
            nvrtc_get_ptx_size: ctx_mock_nvrtc_ptx_size,
            nvrtc_get_ptx: ctx_mock_nvrtc_ptx,
            nvrtc_get_program_log_size: ctx_mock_nvrtc_log_size,
            nvrtc_get_program_log: ctx_mock_nvrtc_log,
            nvrtc_destroy_program: ctx_mock_nvrtc_destroy,
        });
        let ctx = CudaContext::from_parts(
            0,
            Arc::clone(&base_ctx.handle.driver),
            Some(nvrtc),
            Some(fallback_cublas),
            None,
        )
        .expect("fallback ctx");

        let m = 2;
        let n = 3;
        let k = 4;
        let a_raw: Vec<f32> = (0..(2 + m * k)).map(|i| (i as f32) * 0.5 - 2.0).collect();
        let b_raw: Vec<f32> = (0..(1 + n * k)).map(|i| (i as f32) * 0.25 - 1.0).collect();
        let c_raw: Vec<f32> = (0..(2 + m * n)).map(|i| 5.0 + (i as f32) * 0.5).collect();

        let a_bytes = encode_elems(&a_raw, DType::BF16);
        let b_bytes = encode_elems(&b_raw, DType::BF16);
        let c_bytes = encode_elems(&c_raw, DType::BF16);
        let a_q = decode_elems(&a_bytes, DType::BF16);
        let b_q = decode_elems(&b_bytes, DType::BF16);
        let c_q = decode_elems(&c_bytes, DType::BF16);

        let params = CublasGemmParams {
            batch_count: 1,
            m,
            n,
            k,
            a_offset: 2,
            b_offset: 1,
            c_offset: 2,
            trans_a: false,
            trans_b: true,
            lda: k,
            ldb: k,
            ldc: n,
            stride_a: 0,
            stride_b: 0,
            stride_c: 0,
            alpha: 1.0,
            beta: 0.5,
            dtype: DType::BF16,
        };

        let a_buf = ctx.alloc_from_bytes(&a_bytes).expect("a");
        let b_buf = ctx.alloc_from_bytes(&b_bytes).expect("b");
        let mut c_buf = ctx.alloc_from_bytes(&c_bytes).expect("c");

        let before = EX_FAIL_CALLS.load(Ordering::Relaxed);
        ctx.cublas_gemm_row_major(&a_buf, &b_buf, &mut c_buf, params)
            .expect("on-device BF16->F32 fallback must succeed");
        assert_eq!(
            EX_FAIL_CALLS.load(Ordering::Relaxed),
            before + 4,
            "must try all 4 GemmEx compute/algo combinations before falling back on-device"
        );

        let got = decode_elems(&c_buf.read_to_host_bytes().expect("d2h"), DType::BF16);
        let expected = ref_gemm_row_major(&a_q, &b_q, &c_q, params);
        for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (g - e).abs() <= 0.05,
                "BF16 on-device fallback mismatch at {idx}: got {g}, expected {e}"
            );
        }
    }

    #[test]
    fn cublas_gemm_row_major_validation_and_k_zero_half_edge_cases() {
        let ctx = ops_dispatch::new_mock_cuda_context(0).expect("mock cuda ctx");
        let a = ctx.alloc_zeroed(64).expect("a");
        let b = ctx.alloc_zeroed(64).expect("b");
        let mut c = ctx.alloc_zeroed(64).expect("c");

        let base = CublasGemmParams {
            batch_count: 2,
            m: 2,
            n: 2,
            k: 2,
            a_offset: 0,
            b_offset: 0,
            c_offset: 0,
            trans_a: false,
            trans_b: false,
            lda: 2,
            ldb: 2,
            ldc: 2,
            stride_a: 4,
            stride_b: 4,
            stride_c: 4,
            alpha: 1.0,
            beta: 0.0,
            dtype: DType::F32,
        };

        // Negative strides rejected with InvalidArgument.
        assert!(matches!(
            ctx.cublas_gemm_row_major(
                &a,
                &b,
                &mut c,
                CublasGemmParams {
                    stride_a: -1,
                    ..base
                }
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ctx.cublas_gemm_row_major(
                &a,
                &b,
                &mut c,
                CublasGemmParams {
                    stride_b: -1,
                    ..base
                }
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ctx.cublas_gemm_row_major(
                &a,
                &b,
                &mut c,
                CublasGemmParams {
                    stride_c: -1,
                    ..base
                }
            ),
            Err(FireError::InvalidArgument(_))
        ));
        // Overlapping output batch stride rejected with InvalidArgument.
        assert!(matches!(
            ctx.cublas_gemm_row_major(
                &a,
                &b,
                &mut c,
                CublasGemmParams {
                    stride_c: 3,
                    ..base
                }
            ),
            Err(FireError::InvalidArgument(_))
        ));
        // Undersized leading dim rejected with InvalidArgument.
        assert!(matches!(
            ctx.cublas_gemm_row_major(&a, &b, &mut c, CublasGemmParams { lda: 1, ..base }),
            Err(FireError::InvalidArgument(_))
        ));
        // Unsupported dtype rejected with DTypeMismatch.
        assert!(matches!(
            ctx.cublas_gemm_row_major(
                &a,
                &b,
                &mut c,
                CublasGemmParams {
                    dtype: DType::I32,
                    ..base
                }
            ),
            Err(FireError::DTypeMismatch(_))
        ));
        // batch_count == 0 returns Ok(()) cleanly.
        ctx.cublas_gemm_row_major(
            &a,
            &b,
            &mut c,
            CublasGemmParams {
                batch_count: 0,
                ..base
            },
        )
        .expect("batch_count == 0");

        // k == 0 for F16 with non-zero c_offset preserves prefix elements and scales target slice.
        let c_vals = [9.0f32, 1.0, -2.0, 3.0, 4.0];
        let mut c_f16 = ctx
            .alloc_from_bytes(&encode_elems(&c_vals, DType::F16))
            .expect("c_f16");
        let empty = ctx.alloc_zeroed(0).expect("empty");
        ctx.cublas_gemm_row_major(
            &empty,
            &empty,
            &mut c_f16,
            CublasGemmParams {
                batch_count: 1,
                m: 2,
                n: 2,
                k: 0,
                a_offset: 0,
                b_offset: 0,
                c_offset: 1,
                trans_a: false,
                trans_b: false,
                lda: 0,
                ldb: 2,
                ldc: 2,
                stride_a: 0,
                stride_b: 0,
                stride_c: 0,
                alpha: 1.0,
                beta: 2.0,
                dtype: DType::F16,
            },
        )
        .expect("k == 0 f16 scale");
        let got = decode_elems(&c_f16.read_to_host_bytes().expect("d2h"), DType::F16);
        assert_eq!(got, vec![9.0, 2.0, -4.0, 6.0, 8.0]);
    }
}
