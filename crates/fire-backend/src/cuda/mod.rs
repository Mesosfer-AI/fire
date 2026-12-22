//! Optional runtime dynamic CUDA Driver API probing (`nvcuda.dll` / `libcuda.so.1`),
//! NVRTC PTX compilation + 2-tier disk cache, `CudaSlabPool` VRAM allocator, and `CudaContext`
//! execution runtime with zero compile-time CUDA SDK dependencies.

pub mod async_rt;
mod cublas;
mod cublas_lt_fp8;
pub mod cusolver;
pub mod driver;
pub mod introspect_nccl;
pub mod kernels;
pub mod kernels_adamw_vec;
pub mod kernels_core_ext;
pub mod kernels_flash_attn;
pub mod kernels_flex_sparse;
pub mod kernels_moe_dtype17;
pub mod kernels_nanochat;
pub mod kernels_reduce_scatter;
pub mod kernels_spatial_bwd;
pub mod kernels_spatial_fft;
pub mod kernels_strided_compare;
pub mod lib_discovery;
pub mod nvrtc;
pub mod ops_dispatch;
pub mod pool;

#[cfg(test)]
mod context_tests;
#[cfg(test)]
mod kernels_catalog_tests;

pub use cublas::CublasGemmParams;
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
pub use kernels_core_ext::{
    cuda_int_dtype_code, cuda_kernel_names, extended_kernel_catalog, full_kernel_catalog,
    CudaBitwiseOp, CudaMaskedReduceOp, CudaReduceOp, CudaSpecialBinaryOp, CudaSpecialUnaryOp,
};
pub use kernels_flex_sparse::{
    wave14_cuda_kernel_catalog, CudaFlexScoreMod, CudaRreluThresholdMode, WAVE14_CUDA_KERNELS,
};
pub use kernels_moe_dtype17::wave13_cuda_kernel_catalog;
pub use nvrtc::{NvrtcCompiler, NvrtcSymbols, PtxCache, PtxCacheHit};
pub use ops_dispatch::{
    cuda_context_for_ordinal, existing_cuda_context, existing_cuda_contexts,
    FlexAttentionCudaParams, MultinomialRngInput,
};
pub use pool::{CudaBuffer, CudaSlabPool};

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::fmt;
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use fire_alloc::MemoryStatsSnapshot;
use fire_types::{FireError, FireResult};
use libloading::Library;

use crate::cuda::cublas_lt_fp8::{LtAlgoCacheKey, LtCachedPlan};
use crate::cuda::driver::{
    cu_check, cublas_check, driver_library_candidates, CuContext, CuDevice, CuDevicePtr,
    CuFunction, CuModule, CuStream, CublasHandle, CublasLtHandle, FnCuDeviceGet,
    FnCuDeviceGetCount, FnCuDeviceGetName, FnCuDeviceTotalMemV1, FnCuDeviceTotalMemV2,
    FnCuDriverGetVersion, FnCuInit, TotalMemFn, CUBLAS_STATUS_SUCCESS, CUDA_SUCCESS,
    CU_CTX_SCHED_AUTO, CU_STREAM_DEFAULT,
};
use crate::cuda::pool::CudaRuntimeHandle;

/// Returns the complete catalog of all 80 standalone NVRTC CUDA C++ `(entry_symbol, source)`
/// kernels across core (`7`), extended (`31`), Wave 12 (`18`), Wave 13 (`12`), and Wave 14 (`12`).
pub fn cuda_full_kernel_catalog() -> Vec<(&'static str, &'static str)> {
    let mut catalog = kernels_core_ext::full_kernel_catalog();
    catalog.extend(kernels_moe_dtype17::wave13_cuda_kernel_catalog());
    catalog.extend(kernels_flex_sparse::wave14_cuda_kernel_catalog());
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
    CUDA_DISCOVERY.get_or_init(|| {
        let Some(loaded) = lib_discovery::load_cuda_library_tiered(
            driver_library_candidates(),
            None,
            lib_discovery::CudaCompanionKind::None,
        ) else {
            return CudaDiscovery::unavailable();
        };
        probe_cuda_from_library(loaded.lib)
    })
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

#[cfg(test)]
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
    probe_cuda_from_library(lib)
}

fn probe_cuda_from_library(lib: Library) -> CudaDiscovery {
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

// Runtime Execution Context (`CudaContext`)

struct LoadedModule {
    module: CuModule,
    function: CuFunction,
}

type FastModuleKey = (usize, usize, usize, usize, u64);

const MAX_FAST_MODULES: usize = 256;

struct FastModuleEntry {
    function: CuFunction,
    name: String,
    source: String,
    options: Vec<String>,
}

/// Number of 8-byte slots in [`Fp8AmaxRing`] (2 KiB ring, 1 async memset per 256 FP8 quant ops).
pub(crate) const FP8_AMAX_RING_SLOTS: usize = 256;

/// Reusable 256-slot zeroed device ring for FP8 dynamic `amax` reductions on the default stream.
pub(crate) struct Fp8AmaxRing {
    pub(crate) buf: Option<Arc<CudaBuffer>>,
    pub(crate) next_slot: usize,
}

impl Fp8AmaxRing {
    pub(crate) const fn new() -> Self {
        Self {
            buf: None,
            next_slot: 0,
        }
    }
}

/// Resolves persistent cuBLAS/cuBLASLt workspace byte size from optional
/// `FIRE_CUDA_CUBLAS_WORKSPACE_MIB` override (`0` disables) or live device heuristics
/// (`32 MiB` on `sm_80+` / `> 16 GiB`, `8 MiB` on `sm_75`, `0` on mock drivers).
pub(crate) fn resolve_cublas_workspace_bytes(
    env_mib: Option<&str>,
    total_mem_bytes: usize,
    compute_capability: (i32, i32),
    is_live_driver: bool,
) -> usize {
    if let Some(bytes) = env_mib
        .and_then(|v| v.trim().parse::<usize>().ok())
        .and_then(|mib| mib.checked_mul(1024 * 1024))
    {
        return bytes;
    }
    if !is_live_driver {
        return 0;
    }
    const SIXTEEN_GIB: usize = 16 * 1024 * 1024 * 1024;
    if compute_capability >= (8, 0) || total_mem_bytes > SIXTEEN_GIB {
        32 * 1024 * 1024
    } else if compute_capability >= (7, 5) {
        8 * 1024 * 1024
    } else {
        0
    }
}

pub(crate) struct CublasState {
    // Field drop order: destroy cached cuBLASLt plans before `lib` (`LoadedCublas`) unloads.
    pub(crate) lt_algo_cache: HashMap<LtAlgoCacheKey, LtCachedPlan>,
    pub(crate) lib: LoadedCublas,
    pub(crate) handle: CublasHandle,
    pub(crate) runtime: Arc<CudaRuntimeHandle>,
    pub(crate) last_stream: Option<(u64, CuStream)>,
    pub(crate) workspace: Option<(CuDevicePtr, usize)>,
    pub(crate) lt_handle: Option<CublasLtHandle>,
    pub(crate) lt_scale_buf: Option<CuDevicePtr>,
    workspace_attached: bool,
    pub(crate) default_stream_pending: bool,
}

// SAFETY: `CublasHandle`, `CublasLtHandle`, and cached `CuStream` access are strictly serialized
// via `Mutex<CublasState>`.
unsafe impl Send for CublasState {}

impl CublasState {
    pub(crate) fn ensure_stream(
        &mut self,
        default_stream: CuStream,
        stream_id: u64,
        launch_stream: CuStream,
        is_capturing: bool,
    ) -> FireResult<()> {
        let driver = &self.runtime.driver;
        if let Some(set_stream) = self.lib.symbols.cublas_set_stream {
            // Drain pending async default-stream cuBLAS/cuBLASLt work before switching to or
            // running on a non-default stream that shares `self.workspace`.
            if !is_capturing
                && stream_id != 0
                && self.default_stream_pending
                && !default_stream.is_null()
                && default_stream != launch_stream
            {
                // SAFETY: Context is bound and `default_stream` is owned by `self.runtime`.
                let st = unsafe { (driver.symbols.cu_stream_synchronize)(default_stream) };
                cu_check(st, "cuStreamSynchronize")?;
                self.default_stream_pending = false;
            }
            if self.last_stream != Some((stream_id, launch_stream)) {
                // SAFETY: Valid cuBLAS handle and live `CUstream` on bound CUDA context.
                let st = unsafe { set_stream(self.handle, launch_stream) };
                cublas_check(st, "cublasSetStream_v2")?;
                self.last_stream = Some((stream_id, launch_stream));
                // `cublasSetStream_v2` resets any previously bound workspace pointer on the handle.
                self.workspace_attached = false;
            }
        } else if !is_capturing {
            if !launch_stream.is_null() {
                // SAFETY: Context is bound and `launch_stream` is live; drain before stream-0 cuBLAS.
                let st = unsafe { (driver.symbols.cu_stream_synchronize)(launch_stream) };
                cu_check(st, "cuStreamSynchronize")?;
                if launch_stream == default_stream {
                    self.default_stream_pending = false;
                }
            }
            if self.default_stream_pending
                && !default_stream.is_null()
                && default_stream != launch_stream
            {
                // SAFETY: Context is bound and `default_stream` is owned by `self.runtime`.
                let st = unsafe { (driver.symbols.cu_stream_synchronize)(default_stream) };
                cu_check(st, "cuStreamSynchronize")?;
                self.default_stream_pending = false;
            }
        }
        if !self.workspace_attached && !is_capturing {
            self.attach_workspace(false);
        }
        if stream_id == 0 && !is_capturing && self.lib.symbols.cublas_set_stream.is_some() {
            self.default_stream_pending = true;
        }
        Ok(())
    }

    fn attach_workspace(&mut self, allow_free_on_fail: bool) {
        self.workspace_attached = true;
        if let (Some(set_ws), Some((ptr, bytes))) =
            (self.lib.symbols.cublas_set_workspace, self.workspace)
        {
            if ptr != 0 && bytes > 0 {
                // SAFETY: Valid cuBLAS handle and raw device workspace on bound CUDA context.
                let st = unsafe { set_ws(self.handle, ptr as usize as *mut c_void, bytes) };
                if st != CUBLAS_STATUS_SUCCESS && allow_free_on_fail && self.lt_handle.is_none() {
                    // SAFETY: `ptr` was allocated via raw `cu_mem_alloc` on this context during init.
                    unsafe {
                        let _ = (self.runtime.driver.symbols.cu_mem_free)(ptr);
                    }
                    self.workspace = None;
                }
            }
        }
    }
}

impl Drop for CublasState {
    fn drop(&mut self) {
        // Teardown order: bind context, clear cached cuBLASLt plans (destroying layouts &
        // descriptors while `lt_handle` and `LoadedCublas` are live), destroy cuBLASLt & cuBLAS
        // handles, re-bind context, then free raw device workspace and scale staging memory
        // without locking `CudaRuntimeHandle::stream`.
        let _ = self.runtime.bind_context();
        self.lt_algo_cache.clear();
        if let (Some(lt), Some(lt_h)) = (self.lib.lt_symbols, self.lt_handle.take()) {
            if !lt_h.is_null() {
                // SAFETY: `lt_h` was created by `cublasLtCreate` and is destroyed once here.
                unsafe {
                    let _ = (lt.cublas_lt_destroy)(lt_h);
                }
            }
        }
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was created by `cublasCreate_v2` and is destroyed once here.
            unsafe {
                let _ = (self.lib.symbols.cublas_destroy)(self.handle);
            }
            self.handle = ptr::null_mut();
        }
        let _ = self.runtime.bind_context();
        if let Some((ptr, _)) = self.workspace.take() {
            if ptr != 0 {
                // SAFETY: `ptr` was allocated via raw `cu_mem_alloc` on this context.
                unsafe {
                    let _ = (self.runtime.driver.symbols.cu_mem_free)(ptr);
                }
            }
        }
        if let Some(ptr) = self.lt_scale_buf.take() {
            if ptr != 0 {
                // SAFETY: `ptr` was allocated via raw `cu_mem_alloc` on this context.
                unsafe {
                    let _ = (self.runtime.driver.symbols.cu_mem_free)(ptr);
                }
            }
        }
    }
}

/// Thread-safe CUDA device execution context owning the shared [`CudaRuntimeHandle`],
/// [`CudaSlabPool`] VRAM allocator, NVRTC PTX cache, loaded `CUmodule`s, and optional cuBLAS handle.
///
/// Lock order invariant: always acquire `handle.stream` BEFORE `modules`, `ptx_cache`, or `cublas`;
/// never acquire `handle.stream` while holding `fp8_amax_ring`.
pub struct CudaContext {
    ordinal: usize,
    device_name: String,
    driver_version: Option<i32>,
    total_mem_bytes: usize,
    compute_capability: (i32, i32),
    has_cublas_lt: bool,
    // Field drop order: tear down cuBLAS, amax ring, and loaded modules before `pool` and `handle`.
    cublas: Option<Mutex<CublasState>>,
    pub(crate) fp8_amax_ring: Mutex<Fp8AmaxRing>,
    modules: Mutex<HashMap<(u64, String), LoadedModule>>,
    fast_modules: Mutex<HashMap<FastModuleKey, FastModuleEntry>>,
    ptx_cache: Mutex<PtxCache>,
    nvrtc: Option<NvrtcCompiler>,
    pool: Arc<CudaSlabPool>,
    handle: Arc<CudaRuntimeHandle>,
    bf16_gemm_ex_unsupported: std::sync::atomic::AtomicBool,
}

// SAFETY: CUDA Driver API contexts are safe to share across threads when made current via
// `cuCtxSetCurrent` before calls; mutable handles (`handle.stream`, `ptx_cache`, `modules`,
// `cublas`) are individually synchronized with `Mutex`.
unsafe impl Send for CudaContext {}
// SAFETY: All interior state mutation is protected by `Mutex` or `Arc<CudaSlabPool>`.
unsafe impl Sync for CudaContext {}

#[inline]
pub(crate) fn soft_fp16_requested(env_val: Option<&std::ffi::OsStr>) -> bool {
    env_val == Some(std::ffi::OsStr::new("0"))
}

impl CudaContext {
    /// Initializes a live CUDA execution context on `cuda:<ordinal>`.
    ///
    /// Returns `Err(FireError::BackendUnavailable(...))` cleanly whenever no NVIDIA CUDA driver
    /// is installed or `ordinal` is out of range on the current host.
    pub fn try_new(ordinal: usize) -> FireResult<Arc<Self>> {
        let driver = Arc::new(LoadedCudaDriver::load()?);
        let nvrtc = NvrtcCompiler::try_load().ok();
        let cublas = LoadedCublas::try_load_with_major(
            nvrtc.as_ref().and_then(NvrtcCompiler::detected_major),
        );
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

        let compute_capability = crate::cuda::cuda_get_device_properties(ordinal)
            .ok()
            .map(|p| (p.major, p.minor))
            .unwrap_or((0, 0));

        let effective_cc = if compute_capability == (0, 0)
            && device_name.split_whitespace().any(|word| word == "T4")
        {
            (7, 5)
        } else {
            compute_capability
        };

        let ws_env = std::env::var("FIRE_CUDA_CUBLAS_WORKSPACE_MIB").ok();
        let ws_bytes = resolve_cublas_workspace_bytes(
            ws_env.as_deref(),
            total_mem_bytes,
            effective_cc,
            handle.driver.is_live_library(),
        );

        let mut has_cublas_lt = false;
        let cublas = cublas_lib.and_then(|lib| {
            let mut cublas_handle: CublasHandle = ptr::null_mut();
            // SAFETY: Valid cuBLAS library and output handle pointer on active CUDA context.
            let st = unsafe { (lib.symbols.cublas_create)(&mut cublas_handle) };
            if st != CUBLAS_STATUS_SUCCESS || cublas_handle.is_null() {
                return None;
            }
            let lt_handle = lib.lt_symbols.and_then(|lt| {
                let mut raw_lt: CublasLtHandle = ptr::null_mut();
                // SAFETY: Valid cuBLASLt library and output handle slot on active CUDA context.
                let lt_st = unsafe { (lt.cublas_lt_create)(&mut raw_lt) };
                if lt_st == CUBLAS_STATUS_SUCCESS && !raw_lt.is_null() {
                    Some(raw_lt)
                } else {
                    None
                }
            });
            has_cublas_lt = lt_handle.is_some();
            let lt_scale_buf = if lt_handle.is_some() {
                let mut ptr: CuDevicePtr = 0;
                // SAFETY: Active CUDA context is bound; raw 32-byte allocation bypasses slab pool.
                let res = unsafe { (handle.driver.symbols.cu_mem_alloc)(&mut ptr, 32) };
                if res == CUDA_SUCCESS && ptr != 0 {
                    Some(ptr)
                } else {
                    None
                }
            } else {
                None
            };
            let workspace = if ws_bytes > 0
                && (lib.symbols.cublas_set_workspace.is_some() || lt_handle.is_some())
            {
                let mut ptr: CuDevicePtr = 0;
                // SAFETY: Active CUDA context is bound; raw `cu_mem_alloc` bypasses slab pool.
                let res = unsafe { (handle.driver.symbols.cu_mem_alloc)(&mut ptr, ws_bytes) };
                if res == CUDA_SUCCESS && ptr != 0 {
                    Some((ptr, ws_bytes))
                } else {
                    None
                }
            } else {
                None
            };
            let last_stream = if let Some(set_stream) = lib.symbols.cublas_set_stream {
                if !stream.is_null() {
                    // Bind default stream BEFORE initial `cublasSetWorkspace` so the workspace
                    // stays attached on the default execution path.
                    // SAFETY: Valid cuBLAS handle and live default `CUstream` on active context.
                    let st = unsafe { set_stream(cublas_handle, stream) };
                    (st == CUBLAS_STATUS_SUCCESS).then_some((0u64, stream))
                } else {
                    None
                }
            } else {
                None
            };
            let mut state = CublasState {
                lt_algo_cache: HashMap::new(),
                lib,
                handle: cublas_handle,
                runtime: Arc::clone(&handle),
                last_stream,
                workspace,
                lt_handle,
                lt_scale_buf,
                workspace_attached: false,
                default_stream_pending: false,
            };
            state.attach_workspace(true);
            Some(Mutex::new(state))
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

        let pool = CudaSlabPool::for_device(Arc::clone(&handle), total_mem_bytes, effective_cc);

        Ok(Arc::new(Self {
            ordinal,
            device_name,
            driver_version,
            total_mem_bytes,
            compute_capability,
            has_cublas_lt,
            cublas,
            fp8_amax_ring: Mutex::new(Fp8AmaxRing::new()),
            modules: Mutex::new(HashMap::new()),
            fast_modules: Mutex::new(HashMap::new()),
            ptx_cache: Mutex::new(ptx_cache),
            nvrtc,
            pool,
            handle,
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

    /// Returns the detected CUDA compute capability `(major, minor)`, or `(0, 0)` if unknown.
    #[inline]
    pub fn compute_capability(&self) -> (i32, i32) {
        self.compute_capability
    }

    /// Formats an NVRTC `--gpu-architecture=compute_XX` flag clamped to at least `min_cc`.
    pub fn nvrtc_compute_arch_flag(&self, min_cc: (i32, i32)) -> String {
        let (maj, min) = self.compute_capability;
        if maj >= 0 && min >= 0 && (maj, min) >= min_cc {
            format!("--gpu-architecture=compute_{maj}{min}")
        } else {
            format!("--gpu-architecture=compute_{}{}", min_cc.0, min_cc.1)
        }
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
        let old_ring = {
            let mut ring = self.fp8_amax_ring.lock().unwrap_or_else(|e| e.into_inner());
            ring.next_slot = 0;
            ring.buf.take()
        };
        drop(old_ring);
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

        let use_fast = !kernel_name.contains("fused");
        let opt_hash = if options.is_empty() {
            0
        } else {
            nvrtc::fnv1a_64_parts(options)
        };
        let fast_key: FastModuleKey = (
            kernel_name.as_ptr() as usize,
            kernel_name.len(),
            source.as_ptr() as usize,
            source.len(),
            opt_hash,
        );
        let fast_hit = if use_fast {
            let fast = self.fast_modules.lock().unwrap_or_else(|e| e.into_inner());
            fast.get(&fast_key)
                .filter(|e| {
                    e.name == kernel_name
                        && e.source == source
                        && e.options.len() == options.len()
                        && e.options.iter().zip(options.iter()).all(|(a, b)| a == b)
                })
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
            let compile_options = if *SOFT_FP16.get_or_init(|| {
                soft_fp16_requested(std::env::var_os("FIRE_CUDA_NATIVE_FP16").as_deref())
            }) {
                control = options.to_vec();
                control.push("-DFIRE_SOFT_FP16=1");
                &control[..]
            } else {
                options
            };
            let ptx_hash = {
                let cache = self.ptx_cache.lock().unwrap_or_else(|e| e.into_inner());
                cache.cache_key(kernel_name, source, compile_options)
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
                    cache.get_or_compile(compiler, kernel_name, source, compile_options)?;

                let loaded = match self.load_module_and_function(&ptx, kernel_name) {
                    Ok(m) => m,
                    Err(_) if tier == PtxCacheHit::Disk => {
                        // Corrupt or incompatible persisted `.ptx` on disk: evict, recompile atomically, and retry.
                        let (fresh_ptx, _, fresh_tier) = cache.recompile_and_store(
                            compiler,
                            kernel_name,
                            source,
                            compile_options,
                        )?;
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
                            options: options.iter().map(|s| (*s).to_string()).collect(),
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
        // Return cached FP8 amax ring slab to `self.pool` outside `stream_guard` and
        // `fp8_amax_ring` lock before `empty_cache()` frees idle slabs.
        let ring_buf = {
            let mut ring = self.fp8_amax_ring.lock().unwrap_or_else(|e| e.into_inner());
            ring.next_slot = 0;
            ring.buf.take()
        };
        drop(ring_buf);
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
            .field("compute_capability", &self.compute_capability)
            .field("has_nvrtc", &self.nvrtc.is_some())
            .field("has_cublas", &self.cublas.is_some())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use super::soft_fp16_requested;

    #[test]
    fn soft_fp16_requested_only_when_native_fp16_is_zero() {
        assert!(!soft_fp16_requested(None));
        assert!(!soft_fp16_requested(Some(OsStr::new("1"))));
        assert!(soft_fp16_requested(Some(OsStr::new("0"))));
    }
}
