//! Optional runtime dynamic ROCm HIP probing (`amdhip64.dll` / `amdhip64_6.dll` /
//! `libamdhip64.so.6` / `libamdhip64.so`), HIPRTC HSACO compilation + 2-tier disk cache,
//! `RocmSlabPool` VRAM allocator, and `RocmContext` execution runtime with zero compile-time
//! ROCm/HIP SDK dependencies.

pub mod async_rt;
pub mod driver;
pub mod hiprtc;
pub mod introspect_rccl;
pub mod kernels;
pub mod kernels_wave12;
pub mod kernels_wave13;
pub mod kernels_wave14;
pub mod ops_dispatch;
pub mod ops_dispatch_wave12;
pub mod ops_dispatch_wave13;
pub mod ops_dispatch_wave14;
pub mod pool;
pub mod rocsolver;

pub use driver::{
    hip_library_candidates, FnHipDeviceGetName, FnHipDriverGetVersion, FnHipGetDeviceCount,
    FnHipGetDeviceProperties, HipDevicePtr, HipError, HipRuntimeSymbols, HipblasSymbols,
    LoadedHipDriver, LoadedHipblas, HIPBLAS_OP_C, HIPBLAS_OP_N, HIPBLAS_OP_T, HIP_SUCCESS,
};
pub use hiprtc::{HiprtcCompiler, HiprtcSymbols, HsacoCache, HsacoCacheHit};
pub use introspect_rccl::{
    install_mock_rocm_device_properties, install_mock_rocm_mem_info, loaded_rccl,
    rccl_capabilities, rccl_check, rccl_is_available, rccl_library_candidates, rccl_version,
    remove_mock_rocm_device_properties, remove_mock_rocm_mem_info, rocm_get_device_properties,
    rocm_get_rng_state, rocm_get_rng_state_all, rocm_initial_seed, rocm_manual_seed,
    rocm_manual_seed_all, rocm_mem_get_info, rocm_memory_stats, rocm_memory_summary,
    rocm_reset_peak_memory_stats, rocm_set_rng_state, rocm_set_rng_state_all, roctx_current_depth,
    roctx_is_available, roctx_library_candidates, roctx_mark, roctx_range_pop, roctx_range_push,
    with_rocm_rng, LoadedRoctx, RcclCapabilities, RcclComm, RcclLib, RcclResult, RcclSymbols,
    RcclUniqueId, RocmDeviceProperties, RocmIntrospectSymbols, RocmMemoryStats, RoctxSymbols,
};
pub use kernels_wave13::wave13_rocm_kernel_catalog;
pub use kernels_wave14::{
    wave14_rocm_kernel_catalog, RocmFlexScoreMod, RocmRreluThresholdMode, WAVE14_ROCM_KERNELS,
};
pub use ops_dispatch_wave14::FlexAttentionRocmParams;
pub use pool::{RocmBuffer, RocmRuntimeHandle, RocmSlabPool};

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::fmt;
use std::path::PathBuf;
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use fire_alloc::MemoryStatsSnapshot;
use fire_types::{FireError, FireResult};
use libloading::Library;

use crate::rocm::driver::{
    hip_check, hipblas_check, HipFunction, HipModule, HipStream, HipblasHandle,
    HIPBLAS_STATUS_SUCCESS,
};

/// Returns the complete ROCm standalone HIPRTC kernel catalog (`56` base/Wave 12 kernels
/// + `12` Wave 13 kernels + `12` Wave 14 kernels = `80` unique standalone kernels).
pub fn rocm_full_kernel_catalog() -> Vec<(&'static str, &'static str)> {
    let mut catalog = kernels::full_kernel_catalog().to_vec();
    catalog.extend(kernels_wave13::wave13_rocm_kernel_catalog());
    catalog.extend(kernels_wave14::wave14_rocm_kernel_catalog());
    catalog
}

/// Returns the total number of unique standalone HIPRTC kernels in [`rocm_full_kernel_catalog`] (`80`).
#[inline]
pub fn rocm_kernel_catalog_count() -> usize {
    rocm_full_kernel_catalog().len()
}

/// Fixed buffer length of `hipDeviceProp_t::name` (256 bytes at offset 0 across ROCm versions).
const HIP_DEVICE_NAME_BUF_LEN: usize = 256;

/// Generous zeroed padding for `hipDeviceProp_t` so newer ROCm structs never overflow the stack buffer.
const HIP_DEVICE_PROP_PAD_LEN: usize = 4096;

/// Defensive upper bound on enumerated ROCm devices.
const MAX_ROCM_DEVICES: usize = 1024;

/// Injectable ROCm HIP C-ABI symbol table enabling deterministic discovery unit tests on
/// hosts without AMD ROCm installed.
#[derive(Clone, Copy)]
pub struct RocmHipSymbols {
    pub hip_get_device_count: FnHipGetDeviceCount,
    pub hip_driver_get_version: Option<FnHipDriverGetVersion>,
    pub hip_get_device_properties: Option<FnHipGetDeviceProperties>,
    pub hip_device_get_name: Option<FnHipDeviceGetName>,
}

impl fmt::Debug for RocmHipSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RocmHipSymbols")
            .field("has_driver_version", &self.hip_driver_get_version.is_some())
            .field(
                "has_device_properties",
                &self.hip_get_device_properties.is_some(),
            )
            .field("has_device_get_name", &self.hip_device_get_name.is_some())
            .finish()
    }
}

/// Metadata for a discovered AMD ROCm GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RocmDeviceInfo {
    /// Zero-based ROCm device ordinal (`rocm:<ordinal>`).
    pub ordinal: usize,
    /// Human-readable GPU product name reported by `hipGetDeviceProperties` / `hipDeviceGetName`.
    pub name: String,
}

/// Oversized, 16-byte aligned buffer whose leading 256 bytes map to `hipDeviceProp_t::name[256]`.
#[repr(C, align(16))]
struct HipDevicePropBuf {
    name: [u8; HIP_DEVICE_NAME_BUF_LEN],
    _tail: [u8; HIP_DEVICE_PROP_PAD_LEN - HIP_DEVICE_NAME_BUF_LEN],
}

impl HipDevicePropBuf {
    fn zeroed() -> Self {
        Self {
            name: [0u8; HIP_DEVICE_NAME_BUF_LEN],
            _tail: [0u8; HIP_DEVICE_PROP_PAD_LEN - HIP_DEVICE_NAME_BUF_LEN],
        }
    }
}

struct RocmDiscovery {
    initialized: bool,
    driver_version: Option<i32>,
    devices: Vec<RocmDeviceInfo>,
    /// Keeps `amdhip64.dll` / `libamdhip64.so` loaded once probed cleanly.
    _lib: Option<Library>,
}

impl RocmDiscovery {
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

    fn device_info(&self, ordinal: usize) -> Option<RocmDeviceInfo> {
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
                || format!("rocm:{ordinal} (unavailable)"),
                |info| info.name.clone(),
            )
    }

    fn require_device(&self, ordinal: usize) -> FireResult<RocmDeviceInfo> {
        self.device_info(ordinal).ok_or_else(|| {
            FireError::BackendUnavailable(format!(
                "ROCm HIP device rocm:{ordinal} is not available on this host"
            ))
        })
    }
}

impl fmt::Debug for RocmDiscovery {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RocmDiscovery")
            .field("initialized", &self.initialized)
            .field("driver_version", &self.driver_version)
            .field("devices", &self.devices)
            .finish()
    }
}

static ROCM_DISCOVERY: OnceLock<RocmDiscovery> = OnceLock::new();

#[inline]
fn discovery() -> &'static RocmDiscovery {
    ROCM_DISCOVERY.get_or_init(|| probe_rocm_from_candidates(hip_library_candidates()))
}

macro_rules! load_hip_sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: `$name` is a NUL-terminated HIP C symbol matching signature `$ty`.
        // Loading as `Option<$ty>` + `lift_option` safely rejects null addresses.
        unsafe { $lib.get::<Option<$ty>>($name) }
            .ok()
            .and_then(libloading::Symbol::lift_option)
            .map(|sym| *sym)
    }};
}

fn probe_rocm_from_candidates(candidates: &[&str]) -> RocmDiscovery {
    let mut loaded: Option<Library> = None;
    for name in candidates {
        // SAFETY: Attempting to load the platform AMD HIP shared library by standard filename;
        // failure is handled cleanly as ROCm unavailable.
        if let Ok(lib) = unsafe { Library::new(name) } {
            loaded = Some(lib);
            break;
        }
    }
    let Some(lib) = loaded else {
        return RocmDiscovery::unavailable();
    };

    let Some(hip_get_device_count) =
        load_hip_sym!(lib, b"hipGetDeviceCount\0", FnHipGetDeviceCount)
    else {
        return RocmDiscovery::unavailable();
    };
    let hip_driver_get_version =
        load_hip_sym!(lib, b"hipDriverGetVersion\0", FnHipDriverGetVersion);
    let hip_get_device_properties = load_hip_sym!(
        lib,
        b"hipGetDevicePropertiesR0600\0",
        FnHipGetDeviceProperties
    )
    .or_else(|| load_hip_sym!(lib, b"hipGetDeviceProperties\0", FnHipGetDeviceProperties));
    let hip_device_get_name = load_hip_sym!(lib, b"hipDeviceGetName\0", FnHipDeviceGetName);

    let symbols = RocmHipSymbols {
        hip_get_device_count,
        hip_driver_get_version,
        hip_get_device_properties,
        hip_device_get_name,
    };

    // SAFETY: All pointers in `symbols` were resolved non-null from `lib`, which remains alive
    // across `probe_rocm_with_symbols` and is retained in `result._lib` if initialized.
    let mut result = unsafe { probe_rocm_with_symbols(&symbols) };
    if result.initialized {
        result._lib = Some(lib);
    }
    result
}

/// Probes ROCm driver version and device metadata using pre-resolved HIP symbols.
///
/// # Safety
/// Every function pointer in `symbols` must be a valid entry point adhering to the AMD HIP C ABI
/// for the duration of this call.
unsafe fn probe_rocm_with_symbols(symbols: &RocmHipSymbols) -> RocmDiscovery {
    let driver_version = symbols.hip_driver_get_version.and_then(|get_ver| {
        let mut raw_ver: c_int = 0;
        // SAFETY: `get_ver` is a valid `hipDriverGetVersion` pointer and `&mut raw_ver` is valid.
        let res = unsafe { get_ver(&mut raw_ver) };
        if res == HIP_SUCCESS && raw_ver > 0 {
            Some(raw_ver)
        } else {
            None
        }
    });

    let mut raw_count: c_int = 0;
    // SAFETY: `hip_get_device_count` is valid and `&mut raw_count` is a valid `c_int` pointer.
    let count_res = unsafe { (symbols.hip_get_device_count)(&mut raw_count) };
    if count_res != HIP_SUCCESS || raw_count <= 0 {
        return RocmDiscovery {
            initialized: count_res == HIP_SUCCESS,
            driver_version,
            devices: Vec::new(),
            _lib: None,
        };
    }

    let count = usize::try_from(raw_count)
        .unwrap_or(0)
        .min(MAX_ROCM_DEVICES);
    let mut devices = Vec::with_capacity(count);

    for ordinal in 0..count {
        let Ok(ordinal_i32) = c_int::try_from(ordinal) else {
            break;
        };

        let mut name: Option<String> = None;

        // Prefer struct-size-independent `hipDeviceGetName` first to avoid ABI layout fragility.
        if let Some(get_name) = symbols.hip_device_get_name {
            let mut buf = [0u8; HIP_DEVICE_NAME_BUF_LEN];
            // SAFETY: `buf` is a valid writable 256-byte buffer; `ordinal_i32` is in `0..count`.
            let res = unsafe {
                get_name(
                    buf.as_mut_ptr().cast::<c_char>(),
                    HIP_DEVICE_NAME_BUF_LEN as c_int,
                    ordinal_i32,
                )
            };
            if res == HIP_SUCCESS {
                name = decode_c_device_name(&buf);
            }
        }

        // Fall back to `hipGetDevicePropertiesR0600` / `hipGetDeviceProperties` only when
        // `hipDeviceGetName` is unavailable or fails.
        if name.is_none() {
            if let Some(get_props) = symbols.hip_get_device_properties {
                let mut prop_buf = Box::new(HipDevicePropBuf::zeroed());
                // SAFETY: `prop_buf` is a 4096-byte, 16-byte aligned zeroed buffer exceeding
                // `sizeof(hipDeviceProp_t)` across ROCm versions; `ordinal_i32` is in `0..count`.
                let res = unsafe {
                    get_props(
                        (&mut *prop_buf as *mut HipDevicePropBuf).cast(),
                        ordinal_i32,
                    )
                };
                if res == HIP_SUCCESS {
                    name = decode_c_device_name(&prop_buf.name);
                }
            }
        }

        devices.push(RocmDeviceInfo {
            ordinal,
            name: name.unwrap_or_else(|| format!("rocm:{ordinal}")),
        });
    }

    RocmDiscovery {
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

/// Returns `true` if a live ROCm HIP runtime and at least one device were discovered.
pub fn rocm_is_available() -> bool {
    discovery().is_available()
}

/// Returns the number of discovered ROCm devices (`0` if unavailable).
pub fn rocm_device_count() -> usize {
    discovery().device_count()
}

/// Returns the human-readable name for `rocm:<ordinal>`, or `"rocm:<ordinal> (unavailable)"`.
pub fn rocm_device_name(ordinal: usize) -> String {
    discovery().device_name(ordinal)
}

/// Returns the ROCm HIP driver version reported by `hipDriverGetVersion`, or `None` if unavailable.
pub fn rocm_driver_version() -> Option<i32> {
    discovery().driver_version()
}

/// Returns metadata for the discovered ROCm device at `ordinal`, or `None` if unavailable.
pub fn rocm_device_info(ordinal: usize) -> Option<RocmDeviceInfo> {
    discovery().device_info(ordinal)
}

/// Returns device metadata for `rocm:<ordinal>` or `Err(FireError::BackendUnavailable(...))`
/// when ROCm HIP is absent or `ordinal` is out of range.
pub fn require_rocm_device(ordinal: usize) -> FireResult<RocmDeviceInfo> {
    discovery().require_device(ordinal)
}

// ============================================================================
// Runtime Execution Context (`RocmContext`) & Per-Ordinal Registry
// ============================================================================

struct LoadedModule {
    module: HipModule,
    function: HipFunction,
}

struct HipblasState {
    lib: LoadedHipblas,
    handle: HipblasHandle,
}

// SAFETY: `HipblasHandle` access is strictly serialized via `Mutex<HipblasState>`.
unsafe impl Send for HipblasState {}

impl Drop for HipblasState {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was created by `hipblasCreate` and is destroyed once here.
            unsafe {
                let _ = (self.lib.symbols.hipblas_destroy)(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

/// Thread-safe AMD ROCm HIP execution context owning the shared [`RocmRuntimeHandle`],
/// [`RocmSlabPool`] VRAM allocator, HIPRTC HSACO cache, loaded `hipModule_t`s, and optional
/// hipBLAS handle.
///
/// Lock ordering invariant: always acquire `handle.stream` BEFORE `modules`, `hsaco_cache`, or
/// `hipblas`. Never hold `pool.buckets` while acquiring `handle.stream`.
pub struct RocmContext {
    ordinal: usize,
    device_name: String,
    driver_version: Option<i32>,
    total_mem_bytes: usize,
    handle: Arc<RocmRuntimeHandle>,
    pool: Arc<RocmSlabPool>,
    hiprtc: Option<HiprtcCompiler>,
    hsaco_cache: Mutex<HsacoCache>,
    modules: Mutex<HashMap<(u64, String), LoadedModule>>,
    hipblas: Option<Mutex<HipblasState>>,
}

// SAFETY: AMD HIP runtime state is synchronized via `hipSetDevice` + per-subsystem `Mutex`es
// (`handle.stream`, `hsaco_cache`, `modules`, `hipblas`) and `Arc<RocmSlabPool>`.
unsafe impl Send for RocmContext {}
// SAFETY: All interior mutation is protected by `Mutex` or `Arc<RocmSlabPool>`.
unsafe impl Sync for RocmContext {}

impl RocmContext {
    /// Initializes a live AMD ROCm HIP execution context on `rocm:<ordinal>`.
    ///
    /// Returns `Err(FireError::BackendUnavailable(...))` cleanly whenever AMD HIP is not
    /// installed or `ordinal` is out of range on the current host.
    pub fn try_new(ordinal: usize) -> FireResult<Arc<Self>> {
        let driver = Arc::new(LoadedHipDriver::load()?);
        let hiprtc = HiprtcCompiler::try_load().ok();
        let hipblas = LoadedHipblas::try_load();
        Self::from_parts(ordinal, driver, hiprtc, hipblas, None)
    }

    /// Initializes a [`RocmContext`] from injected driver, HIPRTC, hipBLAS, and HSACO cache
    /// directory components (enables full runtime lifecycle testing without AMD hardware).
    pub fn from_parts(
        ordinal: usize,
        driver: Arc<LoadedHipDriver>,
        hiprtc: Option<HiprtcCompiler>,
        hipblas_lib: Option<LoadedHipblas>,
        hsaco_cache_dir: Option<PathBuf>,
    ) -> FireResult<Arc<Self>> {
        let syms = &driver.symbols;

        // SAFETY: `hip_init` is a valid non-null HIP runtime entry point; `0` is the standard flag.
        let init_res = unsafe { (syms.hip_init)(0) };
        if init_res != HIP_SUCCESS {
            return Err(FireError::BackendUnavailable(format!(
                "ROCm hipInit(0) failed with hipError_t {init_res}"
            )));
        }

        let driver_version = syms.hip_driver_get_version.and_then(|get_ver| {
            let mut raw: c_int = 0;
            // SAFETY: Valid `hipDriverGetVersion` pointer and aligned `&mut raw`.
            let res = unsafe { get_ver(&mut raw) };
            (res == HIP_SUCCESS && raw > 0).then_some(raw)
        });

        let mut raw_count: c_int = 0;
        // SAFETY: Valid `hipGetDeviceCount` pointer and aligned `&mut raw_count`.
        let count_res = unsafe { (syms.hip_get_device_count)(&mut raw_count) };
        if count_res != HIP_SUCCESS || raw_count <= 0 {
            return Err(FireError::BackendUnavailable(
                "No AMD ROCm GPUs discovered on this host".into(),
            ));
        }

        let count = usize::try_from(raw_count)
            .unwrap_or(0)
            .min(MAX_ROCM_DEVICES);
        if ordinal >= count {
            return Err(FireError::BackendUnavailable(format!(
                "ROCm device ordinal {ordinal} out of range (discovered {count} device(s))"
            )));
        }
        let device_id = c_int::try_from(ordinal).map_err(|_| {
            FireError::BackendUnavailable(format!("Invalid ROCm ordinal {ordinal}"))
        })?;

        // SAFETY: `device_id` is within `0..count`.
        let set_res = unsafe { (syms.hip_set_device)(device_id) };
        if set_res != HIP_SUCCESS {
            return Err(FireError::BackendUnavailable(format!(
                "hipSetDevice({ordinal}) failed with hipError_t {set_res}"
            )));
        }

        let mut device_name: Option<String> = None;
        if let Some(get_name) = syms.hip_device_get_name {
            let mut name_buf = [0u8; HIP_DEVICE_NAME_BUF_LEN];
            // SAFETY: `name_buf` is a valid writable 256-byte buffer and `device_id` is in range.
            let res = unsafe {
                get_name(
                    name_buf.as_mut_ptr().cast::<c_char>(),
                    HIP_DEVICE_NAME_BUF_LEN as c_int,
                    device_id,
                )
            };
            if res == HIP_SUCCESS {
                device_name = decode_c_device_name(&name_buf);
            }
        }
        if device_name.is_none() {
            if let Some(get_props) = syms.hip_get_device_properties {
                let mut prop_buf = Box::new(HipDevicePropBuf::zeroed());
                // SAFETY: `prop_buf` is a 4096-byte, 16-byte aligned zeroed buffer exceeding
                // `sizeof(hipDeviceProp_t)` across ROCm versions; `device_id` is in range.
                let res = unsafe {
                    get_props((&mut *prop_buf as *mut HipDevicePropBuf).cast(), device_id)
                };
                if res == HIP_SUCCESS {
                    device_name = decode_c_device_name(&prop_buf.name);
                }
            }
        }
        let device_name = device_name.unwrap_or_else(|| format!("rocm:{ordinal}"));

        let total_mem_bytes = syms
            .hip_mem_get_info
            .and_then(|mem_info| {
                let mut free_bytes: usize = 0;
                let mut total_bytes: usize = 0;
                // SAFETY: Device is bound via `hipSetDevice` and both pointers are valid.
                let res = unsafe { mem_info(&mut free_bytes, &mut total_bytes) };
                (res == HIP_SUCCESS).then_some(total_bytes)
            })
            .unwrap_or(0);

        let mut stream: HipStream = ptr::null_mut();
        // SAFETY: Device is bound via `hipSetDevice` and `&mut stream` is a valid output slot.
        let stream_res = unsafe { (syms.hip_stream_create)(&mut stream) };
        if stream_res != HIP_SUCCESS || stream.is_null() {
            return Err(FireError::BackendError(format!(
                "hipStreamCreate on rocm:{ordinal} failed with hipError_t {stream_res}"
            )));
        }

        let handle = RocmRuntimeHandle::new_with_device_id(ordinal, device_id, driver, stream);

        let hipblas = hipblas_lib.and_then(|lib| {
            let mut hb_handle: HipblasHandle = ptr::null_mut();
            // SAFETY: Valid hipBLAS library and output handle pointer on active ROCm device.
            let st = unsafe { (lib.symbols.hipblas_create)(&mut hb_handle) };
            if st == HIPBLAS_STATUS_SUCCESS && !hb_handle.is_null() {
                Some(Mutex::new(HipblasState {
                    lib,
                    handle: hb_handle,
                }))
            } else {
                None
            }
        });

        let fingerprint = format!(
            "{}|{}|rocm{}",
            device_name,
            driver_version.unwrap_or(0),
            ordinal
        );
        let hsaco_cache = match hsaco_cache_dir {
            Some(dir) => HsacoCache::with_dir(dir, fingerprint),
            None => HsacoCache::new(fingerprint),
        };

        let pool = RocmSlabPool::new(Arc::clone(&handle));

        Ok(Arc::new(Self {
            ordinal,
            device_name,
            driver_version,
            total_mem_bytes,
            handle,
            pool,
            hiprtc,
            hsaco_cache: Mutex::new(hsaco_cache),
            modules: Mutex::new(HashMap::new()),
            hipblas,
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
    pub fn has_hiprtc(&self) -> bool {
        self.hiprtc.is_some()
    }

    #[inline]
    pub fn has_hipblas(&self) -> bool {
        self.hipblas.is_some()
    }

    /// Allocates a zero-initialized VRAM buffer from this context's [`RocmSlabPool`].
    pub fn alloc_zeroed(&self, bytes: usize) -> FireResult<RocmBuffer> {
        self.pool.alloc_zeroed(bytes)
    }

    /// Allocates a VRAM buffer initialized from host bytes via `hipMemcpyHtoDAsync`.
    pub fn alloc_from_bytes(&self, data: &[u8]) -> FireResult<RocmBuffer> {
        self.pool.alloc_from_bytes(data)
    }

    /// Asynchronously uploads host bytes into ROCm VRAM through page-locked/pinned host memory
    /// on the active thread-local [`async_rt::RocmStream`] (`async_rt::current_rocm_stream`).
    pub fn upload_pinned_async(&self, src: &[u8]) -> FireResult<RocmBuffer> {
        if src.is_empty() {
            return self.pool.alloc_uninit(0);
        }
        let pinned = match async_rt::try_alloc_rocm_pinned_host(src) {
            Some(buf) => buf,
            None => crate::cpu_pool().alloc_pinned_from_bytes(src)?,
        };
        let mut dst = self.pool.alloc_uninit(src.len())?;
        let cur = async_rt::current_rocm_stream(self.ordinal);
        if !cur.is_default() && !cur.raw_handle().is_null() {
            // SAFETY: `cur.raw_handle()` is a live stream on `self.ordinal`; `cur.synchronize()`
            // runs immediately below so `pinned` and `dst` stay alive until DMA completes.
            unsafe {
                dst.write_from_host_async(pinned.as_slice(), cur.raw_handle())?;
            }
            cur.synchronize()?;
        } else {
            let guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
            let raw_stream = *guard;
            // SAFETY: `raw_stream` is owned by `self.handle` on `self.ordinal`, serialized by
            // `guard`, and synchronized immediately below before `pinned` drops.
            unsafe {
                dst.write_from_host_async(pinned.as_slice(), raw_stream)?;
            }
            if !raw_stream.is_null() {
                // SAFETY: Device was bound by `write_from_host_async` and `guard` serializes
                // access to `raw_stream`, keeping `pinned` alive until DMA finishes.
                let res =
                    unsafe { (self.handle.driver.symbols.hip_stream_synchronize)(raw_stream) };
                hip_check(res, "hipStreamSynchronize")?;
            }
        }
        Ok(dst)
    }

    /// Asynchronously downloads ROCm VRAM bytes into a pinned [`fire_alloc::PooledCpuBuffer`]
    /// on the active thread-local [`async_rt::RocmStream`] (`async_rt::current_rocm_stream`).
    pub fn download_pinned_async(
        &self,
        buf: &RocmBuffer,
    ) -> FireResult<fire_alloc::PooledCpuBuffer> {
        if !buf.belongs_to_pool(&self.pool) {
            return Err(FireError::DeviceMismatch(format!(
                "download_pinned_async requires buffer to belong to rocm:{}'s pool",
                self.ordinal
            )));
        }
        if buf.is_empty() {
            return crate::cpu_pool().alloc_pinned_zeroed(0);
        }
        let mut pinned = match async_rt::try_alloc_rocm_pinned_host_zeroed(buf.len()) {
            Some(b) => b,
            None => crate::cpu_pool().alloc_pinned_zeroed(buf.len())?,
        };
        let cur = async_rt::current_rocm_stream(self.ordinal);
        if !cur.is_default() && !cur.raw_handle().is_null() {
            // SAFETY: `cur.raw_handle()` is a live stream on `self.ordinal`; `cur.synchronize()`
            // completes below before `pinned` is returned or `buf` can be dropped.
            unsafe {
                buf.read_to_host_async(pinned.as_mut_slice(), cur.raw_handle())?;
            }
            cur.synchronize()?;
        } else {
            let guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
            let raw_stream = *guard;
            // SAFETY: `raw_stream` is owned by `self.handle` on `self.ordinal`, serialized by
            // `guard`, and synchronized immediately below before returning `pinned`.
            unsafe {
                buf.read_to_host_async(pinned.as_mut_slice(), raw_stream)?;
            }
            if !raw_stream.is_null() {
                // SAFETY: Device was bound by `read_to_host_async` and `guard` serializes
                // access to `raw_stream`, ensuring DMA writes complete before returning `pinned`.
                let res =
                    unsafe { (self.handle.driver.symbols.hip_stream_synchronize)(raw_stream) };
                hip_check(res, "hipStreamSynchronize")?;
            }
        }
        Ok(pinned)
    }

    /// Copies all logical bytes directly between two [`RocmBuffer`]s owned by this context.
    pub fn copy_device_to_device(&self, dst: &mut RocmBuffer, src: &RocmBuffer) -> FireResult<()> {
        if !dst.belongs_to_pool(&self.pool) || !src.belongs_to_pool(&self.pool) {
            return Err(FireError::DeviceMismatch(format!(
                "copy_device_to_device requires both buffers to belong to rocm:{}'s pool",
                self.ordinal
            )));
        }
        dst.copy_from_device(src)
    }

    /// Returns VRAM slab-pool statistics for this ROCm device.
    pub fn memory_stats(&self) -> MemoryStatsSnapshot {
        self.pool.stats()
    }

    /// Resets peak active VRAM byte telemetry to the current active byte count.
    pub fn reset_peak_memory(&self) {
        self.pool.reset_peak();
    }

    /// Frees all idle cached VRAM slabs back to the HIP runtime.
    pub fn empty_cache(&self) {
        self.pool.empty_cache();
    }

    /// Unloads all cached HIP modules and evicts memory + disk `.fire_cache/rocm/` HSACO files.
    ///
    /// Acquires locks in strict `stream -> modules -> hsaco_cache` order and synchronizes the
    /// stream before unloading any `hipModule_t`, making concurrent launch/unload UAF impossible.
    pub fn clear_kernel_cache(&self) {
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self.handle.set_device();
        if !stream_guard.is_null() {
            // SAFETY: Device is bound and stream is serialized by `stream_guard`.
            unsafe {
                let _ = (self.handle.driver.symbols.hip_stream_synchronize)(*stream_guard);
            }
        }
        let mut mods = self.modules.lock().unwrap_or_else(|e| e.into_inner());
        let drained = std::mem::take(&mut *mods);
        for (_, loaded) in drained {
            if !loaded.module.is_null() {
                // SAFETY: `loaded.module` was created via `hipModuleLoadData` on this device and
                // stream work has completed under `stream_guard`.
                unsafe {
                    let _ = (self.handle.driver.symbols.hip_module_unload)(loaded.module);
                }
            }
        }
        let mut hsaco = self.hsaco_cache.lock().unwrap_or_else(|e| e.into_inner());
        hsaco.clear();
    }

    /// Synchronizes this context's HIP stream (`hipStreamSynchronize`).
    pub fn synchronize(&self) -> FireResult<()> {
        let guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.set_device()?;
        let stream = *guard;
        // SAFETY: `stream` is a valid `hipStream_t` owned by `self.handle` on the active device.
        let res = unsafe { (self.handle.driver.symbols.hip_stream_synchronize)(stream) };
        drop(guard);
        hip_check(res, "hipStreamSynchronize")
    }

    /// Loads an HSACO binary image into a `(hipModule_t, hipFunction_t)` on the active device.
    fn load_module_and_function(
        &self,
        hsaco: &[u8],
        kernel_name: &str,
    ) -> FireResult<LoadedModule> {
        if hsaco.is_empty() {
            return Err(FireError::BackendError(format!(
                "Cannot load empty HSACO binary for '{kernel_name}'"
            )));
        }
        let mut module: HipModule = ptr::null_mut();
        // SAFETY: `hsaco` is a non-empty binary code object valid across `hipModuleLoadData`.
        let mod_res = unsafe {
            (self.handle.driver.symbols.hip_module_load_data)(&mut module, hsaco.as_ptr().cast())
        };
        hip_check(mod_res, "hipModuleLoadData")?;
        if module.is_null() {
            return Err(FireError::BackendError(format!(
                "hipModuleLoadData('{kernel_name}') returned null hipModule_t"
            )));
        }

        let c_name = CString::new(kernel_name).map_err(|e| {
            // SAFETY: Unloading module created just above before returning error.
            unsafe {
                let _ = (self.handle.driver.symbols.hip_module_unload)(module);
            }
            FireError::InvalidArgument(format!("Invalid ROCm kernel name '{kernel_name}': {e}"))
        })?;
        let mut func: HipFunction = ptr::null_mut();
        // SAFETY: `module` is valid and `c_name` is a NUL-terminated ASCII C string.
        let fn_res = unsafe {
            (self.handle.driver.symbols.hip_module_get_function)(&mut func, module, c_name.as_ptr())
        };
        if let Err(err) = hip_check(fn_res, "hipModuleGetFunction") {
            // SAFETY: Unloading module on symbol lookup failure.
            unsafe {
                let _ = (self.handle.driver.symbols.hip_module_unload)(module);
            }
            return Err(err);
        }
        if func.is_null() {
            // SAFETY: Unloading module when runtime returns null function handle.
            unsafe {
                let _ = (self.handle.driver.symbols.hip_module_unload)(module);
            }
            return Err(FireError::BackendError(format!(
                "hipModuleGetFunction('{kernel_name}') returned null hipFunction_t"
            )));
        }

        Ok(LoadedModule {
            module,
            function: func,
        })
    }

    /// Compiles (or fetches from cache), loads, launches, and synchronizes a HIP kernel while
    /// holding locks in strict `stream -> modules -> hsaco_cache` order.
    ///
    /// Raw `hipFunction_t` handles never escape the `modules` lock, and `hipStreamSynchronize`
    /// runs before releasing locks, making concurrent `clear_kernel_cache()` UAF impossible.
    /// If loading a cached disk `.hsaco` fails, the corrupt disk entry is automatically evicted,
    /// recompiled via HIPRTC, atomically rewritten to disk, and loaded.
    ///
    /// # Safety
    /// Every pointer in `args` must match the compiled HIP kernel's parameter layout and remain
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
    ) -> FireResult<HsacoCacheHit> {
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        let mut mods = self.modules.lock().unwrap_or_else(|e| e.into_inner());

        let hsaco_hash = {
            let cache = self.hsaco_cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.cache_key(kernel_name, source, options)
        };
        let mod_key = (hsaco_hash, kernel_name.to_string());

        self.handle.set_device()?;

        let (func, tier) = if let Some(loaded) = mods.get(&mod_key) {
            (loaded.function, HsacoCacheHit::Memory)
        } else {
            let compiler = self.hiprtc.as_ref().ok_or_else(|| {
                FireError::BackendUnavailable(
                    "AMD HIPRTC runtime library is not available to compile HIP kernels".into(),
                )
            })?;
            let mut cache = self.hsaco_cache.lock().unwrap_or_else(|e| e.into_inner());
            let (hsaco, _compile_us, mut tier) =
                cache.get_or_compile(compiler, kernel_name, source, options)?;

            let loaded = match self.load_module_and_function(&hsaco, kernel_name) {
                Ok(m) => m,
                Err(_) if tier == HsacoCacheHit::Disk => {
                    // Corrupt or incompatible persisted `.hsaco` on disk: evict, recompile atomically, and retry.
                    let (fresh_hsaco, _, fresh_tier) =
                        cache.recompile_and_store(compiler, kernel_name, source, options)?;
                    tier = fresh_tier;
                    self.load_module_and_function(&fresh_hsaco, kernel_name)?
                }
                Err(err) => return Err(err),
            };
            drop(cache);

            let func = loaded.function;
            mods.insert(mod_key, loaded);
            (func, tier)
        };

        let cur_stream = async_rt::current_rocm_stream(self.ordinal);
        let launch_stream = if !cur_stream.is_default() && !cur_stream.raw_handle().is_null() {
            cur_stream.raw_handle()
        } else {
            *stream_guard
        };
        let capturing =
            async_rt::is_rocm_capture_active(self.ordinal, cur_stream.stream_id(), launch_stream);

        let params_ptr = if args.is_empty() {
            ptr::null_mut()
        } else {
            args.as_mut_ptr()
        };
        // SAFETY: Caller upholds `args` ABI contract; device is bound, `mods` keeps the owning
        // `hipModule_t` alive, and `launch_stream` is either the active thread-local `RocmStream`
        // or `*stream_guard` serialized by `stream_guard`.
        let launch_res = unsafe {
            (self.handle.driver.symbols.hip_module_launch_kernel)(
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
        hip_check(launch_res, "hipModuleLaunchKernel")?;

        // Synchronize stream BEFORE releasing `mods` and `stream_guard`, unless an active
        // `HipGraph` capture is recording on this stream (AMD HIP forbids stream sync during capture).
        if !capturing {
            // SAFETY: `launch_stream` is a valid `hipStream_t` on the active device.
            let sync_res =
                unsafe { (self.handle.driver.symbols.hip_stream_synchronize)(launch_stream) };
            hip_check(sync_res, "hipStreamSynchronize")?;
        }
        Ok(tier)
    }

    /// Computes row-major `C [m, n] = alpha * (A [m, k] @ B [k, n]) + beta * C` via `hipblasSgemm`.
    #[allow(clippy::too_many_arguments)]
    pub fn hipblas_sgemm_row_major(
        &self,
        a: &RocmBuffer,
        b: &RocmBuffer,
        c: &mut RocmBuffer,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> FireResult<()> {
        let Some(hipblas_mutex) = &self.hipblas else {
            return Err(FireError::BackendUnavailable(
                "AMD hipBLAS library is not loaded on this host".into(),
            ));
        };

        if !a.belongs_to_pool(&self.pool)
            || !b.belongs_to_pool(&self.pool)
            || !c.belongs_to_pool(&self.pool)
        {
            return Err(FireError::DeviceMismatch(format!(
                "hipblas_sgemm_row_major requires all buffers to belong to rocm:{}'s pool",
                self.ordinal
            )));
        }

        let a_bytes = m
            .checked_mul(k)
            .and_then(|elems| elems.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| {
                FireError::InvalidArgument(format!("hipBLAS A byte size overflows usize ({m}x{k})"))
            })?;
        let b_bytes = k
            .checked_mul(n)
            .and_then(|elems| elems.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| {
                FireError::InvalidArgument(format!("hipBLAS B byte size overflows usize ({k}x{n})"))
            })?;
        let c_bytes = m
            .checked_mul(n)
            .and_then(|elems| elems.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| {
                FireError::InvalidArgument(format!("hipBLAS C byte size overflows usize ({m}x{n})"))
            })?;

        if a.len() < a_bytes {
            return Err(FireError::ShapeMismatch(format!(
                "hipblas_sgemm_row_major buffer A too small: got {} bytes, need {} bytes for [{m}, {k}]",
                a.len(),
                a_bytes
            )));
        }
        if b.len() < b_bytes {
            return Err(FireError::ShapeMismatch(format!(
                "hipblas_sgemm_row_major buffer B too small: got {} bytes, need {} bytes for [{k}, {n}]",
                b.len(),
                b_bytes
            )));
        }
        if c.len() < c_bytes {
            return Err(FireError::ShapeMismatch(format!(
                "hipblas_sgemm_row_major buffer C too small: got {} bytes, need {} bytes for [{m}, {n}]",
                c.len(),
                c_bytes
            )));
        }

        if m == 0 || n == 0 {
            return Ok(());
        }

        if k == 0 {
            if c.device_ptr().is_null() {
                return Err(FireError::InvalidArgument(
                    "hipblas_sgemm_row_major received null device pointer for C".into(),
                ));
            }
            if beta == 0.0 {
                return self.pool.memset_zero(c.device_ptr(), c_bytes);
            }
            if beta == 1.0 {
                return self.synchronize();
            }
            let mut bytes = self.pool.read_dtoh(c.device_ptr(), c_bytes)?;
            for chunk in bytes.as_chunks_mut::<4>().0 {
                let v = f32::from_le_bytes(*chunk);
                *chunk = (v * beta).to_le_bytes();
            }
            return self.pool.write_htod(c.device_ptr(), &bytes);
        }

        if a.device_ptr().is_null() || b.device_ptr().is_null() || c.device_ptr().is_null() {
            return Err(FireError::InvalidArgument(
                "hipblas_sgemm_row_major received null device pointer for non-empty matrix".into(),
            ));
        }

        let m_i = c_int::try_from(m)
            .map_err(|_| FireError::InvalidArgument("hipBLAS m overflows c_int".into()))?;
        let n_i = c_int::try_from(n)
            .map_err(|_| FireError::InvalidArgument("hipBLAS n overflows c_int".into()))?;
        let k_i = c_int::try_from(k)
            .map_err(|_| FireError::InvalidArgument("hipBLAS k overflows c_int".into()))?;

        // Lock order: `stream` -> `hipblas`.
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        let state = hipblas_mutex.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.set_device()?;

        if let Some(set_stream) = state.lib.symbols.hipblas_set_stream {
            // SAFETY: Valid hipBLAS handle and live stream owned by `self.handle`.
            let st_stream = unsafe { set_stream(state.handle, *stream_guard) };
            hipblas_check(st_stream, "hipblasSetStream")?;
        } else {
            // SAFETY: `*stream_guard` is valid on the active device.
            let pre_sync =
                unsafe { (self.handle.driver.symbols.hip_stream_synchronize)(*stream_guard) };
            hip_check(pre_sync, "hipStreamSynchronize")?;
        }

        // Row-major `C = A @ B` equals column-major `C^T = B^T @ A^T` -> pass `(B, A)` with `(n, m, k)`.
        // SAFETY: Valid hipBLAS handle on active device; device addresses belong to validated
        // `RocmBuffer`s in `self.pool` with checked capacities.
        let status = unsafe {
            (state.lib.symbols.hipblas_sgemm)(
                state.handle,
                HIPBLAS_OP_N,
                HIPBLAS_OP_N,
                n_i,
                m_i,
                k_i,
                &alpha,
                b.device_ptr().cast::<f32>(),
                n_i,
                a.device_ptr().cast::<f32>(),
                k_i,
                &beta,
                c.device_ptr().cast::<f32>(),
                n_i,
            )
        };
        hipblas_check(status, "hipblasSgemm")?;

        if state.lib.symbols.hipblas_set_stream.is_some() {
            // SAFETY: Synchronize the bound stream before releasing locks.
            let post_sync =
                unsafe { (self.handle.driver.symbols.hip_stream_synchronize)(*stream_guard) };
            hip_check(post_sync, "hipStreamSynchronize")
        } else {
            // SAFETY: Without `hipblasSetStream`, hipBLAS executed on the default stream (`NULL`);
            // synchronize the default stream on the active device before releasing locks.
            let post_sync =
                unsafe { (self.handle.driver.symbols.hip_stream_synchronize)(ptr::null_mut()) };
            hip_check(post_sync, "hipStreamSynchronize")
        }
    }
}

impl Drop for RocmContext {
    fn drop(&mut self) {
        {
            let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
            let _ = self.handle.set_device();
            if !stream_guard.is_null() {
                // SAFETY: Device is bound; drain pending work before unloading modules / hipBLAS.
                unsafe {
                    let _ = (self.handle.driver.symbols.hip_stream_synchronize)(*stream_guard);
                }
            }
            let mut mods = self.modules.lock().unwrap_or_else(|e| e.into_inner());
            for (_, loaded) in std::mem::take(&mut *mods) {
                if !loaded.module.is_null() {
                    // SAFETY: `loaded.module` belongs to this device and stream work completed.
                    unsafe {
                        let _ = (self.handle.driver.symbols.hip_module_unload)(loaded.module);
                    }
                }
            }
            // Drop hipBLAS handle while device is set and stream is synchronized.
            let _ = self.hipblas.take();
        }
        // Release idle pooled VRAM slabs while `self.handle` keeps the HIP stream alive.
        // Live `RocmBuffer`s retain `Arc<RocmSlabPool>` -> `Arc<RocmRuntimeHandle>`, so
        // `hipStreamDestroy` defers until the very last buffer drops.
        self.pool.empty_cache();
    }
}

impl fmt::Debug for RocmContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RocmContext")
            .field("ordinal", &self.ordinal)
            .field("device_name", &self.device_name)
            .field("driver_version", &self.driver_version)
            .field("total_mem_bytes", &self.total_mem_bytes)
            .field("has_hiprtc", &self.hiprtc.is_some())
            .field("has_hipblas", &self.hipblas.is_some())
            .finish()
    }
}

static ROCM_CONTEXTS: OnceLock<Mutex<HashMap<usize, Arc<RocmContext>>>> = OnceLock::new();

#[inline]
fn rocm_context_map() -> &'static Mutex<HashMap<usize, Arc<RocmContext>>> {
    ROCM_CONTEXTS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Returns the lazily initialized [`RocmContext`] for `rocm:<ordinal>`, or
/// `Err(FireError::BackendUnavailable(...))` when AMD HIP is absent or `ordinal` is out of range.
pub fn rocm_context_for_ordinal(ordinal: usize) -> FireResult<Arc<RocmContext>> {
    if let Some(ctx) = existing_rocm_context(ordinal) {
        return Ok(ctx);
    }
    // Fast-path check against cached discovery so unavailable hosts never re-probe `dlopen`.
    let _ = require_rocm_device(ordinal)?;
    let created = RocmContext::try_new(ordinal)?;
    let mut guard = rocm_context_map().lock().unwrap_or_else(|e| e.into_inner());
    let entry = guard.entry(ordinal).or_insert(created);
    Ok(Arc::clone(entry))
}

/// Returns an already-initialized [`RocmContext`] for `ordinal` without creating one.
pub(crate) fn existing_rocm_context(ordinal: usize) -> Option<Arc<RocmContext>> {
    ROCM_CONTEXTS.get().and_then(|map| {
        map.lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&ordinal)
            .cloned()
    })
}

/// Returns a snapshot of all currently initialized [`RocmContext`] instances.
pub(crate) fn existing_rocm_contexts() -> Vec<Arc<RocmContext>> {
    ROCM_CONTEXTS
        .get()
        .map(|map| {
            map.lock()
                .unwrap_or_else(|e| e.into_inner())
                .values()
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocm::pool::mock_vram::{mock_driver, mock_hipblas, mock_runtime_symbols};
    use std::sync::atomic::{AtomicUsize, Ordering};

    unsafe extern "C" fn mock_hip_count_two(count: *mut c_int) -> HipError {
        if count.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *count = 2 };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_count_negative(count: *mut c_int) -> HipError {
        if count.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *count = -3 };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_count_fail(_count: *mut c_int) -> HipError {
        100 // hipErrorNoDevice
    }

    unsafe extern "C" fn mock_hip_driver_ver_ok(ver: *mut c_int) -> HipError {
        if ver.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *ver = 60241133 };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_driver_ver_fail(_ver: *mut c_int) -> HipError {
        3
    }

    unsafe extern "C" fn mock_hip_get_props_ok(prop: *mut c_void, device_id: c_int) -> HipError {
        if prop.is_null() {
            return 1;
        }
        let label: &[u8] = if device_id == 0 {
            b"AMD Instinct MI300X\0"
        } else {
            b"AMD Radeon RX 7900 XTX\0"
        };
        // SAFETY: Caller passes a 4096-byte writable `HipDevicePropBuf`; `label.len() < 256`.
        unsafe {
            ptr::copy_nonoverlapping(label.as_ptr(), prop.cast::<u8>(), label.len());
        }
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_get_props_fail(
        _prop: *mut c_void,
        _device_id: c_int,
    ) -> HipError {
        101
    }

    unsafe extern "C" fn mock_hip_device_name_ok(
        name: *mut c_char,
        len: c_int,
        device: c_int,
    ) -> HipError {
        if name.is_null() || len <= 0 {
            return 1;
        }
        let label: &[u8] = if device == 0 {
            b"Fallback Radeon Pro\0"
        } else {
            b"Fallback MI250X\0"
        };
        let n = label.len().min(len as usize);
        // SAFETY: `name` has `len` writable bytes and `n <= len`.
        unsafe {
            ptr::copy_nonoverlapping(label.as_ptr(), name.cast::<u8>(), n);
        }
        HIP_SUCCESS
    }

    #[test]
    fn live_host_rocm_probe_is_safe_and_consistent() {
        let count = rocm_device_count();
        let avail = rocm_is_available();
        let version = rocm_driver_version();

        assert_eq!(avail, count > 0);
        assert_eq!(rocm_device_count(), count);
        assert_eq!(rocm_is_available(), avail);
        assert_eq!(rocm_driver_version(), version);

        let oob = count.saturating_add(999);
        assert_eq!(rocm_device_info(oob), None);
        assert_eq!(rocm_device_name(oob), format!("rocm:{oob} (unavailable)"));
        assert!(matches!(
            require_rocm_device(oob),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            rocm_context_for_ordinal(oob),
            Err(FireError::BackendUnavailable(_))
        ));

        if !avail {
            assert_eq!(count, 0);
            assert_eq!(rocm_device_name(0), "rocm:0 (unavailable)");
            assert!(matches!(
                require_rocm_device(0),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                RocmContext::try_new(0),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                rocm_context_for_ordinal(0),
                Err(FireError::BackendUnavailable(_))
            ));
        }
    }

    #[test]
    fn missing_hip_library_returns_unavailable() {
        let d = probe_rocm_from_candidates(&[
            "__fire_missing_amdhip64_0__.dll",
            "__fire_missing_libamdhip64_1__.so.6",
        ]);
        assert!(!d.is_available());
        assert_eq!(d.device_count(), 0);
        assert_eq!(d.driver_version(), None);
        assert_eq!(d.device_name(0), "rocm:0 (unavailable)");
        assert!(matches!(
            d.require_device(0),
            Err(FireError::BackendUnavailable(_))
        ));
    }

    unsafe extern "C" fn mock_hip_device_name_fail(
        _name: *mut c_char,
        _len: c_int,
        _device: c_int,
    ) -> HipError {
        101
    }

    #[test]
    fn mock_hip_symbols_prefer_device_get_name_and_fallback_to_props() {
        static PROPS_CALLS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn count_props_ok(prop: *mut c_void, device_id: c_int) -> HipError {
            PROPS_CALLS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock.
            unsafe { mock_hip_get_props_ok(prop, device_id) }
        }

        // 1) When both symbols exist, `hipDeviceGetName` MUST be probed first and `props` skipped.
        let syms_both = RocmHipSymbols {
            hip_get_device_count: mock_hip_count_two,
            hip_driver_get_version: Some(mock_hip_driver_ver_ok),
            hip_get_device_properties: Some(count_props_ok),
            hip_device_get_name: Some(mock_hip_device_name_ok),
        };
        // SAFETY: All function pointers are valid local mocks adhering to HIP C ABI.
        let d_name = unsafe { probe_rocm_with_symbols(&syms_both) };
        assert!(d_name.is_available());
        assert_eq!(d_name.device_count(), 2);
        assert_eq!(d_name.driver_version(), Some(60241133));
        assert_eq!(d_name.device_name(0), "Fallback Radeon Pro");
        assert_eq!(d_name.device_name(1), "Fallback MI250X");
        assert_eq!(
            PROPS_CALLS.load(Ordering::Relaxed),
            0,
            "hipGetDeviceProperties must not be called when hipDeviceGetName succeeds"
        );

        // 2) When `hipDeviceGetName` fails, fall back cleanly to `hipGetDeviceProperties`.
        let syms_props_fb = RocmHipSymbols {
            hip_get_device_count: mock_hip_count_two,
            hip_driver_get_version: Some(mock_hip_driver_ver_ok),
            hip_get_device_properties: Some(count_props_ok),
            hip_device_get_name: Some(mock_hip_device_name_fail),
        };
        // SAFETY: All function pointers are valid local mocks adhering to HIP C ABI.
        let d_props = unsafe { probe_rocm_with_symbols(&syms_props_fb) };
        assert!(d_props.is_available());
        assert_eq!(d_props.device_count(), 2);
        assert_eq!(d_props.device_name(0), "AMD Instinct MI300X");
        assert_eq!(d_props.device_name(1), "AMD Radeon RX 7900 XTX");
        assert_eq!(d_props.device_name(2), "rocm:2 (unavailable)");
        assert_eq!(PROPS_CALLS.load(Ordering::Relaxed), 2);
        assert_eq!(
            d_props.require_device(0).expect("rocm:0 must exist"),
            RocmDeviceInfo {
                ordinal: 0,
                name: String::from("AMD Instinct MI300X"),
            }
        );
        assert!(matches!(
            d_props.require_device(2),
            Err(FireError::BackendUnavailable(_))
        ));

        // 3) When both fail, fall back cleanly to `rocm:<ordinal>`.
        let syms_both_fail = RocmHipSymbols {
            hip_get_device_count: mock_hip_count_two,
            hip_driver_get_version: None,
            hip_get_device_properties: Some(mock_hip_get_props_fail),
            hip_device_get_name: Some(mock_hip_device_name_fail),
        };
        // SAFETY: All function pointers are valid local mocks adhering to HIP C ABI.
        let d_default = unsafe { probe_rocm_with_symbols(&syms_both_fail) };
        assert!(d_default.is_available());
        assert_eq!(d_default.device_name(0), "rocm:0");
        assert_eq!(d_default.device_name(1), "rocm:1");
    }

    #[test]
    fn mock_hip_errors_and_negative_counts_handled_safely() {
        let syms_fail = RocmHipSymbols {
            hip_get_device_count: mock_hip_count_fail,
            hip_driver_get_version: Some(mock_hip_driver_ver_fail),
            hip_get_device_properties: Some(mock_hip_get_props_ok),
            hip_device_get_name: None,
        };
        // SAFETY: All function pointers are valid local mocks adhering to HIP C ABI.
        let d_fail = unsafe { probe_rocm_with_symbols(&syms_fail) };
        assert!(!d_fail.is_available());
        assert_eq!(d_fail.device_count(), 0);
        assert_eq!(d_fail.driver_version(), None);

        let syms_neg = RocmHipSymbols {
            hip_get_device_count: mock_hip_count_negative,
            hip_driver_get_version: Some(mock_hip_driver_ver_ok),
            hip_get_device_properties: None,
            hip_device_get_name: None,
        };
        // SAFETY: All function pointers are valid local mocks adhering to HIP C ABI.
        let d_neg = unsafe { probe_rocm_with_symbols(&syms_neg) };
        assert!(!d_neg.is_available());
        assert_eq!(d_neg.device_count(), 0);
        assert_eq!(d_neg.driver_version(), Some(60241133));
    }

    // --- Mock HIPRTC helpers for RocmContext lifecycle tests ---

    const CTX_MOCK_HSACO: &[u8] = b"\x7fELF\x02\x01\x01\x40MOCK_HSACO_OBJ";

    unsafe extern "C" fn ctx_mock_hiprtc_create(
        prog: *mut hiprtc::HiprtcProgram,
        _src: *const c_char,
        _name: *const c_char,
        _nh: c_int,
        _h: *const *const c_char,
        _inc: *const *const c_char,
    ) -> hiprtc::HiprtcResult {
        // SAFETY: Caller passes valid output pointer.
        unsafe { *prog = 0x77usize as hiprtc::HiprtcProgram };
        hiprtc::HIPRTC_SUCCESS
    }

    unsafe extern "C" fn ctx_mock_hiprtc_compile(
        _prog: hiprtc::HiprtcProgram,
        _n: c_int,
        _opts: *const *const c_char,
    ) -> hiprtc::HiprtcResult {
        hiprtc::HIPRTC_SUCCESS
    }

    unsafe extern "C" fn ctx_mock_hiprtc_code_size(
        _prog: hiprtc::HiprtcProgram,
        sz: *mut usize,
    ) -> hiprtc::HiprtcResult {
        // SAFETY: Caller passes valid output pointer.
        unsafe { *sz = CTX_MOCK_HSACO.len() };
        hiprtc::HIPRTC_SUCCESS
    }

    unsafe extern "C" fn ctx_mock_hiprtc_code(
        _prog: hiprtc::HiprtcProgram,
        buf: *mut c_char,
    ) -> hiprtc::HiprtcResult {
        // SAFETY: Caller allocated `CTX_MOCK_HSACO.len()` bytes matching `ctx_mock_hiprtc_code_size`.
        unsafe {
            ptr::copy_nonoverlapping(
                CTX_MOCK_HSACO.as_ptr(),
                buf.cast::<u8>(),
                CTX_MOCK_HSACO.len(),
            );
        }
        hiprtc::HIPRTC_SUCCESS
    }

    unsafe extern "C" fn ctx_mock_hiprtc_log_size(
        _prog: hiprtc::HiprtcProgram,
        sz: *mut usize,
    ) -> hiprtc::HiprtcResult {
        // SAFETY: Caller passes valid output pointer.
        unsafe { *sz = 0 };
        hiprtc::HIPRTC_SUCCESS
    }

    unsafe extern "C" fn ctx_mock_hiprtc_log(
        _prog: hiprtc::HiprtcProgram,
        _buf: *mut c_char,
    ) -> hiprtc::HiprtcResult {
        hiprtc::HIPRTC_SUCCESS
    }

    unsafe extern "C" fn ctx_mock_hiprtc_destroy(
        prog: *mut hiprtc::HiprtcProgram,
    ) -> hiprtc::HiprtcResult {
        // SAFETY: Caller passes valid pointer.
        unsafe { *prog = ptr::null_mut() };
        hiprtc::HIPRTC_SUCCESS
    }

    fn make_mock_hiprtc() -> HiprtcCompiler {
        HiprtcCompiler::from_symbols(HiprtcSymbols {
            hiprtc_create_program: ctx_mock_hiprtc_create,
            hiprtc_compile_program: ctx_mock_hiprtc_compile,
            hiprtc_get_code_size: ctx_mock_hiprtc_code_size,
            hiprtc_get_code: ctx_mock_hiprtc_code,
            hiprtc_get_program_log_size: ctx_mock_hiprtc_log_size,
            hiprtc_get_program_log: ctx_mock_hiprtc_log,
            hiprtc_destroy_program: ctx_mock_hiprtc_destroy,
        })
    }

    #[test]
    fn mock_rocm_context_full_lifecycle_transfers_compile_launch_sync_and_drop() {
        static LOCAL_LAUNCHES: AtomicUsize = AtomicUsize::new(0);
        static LOCAL_SYNCS: AtomicUsize = AtomicUsize::new(0);
        static LOCAL_UNLOADS: AtomicUsize = AtomicUsize::new(0);
        static LOCAL_STREAM_DESTROYS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn count_launch(
            f: HipFunction,
            gx: c_uint,
            gy: c_uint,
            gz: c_uint,
            bx: c_uint,
            by: c_uint,
            bz: c_uint,
            sm: c_uint,
            st: HipStream,
            p: *mut *mut c_void,
            e: *mut *mut c_void,
        ) -> HipError {
            LOCAL_LAUNCHES.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe {
                (mock_runtime_symbols().hip_module_launch_kernel)(
                    f, gx, gy, gz, bx, by, bz, sm, st, p, e,
                )
            }
        }

        unsafe extern "C" fn count_sync(st: HipStream) -> HipError {
            LOCAL_SYNCS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_runtime_symbols().hip_stream_synchronize)(st) }
        }

        unsafe extern "C" fn count_unload(m: HipModule) -> HipError {
            LOCAL_UNLOADS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_runtime_symbols().hip_module_unload)(m) }
        }

        unsafe extern "C" fn count_stream_destroy(st: HipStream) -> HipError {
            LOCAL_STREAM_DESTROYS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_runtime_symbols().hip_stream_destroy)(st) }
        }

        let mut syms = mock_runtime_symbols();
        syms.hip_module_launch_kernel = count_launch;
        syms.hip_stream_synchronize = count_sync;
        syms.hip_module_unload = count_unload;
        syms.hip_stream_destroy = count_stream_destroy;
        let drv = Arc::new(LoadedHipDriver::from_symbols(syms));

        // Out-of-range ordinal returns BackendUnavailable cleanly.
        assert!(matches!(
            RocmContext::from_parts(5, Arc::clone(&drv), None, None, None),
            Err(FireError::BackendUnavailable(_))
        ));

        let cache_dir =
            std::env::temp_dir().join(format!("fire_rocm_ctx_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache_dir);

        {
            let ctx = RocmContext::from_parts(
                0,
                drv,
                Some(make_mock_hiprtc()),
                Some(mock_hipblas()),
                Some(cache_dir.clone()),
            )
            .expect("mock RocmContext must initialize");
            assert_eq!(ctx.ordinal(), 0);
            assert_eq!(ctx.device_name(), "Mock AMD Instinct MI300X");
            assert_eq!(ctx.driver_version(), Some(60241133));
            assert!(ctx.total_mem_bytes() > 0);
            assert!(ctx.has_hiprtc());
            assert!(ctx.has_hipblas());

            // Allocate, H2D, D2D, and D2H round-trip via RocmContext.
            let src = ctx.alloc_from_bytes(&[11, 22, 33, 44]).expect("alloc src");
            let mut dst = ctx.alloc_zeroed(4).expect("alloc dst");
            ctx.copy_device_to_device(&mut dst, &src).expect("d2d copy");
            assert_eq!(dst.read_to_host_bytes().expect("d2h"), vec![11, 22, 33, 44]);

            // Verify memory stats + reset_peak + empty_cache.
            assert_eq!(ctx.memory_stats().active_bytes, 8);
            assert_eq!(ctx.memory_stats().peak_active_bytes, 8);
            drop(src);
            ctx.reset_peak_memory();
            assert_eq!(ctx.memory_stats().peak_active_bytes, 4);
            ctx.empty_cache();
            assert_eq!(ctx.memory_stats().reserved_pooled_bytes, 0);

            // Compile + load + launch + sync in strict lock order, then hit memory cache.
            let mut dptr = dst.device_ptr();
            let mut params: [*mut c_void; 1] = [(&mut dptr as *mut HipDevicePtr).cast()];
            // SAFETY: Mock kernel and valid stack argument pointer.
            let tier1 = unsafe {
                ctx.launch_cached_kernel(
                    "fire_hip_unary",
                    kernels::HIP_UNARY_SRC,
                    &[],
                    [1, 1, 1],
                    [64, 1, 1],
                    0,
                    &mut params,
                )
                .expect("launch_cached_kernel cold")
            };
            assert_eq!(tier1, HsacoCacheHit::Compiled);

            // SAFETY: Mock kernel and valid stack argument pointer.
            let tier2 = unsafe {
                ctx.launch_cached_kernel(
                    "fire_hip_unary",
                    kernels::HIP_UNARY_SRC,
                    &[],
                    [1, 1, 1],
                    [64, 1, 1],
                    0,
                    &mut params,
                )
                .expect("launch_cached_kernel cached")
            };
            assert_eq!(tier2, HsacoCacheHit::Memory);

            // Clear kernel cache unloads module and deletes disk HSACO.
            ctx.clear_kernel_cache();
            assert_eq!(LOCAL_UNLOADS.load(Ordering::Relaxed), 1);

            // Re-launching after clear cold-compiles again.
            // SAFETY: Mock kernel and valid stack argument pointer.
            let tier3 = unsafe {
                ctx.launch_cached_kernel(
                    "fire_hip_unary",
                    kernels::HIP_UNARY_SRC,
                    &[],
                    [1, 1, 1],
                    [64, 1, 1],
                    0,
                    &mut params,
                )
                .expect("launch_cached_kernel after clear")
            };
            assert_eq!(tier3, HsacoCacheHit::Compiled);

            let syncs_before_explicit = LOCAL_SYNCS.load(Ordering::Relaxed);
            ctx.synchronize().expect("synchronize");
            assert_eq!(LOCAL_LAUNCHES.load(Ordering::Relaxed), 3);
            assert!(LOCAL_SYNCS.load(Ordering::Relaxed) > syncs_before_explicit);
        }

        // Dropping RocmContext unloads remaining module and destroys HIP stream cleanly.
        assert_eq!(LOCAL_UNLOADS.load(Ordering::Relaxed), 2);
        assert_eq!(LOCAL_STREAM_DESTROYS.load(Ordering::Relaxed), 1);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn rocm_buffer_keeps_runtime_handle_alive_until_last_buffer_drops() {
        static LIVE_STREAM_DESTROYS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn track_stream_destroy(s: HipStream) -> HipError {
            LIVE_STREAM_DESTROYS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_runtime_symbols().hip_stream_destroy)(s) }
        }

        let mut syms = mock_runtime_symbols();
        syms.hip_stream_destroy = track_stream_destroy;
        let drv = Arc::new(LoadedHipDriver::from_symbols(syms));

        let ctx = RocmContext::from_parts(0, drv, None, None, None).expect("init ctx");
        let buf1 = ctx.alloc_from_bytes(&[1, 2, 3, 4]).expect("buf1");
        let buf2 = ctx.alloc_from_bytes(&[5, 6, 7, 8]).expect("buf2");

        // Dropping RocmContext while buffers remain alive must NOT destroy stream!
        drop(ctx);
        assert_eq!(
            LIVE_STREAM_DESTROYS.load(Ordering::Relaxed),
            0,
            "hipStreamDestroy must NOT run while RocmBuffer handles are still alive"
        );

        // Surviving buffers remain fully usable after RocmContext drop.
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
            LIVE_STREAM_DESTROYS.load(Ordering::Relaxed),
            0,
            "hipStreamDestroy must still wait for the last RocmBuffer"
        );

        // Dropping the final RocmBuffer tears down pool -> stream.
        drop(buf2);
        assert_eq!(LIVE_STREAM_DESTROYS.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn corrupt_disk_hsaco_automatically_recompiles_and_heals() {
        static HIPRTC_COMPILES: AtomicUsize = AtomicUsize::new(0);
        static MOD_LOAD_ATTEMPTS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn track_hiprtc_compile(
            _prog: hiprtc::HiprtcProgram,
            _n: c_int,
            _opts: *const *const c_char,
        ) -> hiprtc::HiprtcResult {
            HIPRTC_COMPILES.fetch_add(1, Ordering::Relaxed);
            hiprtc::HIPRTC_SUCCESS
        }

        unsafe extern "C" fn reject_corrupt_hsaco_load(
            module: *mut HipModule,
            image: *const c_void,
        ) -> HipError {
            MOD_LOAD_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
            if module.is_null() || image.is_null() {
                return 1;
            }
            // Reject any binary not starting with ELF magic `\x7fELF`.
            // SAFETY: Caller passes a non-empty HSACO byte buffer (at least 4 bytes here).
            let magic = unsafe { std::slice::from_raw_parts(image.cast::<u8>(), 4) };
            if magic != b"\x7fELF" {
                return 209; // hipErrorNoBinaryForGpu / invalid code object
            }
            // SAFETY: Forwarding valid HSACO to baseline mock loader.
            unsafe { (mock_runtime_symbols().hip_module_load_data)(module, image) }
        }

        let mut syms = mock_runtime_symbols();
        syms.hip_module_load_data = reject_corrupt_hsaco_load;
        let drv = Arc::new(LoadedHipDriver::from_symbols(syms));

        let hiprtc = HiprtcCompiler::from_symbols(HiprtcSymbols {
            hiprtc_create_program: ctx_mock_hiprtc_create,
            hiprtc_compile_program: track_hiprtc_compile,
            hiprtc_get_code_size: ctx_mock_hiprtc_code_size,
            hiprtc_get_code: ctx_mock_hiprtc_code,
            hiprtc_get_program_log_size: ctx_mock_hiprtc_log_size,
            hiprtc_get_program_log: ctx_mock_hiprtc_log,
            hiprtc_destroy_program: ctx_mock_hiprtc_destroy,
        });

        let cache_dir = std::env::temp_dir().join(format!(
            "fire_rocm_corrupt_hsaco_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cache_dir);
        std::fs::create_dir_all(&cache_dir).expect("mkdir");

        let src = r#"extern "C" __global__ void recover_hip_kern() {}"#;
        let ctx = RocmContext::from_parts(0, drv, Some(hiprtc), None, Some(cache_dir.clone()))
            .expect("ctx");

        let disk_path = {
            let cache = ctx.hsaco_cache.lock().unwrap_or_else(|e| e.into_inner());
            let key = cache.cache_key("recover_hip_kern", src, &[]);
            cache.disk_path_for_key(key)
        };
        std::fs::write(&disk_path, b"BAD_HSACO_CORRUPTED").expect("seed corrupt hsaco");

        // SAFETY: Mock driver with empty kernel args.
        let tier = unsafe {
            ctx.launch_cached_kernel(
                "recover_hip_kern",
                src,
                &[],
                [1, 1, 1],
                [1, 1, 1],
                0,
                &mut [],
            )
            .expect("corrupt disk HSACO must auto-heal via HIPRTC recompile")
        };
        assert_eq!(tier, HsacoCacheHit::Compiled);
        assert_eq!(MOD_LOAD_ATTEMPTS.load(Ordering::Relaxed), 2);
        assert_eq!(HIPRTC_COMPILES.load(Ordering::Relaxed), 1);

        let healed = std::fs::read(&disk_path).expect("read healed hsaco");
        assert_eq!(healed, CTX_MOCK_HSACO);

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn rocm_hipblas_sgemm_validates_pools_sizes_and_zero_dims() {
        let drv = mock_driver();
        let ctx_a = RocmContext::from_parts(0, Arc::clone(&drv), None, Some(mock_hipblas()), None)
            .expect("ctx_a");
        let ctx_b =
            RocmContext::from_parts(1, drv, None, Some(mock_hipblas()), None).expect("ctx_b");

        let a = ctx_a.alloc_zeroed(2 * 3 * 4).expect("a");
        let b = ctx_a.alloc_zeroed(3 * 4 * 4).expect("b");
        let mut c = ctx_a.alloc_zeroed(2 * 4 * 4).expect("c");

        let mut other_c = ctx_b.alloc_zeroed(2 * 4 * 4).expect("other_c");
        assert!(matches!(
            ctx_a.copy_device_to_device(&mut other_c, &c),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            ctx_a.hipblas_sgemm_row_major(&a, &b, &mut other_c, 2, 4, 3, 1.0, 0.0),
            Err(FireError::DeviceMismatch(_))
        ));

        let tiny = ctx_a.alloc_zeroed(4).expect("tiny");
        assert!(matches!(
            ctx_a.hipblas_sgemm_row_major(&tiny, &b, &mut c, 2, 4, 3, 1.0, 0.0),
            Err(FireError::ShapeMismatch(_))
        ));

        // k == 0 scales C by beta without calling hipBLAS.
        let init_vals = [2.0f32, -3.0, 4.0, 5.0];
        let mut init_bytes = Vec::with_capacity(16);
        for v in init_vals {
            init_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let empty = ctx_a.alloc_zeroed(0).expect("empty");
        let mut c_k0 = ctx_a.alloc_from_bytes(&init_bytes).expect("c_k0");
        ctx_a
            .hipblas_sgemm_row_major(&empty, &empty, &mut c_k0, 2, 2, 0, 1.0, 2.0)
            .expect("k == 0 beta=2");
        let raw_scaled = c_k0.read_to_host_bytes().expect("d2h");
        let scaled: Vec<f32> = raw_scaled
            .as_chunks::<4>()
            .0
            .iter()
            .map(|ch| f32::from_le_bytes(*ch))
            .collect();
        assert_eq!(scaled, vec![4.0, -6.0, 8.0, 10.0]);

        // Valid GEMM succeeds cleanly.
        let before = pool::mock_vram::HIPBLAS_SGEMM_CALLS.load(Ordering::Relaxed);
        ctx_a
            .hipblas_sgemm_row_major(&a, &b, &mut c, 2, 4, 3, 1.0, 0.0)
            .expect("valid hipblas sgemm");
        assert_eq!(
            pool::mock_vram::HIPBLAS_SGEMM_CALLS.load(Ordering::Relaxed),
            before + 1
        );
    }

    #[test]
    fn rocm_hipblas_sgemm_without_set_stream_syncs_default_stream() {
        static BOUND_STREAM_SYNCS: AtomicUsize = AtomicUsize::new(0);
        static DEFAULT_STREAM_SYNCS: AtomicUsize = AtomicUsize::new(0);
        static LOCAL_SGEMM_CALLS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn track_sync(stream: HipStream) -> HipError {
            if stream.is_null() {
                DEFAULT_STREAM_SYNCS.fetch_add(1, Ordering::Relaxed);
                return HIP_SUCCESS;
            }
            BOUND_STREAM_SYNCS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Non-null stream forwarded to baseline mock symbol.
            unsafe { (mock_runtime_symbols().hip_stream_synchronize)(stream) }
        }

        unsafe extern "C" fn local_sgemm(
            handle: HipblasHandle,
            _transa: driver::HipblasOperation,
            _transb: driver::HipblasOperation,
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
        ) -> driver::HipblasStatus {
            if handle.is_null()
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
                return 4;
            }
            LOCAL_SGEMM_CALLS.fetch_add(1, Ordering::Relaxed);
            HIPBLAS_STATUS_SUCCESS
        }

        let mut syms = mock_runtime_symbols();
        syms.hip_stream_synchronize = track_sync;
        let drv = Arc::new(LoadedHipDriver::from_symbols(syms));

        // 1) When hipblasSetStream is present, post-sync synchronizes only the bound stream.
        let mut with_stream_syms = pool::mock_vram::mock_hipblas_symbols();
        with_stream_syms.hipblas_sgemm = local_sgemm;
        let ctx_bound = RocmContext::from_parts(
            0,
            Arc::clone(&drv),
            None,
            Some(LoadedHipblas::from_symbols(with_stream_syms)),
            None,
        )
        .expect("ctx_bound");
        let a1 = ctx_bound.alloc_zeroed(2 * 3 * 4).expect("a1");
        let b1 = ctx_bound.alloc_zeroed(3 * 4 * 4).expect("b1");
        let mut c1 = ctx_bound.alloc_zeroed(2 * 4 * 4).expect("c1");

        let bound_before = BOUND_STREAM_SYNCS.load(Ordering::Relaxed);
        let default_before = DEFAULT_STREAM_SYNCS.load(Ordering::Relaxed);
        ctx_bound
            .hipblas_sgemm_row_major(&a1, &b1, &mut c1, 2, 4, 3, 1.0, 0.0)
            .expect("sgemm with hipblasSetStream");
        assert_eq!(LOCAL_SGEMM_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(
            BOUND_STREAM_SYNCS.load(Ordering::Relaxed),
            bound_before + 1,
            "bound stream must be synchronized post-SGEMM when hipblasSetStream is available"
        );
        assert_eq!(
            DEFAULT_STREAM_SYNCS.load(Ordering::Relaxed),
            default_before,
            "default stream must NOT be synchronized when hipblasSetStream is available"
        );

        // 2) When hipblasSetStream is absent, pre-sync drains bound stream and post-sync drains NULL default stream.
        let mut no_stream_syms = pool::mock_vram::mock_hipblas_symbols();
        no_stream_syms.hipblas_set_stream = None;
        no_stream_syms.hipblas_sgemm = local_sgemm;
        let ctx_default = RocmContext::from_parts(
            0,
            drv,
            None,
            Some(LoadedHipblas::from_symbols(no_stream_syms)),
            None,
        )
        .expect("ctx_default");
        let a2 = ctx_default.alloc_zeroed(2 * 3 * 4).expect("a2");
        let b2 = ctx_default.alloc_zeroed(3 * 4 * 4).expect("b2");
        let mut c2 = ctx_default.alloc_zeroed(2 * 4 * 4).expect("c2");

        let bound_before_no = BOUND_STREAM_SYNCS.load(Ordering::Relaxed);
        let default_before_no = DEFAULT_STREAM_SYNCS.load(Ordering::Relaxed);
        ctx_default
            .hipblas_sgemm_row_major(&a2, &b2, &mut c2, 2, 4, 3, 1.0, 0.0)
            .expect("sgemm without hipblasSetStream");
        assert_eq!(LOCAL_SGEMM_CALLS.load(Ordering::Relaxed), 2);
        assert_eq!(
            BOUND_STREAM_SYNCS.load(Ordering::Relaxed),
            bound_before_no + 1,
            "bound stream must be pre-synchronized before default-stream hipBLAS SGEMM"
        );
        assert_eq!(
            DEFAULT_STREAM_SYNCS.load(Ordering::Relaxed),
            default_before_no + 1,
            "default (NULL) stream must be post-synchronized after default-stream hipBLAS SGEMM"
        );
    }

    #[test]
    fn rocm_module_cache_key_prevents_same_name_different_source_collision() {
        static MOD_LOADS: AtomicUsize = AtomicUsize::new(0);
        static MOD_UNLOADS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn track_load(m: *mut HipModule, img: *const c_void) -> HipError {
            MOD_LOADS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_runtime_symbols().hip_module_load_data)(m, img) }
        }

        unsafe extern "C" fn track_unload(m: HipModule) -> HipError {
            MOD_UNLOADS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_runtime_symbols().hip_module_unload)(m) }
        }

        let mut syms = mock_runtime_symbols();
        syms.hip_module_load_data = track_load;
        syms.hip_module_unload = track_unload;
        let drv = Arc::new(LoadedHipDriver::from_symbols(syms));

        let cache_dir = std::env::temp_dir().join(format!(
            "fire_rocm_mod_collision_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cache_dir);

        {
            let ctx = RocmContext::from_parts(
                0,
                drv,
                Some(make_mock_hiprtc()),
                None,
                Some(cache_dir.clone()),
            )
            .expect("init ctx");

            let src_a = r#"extern "C" __global__ void same_hip_sym(float* x) { x[0] = 1.0f; }"#;
            let src_b = r#"extern "C" __global__ void same_hip_sym(float* x) { x[0] = 2.0f; }"#;

            // SAFETY: Mock driver with empty kernel args.
            let t1 = unsafe {
                ctx.launch_cached_kernel(
                    "same_hip_sym",
                    src_a,
                    &[],
                    [1, 1, 1],
                    [1, 1, 1],
                    0,
                    &mut [],
                )
                .expect("launch src_a")
            };
            assert_eq!(t1, HsacoCacheHit::Compiled);
            assert_eq!(MOD_LOADS.load(Ordering::Relaxed), 1);

            // Different source under the same kernel symbol name must load a distinct hipModule_t.
            // SAFETY: Mock driver with empty kernel args.
            let t2 = unsafe {
                ctx.launch_cached_kernel(
                    "same_hip_sym",
                    src_b,
                    &[],
                    [1, 1, 1],
                    [1, 1, 1],
                    0,
                    &mut [],
                )
                .expect("launch src_b")
            };
            assert_eq!(t2, HsacoCacheHit::Compiled);
            assert_eq!(MOD_LOADS.load(Ordering::Relaxed), 2);

            // Re-launching src_a hits the in-memory module cache without reloading.
            // SAFETY: Mock driver with empty kernel args.
            let t3 = unsafe {
                ctx.launch_cached_kernel(
                    "same_hip_sym",
                    src_a,
                    &[],
                    [1, 1, 1],
                    [1, 1, 1],
                    0,
                    &mut [],
                )
                .expect("launch src_a cached")
            };
            assert_eq!(t3, HsacoCacheHit::Memory);
            assert_eq!(MOD_LOADS.load(Ordering::Relaxed), 2);
        }

        assert_eq!(MOD_UNLOADS.load(Ordering::Relaxed), 2);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn rocm_catalog_reaches_80_and_pinned_async_roundtrips() {
        assert_eq!(rocm_kernel_catalog_count(), 80);
        assert_eq!(rocm_full_kernel_catalog().len(), 80);

        let ctx = ops_dispatch::new_mock_rocm_context(914).expect("mock rocm ctx");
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

        // Empty roundtrip must succeed cleanly.
        let empty_dev = ctx.upload_pinned_async(&[]).expect("empty upload");
        assert!(empty_dev.is_empty());
        let empty_host = ctx
            .download_pinned_async(&empty_dev)
            .expect("empty download");
        assert!(empty_host.is_empty());
        assert!(empty_host.is_pinned());
    }

    #[test]
    fn r13_03_launch_honors_tls_stream_and_skips_sync_during_hip_graph_capture() {
        static LAST_LAUNCH_STREAM: AtomicUsize = AtomicUsize::new(0);
        static LOCAL_SYNCS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn track_launch(
            f: HipFunction,
            gx: c_uint,
            gy: c_uint,
            gz: c_uint,
            bx: c_uint,
            by: c_uint,
            bz: c_uint,
            sm: c_uint,
            st: HipStream,
            p: *mut *mut c_void,
            e: *mut *mut c_void,
        ) -> HipError {
            LAST_LAUNCH_STREAM.store(st as usize, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe {
                (mock_runtime_symbols().hip_module_launch_kernel)(
                    f, gx, gy, gz, bx, by, bz, sm, st, p, e,
                )
            }
        }

        unsafe extern "C" fn track_sync(st: HipStream) -> HipError {
            LOCAL_SYNCS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_runtime_symbols().hip_stream_synchronize)(st) }
        }

        let mut syms = mock_runtime_symbols();
        syms.hip_module_launch_kernel = track_launch;
        syms.hip_stream_synchronize = track_sync;
        let drv = Arc::new(LoadedHipDriver::from_symbols_with_async(
            syms,
            pool::mock_vram::mock_async_symbols(),
        ));

        let cache_dir =
            std::env::temp_dir().join(format!("fire_rocm_tls_capture_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache_dir);

        let ctx = RocmContext::from_parts(
            0,
            Arc::clone(&drv),
            Some(make_mock_hiprtc()),
            None,
            Some(cache_dir.clone()),
        )
        .expect("ctx");

        // 1. Custom TLS stream is honored by launch_cached_kernel and synchronized when not capturing.
        let custom = async_rt::RocmStream::new_with_driver(0, 0, Arc::clone(&drv)).expect("custom");
        let prev = async_rt::set_current_rocm_stream(custom.clone());
        let syncs_before = LOCAL_SYNCS.load(Ordering::Relaxed);
        // SAFETY: Mock kernel launch with empty params.
        unsafe {
            ctx.launch_cached_kernel(
                "tls_stream_test_kern",
                r#"extern "C" __global__ void tls_stream_test_kern() {}"#,
                &[],
                [1, 1, 1],
                [1, 1, 1],
                0,
                &mut [],
            )
            .expect("launch on custom TLS stream");
        }
        assert_eq!(
            LAST_LAUNCH_STREAM.load(Ordering::Relaxed),
            custom.raw_handle() as usize
        );
        assert_eq!(LOCAL_SYNCS.load(Ordering::Relaxed), syncs_before + 1);
        let _ = async_rt::set_current_rocm_stream(prev);

        // 2. HipGraph::capture_begin(None) installs capture stream in TLS, skips sync during capture,
        //    and restores previous TLS stream on capture_end.
        let before_cap_stream = async_rt::current_rocm_stream(0);
        assert!(before_cap_stream.is_default());
        let graph = async_rt::HipGraph::new_with_driver(0, Arc::clone(&drv));

        // Cross-device stream must be rejected with DeviceMismatch.
        let dev1_stream =
            async_rt::RocmStream::new_with_driver(1, 0, Arc::clone(&drv)).expect("dev1");
        assert!(matches!(
            graph.capture_begin(Some(&dev1_stream)),
            Err(FireError::DeviceMismatch(_))
        ));

        graph.capture_begin(None).expect("capture_begin(None)");
        let during_cap_stream = async_rt::current_rocm_stream(0);
        assert!(
            !during_cap_stream.is_default() && !during_cap_stream.raw_handle().is_null(),
            "capture_begin(None) must install non-default capture stream in TLS"
        );

        let syncs_during = LOCAL_SYNCS.load(Ordering::Relaxed);
        // SAFETY: Mock kernel launch with empty params during active capture.
        unsafe {
            ctx.launch_cached_kernel(
                "tls_stream_test_kern",
                r#"extern "C" __global__ void tls_stream_test_kern() {}"#,
                &[],
                [1, 1, 1],
                [1, 1, 1],
                0,
                &mut [],
            )
            .expect("launch during graph capture");
        }
        assert_eq!(
            LAST_LAUNCH_STREAM.load(Ordering::Relaxed),
            during_cap_stream.raw_handle() as usize,
            "kernel launch during capture must target the TLS capture stream"
        );
        assert_eq!(
            LOCAL_SYNCS.load(Ordering::Relaxed),
            syncs_during,
            "launch_cached_kernel must skip hipStreamSynchronize during active HipGraph capture"
        );

        graph.capture_end().expect("capture_end");
        assert_eq!(
            async_rt::current_rocm_stream(0),
            before_cap_stream,
            "capture_end must restore prior TLS stream"
        );

        let _ = std::fs::remove_dir_all(&cache_dir);
    }
}
