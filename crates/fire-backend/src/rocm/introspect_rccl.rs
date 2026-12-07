//! ROCm device introspection (`RocmDeviceProperties`, `rocm_mem_get_info`, rich
//! `RocmMemoryStats`), per-device ROCm RNG state table, optional ROCTX profiling runtime
//! (`libroctx64.so` / `roctx64.dll` with thread-local fallback stack), and optional
//! runtime-loaded AMD RCCL (`librccl.so` / `rccl.dll`) dynamic loader.
//!
//! Mirrors [`crate::cuda::introspect_nccl`] 1-to-1 with zero compile-time ROCm/RCCL SDK
//! dependencies and degrades cleanly without panicking on hosts lacking AMD ROCm drivers.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fmt;
use std::sync::{Mutex, OnceLock};

use fire_types::{FireError, FireResult, Generator};
use libloading::Library;

use crate::rocm::driver::{
    hip_check, hip_library_candidates, FnHipDeviceGetName, FnHipGetDeviceCount, FnHipMemGetInfo,
    HipError, HipStream, HIP_SUCCESS,
};

// ============================================================================
// 1. Device Properties & Runtime Memory Info (`hipDeviceGetAttribute`, `hipMemGetInfo`)
// ============================================================================

/// Fixed buffer size matching AMD `hipDeviceProp_t::name[256]`.
const DEVICE_NAME_BUF_LEN: usize = 256;

/// Defensive upper bound on driver-reported device counts.
const MAX_INTROSPECT_DEVICES: usize = 1024;

/// AMD HIP `hipDeviceAttributeMaxThreadsPerBlock` (from `hip_runtime_api.h`).
pub const HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 56;
/// AMD HIP `hipDeviceAttributeWarpSize` (from `hip_runtime_api.h`).
pub const HIP_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 87;
/// AMD HIP `hipDeviceAttributeMultiprocessorCount` (from `hip_runtime_api.h`).
pub const HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 63;
/// AMD HIP `hipDeviceAttributeComputeCapabilityMajor` (from `hip_runtime_api.h`).
pub const HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 23;
/// AMD HIP `hipDeviceAttributeComputeCapabilityMinor` (from `hip_runtime_api.h`).
pub const HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 61;

pub type FnHipDeviceGetAttribute =
    unsafe extern "C" fn(pi: *mut c_int, attr: c_int, device_id: c_int) -> HipError;
pub type FnHipDeviceTotalMem =
    unsafe extern "C" fn(bytes: *mut usize, device_id: c_int) -> HipError;
pub type FnHipGetDevice = unsafe extern "C" fn(device_id: *mut c_int) -> HipError;
pub type FnHipSetDevice = unsafe extern "C" fn(device_id: c_int) -> HipError;

/// Hardware capabilities and memory capacity of an AMD ROCm GPU (`torch.cuda.get_device_properties`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RocmDeviceProperties {
    /// Zero-based ROCm device ordinal (`rocm:<ordinal>`).
    pub ordinal: usize,
    /// Human-readable GPU product name.
    pub name: String,
    /// GCN/CDNA/RDNA architecture major version (e.g. `9` for MI300X, `11` for RX 7900 XTX).
    pub major: i32,
    /// GCN/CDNA/RDNA architecture minor version.
    pub minor: i32,
    /// Total global VRAM capacity in bytes.
    pub total_memory: u64,
    /// Number of Compute Units (multiprocessors).
    pub multi_processor_count: i32,
    /// Maximum threads per block/workgroup.
    pub max_threads_per_block: i32,
    /// Hardware wavefront size (`64` on CDNA/GCN, `32` on RDNA).
    pub warp_size: i32,
}

impl RocmDeviceProperties {
    /// Constructs a [`RocmDeviceProperties`] descriptor (useful for mock/synthetic devices).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ordinal: usize,
        name: impl Into<String>,
        major: i32,
        minor: i32,
        total_memory: u64,
        multi_processor_count: i32,
        max_threads_per_block: i32,
        warp_size: i32,
    ) -> Self {
        Self {
            ordinal,
            name: name.into(),
            major,
            minor,
            total_memory,
            multi_processor_count,
            max_threads_per_block,
            warp_size,
        }
    }
}

/// Resolved AMD HIP Runtime symbols used for device property & VRAM free/total queries.
#[derive(Clone, Copy)]
pub struct RocmIntrospectSymbols {
    pub hip_get_device_count: FnHipGetDeviceCount,
    pub hip_get_device: Option<FnHipGetDevice>,
    pub hip_set_device: Option<FnHipSetDevice>,
    pub hip_device_get_name: Option<FnHipDeviceGetName>,
    pub hip_device_total_mem: Option<FnHipDeviceTotalMem>,
    pub hip_device_get_attribute: Option<FnHipDeviceGetAttribute>,
    pub hip_mem_get_info: Option<FnHipMemGetInfo>,
}

impl fmt::Debug for RocmIntrospectSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RocmIntrospectSymbols")
            .field("has_get_device", &self.hip_get_device.is_some())
            .field("has_set_device", &self.hip_set_device.is_some())
            .field("has_device_name", &self.hip_device_get_name.is_some())
            .field("has_total_mem", &self.hip_device_total_mem.is_some())
            .field(
                "has_get_attribute",
                &self.hip_device_get_attribute.is_some(),
            )
            .field("has_mem_get_info", &self.hip_mem_get_info.is_some())
            .finish()
    }
}

struct LoadedRocmIntrospect {
    symbols: RocmIntrospectSymbols,
    _lib: Library,
}

macro_rules! load_rocm_introspect_sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: `$name` is a NUL-terminated AMD HIP / ROCTX / RCCL C symbol matching ABI `$ty`.
        // `Option<$ty>` + `lift_option` safely rejects null symbol addresses.
        unsafe { $lib.get::<Option<$ty>>($name) }
            .ok()
            .and_then(libloading::Symbol::lift_option)
            .map(|sym| *sym)
    }};
}

fn load_rocm_introspect_from_candidates(candidates: &[&str]) -> Option<LoadedRocmIntrospect> {
    let mut loaded = None;
    for name in candidates {
        // SAFETY: Attempting to load standard platform AMD HIP shared library by name;
        // failure is handled gracefully as unavailable.
        if let Ok(lib) = unsafe { Library::new(name) } {
            loaded = Some(lib);
            break;
        }
    }
    let lib = loaded?;

    let hip_get_device_count =
        load_rocm_introspect_sym!(lib, b"hipGetDeviceCount\0", FnHipGetDeviceCount)?;
    let hip_get_device = load_rocm_introspect_sym!(lib, b"hipGetDevice\0", FnHipGetDevice);
    let hip_set_device = load_rocm_introspect_sym!(lib, b"hipSetDevice\0", FnHipSetDevice);
    let hip_device_get_name =
        load_rocm_introspect_sym!(lib, b"hipDeviceGetName\0", FnHipDeviceGetName);
    let hip_device_total_mem =
        load_rocm_introspect_sym!(lib, b"hipDeviceTotalMem\0", FnHipDeviceTotalMem);
    let hip_device_get_attribute =
        load_rocm_introspect_sym!(lib, b"hipDeviceGetAttribute\0", FnHipDeviceGetAttribute);
    let hip_mem_get_info = load_rocm_introspect_sym!(lib, b"hipMemGetInfo\0", FnHipMemGetInfo);

    Some(LoadedRocmIntrospect {
        symbols: RocmIntrospectSymbols {
            hip_get_device_count,
            hip_get_device,
            hip_set_device,
            hip_device_get_name,
            hip_device_total_mem,
            hip_device_get_attribute,
            hip_mem_get_info,
        },
        _lib: lib,
    })
}

static ROCM_INTROSPECT_DRIVER: OnceLock<Option<LoadedRocmIntrospect>> = OnceLock::new();

fn loaded_rocm_introspect() -> Option<&'static LoadedRocmIntrospect> {
    ROCM_INTROSPECT_DRIVER
        .get_or_init(|| load_rocm_introspect_from_candidates(hip_library_candidates()))
        .as_ref()
}

fn mock_rocm_device_props_table() -> &'static Mutex<HashMap<usize, RocmDeviceProperties>> {
    static TABLE: OnceLock<Mutex<HashMap<usize, RocmDeviceProperties>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn mock_rocm_mem_info_table() -> &'static Mutex<HashMap<usize, (u64, u64)>> {
    static TABLE: OnceLock<Mutex<HashMap<usize, (u64, u64)>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Installs a mock [`RocmDeviceProperties`] entry for `props.ordinal` (test hook for non-AMD hosts).
pub fn install_mock_rocm_device_properties(
    props: RocmDeviceProperties,
) -> Option<RocmDeviceProperties> {
    mock_rocm_device_props_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(props.ordinal, props)
}

/// Removes any mock [`RocmDeviceProperties`] entry registered for `ordinal`.
pub fn remove_mock_rocm_device_properties(ordinal: usize) -> Option<RocmDeviceProperties> {
    mock_rocm_device_props_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&ordinal)
}

/// Installs a mock `(free_bytes, total_bytes)` response for [`rocm_mem_get_info`] on `ordinal`.
pub fn install_mock_rocm_mem_info(
    ordinal: usize,
    free_bytes: u64,
    total_bytes: u64,
) -> Option<(u64, u64)> {
    mock_rocm_mem_info_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(ordinal, (free_bytes, total_bytes))
}

/// Removes any mock `rocm_mem_get_info` response registered for `ordinal`.
pub fn remove_mock_rocm_mem_info(ordinal: usize) -> Option<(u64, u64)> {
    mock_rocm_mem_info_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&ordinal)
}

fn decode_c_name(buf: &[u8]) -> Option<String> {
    let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let s = String::from_utf8_lossy(&buf[..nul]).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

/// Queries [`RocmDeviceProperties`] for `ordinal` using pre-resolved AMD HIP symbols.
///
/// # Safety
/// Every function pointer in `symbols` must be a valid AMD HIP Runtime API entry point adhering
/// to the expected C-ABI signature for the duration of this call.
pub unsafe fn rocm_get_device_properties_with_symbols(
    ordinal: usize,
    symbols: &RocmIntrospectSymbols,
) -> FireResult<RocmDeviceProperties> {
    let mut raw_count: c_int = 0;
    // SAFETY: `hip_get_device_count` is valid and `&mut raw_count` is properly aligned.
    let count_res = unsafe { (symbols.hip_get_device_count)(&mut raw_count) };
    if count_res != HIP_SUCCESS || raw_count <= 0 {
        return Err(FireError::BackendUnavailable(
            "No AMD ROCm GPUs discovered on this host".into(),
        ));
    }

    let count = usize::try_from(raw_count)
        .unwrap_or(0)
        .min(MAX_INTROSPECT_DEVICES);
    if ordinal >= count {
        return Err(FireError::BackendUnavailable(format!(
            "ROCm device ordinal {ordinal} out of range (discovered {count} device(s))"
        )));
    }
    let ord_i32 = c_int::try_from(ordinal)
        .map_err(|_| FireError::InvalidArgument(format!("Invalid ROCm ordinal {ordinal}")))?;

    let mut name: Option<String> = None;
    if let Some(get_name) = symbols.hip_device_get_name {
        let mut name_buf = [0u8; DEVICE_NAME_BUF_LEN];
        // SAFETY: `name_buf` is a writable 256-byte buffer and `ord_i32` is in `0..count`.
        let name_res = unsafe {
            get_name(
                name_buf.as_mut_ptr().cast::<c_char>(),
                DEVICE_NAME_BUF_LEN as c_int,
                ord_i32,
            )
        };
        if name_res == HIP_SUCCESS {
            name = decode_c_name(&name_buf);
        }
    }
    let name = name.unwrap_or_else(|| format!("rocm:{ordinal}"));

    let total_memory = if let Some(total_fn) = symbols.hip_device_total_mem {
        let mut bytes: usize = 0;
        // SAFETY: `total_fn` is a valid `hipDeviceTotalMem` symbol and `&mut bytes` is valid.
        let rc = unsafe { total_fn(&mut bytes, ord_i32) };
        if rc == HIP_SUCCESS {
            bytes as u64
        } else {
            0
        }
    } else if let (Some(set_dev), Some(mem_info)) =
        (symbols.hip_set_device, symbols.hip_mem_get_info)
    {
        let prev_dev = symbols.hip_get_device.and_then(|get_dev| {
            let mut dev: c_int = 0;
            // SAFETY: `get_dev` is a valid `hipGetDevice` symbol and `&mut dev` is aligned.
            let rc = unsafe { get_dev(&mut dev) };
            (rc == HIP_SUCCESS).then_some(dev)
        });
        // SAFETY: `ord_i32` is in `0..count`.
        let set_rc = unsafe { set_dev(ord_i32) };
        let total_mem = if set_rc == HIP_SUCCESS {
            let mut free: usize = 0;
            let mut total: usize = 0;
            // SAFETY: Device `ord_i32` is bound above and output pointers are valid aligned `usize` references.
            let rc = unsafe { mem_info(&mut free, &mut total) };
            if rc == HIP_SUCCESS {
                total as u64
            } else {
                0
            }
        } else {
            0
        };
        if set_rc == HIP_SUCCESS {
            if let Some(prev) = prev_dev {
                if prev != ord_i32 {
                    // SAFETY: `prev` was reported as the prior active HIP device by `hipGetDevice`.
                    let _ = unsafe { set_dev(prev) };
                }
            }
        }
        total_mem
    } else {
        0
    };

    let query_attr = |attrib: c_int| -> Option<i32> {
        let f = symbols.hip_device_get_attribute?;
        let mut val: c_int = 0;
        // SAFETY: `f` is a valid `hipDeviceGetAttribute` pointer, `&mut val` is aligned, and `ord_i32` is in `0..count`.
        let rc = unsafe { f(&mut val, attrib, ord_i32) };
        (rc == HIP_SUCCESS).then_some(val)
    };

    let major = query_attr(HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).unwrap_or(9);
    let minor = query_attr(HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).unwrap_or(0);
    let multi_processor_count = query_attr(HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).unwrap_or(0);
    let max_threads_per_block =
        query_attr(HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK).unwrap_or(1024);
    let warp_size = query_attr(HIP_DEVICE_ATTRIBUTE_WARP_SIZE).unwrap_or(64);

    Ok(RocmDeviceProperties {
        ordinal,
        name,
        major,
        minor,
        total_memory,
        multi_processor_count,
        max_threads_per_block,
        warp_size,
    })
}

/// Queries hardware properties for `rocm:<ordinal>` (`torch.cuda.get_device_properties` parity).
///
/// Checks explicit test mocks first, then any live/test context installed in the ROCm context
/// registry (synthesizing coherent properties for host-RAM mock contexts), then the live AMD HIP
/// runtime; returns a clean [`FireError::BackendUnavailable`] when ROCm is unavailable.
pub fn rocm_get_device_properties(ordinal: usize) -> FireResult<RocmDeviceProperties> {
    if let Some(mock) = mock_rocm_device_props_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&ordinal)
        .cloned()
    {
        return Ok(mock);
    }

    if let Some(ctx) = crate::rocm::ops_dispatch::existing_test_rocm_context(ordinal)
        .or_else(|| crate::rocm::existing_rocm_context(ordinal))
    {
        if ctx.device_name().starts_with("Mock") {
            return Ok(RocmDeviceProperties {
                ordinal,
                name: ctx.device_name().to_string(),
                major: 9,
                minor: 4,
                total_memory: ctx.total_mem_bytes() as u64,
                multi_processor_count: 64,
                max_threads_per_block: 1024,
                warp_size: 64,
            });
        }
    }

    let Some(loaded) = loaded_rocm_introspect() else {
        return Err(FireError::BackendUnavailable(format!(
            "AMD ROCm HIP runtime is not available to query device properties for rocm:{ordinal}"
        )));
    };
    // SAFETY: `loaded.symbols` were resolved non-null from `loaded._lib`, which lives `'static`.
    unsafe { rocm_get_device_properties_with_symbols(ordinal, &loaded.symbols) }
}

/// Queries `(free_bytes, total_bytes)` on the active AMD HIP device using `symbols`.
///
/// # Safety
/// Function pointers in `symbols` must be valid AMD HIP Runtime API symbols and a valid HIP
/// device must be selected via `hipSetDevice` when invoking real driver symbols.
pub unsafe fn rocm_mem_get_info_with_symbols(
    symbols: &RocmIntrospectSymbols,
) -> FireResult<(u64, u64)> {
    let Some(f) = symbols.hip_mem_get_info else {
        return Err(FireError::BackendUnavailable(
            "AMD HIP symbol 'hipMemGetInfo' is unavailable".into(),
        ));
    };
    let mut free: usize = 0;
    let mut total: usize = 0;
    // SAFETY: `f` is a valid `hipMemGetInfo` function pointer and output pointers are aligned.
    let rc = unsafe { f(&mut free, &mut total) };
    hip_check(rc, "hipMemGetInfo")?;
    Ok((free as u64, total as u64))
}

/// Queries `(free_bytes, total_bytes)` global VRAM for `rocm:<ordinal>` (`hipMemGetInfo` parity).
///
/// Honors mock hooks and test-installed mock contexts cleanly, binds the device and queries
/// `hipMemGetInfo` on live AMD GPUs, and returns [`FireError::BackendUnavailable`] cleanly when
/// no AMD ROCm driver or mock is available.
pub fn rocm_mem_get_info(ordinal: usize) -> FireResult<(u64, u64)> {
    if let Some(&pair) = mock_rocm_mem_info_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&ordinal)
    {
        return Ok(pair);
    }

    if let Some(ctx) = crate::rocm::ops_dispatch::existing_test_rocm_context(ordinal)
        .or_else(|| crate::rocm::existing_rocm_context(ordinal))
    {
        if ctx.device_name().starts_with("Mock") {
            let total = ctx.total_mem_bytes() as u64;
            let snap = ctx.memory_stats();
            let reserved = snap.active_bytes.saturating_add(snap.reserved_pooled_bytes) as u64;
            let free = total.saturating_sub(reserved);
            return Ok((free, total));
        }
        ctx.handle.set_device()?;
        if let Some(f) = ctx.handle.driver.symbols.hip_mem_get_info {
            let mut free: usize = 0;
            let mut total: usize = 0;
            // SAFETY: Device is bound via `hipSetDevice` and output pointers are valid.
            let rc = unsafe { f(&mut free, &mut total) };
            hip_check(rc, "hipMemGetInfo")?;
            return Ok((free as u64, total as u64));
        }
    }

    let Some(loaded) = loaded_rocm_introspect() else {
        return Err(FireError::BackendUnavailable(format!(
            "AMD ROCm HIP runtime is not available to query mem_get_info for rocm:{ordinal}"
        )));
    };
    let ctx = crate::rocm::rocm_context_for_ordinal(ordinal)?;
    ctx.handle.set_device()?;
    // SAFETY: `rocm:<ordinal>` is bound above and `loaded._lib` is `'static`.
    unsafe { rocm_mem_get_info_with_symbols(&loaded.symbols) }
}

// ============================================================================
// 2. Rich `RocmMemoryStats`, Peak Reset & Summary
// ============================================================================

/// Detailed per-device ROCm allocator memory telemetry (`torch.cuda.memory_stats` parity).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RocmMemoryStats {
    /// Currently allocated (active) VRAM bytes.
    pub allocated_bytes_current: u64,
    /// Peak allocated VRAM bytes since context creation or last peak reset.
    pub allocated_bytes_peak: u64,
    /// Total VRAM bytes currently reserved from the HIP runtime (active + pooled slabs).
    pub reserved_bytes_current: u64,
    /// Peak reserved VRAM bytes since context creation or last peak reset.
    pub reserved_bytes_peak: u64,
    /// Cumulative number of VRAM allocation calls.
    pub num_allocs: u64,
    /// Cumulative number of observed VRAM free events.
    pub num_frees: u64,
}

#[derive(Debug, Default)]
struct RocmMemMeta {
    ctx_identity: usize,
    reserved_peak: u64,
    last_active: u64,
    observed_frees: u64,
}

fn rocm_mem_meta_table() -> &'static Mutex<HashMap<usize, RocmMemMeta>> {
    static TABLE: OnceLock<Mutex<HashMap<usize, RocmMemMeta>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Returns rich VRAM allocator statistics for `rocm:<ordinal>`.
///
/// Returns zeroed [`RocmMemoryStats`] safely when `rocm:<ordinal>` has not been initialized.
pub fn rocm_memory_stats(ordinal: usize) -> RocmMemoryStats {
    let Some(ctx) = crate::rocm::ops_dispatch::existing_test_rocm_context(ordinal)
        .or_else(|| crate::rocm::existing_rocm_context(ordinal))
    else {
        return RocmMemoryStats::default();
    };
    let mut table = rocm_mem_meta_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let snap = ctx.memory_stats();
    let allocated_current = snap.active_bytes as u64;
    let allocated_peak = snap.peak_active_bytes as u64;
    let reserved_current = snap.active_bytes.saturating_add(snap.reserved_pooled_bytes) as u64;
    let num_allocs = snap.alloc_calls;
    let ctx_id = std::sync::Arc::as_ptr(&ctx) as usize;

    let entry = table.entry(ordinal).or_default();
    if entry.ctx_identity != ctx_id {
        entry.ctx_identity = ctx_id;
        entry.reserved_peak = reserved_current.max(allocated_peak);
        entry.last_active = allocated_current;
        entry.observed_frees = snap.pool_hits;
    } else {
        entry.reserved_peak = entry
            .reserved_peak
            .max(reserved_current)
            .max(allocated_peak);
        if allocated_current < entry.last_active {
            entry.observed_frees = entry.observed_frees.saturating_add(1);
        }
        entry.last_active = allocated_current;
    }

    if allocated_current == 0 && num_allocs > 0 {
        entry.observed_frees = entry.observed_frees.max(num_allocs);
    } else if snap.reserved_pooled_bytes > 0 && num_allocs > 0 {
        entry.observed_frees = entry.observed_frees.max(1);
    }
    entry.observed_frees = entry.observed_frees.max(snap.pool_hits).min(num_allocs);

    RocmMemoryStats {
        allocated_bytes_current: allocated_current,
        allocated_bytes_peak: allocated_peak,
        reserved_bytes_current: reserved_current,
        reserved_bytes_peak: entry.reserved_peak,
        num_allocs,
        num_frees: entry.observed_frees,
    }
}

/// Resets peak allocated and peak reserved VRAM telemetry for `rocm:<ordinal>`.
pub fn rocm_reset_peak_memory_stats(ordinal: usize) {
    let mut table = rocm_mem_meta_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(ctx) = crate::rocm::ops_dispatch::existing_test_rocm_context(ordinal)
        .or_else(|| crate::rocm::existing_rocm_context(ordinal))
    {
        ctx.reset_peak_memory();
        let snap = ctx.memory_stats();
        let allocated_current = snap.active_bytes as u64;
        let reserved_current = snap.active_bytes.saturating_add(snap.reserved_pooled_bytes) as u64;
        let ctx_id = std::sync::Arc::as_ptr(&ctx) as usize;
        let entry = table.entry(ordinal).or_default();
        if entry.ctx_identity == ctx_id && allocated_current < entry.last_active {
            entry.observed_frees = entry.observed_frees.saturating_add(1);
        } else if entry.ctx_identity != ctx_id {
            entry.observed_frees = snap.pool_hits;
        }
        entry.ctx_identity = ctx_id;
        entry.reserved_peak = reserved_current.max(allocated_current);
        entry.last_active = allocated_current;
    } else {
        table.remove(&ordinal);
    }
}

fn format_bytes_human(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB ({bytes} B)", b / GIB)
    } else if b >= MIB {
        format!("{:.2} MiB ({bytes} B)", b / MIB)
    } else if b >= KIB {
        format!("{:.2} KiB ({bytes} B)", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Formats a PyTorch-style human-readable memory usage summary table for `rocm:<ordinal>`.
pub fn rocm_memory_summary(ordinal: usize) -> String {
    let stats = rocm_memory_stats(ordinal);
    let dev_name = crate::rocm::ops_dispatch::existing_test_rocm_context(ordinal)
        .or_else(|| crate::rocm::existing_rocm_context(ordinal))
        .map(|ctx| ctx.device_name().to_string())
        .unwrap_or_else(|| crate::rocm::rocm_device_name(ordinal));

    format!(
        "|===========================================================================|\n\
         |                  Fire ROCm Memory Summary (rocm:{ordinal})                |\n\
         | Device: {dev_name}\n\
         |---------------------------------------------------------------------------|\n\
         | Metric                     | Current                | Peak                |\n\
         |----------------------------|------------------------|---------------------|\n\
         | Allocated memory           | {:<22} | {:<19} |\n\
         | Reserved memory            | {:<22} | {:<19} |\n\
         |---------------------------------------------------------------------------|\n\
         | Allocation calls: {}   | Observed frees: {}\n\
         |===========================================================================|",
        format_bytes_human(stats.allocated_bytes_current),
        format_bytes_human(stats.allocated_bytes_peak),
        format_bytes_human(stats.reserved_bytes_current),
        format_bytes_human(stats.reserved_bytes_peak),
        stats.num_allocs,
        stats.num_frees,
    )
}

// ============================================================================
// 3. Per-Device ROCm RNG State Table (`Mutex<HashMap<usize, Generator>>`)
// ============================================================================

/// Serialized ROCm RNG state byte length: `seed (u64 LE) || state (u64 LE)` (matches `fire_types`).
pub const ROCM_RNG_STATE_BYTES: usize = 16;

struct RocmRngTable {
    generators: HashMap<usize, Generator>,
    default_seed: u64,
}

impl RocmRngTable {
    fn new() -> Self {
        Self {
            generators: HashMap::new(),
            default_seed: 0,
        }
    }

    fn get_or_create(&mut self, ordinal: usize) -> &mut Generator {
        let seed = self.default_seed;
        self.generators
            .entry(ordinal)
            .or_insert_with(|| Generator::new(seed))
    }
}

fn rocm_rng_table() -> &'static Mutex<RocmRngTable> {
    static TABLE: OnceLock<Mutex<RocmRngTable>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(RocmRngTable::new()))
}

#[inline]
fn encode_generator_state(gen: &Generator) -> Vec<u8> {
    let mut out = Vec::with_capacity(ROCM_RNG_STATE_BYTES);
    out.extend_from_slice(&gen.initial_seed().to_le_bytes());
    out.extend_from_slice(&gen.get_state().to_le_bytes());
    out
}

#[inline]
fn decode_generator_state(state: &[u8]) -> FireResult<(u64, u64)> {
    if state.len() != ROCM_RNG_STATE_BYTES {
        return Err(FireError::InvalidArgument(format!(
            "ROCm RNG state must contain exactly {ROCM_RNG_STATE_BYTES} bytes, got {}",
            state.len()
        )));
    }
    let mut seed_buf = [0u8; 8];
    let mut st_buf = [0u8; 8];
    seed_buf.copy_from_slice(&state[0..8]);
    st_buf.copy_from_slice(&state[8..16]);
    Ok((u64::from_le_bytes(seed_buf), u64::from_le_bytes(st_buf)))
}

/// Seeds the ROCm PRNG for `rocm:<ordinal>`.
pub fn rocm_manual_seed(ordinal: usize, seed: u64) {
    let mut guard = rocm_rng_table().lock().unwrap_or_else(|e| e.into_inner());
    guard.get_or_create(ordinal).manual_seed(seed);
}

/// Seeds the ROCm PRNG across all discovered and active ROCm devices.
///
/// Also updates the default seed inherited by any ordinal initialized subsequently.
pub fn rocm_manual_seed_all(seed: u64) {
    let dev_count = crate::rocm::rocm_device_count();
    let active_ordinals: Vec<usize> = crate::rocm::existing_rocm_contexts()
        .into_iter()
        .map(|ctx| ctx.ordinal())
        .collect();

    let mut guard = rocm_rng_table().lock().unwrap_or_else(|e| e.into_inner());
    guard.default_seed = seed;
    for gen in guard.generators.values_mut() {
        gen.manual_seed(seed);
    }
    for ord in 0..dev_count {
        guard.get_or_create(ord).manual_seed(seed);
    }
    for ord in active_ordinals {
        guard.get_or_create(ord).manual_seed(seed);
    }
}

/// Returns the initial seed for `rocm:<ordinal>`.
pub fn rocm_initial_seed(ordinal: usize) -> u64 {
    let mut guard = rocm_rng_table().lock().unwrap_or_else(|e| e.into_inner());
    guard.get_or_create(ordinal).initial_seed()
}

/// Executes `f` with mutable access to `rocm:<ordinal>`'s deterministic [`Generator`].
pub fn with_rocm_rng<F, R>(ordinal: usize, f: F) -> R
where
    F: FnOnce(&mut Generator) -> R,
{
    let mut guard = rocm_rng_table().lock().unwrap_or_else(|e| e.into_inner());
    f(guard.get_or_create(ordinal))
}

/// Captures the 16-byte serialized RNG state of `rocm:<ordinal>`.
pub fn rocm_get_rng_state(ordinal: usize) -> Vec<u8> {
    let mut guard = rocm_rng_table().lock().unwrap_or_else(|e| e.into_inner());
    encode_generator_state(guard.get_or_create(ordinal))
}

/// Restores the 16-byte serialized RNG state of `rocm:<ordinal>`.
pub fn rocm_set_rng_state(ordinal: usize, state: &[u8]) -> FireResult<()> {
    let (seed, st) = decode_generator_state(state)?;
    let mut guard = rocm_rng_table().lock().unwrap_or_else(|e| e.into_inner());
    let gen = guard.get_or_create(ordinal);
    gen.manual_seed(seed);
    gen.set_state(st);
    Ok(())
}

/// Captures serialized 16-byte RNG states for all discovered/active ROCm ordinals.
pub fn rocm_get_rng_state_all() -> Vec<Vec<u8>> {
    let dev_count = crate::rocm::rocm_device_count();
    let active_max = crate::rocm::existing_rocm_contexts()
        .into_iter()
        .map(|ctx| ctx.ordinal().saturating_add(1))
        .max()
        .unwrap_or(0);

    let guard = rocm_rng_table().lock().unwrap_or_else(|e| e.into_inner());
    let table_max = guard
        .generators
        .keys()
        .copied()
        .map(|o| o.saturating_add(1))
        .max()
        .unwrap_or(0);
    let count = dev_count.max(active_max).max(table_max);
    let default_state = encode_generator_state(&Generator::new(guard.default_seed));
    let mut states = Vec::with_capacity(count);
    for ord in 0..count {
        if let Some(gen) = guard.generators.get(&ord) {
            states.push(encode_generator_state(gen));
        } else {
            states.push(default_state.clone());
        }
    }
    states
}

/// Atomically restores serialized 16-byte RNG states across ordinals `0..states.len()`.
pub fn rocm_set_rng_state_all(states: &[&[u8]]) -> FireResult<()> {
    let mut decoded = Vec::with_capacity(states.len());
    for s in states {
        decoded.push(decode_generator_state(s)?);
    }
    let mut guard = rocm_rng_table().lock().unwrap_or_else(|e| e.into_inner());
    for (ord, (seed, st)) in decoded.into_iter().enumerate() {
        let gen = guard.get_or_create(ord);
        gen.manual_seed(seed);
        gen.set_state(st);
    }
    Ok(())
}

// ============================================================================
// 4. ROCTX Runtime Wrapper (`libroctx64.so` / `roctx64.dll`)
// ============================================================================

pub type FnRoctxRangePushA = unsafe extern "C" fn(message: *const c_char) -> c_int;
pub type FnRoctxRangePop = unsafe extern "C" fn() -> c_int;
pub type FnRoctxMarkA = unsafe extern "C" fn(message: *const c_char);

/// Resolved AMD ROCm TX (ROCTX) C-ABI symbol table.
#[derive(Clone, Copy)]
pub struct RoctxSymbols {
    pub roctx_range_push_a: FnRoctxRangePushA,
    pub roctx_range_pop: FnRoctxRangePop,
    pub roctx_mark_a: FnRoctxMarkA,
}

impl fmt::Debug for RoctxSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RoctxSymbols").finish_non_exhaustive()
    }
}

/// Owned ROCTX shared library handle paired with resolved range/mark function pointers.
pub struct LoadedRoctx {
    symbols: RoctxSymbols,
    _lib: Option<Library>,
}

impl fmt::Debug for LoadedRoctx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedRoctx")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .finish()
    }
}

/// Returns platform-standard AMD ROCTX shared library filenames.
pub fn roctx_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["roctx64.dll", "libroctx64.dll"]
    }
    #[cfg(target_os = "linux")]
    {
        &[
            "librocprofiler-sdk-roctx.so.1",
            "librocprofiler-sdk-roctx.so",
            "libroctx64.so.4",
            "libroctx64.so.1",
            "libroctx64.so",
        ]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        &[
            "librocprofiler-sdk-roctx.so.1",
            "librocprofiler-sdk-roctx.so",
            "libroctx64.so.4",
            "libroctx64.so.1",
            "libroctx64.so",
        ]
    }
}

impl LoadedRoctx {
    /// Attempts to dynamically load ROCTX from platform-standard shared libraries.
    pub fn try_load() -> Option<Self> {
        Self::try_load_from_candidates(roctx_library_candidates())
    }

    /// Attempts to dynamically load ROCTX from `candidates`.
    pub fn try_load_from_candidates(candidates: &[&str]) -> Option<Self> {
        let mut loaded = None;
        for name in candidates {
            // SAFETY: Attempting to load optional AMD ROCTX shared library by filename;
            // absence cleanly activates the thread-local fallback stack.
            if let Ok(lib) = unsafe { Library::new(name) } {
                loaded = Some(lib);
                break;
            }
        }
        let lib = loaded?;
        let roctx_range_push_a =
            load_rocm_introspect_sym!(lib, b"roctxRangePushA\0", FnRoctxRangePushA)?;
        let roctx_range_pop = load_rocm_introspect_sym!(lib, b"roctxRangePop\0", FnRoctxRangePop)?;
        let roctx_mark_a = load_rocm_introspect_sym!(lib, b"roctxMarkA\0", FnRoctxMarkA)?;
        Some(Self {
            symbols: RoctxSymbols {
                roctx_range_push_a,
                roctx_range_pop,
                roctx_mark_a,
            },
            _lib: Some(lib),
        })
    }

    /// Constructs a [`LoadedRoctx`] from injected symbols (for unit tests).
    ///
    /// # Safety
    /// Every function pointer in `symbols` must be a valid ROCTX C-ABI entry point that remains
    /// valid for the entire lifetime of the returned [`LoadedRoctx`].
    pub unsafe fn from_symbols(symbols: RoctxSymbols) -> Self {
        Self {
            symbols,
            _lib: None,
        }
    }

    /// Pushes a range via this ROCTX handle.
    pub fn range_push(&self, msg: &str) -> i32 {
        let c_msg = sanitize_c_string(msg);
        // SAFETY: `self.symbols.roctx_range_push_a` is valid and `c_msg` is NUL-terminated.
        unsafe { (self.symbols.roctx_range_push_a)(c_msg.as_ptr()) }
    }

    /// Pops a range via this ROCTX handle.
    pub fn range_pop(&self) -> i32 {
        // SAFETY: `self.symbols.roctx_range_pop` is a valid no-argument C-ABI symbol.
        unsafe { (self.symbols.roctx_range_pop)() }
    }

    /// Emits an instantaneous marker via this ROCTX handle.
    pub fn mark(&self, msg: &str) {
        let c_msg = sanitize_c_string(msg);
        // SAFETY: `self.symbols.roctx_mark_a` is valid and `c_msg` is NUL-terminated.
        unsafe { (self.symbols.roctx_mark_a)(c_msg.as_ptr()) };
    }
}

fn sanitize_c_string(msg: &str) -> CString {
    match CString::new(msg) {
        Ok(s) => s,
        Err(_) => {
            let clean: Vec<u8> = msg.bytes().filter(|&b| b != 0).collect();
            CString::new(clean).unwrap_or_default()
        }
    }
}

static ROCTX_CACHE: OnceLock<Option<LoadedRoctx>> = OnceLock::new();

fn loaded_roctx() -> Option<&'static LoadedRoctx> {
    ROCTX_CACHE.get_or_init(LoadedRoctx::try_load).as_ref()
}

thread_local! {
    static ROCTX_TLS_STACK: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static ROCTX_TLS_MARK_COUNT: RefCell<u64> = const { RefCell::new(0) };
}

/// Returns `true` if the native AMD ROCTX library (`libroctx64.so` / `roctx64.dll`) was loaded.
pub fn roctx_is_available() -> bool {
    loaded_roctx().is_some()
}

/// Returns the current thread-local ROCTX range nesting depth.
pub fn roctx_current_depth() -> usize {
    ROCTX_TLS_STACK.try_with(|s| s.borrow().len()).unwrap_or(0)
}

/// Pushes a named ROCTX profiling range onto the calling thread's stack.
///
/// Returns the zero-based depth of the started range (`0` for outermost, `1` for first nested, ...).
/// Works safely via a thread-local fallback stack even when ROCm TX is absent.
pub fn roctx_range_push(msg: &str) -> i32 {
    let fallback_depth = ROCTX_TLS_STACK
        .try_with(|cell| {
            let mut stack = cell.borrow_mut();
            let depth = stack.len();
            stack.push(msg.to_string());
            i32::try_from(depth).unwrap_or(i32::MAX)
        })
        .unwrap_or(0);
    if let Some(roctx) = loaded_roctx() {
        roctx.range_push(msg)
    } else {
        fallback_depth
    }
}

/// Pops the most recent ROCTX profiling range on the calling thread.
///
/// Returns the zero-based depth of the ended range, or `-1` if the range stack is empty.
pub fn roctx_range_pop() -> i32 {
    let fallback_depth = ROCTX_TLS_STACK
        .try_with(|cell| {
            let mut stack = cell.borrow_mut();
            if stack.pop().is_some() {
                i32::try_from(stack.len()).unwrap_or(i32::MAX)
            } else {
                -1
            }
        })
        .unwrap_or(-1);
    if let Some(roctx) = loaded_roctx() {
        roctx.range_pop()
    } else {
        fallback_depth
    }
}

/// Emits an instantaneous ROCTX profiling marker (always safe even without `libroctx64`).
pub fn roctx_mark(msg: &str) {
    let _ = ROCTX_TLS_MARK_COUNT.try_with(|cell| {
        let mut c = cell.borrow_mut();
        *c = c.saturating_add(1);
    });
    if let Some(roctx) = loaded_roctx() {
        roctx.mark(msg);
    }
}

// ============================================================================
// 5. Optional AMD RCCL (`librccl.so` / `rccl.dll`) Dynamic Loader
// ============================================================================

/// RCCL / NCCL status code (`ncclResult_t`); `0` (`RCCL_SUCCESS`) indicates success.
pub type RcclResult = c_int;

/// Opaque RCCL communicator handle (`ncclComm_t`).
pub type RcclComm = *mut c_void;

/// RCCL element data type enum (`ncclDataType_t`).
pub type RcclDataType = c_int;

/// RCCL collective reduction operator enum (`ncclRedOp_t`).
pub type RcclRedOp = c_int;

/// RCCL success status (`ncclSuccess`).
pub const RCCL_SUCCESS: RcclResult = 0;

/// Fixed-size 128-byte RCCL unique communicator rendezvous ID (`ncclUniqueId`).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct RcclUniqueId {
    pub internal: [c_char; 128],
}

impl Default for RcclUniqueId {
    fn default() -> Self {
        Self { internal: [0; 128] }
    }
}

impl fmt::Debug for RcclUniqueId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RcclUniqueId")
            .field("len", &self.internal.len())
            .finish()
    }
}

// --- AMD RCCL (NCCL-compatible) C-ABI function pointer signatures ---

pub type FnRcclGetVersion = unsafe extern "C" fn(version: *mut c_int) -> RcclResult;
pub type FnRcclGetUniqueId = unsafe extern "C" fn(unique_id: *mut RcclUniqueId) -> RcclResult;
pub type FnRcclCommInitRank = unsafe extern "C" fn(
    comm: *mut RcclComm,
    nranks: c_int,
    comm_id: RcclUniqueId,
    rank: c_int,
) -> RcclResult;
pub type FnRcclCommDestroy = unsafe extern "C" fn(comm: RcclComm) -> RcclResult;
pub type FnRcclAllReduce = unsafe extern "C" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    count: usize,
    datatype: RcclDataType,
    op: RcclRedOp,
    comm: RcclComm,
    stream: HipStream,
) -> RcclResult;
pub type FnRcclBroadcast = unsafe extern "C" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    count: usize,
    datatype: RcclDataType,
    root: c_int,
    comm: RcclComm,
    stream: HipStream,
) -> RcclResult;
pub type FnRcclAllGather = unsafe extern "C" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    sendcount: usize,
    datatype: RcclDataType,
    comm: RcclComm,
    stream: HipStream,
) -> RcclResult;
pub type FnRcclReduceScatter = unsafe extern "C" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    recvcount: usize,
    datatype: RcclDataType,
    op: RcclRedOp,
    comm: RcclComm,
    stream: HipStream,
) -> RcclResult;
pub type FnRcclSend = unsafe extern "C" fn(
    sendbuff: *const c_void,
    count: usize,
    datatype: RcclDataType,
    peer: c_int,
    comm: RcclComm,
    stream: HipStream,
) -> RcclResult;
pub type FnRcclRecv = unsafe extern "C" fn(
    recvbuff: *mut c_void,
    count: usize,
    datatype: RcclDataType,
    peer: c_int,
    comm: RcclComm,
    stream: HipStream,
) -> RcclResult;
pub type FnRcclGroupStart = unsafe extern "C" fn() -> RcclResult;
pub type FnRcclGroupEnd = unsafe extern "C" fn() -> RcclResult;

/// Runtime availability, version, and collective symbol capability summary for AMD RCCL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RcclCapabilities {
    pub available: bool,
    pub version: Option<i32>,
    pub has_all_reduce: bool,
    pub has_broadcast: bool,
    pub has_all_gather: bool,
    pub has_reduce_scatter: bool,
    pub has_p2p: bool,
    pub has_group: bool,
}

/// Resolved AMD RCCL C-ABI function pointer table.
#[derive(Clone, Copy)]
pub struct RcclSymbols {
    pub nccl_get_version: FnRcclGetVersion,
    pub nccl_get_unique_id: FnRcclGetUniqueId,
    pub nccl_comm_init_rank: FnRcclCommInitRank,
    pub nccl_comm_destroy: FnRcclCommDestroy,
    pub nccl_all_reduce: Option<FnRcclAllReduce>,
    pub nccl_broadcast: Option<FnRcclBroadcast>,
    pub nccl_all_gather: Option<FnRcclAllGather>,
    pub nccl_reduce_scatter: Option<FnRcclReduceScatter>,
    pub nccl_send: Option<FnRcclSend>,
    pub nccl_recv: Option<FnRcclRecv>,
    pub nccl_group_start: Option<FnRcclGroupStart>,
    pub nccl_group_end: Option<FnRcclGroupEnd>,
}

impl RcclSymbols {
    /// Queries the RCCL runtime version integer via `ncclGetVersion` (e.g. `22105` for 2.21.5).
    ///
    /// # Safety
    /// `self.nccl_get_version` must be a valid RCCL `ncclGetVersion` C-ABI function pointer for
    /// the duration of this call.
    pub unsafe fn query_version(&self) -> Option<i32> {
        let mut ver: c_int = 0;
        // SAFETY: Caller guarantees `self.nccl_get_version` is valid and `&mut ver` is aligned.
        let rc = unsafe { (self.nccl_get_version)(&mut ver) };
        (rc == RCCL_SUCCESS && ver > 0).then_some(ver)
    }

    /// Summarizes which RCCL collective and point-to-point entry points are available.
    ///
    /// # Safety
    /// `self.nccl_get_version` must be a valid RCCL `ncclGetVersion` C-ABI function pointer for
    /// the duration of this call.
    pub unsafe fn capabilities(&self) -> RcclCapabilities {
        RcclCapabilities {
            available: true,
            // SAFETY: Forwarded from caller's precondition on `self.nccl_get_version`.
            version: unsafe { self.query_version() },
            has_all_reduce: self.nccl_all_reduce.is_some(),
            has_broadcast: self.nccl_broadcast.is_some(),
            has_all_gather: self.nccl_all_gather.is_some(),
            has_reduce_scatter: self.nccl_reduce_scatter.is_some(),
            has_p2p: self.nccl_send.is_some() && self.nccl_recv.is_some(),
            has_group: self.nccl_group_start.is_some() && self.nccl_group_end.is_some(),
        }
    }
}

impl fmt::Debug for RcclSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RcclSymbols")
            .field("has_all_reduce", &self.nccl_all_reduce.is_some())
            .field("has_broadcast", &self.nccl_broadcast.is_some())
            .field("has_all_gather", &self.nccl_all_gather.is_some())
            .field("has_reduce_scatter", &self.nccl_reduce_scatter.is_some())
            .field("has_send", &self.nccl_send.is_some())
            .field("has_recv", &self.nccl_recv.is_some())
            .field("has_group_start", &self.nccl_group_start.is_some())
            .field("has_group_end", &self.nccl_group_end.is_some())
            .finish()
    }
}

/// Owned AMD RCCL shared library handle paired with resolved RCCL symbols.
pub struct RcclLib {
    symbols: RcclSymbols,
    _lib: Option<Library>,
}

impl fmt::Debug for RcclLib {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RcclLib")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .field("symbols", &self.symbols)
            .finish()
    }
}

/// Returns platform-standard AMD RCCL shared library filenames (`librccl.so` / `rccl.dll`).
pub fn rccl_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["rccl.dll", "librccl.dll"]
    }
    #[cfg(target_os = "linux")]
    {
        &["librccl.so.1", "librccl.so"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        &["librccl.so.1", "librccl.so"]
    }
}

impl RcclLib {
    /// Attempts to dynamically load AMD RCCL from platform-standard shared library names.
    pub fn try_load() -> Option<Self> {
        Self::try_load_from_candidates(rccl_library_candidates())
    }

    /// Attempts to dynamically load AMD RCCL from `candidates` and resolve symbols.
    pub fn try_load_from_candidates(candidates: &[&str]) -> Option<Self> {
        let mut loaded = None;
        for name in candidates {
            // SAFETY: Loading optional AMD RCCL shared library by standard filename;
            // absence cleanly returns `None`.
            if let Ok(lib) = unsafe { Library::new(name) } {
                loaded = Some(lib);
                break;
            }
        }
        let lib = loaded?;

        let nccl_get_version =
            load_rocm_introspect_sym!(lib, b"ncclGetVersion\0", FnRcclGetVersion)?;
        let nccl_get_unique_id =
            load_rocm_introspect_sym!(lib, b"ncclGetUniqueId\0", FnRcclGetUniqueId)?;
        let nccl_comm_init_rank =
            load_rocm_introspect_sym!(lib, b"ncclCommInitRank\0", FnRcclCommInitRank)?;
        let nccl_comm_destroy =
            load_rocm_introspect_sym!(lib, b"ncclCommDestroy\0", FnRcclCommDestroy)?;

        let symbols = RcclSymbols {
            nccl_get_version,
            nccl_get_unique_id,
            nccl_comm_init_rank,
            nccl_comm_destroy,
            nccl_all_reduce: load_rocm_introspect_sym!(lib, b"ncclAllReduce\0", FnRcclAllReduce),
            nccl_broadcast: load_rocm_introspect_sym!(lib, b"ncclBroadcast\0", FnRcclBroadcast),
            nccl_all_gather: load_rocm_introspect_sym!(lib, b"ncclAllGather\0", FnRcclAllGather),
            nccl_reduce_scatter: load_rocm_introspect_sym!(
                lib,
                b"ncclReduceScatter\0",
                FnRcclReduceScatter
            ),
            nccl_send: load_rocm_introspect_sym!(lib, b"ncclSend\0", FnRcclSend),
            nccl_recv: load_rocm_introspect_sym!(lib, b"ncclRecv\0", FnRcclRecv),
            nccl_group_start: load_rocm_introspect_sym!(lib, b"ncclGroupStart\0", FnRcclGroupStart),
            nccl_group_end: load_rocm_introspect_sym!(lib, b"ncclGroupEnd\0", FnRcclGroupEnd),
        };

        Some(Self {
            symbols,
            _lib: Some(lib),
        })
    }

    /// Constructs an [`RcclLib`] from an injected symbol table (for unit tests).
    ///
    /// # Safety
    /// Every function pointer in `symbols` must be a valid RCCL C-ABI entry point that remains
    /// valid for the entire lifetime of the returned [`RcclLib`].
    pub unsafe fn from_symbols(symbols: RcclSymbols) -> Self {
        Self {
            symbols,
            _lib: None,
        }
    }

    /// Queries the RCCL runtime version integer for this instance.
    #[inline]
    pub fn version(&self) -> Option<i32> {
        // SAFETY: `self.symbols` is private and can only come from `try_load*` (backed by `_lib`)
        // or `unsafe fn from_symbols`, so `nccl_get_version` is valid for `&self`.
        unsafe { self.symbols.query_version() }
    }

    /// Returns the collective capability summary for this loaded RCCL instance.
    #[inline]
    pub fn capabilities(&self) -> RcclCapabilities {
        // SAFETY: `self.symbols` is private and guaranteed valid for `&self`.
        unsafe { self.symbols.capabilities() }
    }
}

/// Converts a raw RCCL status code (`ncclResult_t`) into `FireResult<()>`.
#[inline]
pub fn rccl_check(status: RcclResult, op: &str) -> FireResult<()> {
    if status == RCCL_SUCCESS {
        Ok(())
    } else {
        Err(FireError::BackendError(format!(
            "RCCL '{op}' failed with ncclResult_t {status}"
        )))
    }
}

static RCCL_CACHE: OnceLock<Option<RcclLib>> = OnceLock::new();

/// Returns the cached process-wide [`RcclLib`] handle, if RCCL was dynamically loaded.
pub fn loaded_rccl() -> Option<&'static RcclLib> {
    RCCL_CACHE.get_or_init(RcclLib::try_load).as_ref()
}

/// Returns `true` if AMD RCCL (`librccl.so` / `rccl.dll`) is dynamically available.
pub fn rccl_is_available() -> bool {
    loaded_rccl().is_some()
}

/// Returns the runtime RCCL version integer (e.g. `22105` for 2.21.5), or `None` if unavailable.
pub fn rccl_version() -> Option<i32> {
    loaded_rccl().and_then(RcclLib::version)
}

/// Probes and returns cached AMD RCCL collective capability flags.
pub fn rccl_capabilities() -> RcclCapabilities {
    loaded_rccl().map(RcclLib::capabilities).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocm::ops_dispatch::{new_mock_rocm_context, MockRocmContextGuard};
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static MOCK_RCCL_INIT_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_RCCL_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_ROCTX_PUSH_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_ROCTX_POP_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_ROCTX_MARK_CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn mock_hip_count_two(count: *mut c_int) -> HipError {
        if count.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null pointer.
        unsafe { *count = 2 };
        HIP_SUCCESS
    }
    unsafe extern "C" fn mock_hip_device_name(
        name: *mut c_char,
        len: c_int,
        dev: c_int,
    ) -> HipError {
        if name.is_null() || len <= 0 {
            return 1;
        }
        let s: &[u8] = if dev == 0 {
            b"Mock AMD Instinct MI300X\0"
        } else {
            b"Mock AMD Radeon RX 7900 XTX\0"
        };
        let n = s.len().min(len as usize);
        // SAFETY: Checked non-null buffer with `n <= len`.
        unsafe { ptr::copy_nonoverlapping(s.as_ptr(), name.cast::<u8>(), n) };
        HIP_SUCCESS
    }
    unsafe extern "C" fn mock_hip_total_mem(bytes: *mut usize, dev: c_int) -> HipError {
        if bytes.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null pointer.
        unsafe {
            *bytes = if dev == 0 {
                192usize * 1024 * 1024 * 1024
            } else {
                24usize * 1024 * 1024 * 1024
            };
        }
        HIP_SUCCESS
    }
    unsafe extern "C" fn mock_hip_device_attr(
        pi: *mut c_int,
        attrib: c_int,
        dev: c_int,
    ) -> HipError {
        if pi.is_null() {
            return 1;
        }
        let val = match attrib {
            HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR => {
                if dev == 0 {
                    9
                } else {
                    11
                }
            }
            HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR => {
                if dev == 0 {
                    4
                } else {
                    0
                }
            }
            HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT => {
                if dev == 0 {
                    304
                } else {
                    96
                }
            }
            HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK => 1024,
            HIP_DEVICE_ATTRIBUTE_WARP_SIZE => {
                if dev == 0 {
                    64
                } else {
                    32
                }
            }
            _ => return 1,
        };
        // SAFETY: Checked non-null pointer.
        unsafe { *pi = val };
        HIP_SUCCESS
    }
    unsafe extern "C" fn mock_hip_mem_get_info(free: *mut usize, total: *mut usize) -> HipError {
        if free.is_null() || total.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null pointers.
        unsafe {
            *free = 180usize * 1024 * 1024 * 1024;
            *total = 192usize * 1024 * 1024 * 1024;
        }
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_rccl_get_version(ver: *mut c_int) -> RcclResult {
        if ver.is_null() {
            return 4;
        }
        // SAFETY: Checked non-null pointer.
        unsafe { *ver = 22105 };
        RCCL_SUCCESS
    }
    unsafe extern "C" fn mock_rccl_get_unique_id(uid: *mut RcclUniqueId) -> RcclResult {
        if uid.is_null() {
            return 4;
        }
        // SAFETY: Checked non-null pointer.
        unsafe {
            (*uid).internal[0] = 42;
            (*uid).internal[1] = 7;
        }
        RCCL_SUCCESS
    }
    unsafe extern "C" fn mock_rccl_comm_init_rank(
        comm: *mut RcclComm,
        nranks: c_int,
        _uid: RcclUniqueId,
        rank: c_int,
    ) -> RcclResult {
        if comm.is_null() || nranks <= 0 || rank < 0 || rank >= nranks {
            return 4;
        }
        MOCK_RCCL_INIT_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Checked non-null pointer.
        unsafe { *comm = 0xCC01usize as RcclComm };
        RCCL_SUCCESS
    }
    unsafe extern "C" fn mock_rccl_comm_destroy(comm: RcclComm) -> RcclResult {
        if comm.is_null() {
            return 4;
        }
        MOCK_RCCL_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        RCCL_SUCCESS
    }
    unsafe extern "C" fn mock_rccl_all_reduce(
        _s: *const c_void,
        _r: *mut c_void,
        _c: usize,
        _dt: RcclDataType,
        _op: RcclRedOp,
        _comm: RcclComm,
        _st: HipStream,
    ) -> RcclResult {
        RCCL_SUCCESS
    }
    unsafe extern "C" fn mock_rccl_broadcast(
        _s: *const c_void,
        _r: *mut c_void,
        _c: usize,
        _dt: RcclDataType,
        _root: c_int,
        _comm: RcclComm,
        _st: HipStream,
    ) -> RcclResult {
        RCCL_SUCCESS
    }
    unsafe extern "C" fn mock_rccl_send(
        _s: *const c_void,
        _c: usize,
        _dt: RcclDataType,
        _peer: c_int,
        _comm: RcclComm,
        _st: HipStream,
    ) -> RcclResult {
        RCCL_SUCCESS
    }
    unsafe extern "C" fn mock_rccl_recv(
        _r: *mut c_void,
        _c: usize,
        _dt: RcclDataType,
        _peer: c_int,
        _comm: RcclComm,
        _st: HipStream,
    ) -> RcclResult {
        RCCL_SUCCESS
    }
    unsafe extern "C" fn mock_rccl_group_start() -> RcclResult {
        RCCL_SUCCESS
    }
    unsafe extern "C" fn mock_rccl_group_end() -> RcclResult {
        RCCL_SUCCESS
    }

    unsafe extern "C" fn mock_roctx_push(_msg: *const c_char) -> c_int {
        MOCK_ROCTX_PUSH_CALLS.fetch_add(1, Ordering::Relaxed) as c_int
    }
    unsafe extern "C" fn mock_roctx_pop() -> c_int {
        MOCK_ROCTX_POP_CALLS.fetch_add(1, Ordering::Relaxed) as c_int
    }
    unsafe extern "C" fn mock_roctx_mark(_msg: *const c_char) {
        MOCK_ROCTX_MARK_CALLS.fetch_add(1, Ordering::Relaxed);
    }

    #[test]
    fn rocm_device_properties_and_mem_get_info_mock_symbols_and_hooks() {
        // Verify AMD ROCm `hipDeviceAttribute_t` enum discriminants match `hip_runtime_api.h`.
        assert_eq!(HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, 56);
        assert_eq!(HIP_DEVICE_ATTRIBUTE_WARP_SIZE, 87);
        assert_eq!(HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 63);
        assert_eq!(HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 23);
        assert_eq!(HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 61);

        let syms = RocmIntrospectSymbols {
            hip_get_device_count: mock_hip_count_two,
            hip_get_device: None,
            hip_set_device: None,
            hip_device_get_name: Some(mock_hip_device_name),
            hip_device_total_mem: Some(mock_hip_total_mem),
            hip_device_get_attribute: Some(mock_hip_device_attr),
            hip_mem_get_info: Some(mock_hip_mem_get_info),
        };

        // SAFETY: Valid local mock C-ABI symbols.
        let p0 = unsafe { rocm_get_device_properties_with_symbols(0, &syms) }.expect("p0");
        assert_eq!(p0.ordinal, 0);
        assert_eq!(p0.name, "Mock AMD Instinct MI300X");
        assert_eq!((p0.major, p0.minor), (9, 4));
        assert_eq!(p0.total_memory, 192u64 * 1024 * 1024 * 1024);
        assert_eq!(p0.multi_processor_count, 304);
        assert_eq!(p0.max_threads_per_block, 1024);
        assert_eq!(p0.warp_size, 64);

        // SAFETY: Valid local mock C-ABI symbols.
        let p1 = unsafe { rocm_get_device_properties_with_symbols(1, &syms) }.expect("p1");
        assert_eq!(p1.name, "Mock AMD Radeon RX 7900 XTX");
        assert_eq!((p1.major, p1.minor), (11, 0));
        assert_eq!(p1.warp_size, 32);

        // SAFETY: Valid local mock C-ABI symbols.
        assert!(matches!(
            unsafe { rocm_get_device_properties_with_symbols(2, &syms) },
            Err(FireError::BackendUnavailable(_))
        ));

        // SAFETY: Valid local mock C-ABI symbols.
        let (free_b, total_b) = unsafe { rocm_mem_get_info_with_symbols(&syms) }.expect("mem_info");
        assert_eq!(free_b, 180u64 * 1024 * 1024 * 1024);
        assert_eq!(total_b, 192u64 * 1024 * 1024 * 1024);

        let ord = 957usize;
        let synthetic =
            RocmDeviceProperties::new(ord, "Synthetic ROCm GPU", 9, 4, 64 << 30, 120, 1024, 64);
        install_mock_rocm_device_properties(synthetic.clone());
        assert_eq!(
            rocm_get_device_properties(ord).expect("hook props"),
            synthetic
        );
        remove_mock_rocm_device_properties(ord);
        assert!(matches!(
            rocm_get_device_properties(ord),
            Err(FireError::BackendUnavailable(_))
        ));

        install_mock_rocm_mem_info(ord, 48 << 30, 64 << 30);
        assert_eq!(
            rocm_mem_get_info(ord).expect("hook mem"),
            (48 << 30, 64 << 30)
        );
        remove_mock_rocm_mem_info(ord);
        assert!(matches!(
            rocm_mem_get_info(ord),
            Err(FireError::BackendUnavailable(_))
        ));
    }

    #[test]
    fn rocm_rich_memory_stats_peak_reset_and_summary_track_mock_context() {
        let ord = 958usize;
        let ctx = new_mock_rocm_context(ord).expect("mock ctx");
        let _guard = MockRocmContextGuard::install(ord, ctx.clone());

        let s0 = rocm_memory_stats(ord);
        assert_eq!(s0.allocated_bytes_current, 0);

        let b1 = ctx.alloc_zeroed(4096).expect("b1");
        let b2 = ctx.alloc_zeroed(8192).expect("b2");
        let s1 = rocm_memory_stats(ord);
        assert_eq!(s1.allocated_bytes_current, 12288);
        assert!(s1.allocated_bytes_peak >= 12288);
        assert!(s1.reserved_bytes_current >= 12288);
        assert!(s1.reserved_bytes_peak >= s1.reserved_bytes_current);
        assert!(s1.num_allocs >= 2);

        let (free_b, total_b) = rocm_mem_get_info(ord).expect("mock ctx mem_get_info");
        assert!(total_b >= s1.reserved_bytes_current);
        assert_eq!(free_b, total_b - s1.reserved_bytes_current);

        drop(b2);
        let s2 = rocm_memory_stats(ord);
        assert_eq!(s2.allocated_bytes_current, 4096);
        assert!(s2.allocated_bytes_peak >= 12288);
        assert!(s2.num_frees >= 1);

        rocm_reset_peak_memory_stats(ord);
        let s3 = rocm_memory_stats(ord);
        assert_eq!(s3.allocated_bytes_peak, 4096);
        assert_eq!(s3.reserved_bytes_peak, s3.reserved_bytes_current);

        let summary = rocm_memory_summary(ord);
        assert!(summary.contains("Fire ROCm Memory Summary"));
        assert!(summary.contains("Allocated memory"));
        assert!(summary.contains("Reserved memory"));

        drop(b1);
    }

    #[test]
    fn rocm_per_device_rng_roctx_and_rccl_probe_work_cleanly() {
        let ord_a = 959usize;
        let ord_b = 960usize;
        rocm_manual_seed(ord_a, 12345);
        rocm_manual_seed(ord_b, 67890);
        assert_eq!(rocm_initial_seed(ord_a), 12345);
        assert_eq!(rocm_initial_seed(ord_b), 67890);

        let state_a = rocm_get_rng_state(ord_a);
        assert_eq!(state_a.len(), ROCM_RNG_STATE_BYTES);
        let v1 = with_rocm_rng(ord_a, Generator::next_u64);
        let v2 = with_rocm_rng(ord_a, Generator::next_u64);
        assert_ne!(v1, v2);
        rocm_set_rng_state(ord_a, &state_a).expect("restore");
        assert_eq!(with_rocm_rng(ord_a, Generator::next_u64), v1);
        assert!(matches!(
            rocm_set_rng_state(ord_a, &[0u8; 4]),
            Err(FireError::InvalidArgument(_))
        ));

        rocm_manual_seed_all(777);
        assert_eq!(rocm_initial_seed(ord_a), 777);
        assert_eq!(rocm_initial_seed(ord_b), 777);
        let all = rocm_get_rng_state_all();
        assert!(all.len() > ord_b);
        let refs: Vec<&[u8]> = all.iter().map(Vec::as_slice).collect();
        rocm_set_rng_state_all(&refs).expect("set_rng_state_all");

        // ROCTX TLS stack + injected symbols
        let d0 = roctx_current_depth();
        assert_eq!(roctx_range_push("rocm_outer"), d0 as i32);
        assert_eq!(roctx_range_push("rocm_inner"), (d0 + 1) as i32);
        roctx_mark("rocm_mark");
        assert_eq!(roctx_current_depth(), d0 + 2);
        assert_eq!(roctx_range_pop(), (d0 + 1) as i32);
        assert_eq!(roctx_range_pop(), d0 as i32);

        // SAFETY: Local mock ROCTX functions satisfy the C-ABI for the test lifetime.
        let injected_roctx = unsafe {
            LoadedRoctx::from_symbols(RoctxSymbols {
                roctx_range_push_a: mock_roctx_push,
                roctx_range_pop: mock_roctx_pop,
                roctx_mark_a: mock_roctx_mark,
            })
        };
        let p_before = MOCK_ROCTX_PUSH_CALLS.load(Ordering::Relaxed);
        let _ = injected_roctx.range_push("inj");
        let _ = injected_roctx.range_pop();
        injected_roctx.mark("inj_m");
        assert_eq!(MOCK_ROCTX_PUSH_CALLS.load(Ordering::Relaxed), p_before + 1);

        // Missing RCCL returns None cleanly.
        assert!(RcclLib::try_load_from_candidates(&[
            "__fire_missing_rccl_0__.dll",
            "__fire_missing_librccl_1__.so",
        ])
        .is_none());

        // Cached probe consistency.
        let avail = rccl_is_available();
        assert_eq!(rccl_is_available(), avail);
        assert_eq!(rccl_capabilities().available, avail);
        assert_eq!(rccl_version(), rccl_capabilities().version);

        // Injected RCCL symbols test.
        let rccl_syms = RcclSymbols {
            nccl_get_version: mock_rccl_get_version,
            nccl_get_unique_id: mock_rccl_get_unique_id,
            nccl_comm_init_rank: mock_rccl_comm_init_rank,
            nccl_comm_destroy: mock_rccl_comm_destroy,
            nccl_all_reduce: Some(mock_rccl_all_reduce),
            nccl_broadcast: Some(mock_rccl_broadcast),
            nccl_all_gather: None,
            nccl_reduce_scatter: None,
            nccl_send: Some(mock_rccl_send),
            nccl_recv: Some(mock_rccl_recv),
            nccl_group_start: Some(mock_rccl_group_start),
            nccl_group_end: Some(mock_rccl_group_end),
        };
        let dbg_str = format!("{rccl_syms:?}");
        assert!(dbg_str.contains("has_all_reduce: true"));
        assert!(dbg_str.contains("has_all_gather: false"));
        // SAFETY: Local mock RCCL functions satisfy the C-ABI for the test lifetime.
        let mock_rccl = unsafe { RcclLib::from_symbols(rccl_syms) };
        assert_eq!(mock_rccl.version(), Some(22105));
        let caps = mock_rccl.capabilities();
        assert!(
            caps.available
                && caps.has_all_reduce
                && caps.has_broadcast
                && caps.has_p2p
                && caps.has_group
        );
        assert!(!caps.has_all_gather && !caps.has_reduce_scatter);
        rccl_check(RCCL_SUCCESS, "ok").expect("rccl_check ok");
        assert!(rccl_check(2, "err").is_err());
    }

    #[test]
    fn rocm_mem_info_fallback_checks_set_device_and_restores_prior_device() {
        use std::sync::atomic::AtomicI32;

        static CURRENT_DEV: AtomicI32 = AtomicI32::new(0);
        static MEM_INFO_CALLS: AtomicUsize = AtomicUsize::new(0);
        static MEM_INFO_SEEN_DEV: AtomicI32 = AtomicI32::new(-1);

        unsafe extern "C" fn mock_get_dev(dev: *mut c_int) -> HipError {
            if dev.is_null() {
                return 1;
            }
            // SAFETY: Checked non-null pointer.
            unsafe { *dev = CURRENT_DEV.load(Ordering::Relaxed) };
            HIP_SUCCESS
        }
        unsafe extern "C" fn mock_set_dev_ok(dev: c_int) -> HipError {
            CURRENT_DEV.store(dev, Ordering::Relaxed);
            HIP_SUCCESS
        }
        unsafe extern "C" fn mock_set_dev_fail(_dev: c_int) -> HipError {
            101
        }
        unsafe extern "C" fn mock_mem_info_track(free: *mut usize, total: *mut usize) -> HipError {
            MEM_INFO_CALLS.fetch_add(1, Ordering::Relaxed);
            MEM_INFO_SEEN_DEV.store(CURRENT_DEV.load(Ordering::Relaxed), Ordering::Relaxed);
            // SAFETY: Caller passes valid aligned pointers.
            unsafe {
                *free = 10usize << 30;
                *total = 24usize << 30;
            }
            HIP_SUCCESS
        }

        // Case 1: set_device succeeds -> mem_info sees ordinal 1, then prior device 0 is restored.
        CURRENT_DEV.store(0, Ordering::Relaxed);
        MEM_INFO_CALLS.store(0, Ordering::Relaxed);
        let syms_ok = RocmIntrospectSymbols {
            hip_get_device_count: mock_hip_count_two,
            hip_get_device: Some(mock_get_dev),
            hip_set_device: Some(mock_set_dev_ok),
            hip_device_get_name: Some(mock_hip_device_name),
            hip_device_total_mem: None,
            hip_device_get_attribute: Some(mock_hip_device_attr),
            hip_mem_get_info: Some(mock_mem_info_track),
        };
        // SAFETY: Valid local mock C-ABI symbols.
        let p1 = unsafe { rocm_get_device_properties_with_symbols(1, &syms_ok) }.expect("p1");
        assert_eq!(p1.total_memory, 24u64 << 30);
        assert_eq!(MEM_INFO_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(MEM_INFO_SEEN_DEV.load(Ordering::Relaxed), 1);
        assert_eq!(CURRENT_DEV.load(Ordering::Relaxed), 0);

        // Case 2: set_device fails -> mem_info is NOT invoked and total_memory == 0.
        MEM_INFO_CALLS.store(0, Ordering::Relaxed);
        let syms_fail = RocmIntrospectSymbols {
            hip_set_device: Some(mock_set_dev_fail),
            ..syms_ok
        };
        // SAFETY: Valid local mock C-ABI symbols.
        let p1_fail =
            unsafe { rocm_get_device_properties_with_symbols(1, &syms_fail) }.expect("p1_fail");
        assert_eq!(p1_fail.total_memory, 0);
        assert_eq!(MEM_INFO_CALLS.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn rccl_symbols_debug_does_not_invoke_ffi_and_rng_get_all_is_non_mutating() {
        static VERSION_CALLS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn counting_version(ver: *mut c_int) -> RcclResult {
            VERSION_CALLS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Caller passes aligned pointer.
            unsafe { *ver = 22105 };
            RCCL_SUCCESS
        }
        let syms = RcclSymbols {
            nccl_get_version: counting_version,
            nccl_get_unique_id: mock_rccl_get_unique_id,
            nccl_comm_init_rank: mock_rccl_comm_init_rank,
            nccl_comm_destroy: mock_rccl_comm_destroy,
            nccl_all_reduce: Some(mock_rccl_all_reduce),
            nccl_broadcast: None,
            nccl_all_gather: None,
            nccl_reduce_scatter: None,
            nccl_send: None,
            nccl_recv: None,
            nccl_group_start: None,
            nccl_group_end: None,
        };
        let _ = format!("{syms:?}");
        assert_eq!(
            VERSION_CALLS.load(Ordering::Relaxed),
            0,
            "Debug for RcclSymbols must not invoke nccl_get_version FFI"
        );

        // Verify rocm_get_rng_state_all does not insert absent ordinals into the table.
        let absent_ord = 962usize;
        let sparse_ord = 963usize;
        rocm_manual_seed(sparse_ord, 999);
        let all = rocm_get_rng_state_all();
        assert!(all.len() > sparse_ord);
        assert!(
            !rocm_rng_table()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .generators
                .contains_key(&absent_ord),
            "rocm_get_rng_state_all must not mutate the RNG table for absent ordinals"
        );
    }
}
