//! ROCm device properties, runtime VRAM info, rich allocator telemetry, and per-device RNG state.

use std::collections::HashMap;
use std::ffi::{c_char, c_int};
use std::fmt;
use std::sync::{Mutex, OnceLock};

use fire_types::{FireError, FireResult, Generator};
use libloading::Library;

use crate::rocm::driver::{
    hip_check, hip_library_candidates, FnHipDeviceGetName, FnHipGetDeviceCount, FnHipMemGetInfo,
    HipError, HIP_SUCCESS,
};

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

/// Serialized ROCm RNG state byte length: `seed (u64 LE) || state (u64 LE)` (matches `fire_types`).
pub const ROCM_RNG_STATE_BYTES: usize = 16;

pub(super) struct RocmRngTable {
    pub(super) generators: HashMap<usize, Generator>,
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

pub(super) fn rocm_rng_table() -> &'static Mutex<RocmRngTable> {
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
