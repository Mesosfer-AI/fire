//! CUDA device properties, VRAM memory info/stats, and per-device RNG state table.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint};
use std::fmt;
use std::sync::{Mutex, OnceLock};

use fire_types::{FireError, FireResult, Generator};
use libloading::Library;

use crate::cuda::driver::{
    cu_check, driver_library_candidates, CuDevice, CuResult, FnCuDeviceGet, FnCuDeviceGetCount,
    FnCuDeviceGetName, FnCuDeviceTotalMemV1, FnCuDeviceTotalMemV2, FnCuInit, TotalMemFn,
    CUDA_SUCCESS,
};

// 1. Device Properties & Driver Memory Info (`cuDeviceGetAttribute`, `cuMemGetInfo_v2`)

/// Fixed buffer size matching NVIDIA `cudaDeviceProp.name[256]`.
const DEVICE_NAME_BUF_LEN: usize = 256;

/// Defensive upper bound on driver-reported device counts.
const MAX_INTROSPECT_DEVICES: usize = 1024;

/// `CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK` (`cuda.h`).
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
/// `CU_DEVICE_ATTRIBUTE_WARP_SIZE` (`cuda.h`).
pub const CU_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 10;
/// `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT` (`cuda.h`).
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR` (`cuda.h`).
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR` (`cuda.h`).
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

pub type FnCuDeviceGetAttribute =
    unsafe extern "system" fn(pi: *mut c_int, attrib: c_int, dev: CuDevice) -> CuResult;
pub type FnCuDeviceComputeCapability =
    unsafe extern "system" fn(major: *mut c_int, minor: *mut c_int, dev: CuDevice) -> CuResult;
pub type FnCuMemGetInfoV2 =
    unsafe extern "system" fn(free: *mut usize, total: *mut usize) -> CuResult;
pub type FnCuMemGetInfoV1 =
    unsafe extern "system" fn(free: *mut c_uint, total: *mut c_uint) -> CuResult;

/// Hardware capabilities and memory capacity of a CUDA GPU (`torch.cuda.get_device_properties`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaDeviceProperties {
    /// Zero-based CUDA device ordinal (`cuda:<ordinal>`).
    pub ordinal: usize,
    /// Human-readable GPU product name.
    pub name: String,
    /// Compute capability major version (e.g. `8` for Ampere, `9` for Hopper).
    pub major: i32,
    /// Compute capability minor version (e.g. `0` for A100, `9` for RTX 4090).
    pub minor: i32,
    /// Total global VRAM capacity in bytes.
    pub total_memory: u64,
    /// Number of Streaming Multiprocessors (SMs).
    pub multi_processor_count: i32,
    /// Maximum threads per block.
    pub max_threads_per_block: i32,
    /// Hardware warp size (typically `32`).
    pub warp_size: i32,
}

impl CudaDeviceProperties {
    /// Constructs a [`CudaDeviceProperties`] descriptor (useful for mock/synthetic devices).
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

/// Resolved CUDA Driver API symbols used for device property & VRAM free/total queries.
#[derive(Clone, Copy)]
pub struct CudaIntrospectSymbols {
    pub cu_init: FnCuInit,
    pub cu_device_get_count: FnCuDeviceGetCount,
    pub cu_device_get: FnCuDeviceGet,
    pub cu_device_get_name: FnCuDeviceGetName,
    pub cu_device_total_mem: Option<TotalMemFn>,
    pub cu_device_get_attribute: Option<FnCuDeviceGetAttribute>,
    pub cu_device_compute_capability: Option<FnCuDeviceComputeCapability>,
    pub cu_mem_get_info_v2: Option<FnCuMemGetInfoV2>,
    pub cu_mem_get_info_v1: Option<FnCuMemGetInfoV1>,
}

impl fmt::Debug for CudaIntrospectSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaIntrospectSymbols")
            .field("has_total_mem", &self.cu_device_total_mem.is_some())
            .field("has_get_attribute", &self.cu_device_get_attribute.is_some())
            .field(
                "has_mem_get_info",
                &(self.cu_mem_get_info_v2.is_some() || self.cu_mem_get_info_v1.is_some()),
            )
            .finish()
    }
}

struct LoadedCudaIntrospect {
    symbols: CudaIntrospectSymbols,
    _lib: Library,
}

fn load_cuda_introspect_from_library(lib: Library) -> Option<LoadedCudaIntrospect> {
    let cu_init = load_introspect_sym!(lib, b"cuInit\0", FnCuInit)?;
    let cu_device_get_count = load_introspect_sym!(lib, b"cuDeviceGetCount\0", FnCuDeviceGetCount)?;
    let cu_device_get = load_introspect_sym!(lib, b"cuDeviceGet\0", FnCuDeviceGet)?;
    let cu_device_get_name = load_introspect_sym!(lib, b"cuDeviceGetName\0", FnCuDeviceGetName)?;
    let cu_device_total_mem =
        load_introspect_sym!(lib, b"cuDeviceTotalMem_v2\0", FnCuDeviceTotalMemV2)
            .map(TotalMemFn::V2)
            .or_else(|| {
                load_introspect_sym!(lib, b"cuDeviceTotalMem\0", FnCuDeviceTotalMemV1)
                    .map(TotalMemFn::V1)
            });
    let cu_device_get_attribute =
        load_introspect_sym!(lib, b"cuDeviceGetAttribute\0", FnCuDeviceGetAttribute);
    let cu_device_compute_capability = load_introspect_sym!(
        lib,
        b"cuDeviceComputeCapability\0",
        FnCuDeviceComputeCapability
    );
    let cu_mem_get_info_v2 = load_introspect_sym!(lib, b"cuMemGetInfo_v2\0", FnCuMemGetInfoV2);
    let cu_mem_get_info_v1 = load_introspect_sym!(lib, b"cuMemGetInfo\0", FnCuMemGetInfoV1);

    Some(LoadedCudaIntrospect {
        symbols: CudaIntrospectSymbols {
            cu_init,
            cu_device_get_count,
            cu_device_get,
            cu_device_get_name,
            cu_device_total_mem,
            cu_device_get_attribute,
            cu_device_compute_capability,
            cu_mem_get_info_v2,
            cu_mem_get_info_v1,
        },
        _lib: lib,
    })
}

static CUDA_INTROSPECT_DRIVER: OnceLock<Option<LoadedCudaIntrospect>> = OnceLock::new();

fn loaded_cuda_introspect() -> Option<&'static LoadedCudaIntrospect> {
    CUDA_INTROSPECT_DRIVER
        .get_or_init(|| {
            let loaded = crate::cuda::lib_discovery::load_cuda_library_tiered(
                driver_library_candidates(),
                None,
                crate::cuda::lib_discovery::CudaCompanionKind::None,
            )?;
            load_cuda_introspect_from_library(loaded.lib)
        })
        .as_ref()
}

fn mock_device_props_table() -> &'static Mutex<HashMap<usize, CudaDeviceProperties>> {
    static TABLE: OnceLock<Mutex<HashMap<usize, CudaDeviceProperties>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn mock_mem_info_table() -> &'static Mutex<HashMap<usize, (u64, u64)>> {
    static TABLE: OnceLock<Mutex<HashMap<usize, (u64, u64)>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Installs a mock [`CudaDeviceProperties`] entry for `props.ordinal` (test hook for non-NVIDIA hosts).
pub fn install_mock_device_properties(props: CudaDeviceProperties) -> Option<CudaDeviceProperties> {
    mock_device_props_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(props.ordinal, props)
}

/// Removes any mock [`CudaDeviceProperties`] entry registered for `ordinal`.
pub fn remove_mock_device_properties(ordinal: usize) -> Option<CudaDeviceProperties> {
    mock_device_props_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&ordinal)
}

/// Installs a mock `(free_bytes, total_bytes)` response for [`cuda_mem_get_info`] on `ordinal`.
pub fn install_mock_mem_info(
    ordinal: usize,
    free_bytes: u64,
    total_bytes: u64,
) -> Option<(u64, u64)> {
    mock_mem_info_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(ordinal, (free_bytes, total_bytes))
}

/// Removes any mock `cuda_mem_get_info` response registered for `ordinal`.
pub fn remove_mock_mem_info(ordinal: usize) -> Option<(u64, u64)> {
    mock_mem_info_table()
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

/// Queries [`CudaDeviceProperties`] for `ordinal` using pre-resolved CUDA Driver API symbols.
///
/// # Safety
/// Every function pointer in `symbols` must be a valid CUDA Driver API entry point adhering to
/// the expected C-ABI signature for the duration of this call.
pub unsafe fn cuda_get_device_properties_with_symbols(
    ordinal: usize,
    symbols: &CudaIntrospectSymbols,
) -> FireResult<CudaDeviceProperties> {
    // SAFETY: Caller guarantees `symbols.cu_init` is a valid `cuInit` function pointer.
    let init_res = unsafe { (symbols.cu_init)(0) };
    if init_res != CUDA_SUCCESS {
        return Err(FireError::BackendUnavailable(format!(
            "CUDA cuInit(0) failed with CUresult {init_res}"
        )));
    }

    let mut raw_count: c_int = 0;
    // SAFETY: `cu_device_get_count` is valid and `&mut raw_count` is properly aligned.
    let count_res = unsafe { (symbols.cu_device_get_count)(&mut raw_count) };
    if count_res != CUDA_SUCCESS || raw_count <= 0 {
        return Err(FireError::BackendUnavailable(
            "No CUDA GPUs discovered on this host".into(),
        ));
    }

    let count = usize::try_from(raw_count)
        .unwrap_or(0)
        .min(MAX_INTROSPECT_DEVICES);
    if ordinal >= count {
        return Err(FireError::BackendUnavailable(format!(
            "CUDA device ordinal {ordinal} out of range (discovered {count} device(s))"
        )));
    }
    let ord_i32 = c_int::try_from(ordinal)
        .map_err(|_| FireError::InvalidArgument(format!("Invalid CUDA ordinal {ordinal}")))?;

    let mut dev: CuDevice = 0;
    // SAFETY: `ord_i32` is in `0..count` and `&mut dev` is valid.
    let dev_res = unsafe { (symbols.cu_device_get)(&mut dev, ord_i32) };
    if dev_res != CUDA_SUCCESS {
        return Err(FireError::BackendUnavailable(format!(
            "cuDeviceGet({ordinal}) failed with CUresult {dev_res}"
        )));
    }

    let mut name_buf = [0u8; DEVICE_NAME_BUF_LEN];
    // SAFETY: `name_buf` is a writable 256-byte buffer and `dev` came from `cuDeviceGet`.
    let name_res = unsafe {
        (symbols.cu_device_get_name)(
            name_buf.as_mut_ptr().cast::<c_char>(),
            DEVICE_NAME_BUF_LEN as c_int,
            dev,
        )
    };
    let name = if name_res == CUDA_SUCCESS {
        decode_c_name(&name_buf).unwrap_or_else(|| format!("cuda:{ordinal}"))
    } else {
        format!("cuda:{ordinal}")
    };

    let total_memory = symbols
        .cu_device_total_mem
        .and_then(|f| {
            // SAFETY: `dev` is a valid `CUdevice` on this driver.
            unsafe { f.query(dev) }
        })
        .unwrap_or(0) as u64;

    let query_attr = |attrib: c_int| -> Option<i32> {
        let f = symbols.cu_device_get_attribute?;
        let mut val: c_int = 0;
        // SAFETY: `f` is a valid `cuDeviceGetAttribute` pointer, `&mut val` is aligned, and `dev` is valid.
        let rc = unsafe { f(&mut val, attrib, dev) };
        (rc == CUDA_SUCCESS).then_some(val)
    };

    let (mut major, mut minor) = (
        query_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
        query_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
    );
    if major.is_none() || minor.is_none() {
        if let Some(f) = symbols.cu_device_compute_capability {
            let mut maj: c_int = 0;
            let mut min: c_int = 0;
            // SAFETY: `f` is valid and output pointers are properly aligned.
            if unsafe { f(&mut maj, &mut min, dev) } == CUDA_SUCCESS {
                major = Some(maj);
                minor = Some(min);
            }
        }
    }

    let multi_processor_count = query_attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).unwrap_or(0);
    let max_threads_per_block =
        query_attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK).unwrap_or(1024);
    let warp_size = query_attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE).unwrap_or(32);

    Ok(CudaDeviceProperties {
        ordinal,
        name,
        major: major.unwrap_or(0),
        minor: minor.unwrap_or(0),
        total_memory,
        multi_processor_count,
        max_threads_per_block,
        warp_size,
    })
}

/// Queries hardware properties for `cuda:<ordinal>` (`torch.cuda.get_device_properties`).
///
/// Queries the live CUDA driver when present, or returns a clean
/// [`FireError::BackendUnavailable`] when no NVIDIA CUDA driver/device is available
/// (unless a test mock was registered via [`install_mock_device_properties`]).
pub fn cuda_get_device_properties(ordinal: usize) -> FireResult<CudaDeviceProperties> {
    if let Some(mock) = mock_device_props_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&ordinal)
        .cloned()
    {
        return Ok(mock);
    }

    // If a test installed a mock CUDA context in the global context registry, synthesize
    // coherent properties matching ROCm's mock-context introspection behavior.
    if let Some(ctx) = crate::cuda::ops_dispatch::existing_cuda_context(ordinal) {
        if !ctx.handle.driver.is_live_library() {
            return Ok(CudaDeviceProperties {
                ordinal,
                name: ctx.device_name().to_string(),
                major: 8,
                minor: 0,
                total_memory: ctx.total_mem_bytes() as u64,
                multi_processor_count: 108,
                max_threads_per_block: 1024,
                warp_size: 32,
            });
        }
    }

    let Some(loaded) = loaded_cuda_introspect() else {
        return Err(FireError::BackendUnavailable(format!(
            "CUDA driver is not available to query device properties for cuda:{ordinal}"
        )));
    };
    // SAFETY: `loaded.symbols` were resolved non-null from `loaded._lib`, which lives `'static`.
    unsafe { cuda_get_device_properties_with_symbols(ordinal, &loaded.symbols) }
}

/// Queries `(free_bytes, total_bytes)` on the currently bound CUDA context using `symbols`.
///
/// # Safety
/// Function pointers in `symbols` must be valid CUDA Driver API symbols and a valid CUDA context
/// must be current on the calling thread when invoking real driver symbols.
pub unsafe fn cuda_mem_get_info_with_symbols(
    symbols: &CudaIntrospectSymbols,
) -> FireResult<(u64, u64)> {
    if let Some(f) = symbols.cu_mem_get_info_v2 {
        let mut free: usize = 0;
        let mut total: usize = 0;
        // SAFETY: `f` is a valid `cuMemGetInfo_v2` function pointer and output pointers are valid.
        let rc = unsafe { f(&mut free, &mut total) };
        cu_check(rc, "cuMemGetInfo_v2")?;
        return Ok((free as u64, total as u64));
    }
    if let Some(f) = symbols.cu_mem_get_info_v1 {
        let mut free: c_uint = 0;
        let mut total: c_uint = 0;
        // SAFETY: `f` is a valid `cuMemGetInfo` function pointer and output pointers are valid.
        let rc = unsafe { f(&mut free, &mut total) };
        cu_check(rc, "cuMemGetInfo")?;
        return Ok((u64::from(free), u64::from(total)));
    }
    Err(FireError::BackendUnavailable(
        "CUDA Driver symbol 'cuMemGetInfo_v2' / 'cuMemGetInfo' is unavailable".into(),
    ))
}

/// Queries `(free_bytes, total_bytes)` global VRAM for `cuda:<ordinal>` (`torch.cuda.mem_get_info`).
///
/// Binds the device context and invokes `cuMemGetInfo_v2` when a live NVIDIA driver is present;
/// returns a clean [`FireError::BackendUnavailable`] when no CUDA driver or mock is available.
pub fn cuda_mem_get_info(ordinal: usize) -> FireResult<(u64, u64)> {
    if let Some(&pair) = mock_mem_info_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&ordinal)
    {
        return Ok(pair);
    }

    // If a test installed a mock context in the global context registry, synthesize coherent info.
    if let Some(ctx) = crate::cuda::ops_dispatch::existing_cuda_context(ordinal) {
        if !ctx.handle.driver.is_live_library() {
            let total = ctx.total_mem_bytes() as u64;
            let snap = ctx.memory_stats();
            let reserved = snap.active_bytes.saturating_add(snap.reserved_pooled_bytes) as u64;
            let free = total.saturating_sub(reserved);
            return Ok((free, total));
        }
        ctx.handle.bind_context()?;
        let loaded = loaded_cuda_introspect().ok_or_else(|| {
            FireError::BackendUnavailable(format!(
                "CUDA driver is not available for cuda_mem_get_info({ordinal})"
            ))
        })?;
        // SAFETY: `ctx.handle.bind_context()` bound `cuda:<ordinal>` above and `loaded._lib` is `'static`.
        return unsafe { cuda_mem_get_info_with_symbols(&loaded.symbols) };
    }

    let Some(loaded) = loaded_cuda_introspect() else {
        return Err(FireError::BackendUnavailable(format!(
            "CUDA driver is not available to query mem_get_info for cuda:{ordinal}"
        )));
    };
    let ctx = crate::cuda::ops_dispatch::cuda_context_for_ordinal(ordinal)?;
    ctx.handle.bind_context()?;
    // SAFETY: `cuda:<ordinal>` context is bound above and `loaded._lib` is `'static`.
    unsafe { cuda_mem_get_info_with_symbols(&loaded.symbols) }
}

// 2. Rich `CudaMemoryStats`, Peak Reset & Summary

/// Detailed per-device CUDA allocator memory telemetry (`torch.cuda.memory_stats`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CudaMemoryStats {
    /// Currently allocated (active) VRAM bytes.
    pub allocated_bytes_current: u64,
    /// Peak allocated VRAM bytes since context creation or last peak reset.
    pub allocated_bytes_peak: u64,
    /// Total VRAM bytes currently reserved from the CUDA driver (active + pooled slabs).
    pub reserved_bytes_current: u64,
    /// Peak reserved VRAM bytes since context creation or last peak reset.
    pub reserved_bytes_peak: u64,
    /// Cumulative number of VRAM allocation calls.
    pub num_allocs: u64,
    /// Cumulative number of observed VRAM free events.
    pub num_frees: u64,
}

#[derive(Debug, Default)]
struct CudaMemMeta {
    ctx_identity: usize,
    reserved_peak: u64,
    last_active: u64,
    observed_frees: u64,
}

fn cuda_mem_meta_table() -> &'static Mutex<HashMap<usize, CudaMemMeta>> {
    static TABLE: OnceLock<Mutex<HashMap<usize, CudaMemMeta>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Returns rich VRAM allocator statistics for `cuda:<ordinal>` (`torch.cuda.memory_stats`).
///
/// Returns zeroed [`CudaMemoryStats`] safely when `cuda:<ordinal>` has not been initialized.
pub fn cuda_memory_stats(ordinal: usize) -> CudaMemoryStats {
    let mut table = cuda_mem_meta_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(ctx) = crate::cuda::ops_dispatch::existing_cuda_context(ordinal) else {
        return CudaMemoryStats::default();
    };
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

    if allocated_current == 0
        && num_allocs > 0
        && (snap.reserved_pooled_bytes > 0 || snap.pool_hits > 0)
    {
        entry.observed_frees = entry.observed_frees.max(num_allocs);
    } else if snap.reserved_pooled_bytes > 0 && num_allocs > 0 {
        entry.observed_frees = entry.observed_frees.max(1);
    }
    entry.observed_frees = entry.observed_frees.max(snap.pool_hits).min(num_allocs);

    CudaMemoryStats {
        allocated_bytes_current: allocated_current,
        allocated_bytes_peak: allocated_peak,
        reserved_bytes_current: reserved_current,
        reserved_bytes_peak: entry.reserved_peak,
        num_allocs,
        num_frees: entry.observed_frees,
    }
}

/// Resets peak allocated and peak reserved VRAM telemetry for `cuda:<ordinal>`
/// (`torch.cuda.reset_peak_memory_stats`).
pub fn cuda_reset_peak_memory_stats(ordinal: usize) {
    let mut table = cuda_mem_meta_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(ctx) = crate::cuda::ops_dispatch::existing_cuda_context(ordinal) {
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

/// Formats a PyTorch-style human-readable memory usage summary table for `cuda:<ordinal>`
/// (`torch.cuda.memory_summary`).
pub fn cuda_memory_summary(ordinal: usize) -> String {
    let stats = cuda_memory_stats(ordinal);
    let dev_name = crate::cuda::ops_dispatch::existing_cuda_context(ordinal)
        .map(|ctx| ctx.device_name().to_string())
        .unwrap_or_else(|| crate::cuda::cuda_device_name(ordinal));

    format!(
        "|===========================================================================|\n\
         |                  Fire CUDA Memory Summary (cuda:{ordinal})                |\n\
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

// 3. Per-Device CUDA RNG State Table (`Mutex<HashMap<usize, Generator>>`)

/// Serialized CUDA RNG state byte length: `seed (u64 LE) || state (u64 LE)` (matches `fire_types`).
pub const CUDA_RNG_STATE_BYTES: usize = 16;

pub(super) struct CudaRngTable {
    pub(super) generators: HashMap<usize, Generator>,
    default_seed: u64,
}

impl CudaRngTable {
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

pub(super) fn cuda_rng_table() -> &'static Mutex<CudaRngTable> {
    static TABLE: OnceLock<Mutex<CudaRngTable>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(CudaRngTable::new()))
}

#[inline]
fn encode_generator_state(gen: &Generator) -> Vec<u8> {
    let mut out = Vec::with_capacity(CUDA_RNG_STATE_BYTES);
    out.extend_from_slice(&gen.initial_seed().to_le_bytes());
    out.extend_from_slice(&gen.get_state().to_le_bytes());
    out
}

#[inline]
fn decode_generator_state(state: &[u8]) -> FireResult<(u64, u64)> {
    if state.len() != CUDA_RNG_STATE_BYTES {
        return Err(FireError::InvalidArgument(format!(
            "CUDA RNG state must contain exactly {CUDA_RNG_STATE_BYTES} bytes, got {}",
            state.len()
        )));
    }
    let mut seed_buf = [0u8; 8];
    let mut st_buf = [0u8; 8];
    seed_buf.copy_from_slice(&state[0..8]);
    st_buf.copy_from_slice(&state[8..16]);
    Ok((u64::from_le_bytes(seed_buf), u64::from_le_bytes(st_buf)))
}

/// Seeds the CUDA PRNG for `cuda:<ordinal>` (`torch.cuda.manual_seed`).
pub fn cuda_manual_seed(ordinal: usize, seed: u64) {
    let mut guard = cuda_rng_table().lock().unwrap_or_else(|e| e.into_inner());
    guard.get_or_create(ordinal).manual_seed(seed);
}

/// Seeds the CUDA PRNG across all discovered and active CUDA devices (`torch.cuda.manual_seed_all`).
///
/// Also updates the default seed inherited by any ordinal initialized subsequently.
pub fn cuda_manual_seed_all(seed: u64) {
    let dev_count = crate::cuda::cuda_device_count();
    let active_ordinals: Vec<usize> = crate::cuda::ops_dispatch::existing_cuda_contexts()
        .into_iter()
        .map(|ctx| ctx.ordinal())
        .collect();

    let mut guard = cuda_rng_table().lock().unwrap_or_else(|e| e.into_inner());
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

/// Returns the initial seed for `cuda:<ordinal>` (`torch.cuda.initial_seed`).
pub fn cuda_initial_seed(ordinal: usize) -> u64 {
    let mut guard = cuda_rng_table().lock().unwrap_or_else(|e| e.into_inner());
    guard.get_or_create(ordinal).initial_seed()
}

/// Executes `f` with mutable access to `cuda:<ordinal>`'s deterministic [`Generator`].
pub fn with_cuda_rng<F, R>(ordinal: usize, f: F) -> R
where
    F: FnOnce(&mut Generator) -> R,
{
    let mut guard = cuda_rng_table().lock().unwrap_or_else(|e| e.into_inner());
    f(guard.get_or_create(ordinal))
}

/// Captures the 16-byte serialized RNG state of `cuda:<ordinal>` (`torch.cuda.get_rng_state`).
pub fn cuda_get_rng_state(ordinal: usize) -> Vec<u8> {
    let mut guard = cuda_rng_table().lock().unwrap_or_else(|e| e.into_inner());
    encode_generator_state(guard.get_or_create(ordinal))
}

/// Restores the 16-byte serialized RNG state of `cuda:<ordinal>` (`torch.cuda.set_rng_state`).
pub fn cuda_set_rng_state(ordinal: usize, state: &[u8]) -> FireResult<()> {
    let (seed, st) = decode_generator_state(state)?;
    let mut guard = cuda_rng_table().lock().unwrap_or_else(|e| e.into_inner());
    let gen = guard.get_or_create(ordinal);
    gen.manual_seed(seed);
    gen.set_state(st);
    Ok(())
}

/// Captures serialized 16-byte RNG states for all discovered/active CUDA ordinals
/// (`torch.cuda.get_rng_state_all`).
pub fn cuda_get_rng_state_all() -> Vec<Vec<u8>> {
    let dev_count = crate::cuda::cuda_device_count();
    let active_max = crate::cuda::ops_dispatch::existing_cuda_contexts()
        .into_iter()
        .map(|ctx| ctx.ordinal().saturating_add(1))
        .max()
        .unwrap_or(0);

    let guard = cuda_rng_table().lock().unwrap_or_else(|e| e.into_inner());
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

/// Atomically restores serialized 16-byte RNG states across ordinals `0..states.len()`
/// (`torch.cuda.set_rng_state_all`).
pub fn cuda_set_rng_state_all(states: &[&[u8]]) -> FireResult<()> {
    let mut decoded = Vec::with_capacity(states.len());
    for s in states {
        decoded.push(decode_generator_state(s)?);
    }
    let mut guard = cuda_rng_table().lock().unwrap_or_else(|e| e.into_inner());
    for (ord, (seed, st)) in decoded.into_iter().enumerate() {
        let gen = guard.get_or_create(ord);
        gen.manual_seed(seed);
        gen.set_state(st);
    }
    Ok(())
}
