//! CUDA device introspection (`CudaDeviceProperties`, `cuda_mem_get_info`, rich
//! `CudaMemoryStats`), per-device CUDA RNG state table, optional NVTX profiling runtime
//! (`libnvToolsExt.so.1` / `nvToolsExt64_1.dll` with thread-local fallback stack), and
//! optional runtime-loaded NVIDIA NCCL (`libnccl.so.2` / `nccl64_2.dll`) dynamic loader.
//!
//! All native library probing uses `libloading` with zero compile-time CUDA/NCCL SDK
//! dependencies and degrades cleanly without panicking on hosts lacking NVIDIA drivers.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::fmt;
use std::sync::{Mutex, OnceLock};

use fire_types::{FireError, FireResult, Generator};
use libloading::Library;

use crate::cuda::driver::{
    cu_check, driver_library_candidates, CuDevice, CuResult, CuStream, FnCuDeviceGet,
    FnCuDeviceGetCount, FnCuDeviceGetName, FnCuDeviceTotalMemV1, FnCuDeviceTotalMemV2, FnCuInit,
    TotalMemFn, CUDA_SUCCESS,
};

// ============================================================================
// 1. Device Properties & Driver Memory Info (`cuDeviceGetAttribute`, `cuMemGetInfo_v2`)
// ============================================================================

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

macro_rules! load_introspect_sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: `$name` is a NUL-terminated CUDA Driver / toolkit C symbol matching ABI `$ty`.
        // `Option<$ty>` + `lift_option` safely rejects null symbol addresses.
        unsafe { $lib.get::<Option<$ty>>($name) }
            .ok()
            .and_then(libloading::Symbol::lift_option)
            .map(|sym| *sym)
    }};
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

// ============================================================================
// 2. Rich `CudaMemoryStats`, Peak Reset & Summary
// ============================================================================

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

// ============================================================================
// 3. Per-Device CUDA RNG State Table (`Mutex<HashMap<usize, Generator>>`)
// ============================================================================

/// Serialized CUDA RNG state byte length: `seed (u64 LE) || state (u64 LE)` (matches `fire_types`).
pub const CUDA_RNG_STATE_BYTES: usize = 16;

struct CudaRngTable {
    generators: HashMap<usize, Generator>,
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

fn cuda_rng_table() -> &'static Mutex<CudaRngTable> {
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

// ============================================================================
// 4. NVTX Runtime Wrapper (`libnvToolsExt.so.1` / `nvToolsExt64_1.dll`)
// ============================================================================

pub type FnNvtxRangePushA = unsafe extern "system" fn(message: *const c_char) -> c_int;
pub type FnNvtxRangePop = unsafe extern "system" fn() -> c_int;
pub type FnNvtxMarkA = unsafe extern "system" fn(message: *const c_char);

/// Resolved NVIDIA Tools Extension (NVTX) C-ABI symbol table.
#[derive(Clone, Copy)]
pub struct NvtxSymbols {
    pub nvtx_range_push_a: FnNvtxRangePushA,
    pub nvtx_range_pop: FnNvtxRangePop,
    pub nvtx_mark_a: FnNvtxMarkA,
}

impl fmt::Debug for NvtxSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NvtxSymbols").finish_non_exhaustive()
    }
}

/// Owned NVTX shared library handle paired with resolved range/mark function pointers.
pub struct LoadedNvtx {
    symbols: NvtxSymbols,
    _lib: Option<Library>,
}

impl fmt::Debug for LoadedNvtx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedNvtx")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .finish()
    }
}

/// Returns platform-standard NVIDIA NVTX shared library filenames.
pub fn nvtx_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["nvToolsExt64_1.dll", "nvToolsExt32_1.dll"]
    }
    #[cfg(target_os = "linux")]
    {
        &["libnvToolsExt.so.1", "libnvToolsExt.so"]
    }
    #[cfg(target_os = "macos")]
    {
        &["libnvToolsExt.dylib"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        &["libnvToolsExt.so.1", "libnvToolsExt.so"]
    }
}

impl LoadedNvtx {
    /// Attempts to dynamically load NVTX using tiered CUDA library discovery.
    pub fn try_load() -> Option<Self> {
        let loaded = crate::cuda::lib_discovery::load_cuda_library_tiered(
            nvtx_library_candidates(),
            None,
            crate::cuda::lib_discovery::CudaCompanionKind::None,
        )?;
        Self::from_library(loaded.lib)
    }

    /// Attempts to dynamically load NVTX from `candidates`.
    pub fn try_load_from_candidates(candidates: &[&str]) -> Option<Self> {
        let mut loaded = None;
        for name in candidates {
            // SAFETY: Attempting to load optional NVIDIA NVTX shared library by filename;
            // absence cleanly activates the thread-local fallback stack.
            if let Ok(lib) = unsafe { Library::new(name) } {
                loaded = Some(lib);
                break;
            }
        }
        Self::from_library(loaded?)
    }

    fn from_library(lib: Library) -> Option<Self> {
        let nvtx_range_push_a = load_introspect_sym!(lib, b"nvtxRangePushA\0", FnNvtxRangePushA)?;
        let nvtx_range_pop = load_introspect_sym!(lib, b"nvtxRangePop\0", FnNvtxRangePop)?;
        let nvtx_mark_a = load_introspect_sym!(lib, b"nvtxMarkA\0", FnNvtxMarkA)?;
        Some(Self {
            symbols: NvtxSymbols {
                nvtx_range_push_a,
                nvtx_range_pop,
                nvtx_mark_a,
            },
            _lib: Some(lib),
        })
    }

    /// Constructs a [`LoadedNvtx`] from injected symbols (for unit tests).
    ///
    /// # Safety
    /// Every function pointer in `symbols` must be a valid, non-null NVTX C-ABI entry point
    /// matching its declared signature (`nvtxRangePushA`, `nvtxRangePop`, `nvtxMarkA`) and must
    /// remain valid and thread-safe to invoke for the entire lifetime of the returned [`LoadedNvtx`].
    pub unsafe fn from_symbols(symbols: NvtxSymbols) -> Self {
        Self {
            symbols,
            _lib: None,
        }
    }

    /// Pushes a range via this NVTX handle.
    pub fn range_push(&self, msg: &str) -> i32 {
        let c_msg = sanitize_c_string(msg);
        // SAFETY: `self.symbols` is private and upheld valid for `self`'s lifetime by
        // `try_load_from_candidates` or `unsafe fn from_symbols`; `c_msg` is NUL-terminated.
        unsafe { (self.symbols.nvtx_range_push_a)(c_msg.as_ptr()) }
    }

    /// Pops a range via this NVTX handle.
    pub fn range_pop(&self) -> i32 {
        // SAFETY: `self.symbols` is private and upheld valid for `self`'s lifetime by
        // `try_load_from_candidates` or `unsafe fn from_symbols`.
        unsafe { (self.symbols.nvtx_range_pop)() }
    }

    /// Emits an instantaneous marker via this NVTX handle.
    pub fn mark(&self, msg: &str) {
        let c_msg = sanitize_c_string(msg);
        // SAFETY: `self.symbols` is private and upheld valid for `self`'s lifetime by
        // `try_load_from_candidates` or `unsafe fn from_symbols`; `c_msg` is NUL-terminated.
        unsafe { (self.symbols.nvtx_mark_a)(c_msg.as_ptr()) };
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

static NVTX_CACHE: OnceLock<Option<LoadedNvtx>> = OnceLock::new();

fn loaded_nvtx() -> Option<&'static LoadedNvtx> {
    NVTX_CACHE.get_or_init(LoadedNvtx::try_load).as_ref()
}

thread_local! {
    static NVTX_TLS_STACK: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static NVTX_TLS_MARK_COUNT: RefCell<u64> = const { RefCell::new(0) };
}

/// Returns `true` if the native NVIDIA NVTX library (`libnvToolsExt.so.1` / `nvToolsExt64_1.dll`)
/// was dynamically loaded on this host.
pub fn nvtx_is_available() -> bool {
    loaded_nvtx().is_some()
}

/// Returns the current thread-local NVTX range nesting depth.
pub fn nvtx_current_depth() -> usize {
    NVTX_TLS_STACK.try_with(|s| s.borrow().len()).unwrap_or(0)
}

/// Pushes a named NVTX profiling range onto the calling thread's stack (`torch.cuda.nvtx.range_push`).
///
/// Returns the zero-based depth of the started range (`0` for outermost, `1` for first nested, ...).
/// Works safely via a thread-local fallback stack even when the CUDA toolkit is absent.
pub fn nvtx_range_push(msg: &str) -> i32 {
    let fallback_depth = NVTX_TLS_STACK
        .try_with(|cell| {
            let mut stack = cell.borrow_mut();
            let depth = stack.len();
            stack.push(msg.to_string());
            i32::try_from(depth).unwrap_or(i32::MAX)
        })
        .unwrap_or(0);
    if let Some(nvtx) = loaded_nvtx() {
        nvtx.range_push(msg)
    } else {
        fallback_depth
    }
}

/// Pops the most recent NVTX profiling range on the calling thread (`torch.cuda.nvtx.range_pop`).
///
/// Returns the zero-based depth of the ended range, or `-1` if the range stack is empty.
pub fn nvtx_range_pop() -> i32 {
    let fallback_depth = NVTX_TLS_STACK
        .try_with(|cell| {
            let mut stack = cell.borrow_mut();
            if stack.pop().is_some() {
                i32::try_from(stack.len()).unwrap_or(i32::MAX)
            } else {
                -1
            }
        })
        .unwrap_or(-1);
    if let Some(nvtx) = loaded_nvtx() {
        nvtx.range_pop()
    } else {
        fallback_depth
    }
}

/// Emits an instantaneous NVTX profiling marker (`torch.cuda.nvtx.mark`).
///
/// Always safe even when `libnvToolsExt` is not installed on the host.
pub fn nvtx_mark(msg: &str) {
    let _ = NVTX_TLS_MARK_COUNT.try_with(|cell| {
        let mut c = cell.borrow_mut();
        *c = c.saturating_add(1);
    });
    if let Some(nvtx) = loaded_nvtx() {
        nvtx.mark(msg);
    }
}

// ============================================================================
// 5. Optional NVIDIA NCCL (`libnccl.so.2` / `nccl64_2.dll`) Dynamic Loader
// ============================================================================

/// NCCL status code (`ncclResult_t`); `0` (`NCCL_SUCCESS`) indicates success.
pub type NcclResult = c_int;

/// Opaque NCCL communicator handle (`ncclComm_t`).
pub type NcclComm = *mut c_void;

/// NCCL element data type enum (`ncclDataType_t`).
pub type NcclDataType = c_int;

/// NCCL collective reduction operator enum (`ncclRedOp_t`).
pub type NcclRedOp = c_int;

/// NCCL success status (`ncclSuccess`).
pub const NCCL_SUCCESS: NcclResult = 0;

/// Fixed-size 128-byte NCCL unique communicator rendezvous ID (`ncclUniqueId`).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct NcclUniqueId {
    pub internal: [c_char; 128],
}

impl Default for NcclUniqueId {
    fn default() -> Self {
        Self { internal: [0; 128] }
    }
}

impl fmt::Debug for NcclUniqueId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NcclUniqueId")
            .field("len", &self.internal.len())
            .finish()
    }
}

// --- NCCL 2.x C-ABI function pointer signatures ---

pub type FnNcclGetVersion = unsafe extern "system" fn(version: *mut c_int) -> NcclResult;
pub type FnNcclGetUniqueId = unsafe extern "system" fn(unique_id: *mut NcclUniqueId) -> NcclResult;
pub type FnNcclCommInitRank = unsafe extern "system" fn(
    comm: *mut NcclComm,
    nranks: c_int,
    comm_id: NcclUniqueId,
    rank: c_int,
) -> NcclResult;
pub type FnNcclCommDestroy = unsafe extern "system" fn(comm: NcclComm) -> NcclResult;
pub type FnNcclAllReduce = unsafe extern "system" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    count: usize,
    datatype: NcclDataType,
    op: NcclRedOp,
    comm: NcclComm,
    stream: CuStream,
) -> NcclResult;
pub type FnNcclBroadcast = unsafe extern "system" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    count: usize,
    datatype: NcclDataType,
    root: c_int,
    comm: NcclComm,
    stream: CuStream,
) -> NcclResult;
pub type FnNcclAllGather = unsafe extern "system" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    sendcount: usize,
    datatype: NcclDataType,
    comm: NcclComm,
    stream: CuStream,
) -> NcclResult;
pub type FnNcclReduceScatter = unsafe extern "system" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    recvcount: usize,
    datatype: NcclDataType,
    op: NcclRedOp,
    comm: NcclComm,
    stream: CuStream,
) -> NcclResult;
pub type FnNcclSend = unsafe extern "system" fn(
    sendbuff: *const c_void,
    count: usize,
    datatype: NcclDataType,
    peer: c_int,
    comm: NcclComm,
    stream: CuStream,
) -> NcclResult;
pub type FnNcclRecv = unsafe extern "system" fn(
    recvbuff: *mut c_void,
    count: usize,
    datatype: NcclDataType,
    peer: c_int,
    comm: NcclComm,
    stream: CuStream,
) -> NcclResult;
pub type FnNcclGroupStart = unsafe extern "system" fn() -> NcclResult;
pub type FnNcclGroupEnd = unsafe extern "system" fn() -> NcclResult;

/// Runtime availability, version, and collective symbol capability summary for NVIDIA NCCL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NcclCapabilities {
    pub available: bool,
    pub version: Option<i32>,
    pub has_all_reduce: bool,
    pub has_broadcast: bool,
    pub has_all_gather: bool,
    pub has_reduce_scatter: bool,
    pub has_p2p: bool,
    pub has_group: bool,
}

/// Resolved NVIDIA NCCL 2.x C-ABI function pointer table.
#[derive(Clone, Copy)]
pub struct NcclSymbols {
    pub nccl_get_version: FnNcclGetVersion,
    pub nccl_get_unique_id: FnNcclGetUniqueId,
    pub nccl_comm_init_rank: FnNcclCommInitRank,
    pub nccl_comm_destroy: FnNcclCommDestroy,
    pub nccl_all_reduce: Option<FnNcclAllReduce>,
    pub nccl_broadcast: Option<FnNcclBroadcast>,
    pub nccl_all_gather: Option<FnNcclAllGather>,
    pub nccl_reduce_scatter: Option<FnNcclReduceScatter>,
    pub nccl_send: Option<FnNcclSend>,
    pub nccl_recv: Option<FnNcclRecv>,
    pub nccl_group_start: Option<FnNcclGroupStart>,
    pub nccl_group_end: Option<FnNcclGroupEnd>,
}

impl NcclSymbols {
    /// Queries the NCCL runtime version integer via `ncclGetVersion` (e.g. `22105` for 2.21.5).
    ///
    /// # Safety
    /// `self.nccl_get_version` must be a valid C-ABI function pointer adhering to the
    /// `ncclGetVersion(int*) -> ncclResult_t` contract and safe to invoke with a valid aligned
    /// `*mut c_int` on the calling thread.
    pub unsafe fn query_version(&self) -> Option<i32> {
        let mut ver: c_int = 0;
        // SAFETY: Caller guarantees `self.nccl_get_version` is a valid `ncclGetVersion` symbol
        // and `&mut ver` is aligned and writable.
        let rc = unsafe { (self.nccl_get_version)(&mut ver) };
        (rc == NCCL_SUCCESS && ver > 0).then_some(ver)
    }

    /// Summarizes which NCCL collective and point-to-point entry points are available.
    ///
    /// # Safety
    /// `self.nccl_get_version` must satisfy the safety contract of [`Self::query_version`].
    pub unsafe fn capabilities(&self) -> NcclCapabilities {
        // SAFETY: Caller upholds the `query_version` safety contract.
        let version = unsafe { self.query_version() };
        NcclCapabilities {
            available: true,
            version,
            has_all_reduce: self.nccl_all_reduce.is_some(),
            has_broadcast: self.nccl_broadcast.is_some(),
            has_all_gather: self.nccl_all_gather.is_some(),
            has_reduce_scatter: self.nccl_reduce_scatter.is_some(),
            has_p2p: self.nccl_send.is_some() && self.nccl_recv.is_some(),
            has_group: self.nccl_group_start.is_some() && self.nccl_group_end.is_some(),
        }
    }
}

impl fmt::Debug for NcclSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NcclSymbols")
            .field("has_all_reduce", &self.nccl_all_reduce.is_some())
            .field("has_broadcast", &self.nccl_broadcast.is_some())
            .field("has_all_gather", &self.nccl_all_gather.is_some())
            .field("has_reduce_scatter", &self.nccl_reduce_scatter.is_some())
            .field(
                "has_p2p",
                &(self.nccl_send.is_some() && self.nccl_recv.is_some()),
            )
            .field(
                "has_group",
                &(self.nccl_group_start.is_some() && self.nccl_group_end.is_some()),
            )
            .finish()
    }
}

/// Owned NVIDIA NCCL shared library handle paired with resolved NCCL 2.x symbols.
pub struct NcclLib {
    symbols: NcclSymbols,
    _lib: Option<Library>,
}

impl fmt::Debug for NcclLib {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NcclLib")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .field("symbols", &self.symbols)
            .finish()
    }
}

/// Returns platform-standard NVIDIA NCCL shared library filenames.
pub fn nccl_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["nccl64_2.dll", "nccl.dll"]
    }
    #[cfg(target_os = "linux")]
    {
        &["libnccl.so.2", "libnccl.so"]
    }
    #[cfg(target_os = "macos")]
    {
        &["libnccl.dylib"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        &["libnccl.so.2", "libnccl.so"]
    }
}

impl NcclLib {
    /// Attempts to dynamically load NVIDIA NCCL using tiered CUDA library discovery.
    pub fn try_load() -> Option<Self> {
        let loaded = crate::cuda::lib_discovery::load_cuda_library_tiered(
            nccl_library_candidates(),
            None,
            crate::cuda::lib_discovery::CudaCompanionKind::None,
        )?;
        Self::from_library(loaded.lib)
    }

    /// Attempts to dynamically load NVIDIA NCCL from `candidates` and resolve symbols.
    pub fn try_load_from_candidates(candidates: &[&str]) -> Option<Self> {
        let mut loaded = None;
        for name in candidates {
            // SAFETY: Loading optional NVIDIA NCCL shared library by standard filename;
            // absence cleanly returns `None`.
            if let Ok(lib) = unsafe { Library::new(name) } {
                loaded = Some(lib);
                break;
            }
        }
        Self::from_library(loaded?)
    }

    fn from_library(lib: Library) -> Option<Self> {
        let nccl_get_version = load_introspect_sym!(lib, b"ncclGetVersion\0", FnNcclGetVersion)?;
        let nccl_get_unique_id =
            load_introspect_sym!(lib, b"ncclGetUniqueId\0", FnNcclGetUniqueId)?;
        let nccl_comm_init_rank =
            load_introspect_sym!(lib, b"ncclCommInitRank\0", FnNcclCommInitRank)?;
        let nccl_comm_destroy = load_introspect_sym!(lib, b"ncclCommDestroy\0", FnNcclCommDestroy)?;

        let symbols = NcclSymbols {
            nccl_get_version,
            nccl_get_unique_id,
            nccl_comm_init_rank,
            nccl_comm_destroy,
            nccl_all_reduce: load_introspect_sym!(lib, b"ncclAllReduce\0", FnNcclAllReduce),
            nccl_broadcast: load_introspect_sym!(lib, b"ncclBroadcast\0", FnNcclBroadcast),
            nccl_all_gather: load_introspect_sym!(lib, b"ncclAllGather\0", FnNcclAllGather),
            nccl_reduce_scatter: load_introspect_sym!(
                lib,
                b"ncclReduceScatter\0",
                FnNcclReduceScatter
            ),
            nccl_send: load_introspect_sym!(lib, b"ncclSend\0", FnNcclSend),
            nccl_recv: load_introspect_sym!(lib, b"ncclRecv\0", FnNcclRecv),
            nccl_group_start: load_introspect_sym!(lib, b"ncclGroupStart\0", FnNcclGroupStart),
            nccl_group_end: load_introspect_sym!(lib, b"ncclGroupEnd\0", FnNcclGroupEnd),
        };

        Some(Self {
            symbols,
            _lib: Some(lib),
        })
    }

    /// Constructs an [`NcclLib`] from an injected symbol table (for unit tests).
    ///
    /// # Safety
    /// Every function pointer in `symbols` must be a valid, non-null NCCL 2.x C-ABI entry point
    /// adhering to its declared signature and must remain valid and safe to invoke for the entire
    /// lifetime of the returned [`NcclLib`].
    pub unsafe fn from_symbols(symbols: NcclSymbols) -> Self {
        Self {
            symbols,
            _lib: None,
        }
    }

    /// Queries the NCCL runtime version integer for this instance.
    #[inline]
    pub fn version(&self) -> Option<i32> {
        // SAFETY: `self.symbols` is private and upheld valid for `self`'s lifetime by
        // `try_load_from_candidates` or `unsafe fn from_symbols`.
        unsafe { self.symbols.query_version() }
    }

    /// Returns the collective capability summary for this loaded NCCL instance.
    #[inline]
    pub fn capabilities(&self) -> NcclCapabilities {
        // SAFETY: `self.symbols` is private and upheld valid for `self`'s lifetime by
        // `try_load_from_candidates` or `unsafe fn from_symbols`.
        unsafe { self.symbols.capabilities() }
    }
}

/// Converts a raw NCCL status code (`ncclResult_t`) into `FireResult<()>`.
#[inline]
pub fn nccl_check(status: NcclResult, op: &str) -> FireResult<()> {
    if status == NCCL_SUCCESS {
        Ok(())
    } else {
        Err(FireError::BackendError(format!(
            "NCCL '{op}' failed with ncclResult_t {status}"
        )))
    }
}

static NCCL_CACHE: OnceLock<Option<NcclLib>> = OnceLock::new();

/// Returns the cached process-wide [`NcclLib`] handle, if NCCL was dynamically loaded.
pub fn loaded_nccl() -> Option<&'static NcclLib> {
    NCCL_CACHE.get_or_init(NcclLib::try_load).as_ref()
}

/// Returns `true` if NVIDIA NCCL (`libnccl.so.2` / `nccl64_2.dll`) is dynamically available.
pub fn nccl_is_available() -> bool {
    loaded_nccl().is_some()
}

/// Returns the runtime NCCL version integer (e.g. `22105` for 2.21.5), or `None` if unavailable.
pub fn nccl_version() -> Option<i32> {
    loaded_nccl().and_then(NcclLib::version)
}

/// Probes and returns cached NVIDIA NCCL collective capability flags.
pub fn nccl_capabilities() -> NcclCapabilities {
    loaded_nccl().map(NcclLib::capabilities).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ops_dispatch::{new_mock_cuda_context, MockCudaContextGuard};
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static MOCK_NCCL_INIT_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_NCCL_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_NVTX_PUSH_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_NVTX_POP_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_NVTX_MARK_CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn mock_cu_init_ok(_flags: c_uint) -> CuResult {
        CUDA_SUCCESS
    }
    unsafe extern "system" fn mock_cu_count_two(count: *mut c_int) -> CuResult {
        if count.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null pointer.
        unsafe { *count = 2 };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn mock_cu_device_get(dev: *mut CuDevice, ordinal: c_int) -> CuResult {
        if dev.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null pointer.
        unsafe { *dev = ordinal + 100 };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn mock_cu_device_name(
        name: *mut c_char,
        len: c_int,
        dev: CuDevice,
    ) -> CuResult {
        if name.is_null() || len <= 0 {
            return 1;
        }
        let s: &[u8] = if dev == 100 {
            b"Mock NVIDIA H100 80GB\0"
        } else {
            b"Mock NVIDIA RTX 4090\0"
        };
        let n = s.len().min(len as usize);
        // SAFETY: Checked non-null buffer with `n <= len`.
        unsafe { ptr::copy_nonoverlapping(s.as_ptr(), name.cast::<u8>(), n) };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn mock_cu_total_mem_v2(bytes: *mut usize, dev: CuDevice) -> CuResult {
        if bytes.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null pointer.
        unsafe {
            *bytes = if dev == 100 {
                80usize * 1024 * 1024 * 1024
            } else {
                24usize * 1024 * 1024 * 1024
            };
        }
        CUDA_SUCCESS
    }
    unsafe extern "system" fn mock_cu_device_attr(
        pi: *mut c_int,
        attrib: c_int,
        dev: CuDevice,
    ) -> CuResult {
        if pi.is_null() {
            return 1;
        }
        let val = match attrib {
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR => {
                if dev == 100 {
                    9
                } else {
                    8
                }
            }
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR => {
                if dev == 100 {
                    0
                } else {
                    9
                }
            }
            CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT => {
                if dev == 100 {
                    132
                } else {
                    128
                }
            }
            CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK => 1024,
            CU_DEVICE_ATTRIBUTE_WARP_SIZE => 32,
            _ => return 1,
        };
        // SAFETY: Checked non-null pointer.
        unsafe { *pi = val };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn mock_cu_mem_get_info_v2(
        free: *mut usize,
        total: *mut usize,
    ) -> CuResult {
        if free.is_null() || total.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null pointers.
        unsafe {
            *free = 72usize * 1024 * 1024 * 1024;
            *total = 80usize * 1024 * 1024 * 1024;
        }
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_nccl_get_version(ver: *mut c_int) -> NcclResult {
        if ver.is_null() {
            return 4;
        }
        // SAFETY: Checked non-null pointer.
        unsafe { *ver = 22105 };
        NCCL_SUCCESS
    }
    unsafe extern "system" fn mock_nccl_get_unique_id(uid: *mut NcclUniqueId) -> NcclResult {
        if uid.is_null() {
            return 4;
        }
        // SAFETY: Checked non-null pointer.
        unsafe {
            (*uid).internal[0] = 42;
            (*uid).internal[1] = 7;
        }
        NCCL_SUCCESS
    }
    unsafe extern "system" fn mock_nccl_comm_init_rank(
        comm: *mut NcclComm,
        nranks: c_int,
        _uid: NcclUniqueId,
        rank: c_int,
    ) -> NcclResult {
        if comm.is_null() || nranks <= 0 || rank < 0 || rank >= nranks {
            return 4;
        }
        MOCK_NCCL_INIT_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Checked non-null pointer.
        unsafe { *comm = 0xCC01usize as NcclComm };
        NCCL_SUCCESS
    }
    unsafe extern "system" fn mock_nccl_comm_destroy(comm: NcclComm) -> NcclResult {
        if comm.is_null() {
            return 4;
        }
        MOCK_NCCL_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        NCCL_SUCCESS
    }
    unsafe extern "system" fn mock_nccl_all_reduce(
        _s: *const c_void,
        _r: *mut c_void,
        _c: usize,
        _dt: NcclDataType,
        _op: NcclRedOp,
        _comm: NcclComm,
        _st: CuStream,
    ) -> NcclResult {
        NCCL_SUCCESS
    }
    unsafe extern "system" fn mock_nccl_broadcast(
        _s: *const c_void,
        _r: *mut c_void,
        _c: usize,
        _dt: NcclDataType,
        _root: c_int,
        _comm: NcclComm,
        _st: CuStream,
    ) -> NcclResult {
        NCCL_SUCCESS
    }
    unsafe extern "system" fn mock_nccl_send(
        _s: *const c_void,
        _c: usize,
        _dt: NcclDataType,
        _peer: c_int,
        _comm: NcclComm,
        _st: CuStream,
    ) -> NcclResult {
        NCCL_SUCCESS
    }
    unsafe extern "system" fn mock_nccl_recv(
        _r: *mut c_void,
        _c: usize,
        _dt: NcclDataType,
        _peer: c_int,
        _comm: NcclComm,
        _st: CuStream,
    ) -> NcclResult {
        NCCL_SUCCESS
    }
    unsafe extern "system" fn mock_nccl_group_start() -> NcclResult {
        NCCL_SUCCESS
    }
    unsafe extern "system" fn mock_nccl_group_end() -> NcclResult {
        NCCL_SUCCESS
    }

    unsafe extern "system" fn mock_nvtx_push(_msg: *const c_char) -> c_int {
        MOCK_NVTX_PUSH_CALLS.fetch_add(1, Ordering::Relaxed) as c_int
    }
    unsafe extern "system" fn mock_nvtx_pop() -> c_int {
        MOCK_NVTX_POP_CALLS.fetch_add(1, Ordering::Relaxed) as c_int
    }
    unsafe extern "system" fn mock_nvtx_mark(_msg: *const c_char) {
        MOCK_NVTX_MARK_CALLS.fetch_add(1, Ordering::Relaxed);
    }

    #[test]
    fn device_properties_and_mem_get_info_mock_symbols_and_hooks() {
        let syms = CudaIntrospectSymbols {
            cu_init: mock_cu_init_ok,
            cu_device_get_count: mock_cu_count_two,
            cu_device_get: mock_cu_device_get,
            cu_device_get_name: mock_cu_device_name,
            cu_device_total_mem: Some(TotalMemFn::V2(mock_cu_total_mem_v2)),
            cu_device_get_attribute: Some(mock_cu_device_attr),
            cu_device_compute_capability: None,
            cu_mem_get_info_v2: Some(mock_cu_mem_get_info_v2),
            cu_mem_get_info_v1: None,
        };

        // SAFETY: Valid local mock C-ABI symbols.
        let p0 = unsafe { cuda_get_device_properties_with_symbols(0, &syms) }.expect("p0");
        assert_eq!(p0.ordinal, 0);
        assert_eq!(p0.name, "Mock NVIDIA H100 80GB");
        assert_eq!((p0.major, p0.minor), (9, 0));
        assert_eq!(p0.total_memory, 80u64 * 1024 * 1024 * 1024);
        assert_eq!(p0.multi_processor_count, 132);
        assert_eq!(p0.max_threads_per_block, 1024);
        assert_eq!(p0.warp_size, 32);

        // SAFETY: Valid local mock C-ABI symbols.
        let p1 = unsafe { cuda_get_device_properties_with_symbols(1, &syms) }.expect("p1");
        assert_eq!(p1.name, "Mock NVIDIA RTX 4090");
        assert_eq!((p1.major, p1.minor), (8, 9));

        // Out-of-range ordinal returns BackendUnavailable.
        // SAFETY: Valid local mock C-ABI symbols.
        assert!(matches!(
            unsafe { cuda_get_device_properties_with_symbols(2, &syms) },
            Err(FireError::BackendUnavailable(_))
        ));

        // SAFETY: Valid local mock C-ABI symbols.
        let (free_b, total_b) = unsafe { cuda_mem_get_info_with_symbols(&syms) }.expect("mem_info");
        assert_eq!(free_b, 72u64 * 1024 * 1024 * 1024);
        assert_eq!(total_b, 80u64 * 1024 * 1024 * 1024);

        // Mock hook roundtrip on high synthetic ordinal (avoids clashing with ordinal 0).
        let ord = 97usize;
        let synthetic =
            CudaDeviceProperties::new(ord, "Synthetic Test GPU", 8, 6, 16 << 30, 68, 1024, 32);
        install_mock_device_properties(synthetic.clone());
        assert_eq!(
            cuda_get_device_properties(ord).expect("hook props"),
            synthetic
        );
        remove_mock_device_properties(ord);
        assert!(matches!(
            cuda_get_device_properties(ord),
            Err(FireError::BackendUnavailable(_))
        ));

        install_mock_mem_info(ord, 12 << 30, 16 << 30);
        assert_eq!(
            cuda_mem_get_info(ord).expect("hook mem"),
            (12 << 30, 16 << 30)
        );
        remove_mock_mem_info(ord);
        assert!(matches!(
            cuda_mem_get_info(ord),
            Err(FireError::BackendUnavailable(_))
        ));
    }

    #[test]
    fn rich_memory_stats_peak_reset_and_summary_track_mock_context() {
        let ord = 98usize;
        let ctx = new_mock_cuda_context(ord).expect("mock ctx");
        let _guard = MockCudaContextGuard::install(ord, ctx.clone());

        let s0 = cuda_memory_stats(ord);
        assert_eq!(s0.allocated_bytes_current, 0);

        let b1 = ctx.alloc_zeroed(4096).expect("b1");
        let b2 = ctx.alloc_zeroed(8192).expect("b2");
        let s1 = cuda_memory_stats(ord);
        assert_eq!(s1.allocated_bytes_current, 12288);
        assert!(s1.allocated_bytes_peak >= 12288);
        assert!(s1.reserved_bytes_current >= 12288);
        assert!(s1.reserved_bytes_peak >= s1.reserved_bytes_current);
        assert!(s1.num_allocs >= 2);

        let (free_b, total_b) = cuda_mem_get_info(ord).expect("mock ctx mem_get_info");
        assert!(total_b >= s1.reserved_bytes_current);
        assert_eq!(free_b, total_b - s1.reserved_bytes_current);

        drop(b2);
        let s2 = cuda_memory_stats(ord);
        assert_eq!(s2.allocated_bytes_current, 4096);
        assert!(s2.allocated_bytes_peak >= 12288);
        assert!(s2.num_frees >= 1);

        cuda_reset_peak_memory_stats(ord);
        let s3 = cuda_memory_stats(ord);
        assert_eq!(s3.allocated_bytes_peak, 4096);
        assert_eq!(s3.reserved_bytes_peak, s3.reserved_bytes_current);

        let summary = cuda_memory_summary(ord);
        assert!(summary.contains("Fire CUDA Memory Summary"));
        assert!(summary.contains("Allocated memory"));
        assert!(summary.contains("Reserved memory"));

        drop(b1);
        let s4 = cuda_memory_stats(ord);
        assert_eq!(s4.allocated_bytes_current, 0);
        assert_eq!(s4.num_frees, s4.num_allocs);
    }

    #[test]
    fn per_device_cuda_rng_seed_state_roundtrip_and_isolation() {
        let ord_a = 90usize;
        let ord_b = 91usize;

        cuda_manual_seed(ord_a, 1234);
        cuda_manual_seed(ord_b, 5678);
        assert_eq!(cuda_initial_seed(ord_a), 1234);
        assert_eq!(cuda_initial_seed(ord_b), 5678);

        let first_a = with_cuda_rng(ord_a, |g| g.next_u64());
        let saved_a = cuda_get_rng_state(ord_a);
        assert_eq!(saved_a.len(), CUDA_RNG_STATE_BYTES);
        let expected_seq: Vec<u64> = (0..4)
            .map(|_| with_cuda_rng(ord_a, |g| g.next_u64()))
            .collect();

        // Advancing ord_b must not perturb ord_a; reseeding ord_a diverges until state is restored.
        let _ = with_cuda_rng(ord_b, |g| g.next_u64());
        cuda_manual_seed(ord_a, 9999);
        assert_ne!(with_cuda_rng(ord_a, |g| g.next_u64()), first_a);

        cuda_set_rng_state(ord_a, &saved_a).expect("restore state");
        assert_eq!(cuda_initial_seed(ord_a), 1234);
        let replayed: Vec<u64> = (0..4)
            .map(|_| with_cuda_rng(ord_a, |g| g.next_u64()))
            .collect();
        assert_eq!(replayed, expected_seq);

        // Invalid lengths are rejected cleanly without mutating state.
        assert!(matches!(
            cuda_set_rng_state(ord_a, &[0u8; 8]),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(cuda_initial_seed(ord_a), 1234);

        // `cuda_get_rng_state_all` returns states covering seeded ordinals.
        let all_states = cuda_get_rng_state_all();
        assert!(all_states.len() > ord_b);
        assert_eq!(all_states[ord_a].len(), CUDA_RNG_STATE_BYTES);

        // `cuda_manual_seed_all` updates existing and newly accessed ordinals.
        cuda_manual_seed_all(777);
        assert_eq!(cuda_initial_seed(ord_a), 777);
        assert_eq!(cuda_initial_seed(ord_b), 777);
        assert_eq!(cuda_initial_seed(92), 777);
    }

    #[test]
    fn nvtx_fallback_stack_and_mock_symbols_work_safely() {
        // Test fallback stack directly on a clean worker thread.
        std::thread::spawn(|| {
            assert_eq!(nvtx_current_depth(), 0);
            if !nvtx_is_available() {
                assert_eq!(nvtx_range_pop(), -1);
                assert_eq!(nvtx_range_push("outer"), 0);
                assert_eq!(nvtx_current_depth(), 1);
                assert_eq!(nvtx_range_push("inner\0nul"), 1);
                assert_eq!(nvtx_current_depth(), 2);
                nvtx_mark("step_done\0mark");
                assert_eq!(nvtx_range_pop(), 1);
                assert_eq!(nvtx_range_pop(), 0);
                assert_eq!(nvtx_range_pop(), -1);
                assert_eq!(nvtx_current_depth(), 0);
            }
        })
        .join()
        .expect("nvtx thread");

        // Missing library candidates return None cleanly.
        assert!(LoadedNvtx::try_load_from_candidates(&["__fire_missing_nvtx__.dll"]).is_none());

        // Mock NVTX symbols exercise the FFI dispatch path directly.
        let before_push = MOCK_NVTX_PUSH_CALLS.load(Ordering::Relaxed);
        let before_pop = MOCK_NVTX_POP_CALLS.load(Ordering::Relaxed);
        let before_mark = MOCK_NVTX_MARK_CALLS.load(Ordering::Relaxed);
        // SAFETY: Local mock C-ABI functions satisfy the NVTX symbol contract for `'static`.
        let mock = unsafe {
            LoadedNvtx::from_symbols(NvtxSymbols {
                nvtx_range_push_a: mock_nvtx_push,
                nvtx_range_pop: mock_nvtx_pop,
                nvtx_mark_a: mock_nvtx_mark,
            })
        };
        let _ = mock.range_push("fwd");
        mock.mark("checkpoint");
        let _ = mock.range_pop();
        assert_eq!(
            MOCK_NVTX_PUSH_CALLS.load(Ordering::Relaxed),
            before_push + 1
        );
        assert_eq!(MOCK_NVTX_POP_CALLS.load(Ordering::Relaxed), before_pop + 1);
        assert_eq!(
            MOCK_NVTX_MARK_CALLS.load(Ordering::Relaxed),
            before_mark + 1
        );
    }

    #[test]
    fn nccl_missing_candidates_and_mock_symbols_roundtrip() {
        let missing = NcclLib::try_load_from_candidates(&[
            "__fire_missing_nccl_0__.dll",
            "__fire_missing_libnccl_1__.so.2",
        ]);
        assert!(missing.is_none());

        let avail1 = nccl_is_available();
        let avail2 = nccl_is_available();
        assert_eq!(avail1, avail2);
        let caps_host = nccl_capabilities();
        assert_eq!(caps_host.available, avail1);
        assert_eq!(caps_host.version, nccl_version());

        let before_init = MOCK_NCCL_INIT_CALLS.load(Ordering::Relaxed);
        let before_destroy = MOCK_NCCL_DESTROY_CALLS.load(Ordering::Relaxed);

        // SAFETY: Local mock C-ABI functions satisfy the NCCL 2.x symbol contract for `'static`.
        let nccl = unsafe {
            NcclLib::from_symbols(NcclSymbols {
                nccl_get_version: mock_nccl_get_version,
                nccl_get_unique_id: mock_nccl_get_unique_id,
                nccl_comm_init_rank: mock_nccl_comm_init_rank,
                nccl_comm_destroy: mock_nccl_comm_destroy,
                nccl_all_reduce: Some(mock_nccl_all_reduce),
                nccl_broadcast: Some(mock_nccl_broadcast),
                nccl_all_gather: None,
                nccl_reduce_scatter: None,
                nccl_send: Some(mock_nccl_send),
                nccl_recv: Some(mock_nccl_recv),
                nccl_group_start: Some(mock_nccl_group_start),
                nccl_group_end: Some(mock_nccl_group_end),
            })
        };

        assert_eq!(nccl.version(), Some(22105));
        let caps = nccl.capabilities();
        assert!(caps.available);
        assert_eq!(caps.version, Some(22105));
        assert!(caps.has_all_reduce);
        assert!(caps.has_broadcast);
        assert!(!caps.has_all_gather);
        assert!(!caps.has_reduce_scatter);
        assert!(caps.has_p2p);
        assert!(caps.has_group);

        let mut uid = NcclUniqueId::default();
        // SAFETY: Valid mock symbol and output struct.
        let rc_uid = unsafe { (nccl.symbols.nccl_get_unique_id)(&mut uid) };
        assert!(nccl_check(rc_uid, "ncclGetUniqueId").is_ok());
        assert_eq!(uid.internal[0], 42);

        let mut comm: NcclComm = ptr::null_mut();
        // SAFETY: Valid mock symbol and output handle slot.
        let rc_init = unsafe { (nccl.symbols.nccl_comm_init_rank)(&mut comm, 2, uid, 0) };
        assert!(nccl_check(rc_init, "ncclCommInitRank").is_ok());
        assert!(!comm.is_null());

        // SAFETY: Valid mock handle created above.
        let rc_destroy = unsafe { (nccl.symbols.nccl_comm_destroy)(comm) };
        assert!(nccl_check(rc_destroy, "ncclCommDestroy").is_ok());
        assert!(matches!(
            nccl_check(4, "ncclAllReduce"),
            Err(FireError::BackendError(_))
        ));

        assert_eq!(
            MOCK_NCCL_INIT_CALLS.load(Ordering::Relaxed),
            before_init + 1
        );
        assert_eq!(
            MOCK_NCCL_DESTROY_CALLS.load(Ordering::Relaxed),
            before_destroy + 1
        );
    }

    #[test]
    fn wave14_introspect_nccl_audit_a14_04_regressions() {
        // [C2] Debug formatting of NcclSymbols and NcclLib must not invoke FFI `ncclGetVersion`.
        static VER_CALLS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "system" fn counting_nccl_get_version(ver: *mut c_int) -> NcclResult {
            VER_CALLS.fetch_add(1, Ordering::Relaxed);
            if ver.is_null() {
                return 4;
            }
            // SAFETY: Checked non-null pointer.
            unsafe { *ver = 22105 };
            NCCL_SUCCESS
        }

        let syms = NcclSymbols {
            nccl_get_version: counting_nccl_get_version,
            nccl_get_unique_id: mock_nccl_get_unique_id,
            nccl_comm_init_rank: mock_nccl_comm_init_rank,
            nccl_comm_destroy: mock_nccl_comm_destroy,
            nccl_all_reduce: Some(mock_nccl_all_reduce),
            nccl_broadcast: None,
            nccl_all_gather: None,
            nccl_reduce_scatter: None,
            nccl_send: Some(mock_nccl_send),
            nccl_recv: Some(mock_nccl_recv),
            nccl_group_start: None,
            nccl_group_end: None,
        };
        let before = VER_CALLS.load(Ordering::Relaxed);
        let dbg_syms = format!("{syms:?}");
        assert!(dbg_syms.contains("has_all_reduce: true"));
        assert!(dbg_syms.contains("has_p2p: true"));
        assert!(dbg_syms.contains("has_group: false"));
        assert_eq!(VER_CALLS.load(Ordering::Relaxed), before);

        // SAFETY: Local mock C-ABI functions satisfy the NCCL 2.x contract for `'static`.
        let lib = unsafe { NcclLib::from_symbols(syms) };
        let dbg_lib = format!("{lib:?}");
        assert!(dbg_lib.contains("dynamic_lib_loaded: false"));
        assert_eq!(VER_CALLS.load(Ordering::Relaxed), before);

        // Explicit unsafe query invokes `ncclGetVersion`.
        // SAFETY: Valid local mock symbol.
        assert_eq!(unsafe { syms.query_version() }, Some(22105));
        assert_eq!(VER_CALLS.load(Ordering::Relaxed), before + 1);

        // [M6] Active 0-byte allocations must not be falsely counted as freed.
        let ord_zero = 99usize;
        let ctx_zero = new_mock_cuda_context(ord_zero).expect("mock ctx zero");
        let _guard_zero = MockCudaContextGuard::install(ord_zero, ctx_zero.clone());
        let live_zero = ctx_zero.alloc_zeroed(0).expect("0-byte alloc");
        let sz = cuda_memory_stats(ord_zero);
        assert_eq!(sz.allocated_bytes_current, 0);
        assert_eq!(sz.num_allocs, 1);
        assert_eq!(sz.num_frees, 0);
        drop(live_zero);

        // [m3] `cuda_get_rng_state_all()` must not insert absent ordinals into `guard.generators`.
        let sparse_ord = 123usize;
        cuda_manual_seed(sparse_ord, 4242);
        let len_before = cuda_rng_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .generators
            .len();
        let all = cuda_get_rng_state_all();
        assert!(all.len() > sparse_ord);
        let len_after = cuda_rng_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .generators
            .len();
        assert_eq!(len_before, len_after);
    }
}
