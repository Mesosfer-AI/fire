//! Optional runtime dynamic CUDA Driver API probing (`nvcuda.dll` / `libcuda.so.1`) with zero
//! compile-time CUDA SDK dependencies.

use std::ffi::{c_char, c_int, c_uint};
use std::fmt;
use std::sync::OnceLock;

use libloading::Library;

/// CUDA Driver API status code (`CUresult`); `0` (`CUDA_SUCCESS`) indicates success.
type CuResult = c_int;

/// CUDA Driver API device handle (`CUdevice`, C `int`).
type CuDevice = c_int;

/// CUDA Driver API success status (`CUDA_SUCCESS`).
const CUDA_SUCCESS: CuResult = 0;

/// Fixed stack buffer size for `cuDeviceGetName` (matches NVIDIA `cudaDeviceProp.name[256]`).
const CUDA_DEVICE_NAME_BUF_LEN: usize = 256;

/// Defensive upper bound on enumerated devices to guard against malformed driver responses.
const MAX_CUDA_DEVICES: usize = 1024;

type FnCuInit = unsafe extern "system" fn(flags: c_uint) -> CuResult;
type FnCuDriverGetVersion = unsafe extern "system" fn(driver_version: *mut c_int) -> CuResult;
type FnCuDeviceGetCount = unsafe extern "system" fn(count: *mut c_int) -> CuResult;
type FnCuDeviceGet = unsafe extern "system" fn(device: *mut CuDevice, ordinal: c_int) -> CuResult;
type FnCuDeviceGetName =
    unsafe extern "system" fn(name: *mut c_char, len: c_int, dev: CuDevice) -> CuResult;
type FnCuDeviceTotalMemV2 = unsafe extern "system" fn(bytes: *mut usize, dev: CuDevice) -> CuResult;
type FnCuDeviceTotalMemV1 =
    unsafe extern "system" fn(bytes: *mut c_uint, dev: CuDevice) -> CuResult;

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

#[derive(Clone, Copy)]
enum TotalMemFn {
    V2(FnCuDeviceTotalMemV2),
    V1(FnCuDeviceTotalMemV1),
}

impl TotalMemFn {
    /// Queries total global device memory in bytes for a valid `CUdevice` handle.
    ///
    /// # Safety
    /// `dev` must be a valid `CUdevice` obtained from `cuDeviceGet` on the same loaded driver.
    unsafe fn query(self, dev: CuDevice) -> Option<usize> {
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

fn driver_library_candidates() -> &'static [&'static str] {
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
