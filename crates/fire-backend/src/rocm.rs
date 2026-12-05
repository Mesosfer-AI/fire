//! Optional runtime dynamic ROCm HIP probing (`amdhip64.dll` / `libamdhip64.so` /
//! `libamdhip64.so.6`) with zero compile-time ROCm SDK dependencies.

use std::ffi::{c_char, c_int, c_void};
use std::fmt;
use std::sync::OnceLock;

use fire_types::{FireError, FireResult};
use libloading::Library;

/// ROCm HIP runtime status code (`hipError_t`); `0` (`hipSuccess`) indicates success.
pub type HipError = c_int;

/// HIP success status (`hipSuccess`).
pub const HIP_SUCCESS: HipError = 0;

/// Fixed buffer length of `hipDeviceProp_t::name` (256 bytes at offset 0 across ROCm versions).
const HIP_DEVICE_NAME_BUF_LEN: usize = 256;

/// Generous zeroed padding for `hipDeviceProp_t` so newer ROCm structs never overflow the stack buffer.
const HIP_DEVICE_PROP_PAD_LEN: usize = 4096;

/// Defensive upper bound on enumerated ROCm devices.
const MAX_ROCM_DEVICES: usize = 1024;

pub type FnHipGetDeviceCount = unsafe extern "C" fn(count: *mut c_int) -> HipError;
pub type FnHipDriverGetVersion = unsafe extern "C" fn(driver_version: *mut c_int) -> HipError;
pub type FnHipGetDeviceProperties =
    unsafe extern "C" fn(prop: *mut c_void, device_id: c_int) -> HipError;
pub type FnHipDeviceGetName =
    unsafe extern "C" fn(name: *mut c_char, len: c_int, device: c_int) -> HipError;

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

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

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

        if !avail {
            assert_eq!(count, 0);
            assert_eq!(rocm_device_name(0), "rocm:0 (unavailable)");
            assert!(matches!(
                require_rocm_device(0),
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
        use std::sync::atomic::{AtomicUsize, Ordering};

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
}
