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

unsafe extern "C" fn mock_hip_get_props_fail(_prop: *mut c_void, _device_id: c_int) -> HipError {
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

    let cache_dir = std::env::temp_dir().join(format!("fire_rocm_ctx_test_{}", std::process::id()));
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
    let ctx =
        RocmContext::from_parts(0, drv, Some(hiprtc), None, Some(cache_dir.clone())).expect("ctx");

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
    let ctx_b = RocmContext::from_parts(1, drv, None, Some(mock_hipblas()), None).expect("ctx_b");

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
            ctx.launch_cached_kernel("same_hip_sym", src_a, &[], [1, 1, 1], [1, 1, 1], 0, &mut [])
                .expect("launch src_a")
        };
        assert_eq!(t1, HsacoCacheHit::Compiled);
        assert_eq!(MOD_LOADS.load(Ordering::Relaxed), 1);

        // Different source under the same kernel symbol name must load a distinct hipModule_t.
        // SAFETY: Mock driver with empty kernel args.
        let t2 = unsafe {
            ctx.launch_cached_kernel("same_hip_sym", src_b, &[], [1, 1, 1], [1, 1, 1], 0, &mut [])
                .expect("launch src_b")
        };
        assert_eq!(t2, HsacoCacheHit::Compiled);
        assert_eq!(MOD_LOADS.load(Ordering::Relaxed), 2);

        // Re-launching src_a hits the in-memory module cache without reloading.
        // SAFETY: Mock driver with empty kernel args.
        let t3 = unsafe {
            ctx.launch_cached_kernel("same_hip_sym", src_a, &[], [1, 1, 1], [1, 1, 1], 0, &mut [])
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
    let dev1_stream = async_rt::RocmStream::new_with_driver(1, 0, Arc::clone(&drv)).expect("dev1");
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
