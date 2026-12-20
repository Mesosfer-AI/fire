use super::*;
use crate::cuda::driver::{CuResult, CublasStatus};
use crate::cuda::pool::mock_vram::{mock_driver, mock_runtime_symbols};
use fire_types::DType;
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

unsafe extern "system" fn mock_cu_device_get_ok(dev: *mut CuDevice, ordinal: c_int) -> CuResult {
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

unsafe extern "system" fn mock_cu_total_mem_v2_ok(bytes: *mut usize, dev: CuDevice) -> CuResult {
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

unsafe extern "system" fn mock_cu_total_mem_v1_ok(bytes: *mut c_uint, _dev: CuDevice) -> CuResult {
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

unsafe extern "C" fn ctx_mock_nvrtc_destroy(prog: *mut nvrtc::NvrtcProgram) -> nvrtc::NvrtcResult {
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

    unsafe extern "system" fn capture_stream_create(ph: *mut CuStream, flags: c_uint) -> CuResult {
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

    let cache_dir = std::env::temp_dir().join(format!("fire_cuda_ctx_test_{}", std::process::id()));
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
    unsafe extern "system" fn mock_destroy(_h: CublasHandle) -> crate::cuda::driver::CublasStatus {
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
        cublas_set_workspace: None,
        cublas_sgemm: mock_sgemm,
        cublas_sgemm_strided_batched: None,
        cublas_gemm_ex: None,
        cublas_gemm_strided_batched_ex: None,
    });
    let cublas_no_stream = LoadedCublas::from_symbols(CublasSymbols {
        cublas_create: mock_create,
        cublas_destroy: mock_destroy,
        cublas_set_stream: None,
        cublas_set_workspace: None,
        cublas_sgemm: mock_sgemm,
        cublas_sgemm_strided_batched: None,
        cublas_gemm_ex: None,
        cublas_gemm_strided_batched_ex: None,
    });

    let ctx_a = CudaContext::from_parts(0, Arc::clone(&drv), None, Some(cublas_with_stream), None)
        .expect("ctx_a");
    let ctx_b = CudaContext::from_parts(0, drv, None, Some(cublas_no_stream), None).expect("ctx_b");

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
    let ctx =
        CudaContext::from_parts(0, drv, Some(nvrtc), None, Some(cache_dir.clone())).expect("ctx");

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
        cublas_set_workspace: None,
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

#[test]
fn lib_discovery_candidate_ordering_major_detection_and_tiered_dirs() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    assert_eq!(lib_discovery::detect_cuda_major("libnvrtc.so.12"), Some(12));
    assert_eq!(lib_discovery::detect_cuda_major("libnvrtc.so.13"), Some(13));
    assert_eq!(
        lib_discovery::detect_cuda_major("libnvrtc.so.11.2"),
        Some(11)
    );
    assert_eq!(
        lib_discovery::detect_cuda_major("nvrtc64_120_0.dll"),
        Some(12)
    );
    assert_eq!(
        lib_discovery::detect_cuda_major("nvrtc64_130_0.dll"),
        Some(13)
    );
    assert_eq!(
        lib_discovery::detect_cuda_major("nvrtc64_112_0.dll"),
        Some(11)
    );
    assert_eq!(
        lib_discovery::detect_cuda_major("cublas64_12.dll"),
        Some(12)
    );
    assert_eq!(
        lib_discovery::detect_cuda_major("cublas64_13.dll"),
        Some(13)
    );
    assert_eq!(
        lib_discovery::detect_cuda_major("/usr/local/cuda-12.4/lib64/libcublas.so.13"),
        Some(13)
    );
    assert_eq!(lib_discovery::detect_cuda_major("libcublas.so"), None);
    assert_eq!(lib_discovery::detect_cuda_major("libcuda.so.1"), None);
    assert_eq!(lib_discovery::detect_cuda_major("nvcuda.dll"), None);

    let linux_cublas = [
        "libcublas.so.12",
        "libcublas.so.13",
        "libcublas.so.11",
        "libcublas.so",
    ];
    assert_eq!(
        lib_discovery::order_candidates_for_major(&linux_cublas, None),
        vec![
            "libcublas.so.12",
            "libcublas.so.13",
            "libcublas.so.11",
            "libcublas.so",
        ]
    );
    assert_eq!(
        lib_discovery::order_candidates_for_major(&linux_cublas, Some(13)),
        vec![
            "libcublas.so.13",
            "libcublas.so.12",
            "libcublas.so.11",
            "libcublas.so",
        ]
    );
    assert_eq!(
        lib_discovery::order_candidates_for_major(&linux_cublas, Some(12)),
        vec![
            "libcublas.so.12",
            "libcublas.so.13",
            "libcublas.so.11",
            "libcublas.so",
        ]
    );

    // Without preferred_major, directory precedence wins: earlier dir's CUDA 13 is probed before
    // a later dir's CUDA 12, while within one dir CUDA 12 still precedes CUDA 13.
    let dir_first = std::path::PathBuf::from("dir_cuda13_first");
    let dir_second = std::path::PathBuf::from("dir_cuda12_second");
    let probes_unpinned = lib_discovery::plan_dir_candidate_probes(
        &[dir_first.clone(), dir_second.clone()],
        &["libnvrtc.so.12", "libnvrtc.so.13"],
        None,
    );
    assert_eq!(
        probes_unpinned,
        vec![
            (dir_first.clone(), "libnvrtc.so.12"),
            (dir_first.clone(), "libnvrtc.so.13"),
            (dir_second.clone(), "libnvrtc.so.12"),
            (dir_second.clone(), "libnvrtc.so.13"),
        ]
    );
    // With preferred_major = Some(13), matching major across all dirs precedes other majors.
    let probes_pinned13 = lib_discovery::plan_dir_candidate_probes(
        &[dir_first.clone(), dir_second.clone()],
        &["libcublas.so.12", "libcublas.so.13"],
        Some(13),
    );
    assert_eq!(
        probes_pinned13,
        vec![
            (dir_first.clone(), "libcublas.so.13"),
            (dir_second.clone(), "libcublas.so.13"),
            (dir_first, "libcublas.so.12"),
            (dir_second, "libcublas.so.12"),
        ]
    );

    let root = std::env::temp_dir().join(format!("fire_lib_discovery_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let _guard = TempDirGuard(root.clone());

    let explicit_a = root.join("explicit_a");
    let explicit_b = root.join("explicit_b");
    let missing_dir = root.join("does_not_exist");
    let site_dir = root.join("site_packages");
    let wheel_cublas = site_dir.join("nvidia").join("cublas").join("lib");
    let wheel_nvrtc = site_dir.join("nvidia").join("cuda_nvrtc").join("lib");
    let cuda_home = root.join("cuda_home");
    let cuda_lib64 = cuda_home.join("lib64");
    let cuda_bin = cuda_home.join("bin");

    for dir in [
        &explicit_a,
        &explicit_b,
        &wheel_cublas,
        &wheel_nvrtc,
        &cuda_lib64,
        &cuda_bin,
    ] {
        std::fs::create_dir_all(dir).expect("create temp test dir");
    }

    let fire_env = std::env::join_paths([&explicit_a, &missing_dir, &explicit_a]).expect("join");
    let loader_env = std::env::join_paths([&explicit_b, &explicit_a]).expect("join");
    let tier1 = lib_discovery::collect_tier1_dirs_from(Some(&fire_env), Some(&loader_env));
    assert_eq!(tier1, vec![explicit_a, explicit_b]);

    let site_env = std::env::join_paths([&site_dir]).expect("join");
    let tier3 = lib_discovery::collect_auto_dirs_from(
        Some(&site_env),
        Some(cuda_home.as_os_str()),
        None,
        false,
    );
    assert_eq!(
        tier3,
        vec![site_dir, wheel_cublas, wheel_nvrtc, cuda_lib64, cuda_bin]
    );
}

#[test]
fn cuda_context_compute_capability_and_nvrtc_arch_flag() {
    const TEST_ORDINAL: usize = 777;

    struct MockPropsGuard(usize);
    impl Drop for MockPropsGuard {
        fn drop(&mut self) {
            let _ = remove_mock_device_properties(self.0);
        }
    }
    let _guard = MockPropsGuard(TEST_ORDINAL);

    let cases = [
        (7, 5, "Tesla T4", "--gpu-architecture=compute_75"),
        (8, 0, "NVIDIA A100", "--gpu-architecture=compute_80"),
        (8, 9, "NVIDIA RTX 4090", "--gpu-architecture=compute_89"),
        (9, 0, "NVIDIA H100", "--gpu-architecture=compute_90"),
        (7, 0, "Tesla V100", "--gpu-architecture=compute_75"),
    ];

    for (major, minor, name, expected_flag) in cases {
        install_mock_device_properties(CudaDeviceProperties::new(
            TEST_ORDINAL,
            name,
            major,
            minor,
            16 * 1024 * 1024 * 1024,
            40,
            1024,
            32,
        ));
        let ctx = ops_dispatch::new_mock_cuda_context(TEST_ORDINAL)
            .expect("mock CudaContext must initialize with mock device properties");
        assert_eq!(ctx.compute_capability(), (major, minor));
        assert_eq!(ctx.nvrtc_compute_arch_flag((7, 5)), expected_flag);
        let dbg = format!("{ctx:?}");
        assert!(
            dbg.contains("compute_capability"),
            "Debug formatting must include compute_capability, got: {dbg}"
        );
    }

    let _ = remove_mock_device_properties(TEST_ORDINAL);
    let ctx_unknown = ops_dispatch::new_mock_cuda_context(TEST_ORDINAL)
        .expect("mock CudaContext without properties must still initialize");
    assert_eq!(ctx_unknown.compute_capability(), (0, 0));
    assert_eq!(
        ctx_unknown.nvrtc_compute_arch_flag((7, 5)),
        "--gpu-architecture=compute_75"
    );
}

#[test]
fn nvrtc_compile_to_ptx_retries_descending_compute_arch_on_invalid_option() {
    static RETRY_CREATES: AtomicUsize = AtomicUsize::new(0);
    static RETRY_DESTROYS: AtomicUsize = AtomicUsize::new(0);
    static ATTEMPT_LOG: OnceLock<Mutex<Vec<Vec<String>>>> = OnceLock::new();

    unsafe extern "C" fn retry_create(
        prog: *mut nvrtc::NvrtcProgram,
        _src: *const c_char,
        _name: *const c_char,
        _nh: c_int,
        _h: *const *const c_char,
        _inc: *const *const c_char,
    ) -> nvrtc::NvrtcResult {
        if prog.is_null() {
            return nvrtc::NVRTC_ERROR_INVALID_OPTION;
        }
        let id = RETRY_CREATES.fetch_add(1, Ordering::Relaxed) + 1;
        // SAFETY: Checked non-null output handle slot.
        unsafe { *prog = id as nvrtc::NvrtcProgram };
        nvrtc::NVRTC_SUCCESS
    }

    unsafe extern "C" fn retry_compile(
        _prog: nvrtc::NvrtcProgram,
        num_options: c_int,
        options: *const *const c_char,
    ) -> nvrtc::NvrtcResult {
        let mut opts = Vec::new();
        if num_options > 0 && !options.is_null() {
            for idx in 0..(num_options as usize) {
                // SAFETY: `options` points to `num_options` valid NUL-terminated C strings.
                let opt_ptr = unsafe { *options.add(idx) };
                if !opt_ptr.is_null() {
                    // SAFETY: `opt_ptr` is a valid NUL-terminated CString from `compile_to_ptx`.
                    let s = unsafe { std::ffi::CStr::from_ptr(opt_ptr) }
                        .to_string_lossy()
                        .into_owned();
                    opts.push(s);
                }
            }
        }
        let log = ATTEMPT_LOG.get_or_init(|| Mutex::new(Vec::new()));
        log.lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(opts.clone());

        if opts
            .iter()
            .any(|o| o == "--gpu-architecture=compute_120" || o == "--gpu-architecture=compute_89")
        {
            nvrtc::NVRTC_ERROR_INVALID_OPTION
        } else if opts
            .iter()
            .any(|o| o == "--gpu-architecture=compute_90" || o == "--gpu-architecture=compute_80")
        {
            nvrtc::NVRTC_SUCCESS
        } else {
            6
        }
    }

    unsafe extern "C" fn retry_destroy(prog: *mut nvrtc::NvrtcProgram) -> nvrtc::NvrtcResult {
        if prog.is_null() {
            return nvrtc::NVRTC_ERROR_INVALID_OPTION;
        }
        RETRY_DESTROYS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Checked non-null handle pointer.
        unsafe { *prog = ptr::null_mut() };
        nvrtc::NVRTC_SUCCESS
    }

    let compiler = NvrtcCompiler::from_symbols(NvrtcSymbols {
        nvrtc_create_program: retry_create,
        nvrtc_compile_program: retry_compile,
        nvrtc_get_ptx_size: ctx_mock_nvrtc_ptx_size,
        nvrtc_get_ptx: ctx_mock_nvrtc_ptx,
        nvrtc_get_program_log_size: ctx_mock_nvrtc_log_size,
        nvrtc_get_program_log: ctx_mock_nvrtc_log,
        nvrtc_destroy_program: retry_destroy,
    });

    let creates_before = RETRY_CREATES.load(Ordering::Relaxed);
    let destroys_before = RETRY_DESTROYS.load(Ordering::Relaxed);
    let ptx_120 = compiler
        .compile_to_ptx(
            "fallback_120_kernel",
            "extern \"C\" __global__ void k() {}",
            &["--gpu-architecture=compute_120", "-DFIRE_DQ_TILES=1"],
        )
        .expect("compute_120 invalid option must fall back to compute_90");
    assert_eq!(ptx_120, b".version 8\n\0");
    assert_eq!(RETRY_CREATES.load(Ordering::Relaxed), creates_before + 2);
    assert_eq!(RETRY_DESTROYS.load(Ordering::Relaxed), destroys_before + 2);

    let ptx_89 = compiler
        .compile_to_ptx(
            "fallback_89_kernel",
            "extern \"C\" __global__ void k() {}",
            &["--gpu-architecture=compute_89"],
        )
        .expect("compute_89 invalid option must skip compute_90 and fall back to compute_80");
    assert_eq!(ptx_89, b".version 8\n\0");
    assert_eq!(RETRY_CREATES.load(Ordering::Relaxed), creates_before + 4);
    assert_eq!(RETRY_DESTROYS.load(Ordering::Relaxed), destroys_before + 4);

    let attempts = ATTEMPT_LOG
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    assert_eq!(
        attempts,
        vec![
            vec![
                String::from("--gpu-architecture=compute_120"),
                String::from("-DFIRE_DQ_TILES=1"),
            ],
            vec![
                String::from("--gpu-architecture=compute_90"),
                String::from("-DFIRE_DQ_TILES=1"),
            ],
            vec![String::from("--gpu-architecture=compute_89")],
            vec![String::from("--gpu-architecture=compute_80")],
        ]
    );
}
