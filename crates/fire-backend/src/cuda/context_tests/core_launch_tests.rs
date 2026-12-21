use super::super::*;
use crate::cuda::driver::CuResult;
use crate::cuda::pool::mock_vram::{mock_driver, mock_runtime_symbols};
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

pub(super) unsafe extern "C" fn ctx_mock_nvrtc_create(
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

pub(super) unsafe extern "C" fn ctx_mock_nvrtc_compile(
    _prog: nvrtc::NvrtcProgram,
    _n: c_int,
    _opts: *const *const c_char,
) -> nvrtc::NvrtcResult {
    nvrtc::NVRTC_SUCCESS
}

pub(super) unsafe extern "C" fn ctx_mock_nvrtc_ptx_size(
    _prog: nvrtc::NvrtcProgram,
    sz: *mut usize,
) -> nvrtc::NvrtcResult {
    // SAFETY: Caller passes valid output pointer.
    unsafe { *sz = 12 };
    nvrtc::NVRTC_SUCCESS
}

pub(super) unsafe extern "C" fn ctx_mock_nvrtc_ptx(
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

pub(super) unsafe extern "C" fn ctx_mock_nvrtc_log_size(
    _prog: nvrtc::NvrtcProgram,
    sz: *mut usize,
) -> nvrtc::NvrtcResult {
    // SAFETY: Caller passes valid output pointer.
    unsafe { *sz = 0 };
    nvrtc::NVRTC_SUCCESS
}

pub(super) unsafe extern "C" fn ctx_mock_nvrtc_log(
    _prog: nvrtc::NvrtcProgram,
    _buf: *mut c_char,
) -> nvrtc::NvrtcResult {
    nvrtc::NVRTC_SUCCESS
}

pub(super) unsafe extern "C" fn ctx_mock_nvrtc_destroy(
    prog: *mut nvrtc::NvrtcProgram,
) -> nvrtc::NvrtcResult {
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
