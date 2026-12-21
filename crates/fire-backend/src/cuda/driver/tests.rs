use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use fire_types::FireError;

use super::*;

static MOCK_CUBLAS_CREATE_CALLS: AtomicUsize = AtomicUsize::new(0);
static MOCK_CUBLAS_SET_STREAM_CALLS: AtomicUsize = AtomicUsize::new(0);
static MOCK_CUBLAS_SGEMM_CALLS: AtomicUsize = AtomicUsize::new(0);
static MOCK_CUBLAS_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn mock_cublas_create(handle: *mut CublasHandle) -> CublasStatus {
    if handle.is_null() {
        return 1;
    }
    MOCK_CUBLAS_CREATE_CALLS.fetch_add(1, Ordering::Relaxed);
    // SAFETY: Checked non-null; test caller passes a valid mutable `CublasHandle` slot.
    unsafe { *handle = 0x1234usize as CublasHandle };
    CUBLAS_STATUS_SUCCESS
}

unsafe extern "system" fn mock_cublas_destroy(handle: CublasHandle) -> CublasStatus {
    if handle.is_null() {
        return 1;
    }
    MOCK_CUBLAS_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
    CUBLAS_STATUS_SUCCESS
}

unsafe extern "system" fn mock_cublas_set_stream(
    handle: CublasHandle,
    _stream: CuStream,
) -> CublasStatus {
    if handle.is_null() {
        return 1;
    }
    MOCK_CUBLAS_SET_STREAM_CALLS.fetch_add(1, Ordering::Relaxed);
    CUBLAS_STATUS_SUCCESS
}

unsafe extern "system" fn mock_cublas_sgemm(
    handle: CublasHandle,
    _transa: CublasOperation,
    _transb: CublasOperation,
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
) -> CublasStatus {
    if handle.is_null() || alpha.is_null() || beta.is_null() || m <= 0 || n <= 0 || k <= 0 {
        return 7;
    }
    MOCK_CUBLAS_SGEMM_CALLS.fetch_add(1, Ordering::Relaxed);
    CUBLAS_STATUS_SUCCESS
}

#[test]
fn missing_driver_and_cublas_candidates_return_clean_unavailable() {
    let drv = LoadedCudaDriver::load_from_candidates(&[
        "__fire_missing_nvcuda_0__.dll",
        "__fire_missing_libcuda_1__.so.1",
    ]);
    assert!(matches!(drv, Err(FireError::BackendUnavailable(_))));

    let cublas = LoadedCublas::try_load_from_candidates(&[
        "__fire_missing_cublas_0__.dll",
        "__fire_missing_libcublas_1__.so.12",
    ]);
    assert!(cublas.is_none());
}

#[test]
fn cu_check_and_cublas_check_map_error_codes() {
    assert!(cu_check(CUDA_SUCCESS, "cuInit").is_ok());
    assert!(matches!(
        cu_check(CUDA_ERROR_NO_DEVICE, "cuDeviceGetCount"),
        Err(FireError::BackendUnavailable(_))
    ));
    assert!(matches!(
        cu_check(CUDA_ERROR_NOT_INITIALIZED, "cuCtxCreate"),
        Err(FireError::BackendUnavailable(_))
    ));
    assert!(matches!(
        cu_check(2, "cuMemAlloc_v2"),
        Err(FireError::BackendError(_))
    ));

    assert!(cublas_check(CUBLAS_STATUS_SUCCESS, "cublasSgemm_v2").is_ok());
    assert!(matches!(
        cublas_check(7, "cublasSgemm_v2"),
        Err(FireError::BackendError(_))
    ));
}

#[test]
fn injectable_mock_cublas_symbols_roundtrip() {
    let before_create = MOCK_CUBLAS_CREATE_CALLS.load(Ordering::Relaxed);
    let before_set_stream = MOCK_CUBLAS_SET_STREAM_CALLS.load(Ordering::Relaxed);
    let before_sgemm = MOCK_CUBLAS_SGEMM_CALLS.load(Ordering::Relaxed);
    let before_destroy = MOCK_CUBLAS_DESTROY_CALLS.load(Ordering::Relaxed);

    let cublas = LoadedCublas::from_symbols(CublasSymbols {
        cublas_create: mock_cublas_create,
        cublas_destroy: mock_cublas_destroy,
        cublas_set_stream: Some(mock_cublas_set_stream),
        cublas_set_workspace: None,
        cublas_sgemm: mock_cublas_sgemm,
        cublas_sgemm_strided_batched: None,
        cublas_gemm_ex: None,
        cublas_gemm_strided_batched_ex: None,
    });

    let mut handle: CublasHandle = std::ptr::null_mut();
    // SAFETY: Mock cuBLAS symbols are valid local functions matching C ABI.
    let st_create = unsafe { (cublas.symbols.cublas_create)(&mut handle) };
    assert!(cublas_check(st_create, "cublasCreate_v2").is_ok());
    assert!(!handle.is_null());

    if let Some(set_stream) = cublas.symbols.cublas_set_stream {
        // SAFETY: Valid mock handle returned by `mock_cublas_create`.
        let st_stream = unsafe { set_stream(handle, 0x5678usize as CuStream) };
        assert!(cublas_check(st_stream, "cublasSetStream_v2").is_ok());
    }

    let alpha = 1.0f32;
    let beta = 0.0f32;
    // SAFETY: Valid mock handle and host scalar pointers.
    let st_gemm = unsafe {
        (cublas.symbols.cublas_sgemm)(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            4,
            4,
            4,
            &alpha,
            std::ptr::null(),
            4,
            std::ptr::null(),
            4,
            &beta,
            std::ptr::null_mut(),
            4,
        )
    };
    assert!(cublas_check(st_gemm, "cublasSgemm_v2").is_ok());

    // SAFETY: Valid mock handle returned by `mock_cublas_create`.
    let st_destroy = unsafe { (cublas.symbols.cublas_destroy)(handle) };
    assert!(cublas_check(st_destroy, "cublasDestroy_v2").is_ok());

    assert_eq!(
        MOCK_CUBLAS_CREATE_CALLS.load(Ordering::Relaxed),
        before_create + 1
    );
    assert_eq!(
        MOCK_CUBLAS_SET_STREAM_CALLS.load(Ordering::Relaxed),
        before_set_stream + 1
    );
    assert_eq!(
        MOCK_CUBLAS_SGEMM_CALLS.load(Ordering::Relaxed),
        before_sgemm + 1
    );
    assert_eq!(
        MOCK_CUBLAS_DESTROY_CALLS.load(Ordering::Relaxed),
        before_destroy + 1
    );
}

#[test]
fn cuda_driver_optional_async_wrappers_handle_absent_and_present_symbols() {
    use crate::cuda::pool::mock_vram::{
        mock_async_symbols, mock_driver, mock_driver_with_async, mock_runtime_symbols,
        EVENT_CREATE_CALLS, EVENT_DESTROY_CALLS, EVENT_ELAPSED_CALLS, GRAPH_BEGIN_CALLS,
        GRAPH_DESTROY_CALLS, GRAPH_END_CALLS, GRAPH_EXEC_DESTROY_CALLS, GRAPH_INSTANTIATE_CALLS,
        GRAPH_INSTANTIATE_V2_CALLS, GRAPH_LAUNCH_CALLS, MOCK_ASYNC_TEST_LOCK, PINNED_ALLOC_CALLS,
        PINNED_FREE_CALLS, STREAM_PRIORITY_CREATE_CALLS,
    };

    let _test_guard = MOCK_ASYNC_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // 1) Driver with no optional async symbols returns BackendUnavailable cleanly.
    let basic = mock_driver();
    assert!(!basic.is_live_library());
    assert!(matches!(
        basic.stream_create_with_priority(CU_STREAM_NON_BLOCKING, -1),
        Err(FireError::BackendUnavailable(_))
    ));
    // SAFETY: `basic` has `cu_stream_query = None`, so the handle is never dereferenced.
    assert!(matches!(
        unsafe { basic.stream_query(0x100usize as CUstream) },
        Err(FireError::BackendUnavailable(_))
    ));
    assert!(matches!(
        basic.event_create(CU_EVENT_DEFAULT),
        Err(FireError::BackendUnavailable(_))
    ));
    assert!(matches!(
        basic.mem_alloc_host(64),
        Err(FireError::BackendUnavailable(_))
    ));
    // SAFETY: `basic` has `cu_stream_begin_capture = None`, so the handle is never dereferenced.
    assert!(matches!(
        unsafe {
            basic.stream_begin_capture(0x100usize as CUstream, CU_STREAM_CAPTURE_MODE_GLOBAL)
        },
        Err(FireError::BackendUnavailable(_))
    ));
    // SAFETY: `basic` has no graph-instantiate symbol, so the handle is never dereferenced.
    assert!(matches!(
        unsafe { basic.graph_instantiate(0x200usize as CUgraph, 0) },
        Err(FireError::BackendUnavailable(_))
    ));

    // 2) Driver with all async/event/pinned/graph symbols succeeds end-to-end.
    let drv = mock_driver_with_async();
    let prio_before = STREAM_PRIORITY_CREATE_CALLS.load(Ordering::Relaxed);
    let ev_c_before = EVENT_CREATE_CALLS.load(Ordering::Relaxed);
    let ev_d_before = EVENT_DESTROY_CALLS.load(Ordering::Relaxed);
    let ev_e_before = EVENT_ELAPSED_CALLS.load(Ordering::Relaxed);
    let pin_a_before = PINNED_ALLOC_CALLS.load(Ordering::Relaxed);
    let pin_f_before = PINNED_FREE_CALLS.load(Ordering::Relaxed);
    let gb_before = GRAPH_BEGIN_CALLS.load(Ordering::Relaxed);
    let ge_before = GRAPH_END_CALLS.load(Ordering::Relaxed);
    let gi_before = GRAPH_INSTANTIATE_CALLS.load(Ordering::Relaxed);
    let gl_before = GRAPH_LAUNCH_CALLS.load(Ordering::Relaxed);
    let gd_before = GRAPH_DESTROY_CALLS.load(Ordering::Relaxed);
    let ged_before = GRAPH_EXEC_DESTROY_CALLS.load(Ordering::Relaxed);

    let st = drv
        .stream_create_with_priority(CU_STREAM_NON_BLOCKING, -1)
        .expect("stream_create_with_priority");
    // SAFETY: `st` was freshly created by `drv.stream_create_with_priority` and is live.
    assert!(unsafe { drv.stream_query(st) }.expect("stream_query"));
    // SAFETY: `st` is a live mock `CUstream` created on `drv`.
    unsafe { drv.stream_synchronize(st) }.expect("stream_synchronize");

    let e1 = drv.event_create(CU_EVENT_DEFAULT).expect("event_create 1");
    let e2 = drv.event_create(CU_EVENT_DEFAULT).expect("event_create 2");
    // SAFETY: `e1`, `e2`, and `st` are live mock handles created on `drv`.
    unsafe {
        drv.event_record(e1, st).expect("event_record 1");
        drv.stream_wait_event(st, e1, 0).expect("stream_wait_event");
        drv.event_record(e2, st).expect("event_record 2");
        drv.event_synchronize(e2).expect("event_synchronize");
        assert!(drv.event_query(e2).expect("event_query"));
        let elapsed = drv.event_elapsed_time(e1, e2).expect("event_elapsed_time");
        assert!((elapsed - 1.25).abs() < 1e-6);
        drv.event_destroy(e1).expect("event_destroy 1");
        drv.event_destroy(e2).expect("event_destroy 2");
    }

    let host_ptr = drv.mem_alloc_host(256).expect("mem_alloc_host");
    assert!(!host_ptr.is_null());
    // SAFETY: `host_ptr` was allocated by `drv.mem_alloc_host` and is freed once here.
    unsafe { drv.mem_free_host(host_ptr) }.expect("mem_free_host");

    // SAFETY: `st` is a live mock stream and `g`/`gexec` are produced and destroyed in order.
    unsafe {
        drv.stream_begin_capture(st, CU_STREAM_CAPTURE_MODE_GLOBAL)
            .expect("stream_begin_capture");
        let g = drv.stream_end_capture(st).expect("stream_end_capture");
        let gexec = drv.graph_instantiate(g, 0).expect("graph_instantiate");
        drv.graph_launch(gexec, st).expect("graph_launch");
        drv.graph_exec_destroy(gexec).expect("graph_exec_destroy");
        drv.graph_destroy(g).expect("graph_destroy");
        drv.stream_destroy(st).expect("stream_destroy");
    }

    assert_eq!(
        STREAM_PRIORITY_CREATE_CALLS.load(Ordering::Relaxed),
        prio_before + 1
    );
    assert_eq!(EVENT_CREATE_CALLS.load(Ordering::Relaxed), ev_c_before + 2);
    assert_eq!(EVENT_DESTROY_CALLS.load(Ordering::Relaxed), ev_d_before + 2);
    assert_eq!(EVENT_ELAPSED_CALLS.load(Ordering::Relaxed), ev_e_before + 1);
    assert_eq!(PINNED_ALLOC_CALLS.load(Ordering::Relaxed), pin_a_before + 1);
    assert_eq!(PINNED_FREE_CALLS.load(Ordering::Relaxed), pin_f_before + 1);
    assert_eq!(GRAPH_BEGIN_CALLS.load(Ordering::Relaxed), gb_before + 1);
    assert_eq!(GRAPH_END_CALLS.load(Ordering::Relaxed), ge_before + 1);
    assert_eq!(
        GRAPH_INSTANTIATE_CALLS.load(Ordering::Relaxed),
        gi_before + 1
    );
    assert_eq!(GRAPH_LAUNCH_CALLS.load(Ordering::Relaxed), gl_before + 1);
    assert_eq!(GRAPH_DESTROY_CALLS.load(Ordering::Relaxed), gd_before + 1);
    assert_eq!(
        GRAPH_EXEC_DESTROY_CALLS.load(Ordering::Relaxed),
        ged_before + 1
    );

    // 3) Fallback to cuGraphInstantiate_v2 when cuGraphInstantiateWithFlags is absent,
    //    and CUDA_ERROR_NOT_READY -> Ok(false) on stream_query/event_query.
    unsafe extern "system" fn mock_not_ready_stream(_s: CUstream) -> CuResult {
        CUDA_ERROR_NOT_READY
    }
    unsafe extern "system" fn mock_not_ready_event(_e: CUevent) -> CuResult {
        CUDA_ERROR_NOT_READY
    }

    let mut legacy_async = mock_async_symbols();
    legacy_async.cu_graph_instantiate_with_flags = None;
    legacy_async.cu_stream_query = Some(mock_not_ready_stream);
    legacy_async.cu_event_query = Some(mock_not_ready_event);
    let legacy_drv =
        LoadedCudaDriver::from_symbols_with_async(mock_runtime_symbols(), legacy_async);

    let v2_before = GRAPH_INSTANTIATE_V2_CALLS.load(Ordering::Relaxed);
    // SAFETY: `legacy_drv` uses mock symbols that inspect handle nullness without dereferencing.
    let g_exec_v2 = unsafe { legacy_drv.graph_instantiate(0x3333usize as CUgraph, 0) }
        .expect("v2 graph instantiate fallback");
    assert!(!g_exec_v2.is_null());
    assert_eq!(
        GRAPH_INSTANTIATE_V2_CALLS.load(Ordering::Relaxed),
        v2_before + 1
    );
    // SAFETY: `legacy_drv` uses mock `mock_not_ready_stream` which does not dereference handle.
    assert!(!unsafe { legacy_drv.stream_query(0x100usize as CUstream) }
        .expect("not-ready stream query"));
    // SAFETY: `legacy_drv` uses mock `mock_not_ready_event` which does not dereference handle.
    assert!(
        !unsafe { legacy_drv.event_query(0x200usize as CUevent) }.expect("not-ready event query")
    );
}

#[test]
fn cublas_lt_abi_layout_constants_and_mock_symbols() {
    assert_eq!(std::mem::size_of::<CublasLtMatmulAlgo>(), 64);
    assert_eq!(std::mem::align_of::<CublasLtMatmulAlgo>(), 8);
    #[cfg(target_pointer_width = "64")]
    assert_eq!(std::mem::size_of::<CublasLtMatmulHeuristicResult>(), 96);
    assert_eq!(std::mem::align_of::<CublasLtMatmulHeuristicResult>(), 8);

    assert_eq!(CUDA_R_8F_E4M3, 28);
    assert_eq!(CUDA_R_8F_E5M2, 29);
    assert_eq!(CUBLASLT_MATMUL_DESC_TRANSA, 3);
    assert_eq!(CUBLASLT_MATMUL_DESC_TRANSB, 4);
    assert_eq!(CUBLASLT_MATMUL_DESC_EPILOGUE, 7);
    assert_eq!(CUBLASLT_MATMUL_DESC_BIAS_POINTER, 8);
    assert_eq!(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, 17);
    assert_eq!(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, 18);
    assert_eq!(CUBLASLT_MATMUL_DESC_FAST_ACCUM, 25);
    assert_eq!(CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, 26);
    assert_eq!(CUBLASLT_EPILOGUE_DEFAULT, 1);
    assert_eq!(CUBLASLT_EPILOGUE_BIAS, 4);
    assert_eq!(CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, 1);
    assert!(!cublas_lt_library_candidates().is_empty());

    unsafe extern "system" fn lt_create(h: *mut CublasLtHandle) -> CublasStatus {
        if h.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null local test slot.
        unsafe { *h = 0x4321usize as CublasLtHandle };
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_destroy(_: CublasLtHandle) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_desc_new(
        _: *mut CublasLtMatmulDesc,
        _: c_int,
        _: c_int,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_desc_attr(
        _: CublasLtMatmulDesc,
        _: c_int,
        _: *const c_void,
        _: usize,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_layout_new(
        _: *mut CublasLtMatrixLayout,
        _: c_int,
        _: u64,
        _: u64,
        _: i64,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_pref_new(_: *mut CublasLtMatmulPreference) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_heur(
        _: CublasLtHandle,
        _: CublasLtMatmulDesc,
        _: CublasLtMatrixLayout,
        _: CublasLtMatrixLayout,
        _: CublasLtMatrixLayout,
        _: CublasLtMatrixLayout,
        _: CublasLtMatmulPreference,
        _: c_int,
        _: *mut CublasLtMatmulHeuristicResult,
        _: *mut c_int,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_mm(
        _: CublasLtHandle,
        _: CublasLtMatmulDesc,
        _: *const c_void,
        _: *const c_void,
        _: CublasLtMatrixLayout,
        _: *const c_void,
        _: CublasLtMatrixLayout,
        _: *const c_void,
        _: *const c_void,
        _: CublasLtMatrixLayout,
        _: *mut c_void,
        _: CublasLtMatrixLayout,
        _: *const CublasLtMatmulAlgo,
        _: *mut c_void,
        _: usize,
        _: CuStream,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }

    let base = CublasSymbols {
        cublas_create: mock_cublas_create,
        cublas_destroy: mock_cublas_destroy,
        cublas_set_stream: Some(mock_cublas_set_stream),
        cublas_set_workspace: None,
        cublas_sgemm: mock_cublas_sgemm,
        cublas_sgemm_strided_batched: None,
        cublas_gemm_ex: None,
        cublas_gemm_strided_batched_ex: None,
    };
    let lt_syms = CublasLtSymbols {
        cublas_lt_create: lt_create,
        cublas_lt_destroy: lt_destroy,
        cublas_lt_matmul_desc_create: lt_desc_new,
        cublas_lt_matmul_desc_destroy: lt_destroy,
        cublas_lt_matmul_desc_set_attribute: lt_desc_attr,
        cublas_lt_matrix_layout_create: lt_layout_new,
        cublas_lt_matrix_layout_destroy: lt_destroy,
        cublas_lt_matmul_preference_create: lt_pref_new,
        cublas_lt_matmul_preference_destroy: lt_destroy,
        cublas_lt_matmul_preference_set_attribute: lt_desc_attr,
        cublas_lt_matmul_algo_get_heuristic: lt_heur,
        cublas_lt_matmul: lt_mm,
    };
    assert!(LoadedCublas::from_symbols(base).lt_symbols.is_none());
    let with_lt = LoadedCublas::from_symbols_with_lt(base, lt_syms);
    let lt = with_lt.lt_symbols.expect("lt_symbols");
    let mut h: CublasLtHandle = ptr::null_mut();
    // SAFETY: Valid local mock cuBLASLt function pointers.
    assert_eq!(
        unsafe { (lt.cublas_lt_create)(&mut h) },
        CUBLAS_STATUS_SUCCESS
    );
    assert!(!h.is_null());
    // SAFETY: Valid local mock handle created above.
    assert_eq!(unsafe { (lt.cublas_lt_destroy)(h) }, CUBLAS_STATUS_SUCCESS);
}
