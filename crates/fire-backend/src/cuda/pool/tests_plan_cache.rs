use super::mock_vram::{is_live_ptr, mock_driver};
use super::*;

#[test]
fn cuda_buffer_async_host_transfers_with_async_and_sync_fallback_drivers() {
    use super::mock_vram::{
        mock_driver_with_async, ASYNC_DTOH_CALLS, ASYNC_HTOD_CALLS, MOCK_ASYNC_TEST_LOCK,
    };
    use std::sync::atomic::Ordering;

    let _test_guard = MOCK_ASYNC_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // 1) Driver with async H2D/D2H symbols dispatches through cuMemcpy*Async_v2.
    let async_drv = mock_driver_with_async();
    let handle = CudaRuntimeHandle::new(
        0,
        async_drv,
        0xCA11usize as CuContext,
        0x5111usize as CuStream,
    );
    let pool = CudaSlabPool::new(handle);
    let mut buf = pool.alloc_zeroed(128).expect("alloc 128");
    let payload: Vec<u8> = (0..128).map(|i| (i * 3 + 7) as u8).collect();

    let htod_before = ASYNC_HTOD_CALLS.load(Ordering::Relaxed);
    let dtoh_before = ASYNC_DTOH_CALLS.load(Ordering::Relaxed);

    let custom_stream = 0x7777usize as CUstream;
    // SAFETY: Mock async driver completes synchronously in-call; `payload` and `buf` are live.
    unsafe { buf.write_from_host_async(&payload, custom_stream) }.expect("async h2d");
    let mut out = vec![0u8; 128];
    // SAFETY: Mock async driver completes synchronously in-call; `out` and `buf` are live.
    unsafe { buf.read_to_host_async(&mut out, custom_stream) }.expect("async d2h");
    assert_eq!(out, payload);
    assert_eq!(ASYNC_HTOD_CALLS.load(Ordering::Relaxed), htod_before + 1);
    assert_eq!(ASYNC_DTOH_CALLS.load(Ordering::Relaxed), dtoh_before + 1);

    // Length mismatches are rejected cleanly.
    // SAFETY: Length mismatch returns `Err(ShapeMismatch)` before touching driver symbols.
    assert!(matches!(
        unsafe { buf.write_from_host_async(&[1, 2, 3], custom_stream) },
        Err(FireError::ShapeMismatch(_))
    ));
    let mut short = [0u8; 4];
    // SAFETY: Length mismatch returns `Err(ShapeMismatch)` before touching driver symbols.
    assert!(matches!(
        unsafe { buf.read_to_host_async(&mut short, custom_stream) },
        Err(FireError::ShapeMismatch(_))
    ));

    // 2) Driver without async symbols cleanly falls back to synchronous H2D/D2H and
    //    synchronizes any non-null caller stream before running stream-0 copies.
    let sync_drv = mock_driver();
    let sync_handle = CudaRuntimeHandle::new(
        0,
        sync_drv,
        0xCA22usize as CuContext,
        0x5222usize as CuStream,
    );
    let sync_pool = CudaSlabPool::new(sync_handle);
    let mut sync_buf = sync_pool.alloc_zeroed(64).expect("alloc 64");
    let data64: Vec<u8> = (0..64).map(|i| (i ^ 0xA5) as u8).collect();
    // SAFETY: Sync fallback driver completes synchronously; null stream targets context stream.
    unsafe { sync_buf.write_from_host_async(&data64, std::ptr::null_mut()) }
        .expect("sync fallback h2d");
    let mut out64 = vec![0u8; 64];
    // SAFETY: Sync fallback driver completes synchronously; null stream targets context stream.
    unsafe { sync_buf.read_to_host_async(&mut out64, std::ptr::null_mut()) }
        .expect("sync fallback d2h");
    assert_eq!(out64, data64);

    // Non-null caller stream in synchronous fallback path must also be synchronized.
    let syncs_before = super::mock_vram::SYNC_CALLS.load(Ordering::Relaxed);
    // SAFETY: Sync fallback completes synchronously; mock driver accepts non-null `custom_stream`.
    unsafe { sync_buf.write_from_host_async(&data64, custom_stream) }
        .expect("sync fallback h2d custom stream");
    let syncs_after_h2d = super::mock_vram::SYNC_CALLS.load(Ordering::Relaxed);
    // Expects context stream sync + caller stream sync + post-copy context sync (>= 3).
    assert!(
        syncs_after_h2d >= syncs_before + 3,
        "synchronous H2D fallback must synchronize non-null caller stream"
    );
    // SAFETY: Sync fallback completes synchronously; mock driver accepts non-null `custom_stream`.
    unsafe { sync_buf.read_to_host_async(&mut out64, custom_stream) }
        .expect("sync fallback d2h custom stream");
    let syncs_after_d2h = super::mock_vram::SYNC_CALLS.load(Ordering::Relaxed);
    // Expects context stream sync + caller stream sync (>= 2).
    assert!(
        syncs_after_d2h >= syncs_after_h2d + 2,
        "synchronous D2H fallback must synchronize non-null caller stream"
    );
    assert_eq!(out64, data64);
}

#[test]
fn resolve_cuda_pool_config_autosizes_sm75_plus_and_honors_overrides() {
    const MIB: usize = 1024 * 1024;
    assert_eq!(
        resolve_cuda_pool_config(None, 15_360 * MIB, (7, 5), true),
        (11_520 * MIB, true)
    );
    assert_eq!(
        resolve_cuda_pool_config(None, 15_109 * MIB, (7, 5), true),
        (11_328 * MIB, true)
    );
    assert_eq!(
        resolve_cuda_pool_config(None, 24_576 * MIB, (8, 9), true),
        (18_432 * MIB, true)
    );
    assert_eq!(
        resolve_cuda_pool_config(None, 81_920 * MIB, (8, 0), true),
        (32_768 * MIB, true)
    );
    assert_eq!(
        resolve_cuda_pool_config(None, 16_384 * MIB, (7, 0), true),
        (DEFAULT_MAX_CUDA_POOLED_BYTES, false)
    );
    assert_eq!(
        resolve_cuda_pool_config(None, 16_384 * MIB, (7, 5), false),
        (DEFAULT_MAX_CUDA_POOLED_BYTES, false)
    );
    assert_eq!(
        resolve_cuda_pool_config(Some("4608"), 0, (0, 0), false),
        (4608 * MIB, true)
    );
    assert_eq!(
        resolve_cuda_pool_config(Some("0"), 15_360 * MIB, (7, 5), true),
        (0, false)
    );
}

#[test]
fn slab_pool_evicts_largest_bucket_single_sync_and_active_stream_async() {
    use super::mock_vram::{mock_async_symbols, MOCK_ASYNC_TEST_LOCK};
    use crate::cuda::async_rt::{
        current_cuda_stream, set_current_cuda_stream, CudaGraph, CudaStream,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    let _test_guard = MOCK_ASYNC_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    static LOCAL_SYNCS: AtomicUsize = AtomicUsize::new(0);
    static LAST_MEMSET_STREAM: AtomicUsize = AtomicUsize::new(0);
    static LAST_DTOD_STREAM: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn count_sync(st: CuStream) -> crate::cuda::driver::CuResult {
        LOCAL_SYNCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarding to mock stream sync.
        unsafe { (mock_vram::mock_runtime_symbols().cu_stream_synchronize)(st) }
    }
    unsafe extern "system" fn track_memset_async(
        ptr: CuDevicePtr,
        uc: u8,
        n: usize,
        st: CuStream,
    ) -> crate::cuda::driver::CuResult {
        LAST_MEMSET_STREAM.store(st as usize, Ordering::Relaxed);
        // SAFETY: Forwarding to mock async memset.
        unsafe { (mock_async_symbols().cu_memset_d8_async.unwrap())(ptr, uc, n, st) }
    }
    unsafe extern "system" fn track_dtod_async(
        dst: CuDevicePtr,
        src: CuDevicePtr,
        n: usize,
        st: CuStream,
    ) -> crate::cuda::driver::CuResult {
        LAST_DTOD_STREAM.store(st as usize, Ordering::Relaxed);
        // SAFETY: Forwarding to mock async dtod.
        unsafe { (mock_async_symbols().cu_memcpy_dtod_async.unwrap())(dst, src, n, st) }
    }

    let mut r_syms = mock_vram::mock_runtime_symbols();
    r_syms.cu_stream_synchronize = count_sync;
    let mut a_syms = mock_async_symbols();
    a_syms.cu_memset_d8_async = Some(track_memset_async);
    a_syms.cu_memcpy_dtod_async = Some(track_dtod_async);
    let drv = Arc::new(LoadedCudaDriver::from_symbols_with_async(r_syms, a_syms));
    let handle = CudaRuntimeHandle::new(
        0,
        Arc::clone(&drv),
        0xCA33usize as CuContext,
        0x5333usize as CuStream,
    );
    let quantum = 256 * 1024;
    let pool = CudaSlabPool::configured(handle, 4 * quantum, true);

    // Largest-bucket eviction: 3q + 1q cached, drop 2q -> evicts 3q (one sync), keeps 1q + 2q.
    let b_big = pool.alloc_uninit(3 * quantum).unwrap();
    let b_small = pool.alloc_uninit(quantum).unwrap();
    let b_med = pool.alloc_uninit(2 * quantum).unwrap();
    let big_ptr = b_big.device_ptr();
    let small_ptr = b_small.device_ptr();
    let med_ptr = b_med.device_ptr();
    drop(b_big);
    drop(b_small);
    assert_eq!(pool.stats().reserved_pooled_bytes, 4 * quantum);

    let syncs_before_evict = LOCAL_SYNCS.load(Ordering::Relaxed);
    drop(b_med);
    assert_eq!(LOCAL_SYNCS.load(Ordering::Relaxed), syncs_before_evict + 1);
    assert!(!is_live_ptr(big_ptr));
    assert!(is_live_ptr(small_ptr));
    assert!(is_live_ptr(med_ptr));
    assert_eq!(pool.stats().reserved_pooled_bytes, 3 * quantum);

    // Single-sync empty_cache across multiple slabs.
    let syncs_before_empty = LOCAL_SYNCS.load(Ordering::Relaxed);
    pool.empty_cache();
    assert_eq!(LOCAL_SYNCS.load(Ordering::Relaxed), syncs_before_empty + 1);
    assert!(!is_live_ptr(small_ptr));
    assert!(!is_live_ptr(med_ptr));
    assert_eq!(pool.stats().reserved_pooled_bytes, 0);

    // Active-stream async memset_zero & copy_dtod during graph capture skip syncs.
    let prev = set_current_cuda_stream(CudaStream::default_for(0));
    let graph = CudaGraph::new_with_driver(0, Arc::clone(&drv));
    graph.capture_begin(None).unwrap();
    let cap_raw = current_cuda_stream(0).raw_handle() as usize;
    assert_ne!(cap_raw, 0);

    let syncs_before_cap = LOCAL_SYNCS.load(Ordering::Relaxed);
    let z = pool.alloc_zeroed(64).unwrap();
    let mut dst = pool.alloc_uninit(64).unwrap();
    dst.copy_from_device(&z).unwrap();
    assert_eq!(LAST_MEMSET_STREAM.load(Ordering::Relaxed), cap_raw);
    assert_eq!(LAST_DTOD_STREAM.load(Ordering::Relaxed), cap_raw);
    assert_eq!(LOCAL_SYNCS.load(Ordering::Relaxed), syncs_before_cap);

    // Capturing without async symbols returns BackendUnavailable instead of syncing.
    let no_async_handle = CudaRuntimeHandle::new(
        0,
        mock_driver(),
        0xCA44usize as CuContext,
        0x5444usize as CuStream,
    );
    let no_async_pool = CudaSlabPool::new(no_async_handle);
    assert!(matches!(
        no_async_pool.alloc_zeroed(64),
        Err(FireError::BackendUnavailable(_))
    ));
    let na_src = no_async_pool.alloc_uninit(64).unwrap();
    let mut na_dst = no_async_pool.alloc_uninit(64).unwrap();
    assert!(matches!(
        na_dst.copy_from_device(&na_src),
        Err(FireError::BackendUnavailable(_))
    ));

    graph.capture_end().unwrap();
    let _ = set_current_cuda_stream(prev);
}

#[test]
fn memset_zero_and_copy_dtod_sync_policy_across_stream_modes() {
    use super::mock_vram::{mock_async_symbols, MOCK_ASYNC_TEST_LOCK};
    use crate::cuda::async_rt::{
        current_cuda_stream, set_current_cuda_stream, CudaGraph, CudaStream,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    let _test_guard = MOCK_ASYNC_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    static POLICY_SYNCS: AtomicUsize = AtomicUsize::new(0);
    static LAST_SYNC_STREAM: AtomicUsize = AtomicUsize::new(0);
    static LAST_MEMSET_STREAM: AtomicUsize = AtomicUsize::new(0);
    static LAST_DTOD_STREAM: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn count_sync(st: CuStream) -> crate::cuda::driver::CuResult {
        POLICY_SYNCS.fetch_add(1, Ordering::Relaxed);
        LAST_SYNC_STREAM.store(st as usize, Ordering::Relaxed);
        // SAFETY: Forwarding to mock stream sync.
        unsafe { (mock_vram::mock_runtime_symbols().cu_stream_synchronize)(st) }
    }
    unsafe extern "system" fn track_memset_async(
        ptr: CuDevicePtr,
        uc: u8,
        n: usize,
        st: CuStream,
    ) -> crate::cuda::driver::CuResult {
        LAST_MEMSET_STREAM.store(st as usize, Ordering::Relaxed);
        // SAFETY: Forwarding to mock async memset.
        unsafe { (mock_async_symbols().cu_memset_d8_async.unwrap())(ptr, uc, n, st) }
    }
    unsafe extern "system" fn track_dtod_async(
        dst: CuDevicePtr,
        src: CuDevicePtr,
        n: usize,
        st: CuStream,
    ) -> crate::cuda::driver::CuResult {
        LAST_DTOD_STREAM.store(st as usize, Ordering::Relaxed);
        // SAFETY: Forwarding to mock async dtod.
        unsafe { (mock_async_symbols().cu_memcpy_dtod_async.unwrap())(dst, src, n, st) }
    }

    let mut r_syms = mock_vram::mock_runtime_symbols();
    r_syms.cu_stream_synchronize = count_sync;
    let mut a_syms = mock_async_symbols();
    a_syms.cu_memset_d8_async = Some(track_memset_async);
    a_syms.cu_memcpy_dtod_async = Some(track_dtod_async);
    let drv = Arc::new(LoadedCudaDriver::from_symbols_with_async(r_syms, a_syms));
    let default_stream_raw = 0x5555usize;
    let handle = CudaRuntimeHandle::new(
        0,
        Arc::clone(&drv),
        0xCA55usize as CuContext,
        default_stream_raw as CuStream,
    );
    let pool = CudaSlabPool::new(handle);
    let src = pool.alloc_from_bytes(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    let mut dst = pool.alloc_uninit(8).unwrap();

    struct RestoreStream(CudaStream);
    impl Drop for RestoreStream {
        fn drop(&mut self) {
            let _ = set_current_cuda_stream(self.0.clone());
        }
    }
    let _restore = RestoreStream(set_current_cuda_stream(CudaStream::default_for(0)));

    // 1) Default stream: 0-sync async pipelining on context stream.
    let s0 = POLICY_SYNCS.load(Ordering::Relaxed);
    pool.memset_zero(dst.device_ptr(), dst.len()).unwrap();
    assert_eq!(
        LAST_MEMSET_STREAM.load(Ordering::Relaxed),
        default_stream_raw
    );
    assert_eq!(POLICY_SYNCS.load(Ordering::Relaxed), s0);
    dst.copy_from_device(&src).unwrap();
    assert_eq!(LAST_DTOD_STREAM.load(Ordering::Relaxed), default_stream_raw);
    assert_eq!(POLICY_SYNCS.load(Ordering::Relaxed), s0);

    // 2) Non-default non-capturing stream: syncs target stream after memset_zero and copy_dtod.
    let user_stream = CudaStream::new_with_driver(0, 0, Arc::clone(&drv)).unwrap();
    let user_raw = user_stream.raw_handle() as usize;
    assert_ne!(user_raw, 0);
    assert_ne!(user_raw, default_stream_raw);
    let _ = set_current_cuda_stream(user_stream);

    let s1 = POLICY_SYNCS.load(Ordering::Relaxed);
    pool.memset_zero(dst.device_ptr(), dst.len()).unwrap();
    assert_eq!(LAST_MEMSET_STREAM.load(Ordering::Relaxed), user_raw);
    assert_eq!(LAST_SYNC_STREAM.load(Ordering::Relaxed), user_raw);
    assert_eq!(POLICY_SYNCS.load(Ordering::Relaxed), s1 + 1);

    dst.copy_from_device(&src).unwrap();
    assert_eq!(LAST_DTOD_STREAM.load(Ordering::Relaxed), user_raw);
    assert_eq!(LAST_SYNC_STREAM.load(Ordering::Relaxed), user_raw);
    assert_eq!(POLICY_SYNCS.load(Ordering::Relaxed), s1 + 2);

    // 3) Capturing stream: stays 0-sync for both memset_zero and copy_dtod.
    let _ = set_current_cuda_stream(CudaStream::default_for(0));
    let graph = CudaGraph::new_with_driver(0, Arc::clone(&drv));
    graph.capture_begin(None).unwrap();
    let cap_raw = current_cuda_stream(0).raw_handle() as usize;
    assert_ne!(cap_raw, 0);

    let s2 = POLICY_SYNCS.load(Ordering::Relaxed);
    pool.memset_zero(dst.device_ptr(), dst.len()).unwrap();
    assert_eq!(LAST_MEMSET_STREAM.load(Ordering::Relaxed), cap_raw);
    assert_eq!(POLICY_SYNCS.load(Ordering::Relaxed), s2);
    dst.copy_from_device(&src).unwrap();
    assert_eq!(LAST_DTOD_STREAM.load(Ordering::Relaxed), cap_raw);
    assert_eq!(POLICY_SYNCS.load(Ordering::Relaxed), s2);
    graph.capture_end().unwrap();
}
