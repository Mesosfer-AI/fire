//! Isolated VRAM slab pool scoped to a single [`crate::cuda::async_rt::CudaGraph`] capture.
//!
//! While stream capture is active on the current thread, dropped transient [`super::CudaBuffer`]
//! slabs park inside the owning [`GraphCapturePool`] instead of returning to the global
//! [`super::CudaSlabPool`] buckets. Subsequent allocations within the same capture reuse those
//! parked slabs, while post-capture eager allocations and `empty_cache()` cannot alias or free
//! them until the captured graph resets or drops.

use std::any::Any;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, Weak};

use crate::cuda::driver::CuDevicePtr;
use crate::cuda::pool::CudaSlabPool;

thread_local! {
    static ACTIVE_CAPTURE_POOL: RefCell<Option<Weak<GraphCapturePool>>> =
        const { RefCell::new(None) };
}

/// Per-graph isolated idle slab container owned by `CudaGraphState`.
pub(crate) struct GraphCapturePool {
    ordinal: usize,
    pool: Arc<CudaSlabPool>,
    idle: Mutex<BTreeMap<usize, Vec<CuDevicePtr>>>,
    pinned_resources: Mutex<Vec<Box<dyn Any + Send + Sync>>>,
}

impl GraphCapturePool {
    fn new(ordinal: usize, pool: Arc<CudaSlabPool>) -> Arc<Self> {
        Arc::new(Self {
            ordinal,
            pool,
            idle: Mutex::new(BTreeMap::new()),
            pinned_resources: Mutex::new(Vec::new()),
        })
    }

    /// Parks a capture-owned slab in this pool so post-capture drops stay isolated until graph reset.
    pub(crate) fn park_slab(&self, ptr: CuDevicePtr, logical_len: usize, cap: usize) {
        if ptr == 0 || cap == 0 {
            self.pool.tracker.record_free(logical_len, 0);
            return;
        }
        let mut guard = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        guard.entry(cap).or_default().push(ptr);
        self.pool.tracker.record_free(logical_len, cap);
    }
}

impl Drop for GraphCapturePool {
    fn drop(&mut self) {
        let self_ptr: *const Self = self;
        let _ = ACTIVE_CAPTURE_POOL.try_with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut() {
                if slot
                    .as_ref()
                    .is_some_and(|weak| std::ptr::eq(weak.as_ptr(), self_ptr))
                {
                    *slot = None;
                }
            }
        });
        let drained = {
            let mut guard = self.idle.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        if !drained.is_empty() {
            self.pool.reclaim_captured_slabs(drained);
        }
        let pinned = {
            let mut guard = self
                .pinned_resources
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        drop(pinned);
    }
}

fn active_capture_pool(ordinal: usize, pool: &Arc<CudaSlabPool>) -> Option<Arc<GraphCapturePool>> {
    ACTIVE_CAPTURE_POOL
        .try_with(|cell| {
            let mut slot = cell.borrow_mut();
            let weak = slot.as_ref()?;
            let Some(gp) = weak.upgrade() else {
                *slot = None;
                return None;
            };
            if gp.ordinal == ordinal && Arc::ptr_eq(&gp.pool, pool) {
                Some(gp)
            } else {
                None
            }
        })
        .ok()
        .flatten()
}

/// Installs a fresh [`GraphCapturePool`] in thread-local storage for `ordinal` and returns it.
pub(crate) fn begin_capture_pool(ordinal: usize, pool: Arc<CudaSlabPool>) -> Arc<GraphCapturePool> {
    let gp = GraphCapturePool::new(ordinal, pool);
    let weak = Arc::downgrade(&gp);
    let _ = ACTIVE_CAPTURE_POOL.try_with(|cell| {
        *cell.borrow_mut() = Some(weak);
    });
    gp
}

/// Clears thread-local capture-pool routing if it still points to `expected` on `ordinal`.
pub(crate) fn end_capture_pool(ordinal: usize, expected: &Arc<GraphCapturePool>) {
    if expected.ordinal != ordinal {
        return;
    }
    let expected_ptr = Arc::as_ptr(expected);
    let _ = ACTIVE_CAPTURE_POOL.try_with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot
            .as_ref()
            .is_some_and(|weak| std::ptr::eq(weak.as_ptr(), expected_ptr))
        {
            *slot = None;
        }
    });
}

/// Attempts to reuse an idle slab of size `bucket` from the active capture pool.
pub(crate) fn try_checkout_idle(
    ordinal: usize,
    pool: &Arc<CudaSlabPool>,
    bucket: usize,
) -> Option<CuDevicePtr> {
    let gp = active_capture_pool(ordinal, pool)?;
    let mut guard = gp.idle.lock().unwrap_or_else(|e| e.into_inner());
    let ptr = guard.get_mut(&bucket).and_then(Vec::pop)?;
    if guard.get(&bucket).is_some_and(Vec::is_empty) {
        guard.remove(&bucket);
    }
    pool.tracker.record_pool_release(bucket);
    Some(ptr)
}

/// Returns a weak handle to the active capture pool for `(ordinal, pool)` if capturing.
pub(crate) fn current_capture_pool_weak(
    ordinal: usize,
    pool: &Arc<CudaSlabPool>,
) -> Option<Weak<GraphCapturePool>> {
    active_capture_pool(ordinal, pool).map(|gp| Arc::downgrade(&gp))
}

/// Pins an arbitrary resource (such as a cached inference weight tensor) to the active capture
/// pool on `ordinal` so it cannot be freed until the captured graph resets or drops.
pub(crate) fn pin_resource(ordinal: usize, resource: Box<dyn Any + Send + Sync>) -> bool {
    let maybe_gp = ACTIVE_CAPTURE_POOL
        .try_with(|cell| {
            let mut slot = cell.borrow_mut();
            let weak = slot.as_ref()?;
            let Some(gp) = weak.upgrade() else {
                *slot = None;
                return None;
            };
            (gp.ordinal == ordinal).then_some(gp)
        })
        .ok()
        .flatten();
    let Some(gp) = maybe_gp else {
        return false;
    };
    let mut guard = gp
        .pinned_resources
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.push(resource);
    true
}

/// Attempts to park a dropped slab inside the active capture pool instead of global buckets.
pub(crate) fn try_park_slab(
    ordinal: usize,
    pool: &Arc<CudaSlabPool>,
    ptr: CuDevicePtr,
    logical_len: usize,
    cap: usize,
) -> bool {
    if ptr == 0 || cap == 0 {
        return false;
    }
    let Some(gp) = active_capture_pool(ordinal, pool) else {
        return false;
    };
    gp.park_slab(ptr, logical_len, cap);
    true
}

#[cfg(test)]
mod tests {
    use std::ffi::c_int;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::cuda::async_rt::{
        current_cuda_stream, set_current_cuda_stream, CudaGraph, CudaStream,
    };
    use crate::cuda::driver::{
        CUgraphExec, CuContext, CuDevice, CuResult, CuStream, LoadedCudaDriver, CUDA_SUCCESS,
    };
    use crate::cuda::ops_dispatch::MockCudaContextGuard;
    use crate::cuda::pool::mock_vram::{
        is_live_ptr, mock_async_symbols, mock_runtime_symbols, MOCK_ASYNC_TEST_LOCK,
    };
    use crate::cuda::pool::CudaRuntimeHandle;
    use crate::cuda::CudaContext;

    unsafe extern "system" fn mock_many_device_count(count: *mut c_int) -> CuResult {
        if count.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *count = 1024 };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_many_device_get(dev: *mut CuDevice, ordinal: c_int) -> CuResult {
        if dev.is_null() || !(0..1024).contains(&ordinal) {
            return 101;
        }
        // SAFETY: Checked non-null.
        unsafe { *dev = ordinal };
        CUDA_SUCCESS
    }

    fn make_driver(
        mem_free_override: Option<crate::cuda::driver::FnCuMemFree>,
        graph_launch_override: Option<crate::cuda::driver::FnCuGraphLaunch>,
    ) -> Arc<LoadedCudaDriver> {
        let mut r_syms = mock_runtime_symbols();
        r_syms.cu_device_get_count = mock_many_device_count;
        r_syms.cu_device_get = mock_many_device_get;
        if let Some(f) = mem_free_override {
            r_syms.cu_mem_free = f;
        }
        let mut a_syms = mock_async_symbols();
        if let Some(f) = graph_launch_override {
            a_syms.cu_graph_launch = Some(f);
        }
        Arc::new(LoadedCudaDriver::from_symbols_with_async(r_syms, a_syms))
    }

    fn make_registered_ctx(
        ordinal: usize,
        drv: Arc<LoadedCudaDriver>,
    ) -> (Arc<CudaContext>, MockCudaContextGuard) {
        let ctx = CudaContext::from_parts(ordinal, drv, None, None, None)
            .expect("create mock cuda context");
        let guard = MockCudaContextGuard::install(ordinal, Arc::clone(&ctx));
        (ctx, guard)
    }

    #[test]
    fn transient_buffer_reused_in_capture_isolated_from_eager_and_reclaimed_on_reset() {
        const ORDINAL: usize = 701;
        let _async_lock = MOCK_ASYNC_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (ctx, _ctx_guard) = make_registered_ctx(ORDINAL, make_driver(None, None));
        let pool = &ctx.pool;
        let prev_stream = set_current_cuda_stream(CudaStream::default_for(ORDINAL));

        let graph = CudaGraph::new_with_handle(ORDINAL, Arc::clone(&ctx.handle));
        graph.capture_begin(None).expect("capture_begin");

        let tmp1 = pool.alloc_uninit(300).expect("tmp1");
        let transient_ptr = tmp1.device_ptr();
        assert_eq!(tmp1.capacity(), 512);
        drop(tmp1);
        assert_eq!(pool.stats().active_bytes, 0);
        assert_eq!(pool.stats().reserved_pooled_bytes, 512);

        let tmp2 = pool.alloc_uninit(400).expect("tmp2");
        assert_eq!(tmp2.device_ptr(), transient_ptr);
        assert_eq!(pool.stats().pool_hits, 1);
        assert_eq!(pool.stats().reserved_pooled_bytes, 0);
        drop(tmp2);
        assert_eq!(pool.stats().active_bytes, 0);
        assert_eq!(pool.stats().reserved_pooled_bytes, 512);

        graph.capture_end().expect("capture_end");

        let eager = pool.alloc_uninit(300).expect("eager");
        let eager_ptr = eager.device_ptr();
        assert_ne!(eager_ptr, transient_ptr);
        assert_eq!(pool.stats().active_bytes, 300);
        assert_eq!(pool.stats().reserved_pooled_bytes, 512);
        drop(eager);
        assert_eq!(pool.stats().reserved_pooled_bytes, 1024);

        // `empty_cache()` must release eager buckets without freeing live captured graph slabs.
        pool.empty_cache();
        assert!(!is_live_ptr(eager_ptr));
        assert!(is_live_ptr(transient_ptr));
        assert_eq!(pool.stats().active_bytes, 0);
        assert_eq!(pool.stats().reserved_pooled_bytes, 512);

        graph.reset();
        assert!(is_live_ptr(transient_ptr));
        assert_eq!(pool.stats().active_bytes, 0);
        assert_eq!(pool.stats().reserved_pooled_bytes, 512);

        let reclaimed = pool.alloc_uninit(300).expect("reclaimed");
        assert_eq!(reclaimed.device_ptr(), transient_ptr);
        assert_eq!(pool.stats().reserved_pooled_bytes, 0);
        drop(reclaimed);
        pool.empty_cache();
        assert!(!is_live_ptr(transient_ptr));
        assert_eq!(pool.stats().active_bytes, 0);
        assert_eq!(pool.stats().reserved_pooled_bytes, 0);

        let _ = set_current_cuda_stream(prev_stream);
    }

    #[test]
    fn outliving_buffer_is_not_double_freed_across_reset_and_drop() {
        const ORDINAL: usize = 702;
        let _async_lock = MOCK_ASYNC_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        static INVALID_FREES: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "system" fn checked_mem_free(dptr: CuDevicePtr) -> CuResult {
            // SAFETY: Forwards to mock VRAM free handler.
            let res = unsafe { (mock_runtime_symbols().cu_mem_free)(dptr) };
            if res != CUDA_SUCCESS {
                INVALID_FREES.fetch_add(1, Ordering::Relaxed);
            }
            res
        }

        let drv = make_driver(Some(checked_mem_free), None);
        let (ctx, _ctx_guard) = make_registered_ctx(ORDINAL, drv);
        let pool = &ctx.pool;
        let prev_stream = set_current_cuda_stream(CudaStream::default_for(ORDINAL));
        let graph = CudaGraph::new_with_handle(ORDINAL, Arc::clone(&ctx.handle));

        // Order 1: `graph.reset()` before dropping the outliving buffer.
        graph.capture_begin(None).expect("capture_begin 1");
        let transient1 = pool.alloc_uninit(256).expect("transient1");
        let outliving1 = pool.alloc_uninit(256).expect("outliving1");
        let t1_ptr = transient1.device_ptr();
        let o1_ptr = outliving1.device_ptr();
        assert_ne!(t1_ptr, o1_ptr);
        drop(transient1);
        graph.capture_end().expect("capture_end 1");

        graph.reset();
        assert!(is_live_ptr(o1_ptr));
        assert_eq!(pool.stats().active_bytes, 256);
        assert_eq!(pool.stats().reserved_pooled_bytes, 256);
        drop(outliving1);
        assert_eq!(pool.stats().active_bytes, 0);
        assert_eq!(pool.stats().reserved_pooled_bytes, 512);
        pool.empty_cache();
        assert!(!is_live_ptr(t1_ptr));
        assert!(!is_live_ptr(o1_ptr));
        assert_eq!(pool.stats().reserved_pooled_bytes, 0);

        // Order 2: dropping a capture-allocated buffer after `capture_end` while `graph` is live
        // must keep its slab parked in `GraphCapturePool` (protected from `empty_cache`) until reset.
        graph.capture_begin(None).expect("capture_begin 2");
        let transient2 = pool.alloc_uninit(256).expect("transient2");
        let outliving2 = pool.alloc_uninit(256).expect("outliving2");
        let t2_ptr = transient2.device_ptr();
        let o2_ptr = outliving2.device_ptr();
        drop(transient2);
        graph.capture_end().expect("capture_end 2");

        drop(outliving2);
        pool.empty_cache();
        assert!(is_live_ptr(o2_ptr));
        assert!(is_live_ptr(t2_ptr));
        graph.reset();
        pool.empty_cache();
        assert!(!is_live_ptr(o2_ptr));
        assert!(!is_live_ptr(t2_ptr));
        assert_eq!(pool.stats().active_bytes, 0);
        assert_eq!(pool.stats().reserved_pooled_bytes, 0);
        assert_eq!(INVALID_FREES.load(Ordering::Relaxed), 0);

        let _ = set_current_cuda_stream(prev_stream);
    }

    #[test]
    fn reclaim_overflow_frees_excess_slabs_and_keeps_tracker_balanced() {
        const ORDINAL: usize = 703;
        let drv = make_driver(None, None);
        let handle = CudaRuntimeHandle::new(
            ORDINAL,
            drv,
            0xCA73usize as CuContext,
            0x5703usize as CuStream,
        );
        let pool = CudaSlabPool::configured(handle, 512, false);

        let stream = CudaStream::new(ORDINAL, 0).expect("stream");
        let prev = set_current_cuda_stream(stream.clone());
        stream.set_capturing(true);
        let gp = begin_capture_pool(ORDINAL, Arc::clone(&pool));

        let a = pool.alloc_uninit(512).expect("a");
        let b = pool.alloc_uninit(512).expect("b");
        let ptr_a = a.device_ptr();
        let ptr_b = b.device_ptr();
        drop(a);
        drop(b);
        assert_eq!(pool.stats().active_bytes, 0);
        assert_eq!(pool.stats().reserved_pooled_bytes, 1024);

        end_capture_pool(ORDINAL, &gp);
        stream.set_capturing(false);
        let _ = set_current_cuda_stream(prev);

        drop(gp);
        assert_eq!(pool.stats().active_bytes, 0);
        assert_eq!(pool.stats().reserved_pooled_bytes, 512);
        let live_count = usize::from(is_live_ptr(ptr_a)) + usize::from(is_live_ptr(ptr_b));
        assert_eq!(live_count, 1);

        pool.empty_cache();
        assert!(!is_live_ptr(ptr_a));
        assert!(!is_live_ptr(ptr_b));
        assert_eq!(pool.stats().reserved_pooled_bytes, 0);
    }

    #[test]
    fn default_stream_replay_launches_on_context_fifo_stream() {
        const ORDINAL: usize = 704;
        let _async_lock = MOCK_ASYNC_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        static REPLAY_LAUNCH_STREAM: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "system" fn recording_graph_launch(
            exec: CUgraphExec,
            stream: CuStream,
        ) -> CuResult {
            REPLAY_LAUNCH_STREAM.store(stream as usize, Ordering::Relaxed);
            // SAFETY: Forwards to mock graph launch handler.
            unsafe { (mock_async_symbols().cu_graph_launch.unwrap())(exec, stream) }
        }

        let drv = make_driver(None, Some(recording_graph_launch));
        let (ctx, _ctx_guard) = make_registered_ctx(ORDINAL, drv);
        let fifo_stream = *ctx.handle.stream.lock().unwrap_or_else(|e| e.into_inner()) as usize;
        assert_ne!(fifo_stream, 0);

        let prev = set_current_cuda_stream(CudaStream::default_for(ORDINAL));
        let graph = CudaGraph::new_with_handle(ORDINAL, Arc::clone(&ctx.handle));
        graph.capture_begin(None).expect("capture_begin");
        let cap_stream_raw = current_cuda_stream(ORDINAL).raw_handle() as usize;
        assert_ne!(cap_stream_raw, 0);
        assert_ne!(cap_stream_raw, fifo_stream);
        graph.capture_end().expect("capture_end");

        assert!(current_cuda_stream(ORDINAL).is_default());
        graph.replay().expect("default-stream replay");
        assert_eq!(REPLAY_LAUNCH_STREAM.load(Ordering::Relaxed), fifo_stream);

        let custom = CudaStream::new_with_driver(ORDINAL, 0, Arc::clone(&ctx.handle.driver))
            .expect("custom stream");
        let custom_raw = custom.raw_handle() as usize;
        let _ = set_current_cuda_stream(custom);
        graph.replay().expect("custom-stream replay");
        assert_eq!(REPLAY_LAUNCH_STREAM.load(Ordering::Relaxed), custom_raw);

        let _ = set_current_cuda_stream(prev);
        graph.reset();
    }
}
