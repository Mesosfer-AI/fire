//! Power-of-2 bucketed CUDA VRAM slab pool (`CudaSlabPool`) and RAII device buffer (`CudaBuffer`).

pub(crate) mod graph_capture;
pub mod plan;
#[cfg(test)]
mod tests_plan_cache;
#[cfg(test)]
mod tests_pool;

#[cfg(test)]
pub(crate) use tests_pool::mock_vram;

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex, Weak};

use fire_alloc::{MemoryStatsSnapshot, MemoryTracker};
use fire_types::{FireError, FireResult};

use crate::cuda::driver::{cu_check, CUstream, CuContext, CuDevicePtr, CuStream, LoadedCudaDriver};

/// Minimum non-zero VRAM slab bucket size (256 bytes, matching NVIDIA CUDA device alignment).
pub const CUDA_MIN_SLAB_BYTES: usize = 256;

/// Maximum idle slabs retained per power-of-2 size bucket.
const MAX_SLABS_PER_BUCKET: usize = 64;

/// Default cap on idle pooled VRAM bytes retained per pool (512 MiB).
const DEFAULT_MAX_CUDA_POOLED_BYTES: usize = 512 * 1024 * 1024;

/// Resolves `(max_pooled_bytes, training_reuse)` for [`CudaSlabPool`] from an explicit
/// `FIRE_CUDA_TRAIN_CACHE_MIB` override or live SM75+ VRAM auto-sizing.
pub(crate) fn resolve_cuda_pool_config(
    env_mib: Option<&str>,
    total_mem_bytes: usize,
    compute_capability: (i32, i32),
    is_live_driver: bool,
) -> (usize, bool) {
    if let Some(bytes) = env_mib
        .and_then(|v| v.trim().parse::<usize>().ok())
        .and_then(|mib| mib.checked_mul(1024 * 1024))
    {
        return (bytes, bytes > 0);
    }
    let sm75_plus =
        compute_capability.0 > 7 || (compute_capability.0 == 7 && compute_capability.1 >= 5);
    const MIN_AUTO_VRAM: usize = 2 * 1024 * 1024 * 1024;
    if is_live_driver && sm75_plus && total_mem_bytes >= MIN_AUTO_VRAM {
        const ALIGN: usize = 64 * 1024 * 1024;
        const MAX_AUTO: usize = 32 * 1024 * 1024 * 1024;
        let target = ((total_mem_bytes / 4).saturating_mul(3) / ALIGN) * ALIGN;
        return (target.clamp(DEFAULT_MAX_CUDA_POOLED_BYTES, MAX_AUTO), true);
    }
    (DEFAULT_MAX_CUDA_POOLED_BYTES, false)
}

/// Shared CUDA Driver context & stream owner ensuring `CUcontext` and `CUstream` outlive every
/// [`crate::cuda::CudaContext`], [`CudaSlabPool`], and [`CudaBuffer`].
///
/// Lock ordering invariant across the CUDA backend: always acquire `handle.stream` BEFORE any
/// `CudaContext::modules`, `CudaContext::ptx_cache`, or `CudaContext::cublas` lock. Never hold
/// `CudaSlabPool::buckets` while acquiring `handle.stream`.
pub(crate) struct CudaRuntimeHandle {
    pub(crate) driver: Arc<LoadedCudaDriver>,
    pub(crate) ordinal: usize,
    pub(crate) context: CuContext,
    pub(crate) stream: Mutex<CuStream>,
}

// SAFETY: CUDA Driver contexts are thread-safe when bound via `cuCtxSetCurrent` before calls;
// `stream` access is strictly serialized by `Mutex<CuStream>` and `driver` is `Send + Sync`.
unsafe impl Send for CudaRuntimeHandle {}
// SAFETY: Interior mutation of `stream` is synchronized by `Mutex`; other fields are immutable.
unsafe impl Sync for CudaRuntimeHandle {}

impl CudaRuntimeHandle {
    pub(crate) fn new(
        ordinal: usize,
        driver: Arc<LoadedCudaDriver>,
        context: CuContext,
        stream: CuStream,
    ) -> Arc<Self> {
        Arc::new(Self {
            driver,
            ordinal,
            context,
            stream: Mutex::new(stream),
        })
    }

    pub(crate) fn bind_context(&self) -> FireResult<()> {
        if self.context.is_null() {
            return Ok(());
        }
        // SAFETY: `self.context` is owned by `self` and alive for the entire lifetime of `Arc<Self>`.
        let res = unsafe { (self.driver.symbols.cu_ctx_set_current)(self.context) };
        cu_check(res, "cuCtxSetCurrent")
    }
}

impl Drop for CudaRuntimeHandle {
    fn drop(&mut self) {
        if !self.context.is_null() {
            // SAFETY: `self.context` is still valid prior to teardown.
            unsafe {
                let _ = (self.driver.symbols.cu_ctx_set_current)(self.context);
            }
        }
        let stream = {
            let mut guard = self.stream.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::replace(&mut *guard, std::ptr::null_mut())
        };
        if !stream.is_null() {
            // SAFETY: Synchronize stream before destroying stream and context.
            unsafe {
                let _ = (self.driver.symbols.cu_stream_synchronize)(stream);
            }
        }
        if !self.context.is_null() {
            // SAFETY: Ensure all context work completes before tearing down stream and context.
            unsafe {
                let _ = (self.driver.symbols.cu_ctx_synchronize)();
            }
        }
        if !stream.is_null() {
            // SAFETY: `stream` was created on `self.context` and is destroyed once here.
            unsafe {
                let _ = (self.driver.symbols.cu_stream_destroy)(stream);
            }
        }
        if !self.context.is_null() {
            // SAFETY: `self.context` was created by `cuCtxCreate_v2`; every `CudaContext`,
            // `CudaSlabPool`, and `CudaBuffer` sharing this handle has already been dropped.
            unsafe {
                let _ = (self.driver.symbols.cu_ctx_destroy)(self.context);
            }
            self.context = std::ptr::null_mut();
        }
    }
}

/// Power-of-2 bucketed CUDA VRAM slab pool reusing freed `CuDevicePtr` allocations.
pub struct CudaSlabPool {
    handle: Arc<CudaRuntimeHandle>,
    buckets: Mutex<BTreeMap<usize, Vec<CuDevicePtr>>>,
    tracker: MemoryTracker,
    max_pooled_bytes: usize,
    training_reuse: bool,
}

// SAFETY: `handle` is `Send + Sync`, `buckets` is protected by a `Mutex`, and `tracker` is atomic.
unsafe impl Send for CudaSlabPool {}
// SAFETY: All interior mutation of `buckets` is synchronized by `Mutex`; `tracker` is atomic.
unsafe impl Sync for CudaSlabPool {}

impl CudaSlabPool {
    /// Creates a new CUDA VRAM slab pool sharing `handle`.
    #[cfg(test)]
    pub(crate) fn new(handle: Arc<CudaRuntimeHandle>) -> Arc<Self> {
        Self::for_device(handle, 0, (0, 0))
    }

    /// Creates a new CUDA VRAM slab pool sharing `handle`, sizing idle VRAM reuse for the device.
    pub(crate) fn for_device(
        handle: Arc<CudaRuntimeHandle>,
        total_mem_bytes: usize,
        compute_capability: (i32, i32),
    ) -> Arc<Self> {
        let (bytes, training_reuse) = resolve_cuda_pool_config(
            std::env::var("FIRE_CUDA_TRAIN_CACHE_MIB").ok().as_deref(),
            total_mem_bytes,
            compute_capability,
            handle.driver.is_live_library(),
        );
        Self::configured(handle, bytes, training_reuse)
    }

    fn configured(
        handle: Arc<CudaRuntimeHandle>,
        max_pooled_bytes: usize,
        training_reuse: bool,
    ) -> Arc<Self> {
        Arc::new(Self {
            handle,
            training_reuse,
            buckets: Mutex::new(BTreeMap::new()),
            tracker: MemoryTracker::new(),
            max_pooled_bytes,
        })
    }

    /// Returns the zero-based CUDA device ordinal (`cuda:<ordinal>`) served by this pool.
    #[inline]
    pub fn ordinal(&self) -> usize {
        self.handle.ordinal
    }

    /// Allocates an uninitialized pooled CUDA VRAM buffer of `bytes` logical bytes.
    pub fn alloc_uninit(self: &Arc<Self>, bytes: usize) -> FireResult<CudaBuffer> {
        if bytes == 0 {
            self.tracker.record_alloc(0, false);
            return Ok(CudaBuffer {
                ordinal: self.handle.ordinal,
                byte_len: 0,
                ptr: 0,
                capacity: 0,
                slot: None,
                capture_pool: None,
                pool: Arc::clone(self),
            });
        }
        let slot = plan::poll(self, bytes)?;
        if let Some(view) = slot.as_ref().and_then(|s| s.view(bytes)) {
            return Ok(view);
        }
        let (ptr, cap, hit, capture_pool) = self.checkout_ptr(bytes)?;
        self.tracker.record_alloc(bytes, hit);
        Ok(CudaBuffer {
            ordinal: self.handle.ordinal,
            byte_len: bytes,
            ptr,
            capacity: cap,
            slot,
            capture_pool,
            pool: Arc::clone(self),
        })
    }

    /// Allocates a zero-initialized pooled CUDA VRAM buffer of `bytes` logical bytes.
    pub fn alloc_zeroed(self: &Arc<Self>, bytes: usize) -> FireResult<CudaBuffer> {
        if bytes == 0 {
            self.tracker.record_alloc(0, false);
            return Ok(CudaBuffer {
                ordinal: self.handle.ordinal,
                byte_len: 0,
                ptr: 0,
                capacity: 0,
                slot: None,
                capture_pool: None,
                pool: Arc::clone(self),
            });
        }
        let slot = plan::poll(self, bytes)?;
        if let Some(view) = slot.as_ref().and_then(|s| s.view(bytes)) {
            self.memset_zero(view.ptr, bytes)?;
            return Ok(view);
        }
        let (ptr, cap, hit, capture_pool) = self.checkout_ptr(bytes)?;
        if let Err(err) = self.memset_zero(ptr, bytes) {
            self.free_ptr_raw(ptr);
            return Err(err);
        }
        self.tracker.record_alloc(bytes, hit);
        Ok(CudaBuffer {
            ordinal: self.handle.ordinal,
            byte_len: bytes,
            ptr,
            capacity: cap,
            slot,
            capture_pool,
            pool: Arc::clone(self),
        })
    }

    /// Allocates a zero-initialized pooled CUDA VRAM buffer bypassing `plan::poll`.
    /// Used for context-owned persistent scratch rings that outlive single training steps.
    pub(crate) fn alloc_zeroed_unplanned(self: &Arc<Self>, bytes: usize) -> FireResult<CudaBuffer> {
        if bytes == 0 {
            self.tracker.record_alloc(0, false);
            return Ok(CudaBuffer {
                ordinal: self.handle.ordinal,
                byte_len: 0,
                ptr: 0,
                capacity: 0,
                slot: None,
                capture_pool: None,
                pool: Arc::clone(self),
            });
        }
        let (ptr, cap, hit, capture_pool) = self.checkout_ptr(bytes)?;
        if let Err(err) = self.memset_zero(ptr, bytes) {
            self.free_ptr_raw(ptr);
            return Err(err);
        }
        self.tracker.record_alloc(bytes, hit);
        Ok(CudaBuffer {
            ordinal: self.handle.ordinal,
            byte_len: bytes,
            ptr,
            capacity: cap,
            slot: None,
            capture_pool,
            pool: Arc::clone(self),
        })
    }

    /// Allocates a pooled CUDA VRAM buffer initialized from host slice `data`.
    pub fn alloc_from_bytes(self: &Arc<Self>, data: &[u8]) -> FireResult<CudaBuffer> {
        let bytes = data.len();
        if bytes == 0 {
            self.tracker.record_alloc(0, false);
            return Ok(CudaBuffer {
                ordinal: self.handle.ordinal,
                byte_len: 0,
                ptr: 0,
                capacity: 0,
                slot: None,
                capture_pool: None,
                pool: Arc::clone(self),
            });
        }
        let (ptr, cap, hit, capture_pool) = self.checkout_ptr(bytes)?;
        if let Err(err) = self.write_htod(ptr, data) {
            self.free_ptr_raw(ptr);
            return Err(err);
        }
        self.tracker.record_alloc(bytes, hit);
        Ok(CudaBuffer {
            ordinal: self.handle.ordinal,
            byte_len: bytes,
            ptr,
            capacity: cap,
            slot: None,
            capture_pool,
            pool: Arc::clone(self),
        })
    }

    /// Releases every idle cached `CuDevicePtr` slab back to the CUDA Driver via `cuMemFree_v2`.
    pub fn empty_cache(&self) {
        let mut to_free: Vec<CuDevicePtr> = Vec::new();
        {
            let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
            let drained = std::mem::take(&mut *guard);
            let mut released_bytes = 0usize;
            for (cap, ptrs) in drained {
                released_bytes = released_bytes.saturating_add(cap.saturating_mul(ptrs.len()));
                to_free.extend(ptrs);
            }
            if released_bytes > 0 {
                self.tracker.record_pool_release(released_bytes);
            }
        }
        self.free_ptrs_raw(&to_free);
    }

    /// Returns a point-in-time snapshot of CUDA VRAM allocator telemetry.
    pub fn stats(&self) -> MemoryStatsSnapshot {
        self.tracker.snapshot()
    }

    /// Resets the peak active VRAM byte counter to the current active byte level.
    pub fn reset_peak(&self) {
        self.tracker.reset_peak();
    }

    fn sync_stream_locked(&self, stream: CuStream) -> FireResult<()> {
        if stream.is_null() {
            return Ok(());
        }
        // SAFETY: Context is bound and caller holds `self.handle.stream` lock.
        let res = unsafe { (self.handle.driver.symbols.cu_stream_synchronize)(stream) };
        cu_check(res, "cuStreamSynchronize")
    }

    fn sync_context_locked(&self) -> FireResult<()> {
        if self.handle.context.is_null() {
            return Ok(());
        }
        // SAFETY: Context is bound and caller holds `self.handle.stream` lock.
        let res = unsafe { (self.handle.driver.symbols.cu_ctx_synchronize)() };
        cu_check(res, "cuCtxSynchronize")
    }

    fn checkout_ptr(
        self: &Arc<Self>,
        bytes: usize,
    ) -> FireResult<(
        CuDevicePtr,
        usize,
        bool,
        Option<Weak<graph_capture::GraphCapturePool>>,
    )> {
        // Repeated training shapes (e.g. 3 MiB activations) otherwise waste
        // space in power-of-two buckets. Small allocations keep the old classes.
        const QUANTUM: usize = 256 * 1024;
        let bucket = if self.training_reuse && bytes > QUANTUM {
            bytes.checked_next_multiple_of(QUANTUM)
        } else {
            bytes.max(CUDA_MIN_SLAB_BYTES).checked_next_power_of_two()
        }
        .ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "CUDA allocation size {bytes} overflows slab bucket"
            ))
        })?;

        let cur = crate::cuda::async_rt::current_cuda_stream(self.handle.ordinal);
        let cap_pool = if cur.is_capturing() {
            graph_capture::current_capture_pool_weak(self.ordinal(), self)
        } else {
            None
        };
        if cur.is_capturing() {
            if let Some(ptr) = graph_capture::try_checkout_idle(self.ordinal(), self, bucket) {
                return Ok((ptr, bucket, true, cap_pool));
            }
        }

        let reused = {
            let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
            let popped = guard.get_mut(&bucket).and_then(Vec::pop);
            if popped.is_some() {
                self.tracker.record_pool_release(bucket);
            }
            popped
        };
        if let Some(ptr) = reused {
            if !cur.is_default() && !cur.is_capturing() {
                // Default-stream launches are asynchronous, so a recycled slab may still have
                // pending work on `*self.handle.stream`. Sync the default stream before handing
                // the slab to a non-default (`CU_STREAM_NON_BLOCKING`) stream.
                let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
                self.handle.bind_context()?;
                self.sync_stream_locked(*stream_guard)?;
            }
            return Ok((ptr, bucket, true, cap_pool));
        }

        let allocate = |ptr: &mut CuDevicePtr| -> FireResult<_> {
            let _guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
            self.handle.bind_context()?;
            // SAFETY: the context is bound and ptr points to a writable handle.
            Ok(unsafe { (self.handle.driver.symbols.cu_mem_alloc)(ptr, bucket) })
        };
        let mut dptr: CuDevicePtr = 0;
        let mut res = allocate(&mut dptr)?;
        const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;
        if res == CUDA_ERROR_OUT_OF_MEMORY && self.training_reuse && !cur.is_capturing() {
            // Release the stream lock before draining other idle size classes.
            self.empty_cache();
            res = allocate(&mut dptr)?;
        }
        cu_check(res, "cuMemAlloc_v2")?;
        if dptr == 0 {
            return Err(FireError::BackendError(
                "cuMemAlloc_v2 returned null device pointer (0)".into(),
            ));
        }
        Ok((dptr, bucket, false, cap_pool))
    }

    #[inline]
    fn can_use_default_stream_async(&self, stream: CuStream) -> bool {
        !stream.is_null()
            && crate::cuda::async_rt::current_cuda_stream(self.handle.ordinal).is_default()
    }

    pub(crate) fn memset_zero(&self, ptr: CuDevicePtr, bytes: usize) -> FireResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.bind_context()?;
        let cur = crate::cuda::async_rt::current_cuda_stream(self.handle.ordinal);
        let cur_raw = cur.raw_handle();
        let is_default = cur.is_default() || cur_raw.is_null();
        let target_stream = if is_default { *stream_guard } else { cur_raw };
        if !target_stream.is_null() {
            if let Some(memset_async) = self.handle.driver.async_symbols.cu_memset_d8_async {
                // SAFETY: Context is bound, `ptr` has device capacity >= `bytes`, and
                // `target_stream` is a live `CUstream` (active user stream kept live by `cur`
                // or the context FIFO stream serialized by `stream_guard`).
                let res = unsafe { memset_async(ptr, 0, bytes, target_stream) };
                cu_check(res, "cuMemsetD8Async")?;
                if !is_default && !cur.is_capturing() {
                    self.sync_stream_locked(target_stream)?;
                }
                return Ok(());
            }
        }
        if cur.is_capturing() {
            return Err(FireError::BackendUnavailable(
                "CUDA Graph capture requires cuMemsetD8Async on a non-null stream".into(),
            ));
        }
        self.sync_stream_locked(*stream_guard)?;
        if !is_default && cur_raw != *stream_guard {
            self.sync_stream_locked(cur_raw)?;
        }
        // SAFETY: `ptr` is a live CUDA device allocation with capacity >= `bytes`.
        let res = unsafe { (self.handle.driver.symbols.cu_memset_d8)(ptr, 0, bytes) };
        cu_check(res, "cuMemsetD8_v2")?;
        self.sync_context_locked()
    }

    pub(crate) fn write_htod(&self, ptr: CuDevicePtr, data: &[u8]) -> FireResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.bind_context()?;
        self.sync_stream_locked(*stream_guard)?;
        // SAFETY: `ptr` has device capacity >= `data.len()` and `data.as_ptr()` is valid for
        // `data.len()` readable bytes for the duration of the synchronous `cuMemcpyHtoD_v2` call.
        let res = unsafe {
            (self.handle.driver.symbols.cu_memcpy_htod)(ptr, data.as_ptr().cast(), data.len())
        };
        cu_check(res, "cuMemcpyHtoD_v2")?;
        self.sync_context_locked()
    }

    pub(crate) fn read_dtoh(&self, ptr: CuDevicePtr, bytes: usize) -> FireResult<Vec<u8>> {
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.bind_context()?;
        self.sync_stream_locked(*stream_guard)?;
        let mut out = vec![0u8; bytes];
        // SAFETY: `out` has `bytes` writable bytes and `ptr` has device capacity >= `bytes`
        // for the synchronous `cuMemcpyDtoH_v2` transfer.
        let res = unsafe {
            (self.handle.driver.symbols.cu_memcpy_dtoh)(out.as_mut_ptr().cast(), ptr, bytes)
        };
        cu_check(res, "cuMemcpyDtoH_v2")?;
        Ok(out)
    }

    /// Asynchronously copies `data` to `ptr` on `stream` (or `*self.handle.stream` when null),
    /// falling back to synchronous `cuMemcpyHtoD_v2` (synchronizing both the context stream and
    /// any non-null caller `stream` first) when `cuMemcpyHtoDAsync_v2` is unavailable.
    ///
    /// # Safety
    /// `ptr` must be a live device allocation on `self.handle` with capacity >= `data.len()`,
    /// `stream` must be null or a valid live `CUstream` on the same context, and `data` + `ptr`
    /// must remain valid and free of conflicting mutations until `stream` completes.
    pub(crate) unsafe fn write_htod_async(
        &self,
        ptr: CuDevicePtr,
        data: &[u8],
        stream: CUstream,
    ) -> FireResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.bind_context()?;
        if self
            .handle
            .driver
            .async_symbols
            .cu_memcpy_htod_async
            .is_some()
        {
            let target_stream = if !stream.is_null() {
                stream
            } else {
                *stream_guard
            };
            // SAFETY: Context is bound, `ptr` has device capacity >= `data.len()`, and caller
            // upholds `data`/`ptr` lifetime and `target_stream` validity across async DMA.
            unsafe {
                self.handle
                    .driver
                    .memcpy_htod_async(ptr, data, target_stream)
            }
        } else {
            self.sync_stream_locked(*stream_guard)?;
            if !stream.is_null() && stream != *stream_guard {
                self.sync_stream_locked(stream)?;
            }
            // SAFETY: `ptr` has device capacity >= `data.len()` and `data.as_ptr()` is valid
            // for `data.len()` readable bytes for the synchronous `cuMemcpyHtoD_v2` fallback.
            let res = unsafe {
                (self.handle.driver.symbols.cu_memcpy_htod)(ptr, data.as_ptr().cast(), data.len())
            };
            cu_check(res, "cuMemcpyHtoD_v2")?;
            self.sync_context_locked()
        }
    }

    /// Asynchronously copies `dst.len()` bytes from `ptr` into `dst` on `stream` (or
    /// `*self.handle.stream` when null), falling back to synchronous `cuMemcpyDtoH_v2`
    /// (synchronizing both the context stream and any non-null caller `stream` first) when
    /// `cuMemcpyDtoHAsync_v2` is unavailable.
    ///
    /// # Safety
    /// `ptr` must be a live device allocation on `self.handle` with capacity >= `dst.len()`,
    /// `stream` must be null or a valid live `CUstream` on the same context, and `dst` + `ptr`
    /// must remain valid and free of conflicting reads/writes until `stream` completes.
    pub(crate) unsafe fn read_dtoh_async(
        &self,
        ptr: CuDevicePtr,
        dst: &mut [u8],
        stream: CUstream,
    ) -> FireResult<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.bind_context()?;
        if self
            .handle
            .driver
            .async_symbols
            .cu_memcpy_dtoh_async
            .is_some()
        {
            let target_stream = if !stream.is_null() {
                stream
            } else {
                *stream_guard
            };
            // SAFETY: Context is bound, `ptr` has device capacity >= `dst.len()`, and caller
            // upholds `dst`/`ptr` lifetime and `target_stream` validity across async DMA.
            unsafe {
                self.handle
                    .driver
                    .memcpy_dtoh_async(dst, ptr, target_stream)
            }
        } else {
            self.sync_stream_locked(*stream_guard)?;
            if !stream.is_null() && stream != *stream_guard {
                self.sync_stream_locked(stream)?;
            }
            // SAFETY: `dst` has `dst.len()` writable bytes and `ptr` has device capacity >=
            // `dst.len()` for the synchronous `cuMemcpyDtoH_v2` fallback.
            let res = unsafe {
                (self.handle.driver.symbols.cu_memcpy_dtoh)(dst.as_mut_ptr().cast(), ptr, dst.len())
            };
            cu_check(res, "cuMemcpyDtoH_v2")
        }
    }

    fn copy_dtod(&self, dst: CuDevicePtr, src: CuDevicePtr, bytes: usize) -> FireResult<()> {
        if bytes == 0 || dst == src {
            return Ok(());
        }
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.bind_context()?;
        let cur = crate::cuda::async_rt::current_cuda_stream(self.handle.ordinal);
        let cur_raw = cur.raw_handle();
        let is_default = cur.is_default() || cur_raw.is_null();
        let target_stream = if is_default { *stream_guard } else { cur_raw };
        if !target_stream.is_null() {
            if let Some(dtod_async) = self.handle.driver.async_symbols.cu_memcpy_dtod_async {
                // SAFETY: Context is bound, both `dst` and `src` are valid CUDA device allocations
                // with capacity >= `bytes`, and `target_stream` is a live `CUstream`.
                let res = unsafe { dtod_async(dst, src, bytes, target_stream) };
                cu_check(res, "cuMemcpyDtoDAsync_v2")?;
                if !is_default && !cur.is_capturing() {
                    self.sync_stream_locked(target_stream)?;
                }
                return Ok(());
            }
        }
        if cur.is_capturing() {
            return Err(FireError::BackendUnavailable(
                "CUDA Graph capture requires cuMemcpyDtoDAsync_v2 on a non-null stream".into(),
            ));
        }
        self.sync_stream_locked(*stream_guard)?;
        if !is_default && cur_raw != *stream_guard {
            self.sync_stream_locked(cur_raw)?;
        }
        // SAFETY: Both `dst` and `src` are valid CUDA device allocations on the same context
        // with capacity >= `bytes`.
        let res = unsafe { (self.handle.driver.symbols.cu_memcpy_dtod)(dst, src, bytes) };
        cu_check(res, "cuMemcpyDtoD_v2")?;
        self.sync_context_locked()
    }

    fn recycle_ptr(
        self: &Arc<Self>,
        ptr: CuDevicePtr,
        logical_len: usize,
        cap: usize,
        capture_pool: Option<&Weak<graph_capture::GraphCapturePool>>,
    ) {
        if ptr == 0 || cap == 0 {
            self.tracker.record_free(logical_len, 0);
            return;
        }
        if let Some(gp) = capture_pool.and_then(Weak::upgrade) {
            gp.park_slab(ptr, logical_len, cap);
            return;
        }
        if crate::cuda::async_rt::current_cuda_stream(self.handle.ordinal).is_capturing()
            && graph_capture::try_park_slab(self.handle.ordinal, self, ptr, logical_len, cap)
        {
            return;
        }
        let limit = if self.training_reuse {
            1024
        } else {
            MAX_SLABS_PER_BUCKET
        };
        let mut evicted: Vec<CuDevicePtr> = Vec::new();
        let cached = {
            let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
            let bucket_full = guard.get(&cap).is_some_and(|v| v.len() >= limit);
            if !bucket_full && cap <= self.max_pooled_bytes {
                let mut current_pooled = self.tracker.snapshot().reserved_pooled_bytes;
                let needed = current_pooled
                    .saturating_add(cap)
                    .saturating_sub(self.max_pooled_bytes);
                if needed > 0 {
                    // Evict largest other-size buckets only when doing so makes room for `cap`,
                    // avoiding pointless same-bucket churn.
                    let evictable_bytes: usize = guard
                        .iter()
                        .filter(|(&k, _)| k != cap)
                        .fold(0usize, |acc, (&k, v)| {
                            acc.saturating_add(k.saturating_mul(v.len()))
                        });
                    if evictable_bytes >= needed {
                        let mut evicted_bytes = 0usize;
                        while current_pooled.saturating_add(cap) > self.max_pooled_bytes {
                            let Some(evict_cap) = guard.keys().rev().find(|&&k| k != cap).copied()
                            else {
                                break;
                            };
                            let remove_empty = if let Some(bucket) = guard.get_mut(&evict_cap) {
                                if let Some(evicted_ptr) = bucket.pop() {
                                    current_pooled = current_pooled.saturating_sub(evict_cap);
                                    evicted_bytes = evicted_bytes.saturating_add(evict_cap);
                                    evicted.push(evicted_ptr);
                                }
                                bucket.is_empty()
                            } else {
                                false
                            };
                            if remove_empty {
                                guard.remove(&evict_cap);
                            }
                        }
                        if evicted_bytes > 0 {
                            self.tracker.record_pool_release(evicted_bytes);
                        }
                    }
                }
                if current_pooled.saturating_add(cap) <= self.max_pooled_bytes {
                    guard.entry(cap).or_default().push(ptr);
                    self.tracker.record_free(logical_len, cap);
                    true
                } else {
                    false
                }
            } else {
                false
            }
        };
        if !evicted.is_empty() {
            self.free_ptrs_raw(&evicted);
        }
        if !cached {
            self.free_ptr_raw(ptr);
            self.tracker.record_free(logical_len, 0);
        }
    }

    pub(crate) fn reclaim_captured_slabs(&self, slabs: BTreeMap<usize, Vec<CuDevicePtr>>) {
        let limit = if self.training_reuse {
            1024
        } else {
            MAX_SLABS_PER_BUCKET
        };
        let incoming_bytes: usize = slabs.iter().fold(0usize, |acc, (&cap, ptrs)| {
            acc.saturating_add(cap.saturating_mul(ptrs.len()))
        });
        let mut to_free: Vec<CuDevicePtr> = Vec::new();
        {
            let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
            let mut current_pooled = self
                .tracker
                .snapshot()
                .reserved_pooled_bytes
                .saturating_sub(incoming_bytes);
            let mut freed_bytes = 0usize;
            for (cap, ptrs) in slabs {
                if cap == 0 {
                    continue;
                }
                for ptr in ptrs {
                    if ptr == 0 {
                        continue;
                    }
                    let bucket_len = guard.get(&cap).map_or(0, Vec::len);
                    if bucket_len < limit
                        && current_pooled.saturating_add(cap) <= self.max_pooled_bytes
                    {
                        guard.entry(cap).or_default().push(ptr);
                        current_pooled = current_pooled.saturating_add(cap);
                    } else {
                        to_free.push(ptr);
                        freed_bytes = freed_bytes.saturating_add(cap);
                    }
                }
            }
            if freed_bytes > 0 {
                self.tracker.record_pool_release(freed_bytes);
            }
        }
        if !to_free.is_empty() {
            self.free_ptrs_raw(&to_free);
        }
    }

    fn free_ptrs_raw(&self, ptrs: &[CuDevicePtr]) {
        if ptrs.iter().all(|&p| p == 0) {
            return;
        }
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self.handle.bind_context();
        let _ = self.sync_stream_locked(*stream_guard);
        for &ptr in ptrs {
            if ptr != 0 {
                // SAFETY: `ptr` was allocated by `cuMemAlloc_v2` on this context and is no longer referenced.
                unsafe {
                    let _ = (self.handle.driver.symbols.cu_mem_free)(ptr);
                }
            }
        }
    }

    fn free_ptr_raw(&self, ptr: CuDevicePtr) {
        if ptr != 0 {
            self.free_ptrs_raw(&[ptr]);
        }
    }
}

impl Drop for CudaSlabPool {
    fn drop(&mut self) {
        self.empty_cache();
    }
}

impl fmt::Debug for CudaSlabPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaSlabPool")
            .field("ordinal", &self.handle.ordinal)
            .field("stats", &self.stats())
            .finish()
    }
}

/// RAII handle to a slab-pooled CUDA device VRAM buffer (`Device::Cuda(ordinal)`).
///
/// Dropping this handle returns the underlying `CuDevicePtr` slab to [`CudaSlabPool`].
/// Every `CudaBuffer` transitively retains [`CudaRuntimeHandle`] via its [`CudaSlabPool`] so
/// the owning CUDA context and stream stay valid until the final buffer drops.
pub struct CudaBuffer {
    slot: Option<Arc<plan::Slot>>,
    capture_pool: Option<Weak<graph_capture::GraphCapturePool>>,
    ordinal: usize,
    byte_len: usize,
    ptr: CuDevicePtr,
    capacity: usize,
    pool: Arc<CudaSlabPool>,
}

// SAFETY: `CuDevicePtr` is an integer device address (`u64`) and `pool: Arc<CudaSlabPool>` is
// `Send + Sync`, binding the CUDA context before every driver transfer.
unsafe impl Send for CudaBuffer {}
// SAFETY: Shared references perform read-only D2H transfers through the thread-safe `pool`.
unsafe impl Sync for CudaBuffer {}

impl CudaBuffer {
    /// Returns the zero-based CUDA device ordinal (`cuda:<ordinal>`) owning this buffer.
    #[inline]
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// Returns the logical byte length of this CUDA buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.byte_len
    }

    /// Returns `true` if this CUDA buffer has zero logical bytes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    /// Returns the raw 64-bit CUDA device pointer (`0` for zero-length buffers).
    #[inline]
    pub fn device_ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    /// Returns the backing power-of-2 slab capacity in bytes.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns `true` iff this buffer belongs to the exact same [`CudaSlabPool`] / CUDA context.
    #[inline]
    pub(crate) fn belongs_to_pool(&self, pool: &Arc<CudaSlabPool>) -> bool {
        Arc::ptr_eq(&self.pool, pool)
    }

    /// Copies all logical bytes from device VRAM to a host `Vec<u8>` via `cuMemcpyDtoH_v2`.
    pub fn read_to_host_bytes(&self) -> FireResult<Vec<u8>> {
        if self.byte_len == 0 || self.ptr == 0 {
            return Ok(Vec::new());
        }
        self.pool.read_dtoh(self.ptr, self.byte_len)
    }

    /// Overwrites all logical bytes of this device buffer from host slice `data` via `cuMemcpyHtoD_v2`.
    pub fn write_from_host_bytes(&mut self, data: &[u8]) -> FireResult<()> {
        if data.len() != self.byte_len {
            return Err(FireError::ShapeMismatch(format!(
                "CudaBuffer::write_from_host_bytes length mismatch: buffer {} bytes vs input {} bytes",
                self.byte_len,
                data.len()
            )));
        }
        if self.byte_len == 0 || self.ptr == 0 {
            return Ok(());
        }
        self.pool.write_htod(self.ptr, data)
    }

    /// Asynchronously copies `src` host bytes into this device buffer on `stream` via
    /// `cuMemcpyHtoDAsync_v2` (falling back cleanly to synchronous `cuMemcpyHtoD_v2` when the
    /// async transfer symbol is absent).
    ///
    /// # Safety
    /// - `stream` must be null (default/context stream) or a valid, live `CUstream` handle
    ///   belonging to the same CUDA context as `self`.
    /// - The host memory backing `src` must remain valid, live, and unmodified until `stream`
    ///   completes or is synchronized.
    /// - `self` must remain live and free of conflicting concurrent device accesses until `stream`
    ///   completes or is synchronized.
    pub unsafe fn write_from_host_async(&mut self, src: &[u8], stream: CUstream) -> FireResult<()> {
        if src.len() != self.byte_len {
            return Err(FireError::ShapeMismatch(format!(
                "CudaBuffer::write_from_host_async length mismatch: buffer {} bytes vs input {} bytes",
                self.byte_len,
                src.len()
            )));
        }
        if self.byte_len == 0 || self.ptr == 0 {
            return Ok(());
        }
        // SAFETY: `self.ptr` has capacity >= `self.byte_len == src.len()`, and caller upholds
        // `stream` validity and host/device lifetime invariants until completion.
        unsafe { self.pool.write_htod_async(self.ptr, src, stream) }
    }

    /// Asynchronously copies all logical bytes from this device buffer into `dst` on `stream` via
    /// `cuMemcpyDtoHAsync_v2` (falling back cleanly to synchronous `cuMemcpyDtoH_v2` when the
    /// async transfer symbol is absent).
    ///
    /// # Safety
    /// - `stream` must be null (default/context stream) or a valid, live `CUstream` handle
    ///   belonging to the same CUDA context as `self`.
    /// - The host memory backing `dst` must remain valid, live, and free of host reads/writes
    ///   until `stream` completes or is synchronized.
    /// - `self` must remain live and free of conflicting concurrent device writes until `stream`
    ///   completes or is synchronized.
    pub unsafe fn read_to_host_async(&self, dst: &mut [u8], stream: CUstream) -> FireResult<()> {
        if dst.len() != self.byte_len {
            return Err(FireError::ShapeMismatch(format!(
                "CudaBuffer::read_to_host_async length mismatch: buffer {} bytes vs output {} bytes",
                self.byte_len,
                dst.len()
            )));
        }
        if self.byte_len == 0 || self.ptr == 0 {
            return Ok(());
        }
        // SAFETY: `self.ptr` has capacity >= `self.byte_len == dst.len()`, and caller upholds
        // `stream` validity and host/device lifetime invariants until completion.
        unsafe { self.pool.read_dtoh_async(self.ptr, dst, stream) }
    }

    /// Copies all logical bytes from `src` on the same CUDA context/pool via `cuMemcpyDtoD_v2`.
    pub fn copy_from_device(&mut self, src: &CudaBuffer) -> FireResult<()> {
        if !Arc::ptr_eq(&self.pool, &src.pool) {
            return Err(FireError::DeviceMismatch(format!(
                "CudaBuffer::copy_from_device pool/context mismatch: dst cuda:{} vs src cuda:{}",
                self.ordinal, src.ordinal
            )));
        }
        if self.byte_len != src.byte_len {
            return Err(FireError::ShapeMismatch(format!(
                "CudaBuffer::copy_from_device byte mismatch: dst {} vs src {}",
                self.byte_len, src.byte_len
            )));
        }
        if self.byte_len == 0 {
            return Ok(());
        }
        self.pool.copy_dtod(self.ptr, src.ptr, self.byte_len)
    }

    /// Whether the copy can be queued asynchronously on the current default stream.
    pub(crate) fn can_copy_async_on_default_stream(&self) -> bool {
        let handle = &self.pool.handle;
        if handle.driver.async_symbols.cu_memcpy_dtod_async.is_none() {
            return false;
        }
        let stream = handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        self.pool.can_use_default_stream_async(*stream)
    }

    /// Copies a byte range between buffers from the same CUDA context and slab pool.
    pub fn copy_from_device_range(
        &mut self,
        dst_offset: usize,
        src: &CudaBuffer,
        src_offset: usize,
        byte_count: usize,
    ) -> FireResult<()> {
        if !Arc::ptr_eq(&self.pool, &src.pool) {
            return Err(FireError::DeviceMismatch(format!(
                "CUDA range copy pool/context mismatch: dst cuda:{} vs src cuda:{}",
                self.ordinal, src.ordinal
            )));
        }
        let dst_ptr = self.range_ptr(dst_offset, byte_count)?;
        let src_ptr = src.range_ptr(src_offset, byte_count)?;
        self.pool.copy_dtod(dst_ptr, src_ptr, byte_count)
    }

    fn range_ptr(&self, offset: usize, byte_count: usize) -> FireResult<CuDevicePtr> {
        if offset > self.byte_len || byte_count > self.byte_len - offset {
            return Err(FireError::OutOfBounds(format!(
                "CUDA buffer of {} bytes cannot address {byte_count} bytes at offset {offset}",
                self.byte_len
            )));
        }
        self.ptr
            .checked_add(offset as CuDevicePtr)
            .ok_or_else(|| FireError::OutOfBounds("CUDA range copy device pointer overflow".into()))
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if self.slot.as_ref().is_some_and(|s| s.arena.is_some()) {
            return;
        }
        let ptr = std::mem::replace(&mut self.ptr, 0);
        let cap_pool = self.capture_pool.take();
        self.pool
            .recycle_ptr(ptr, self.byte_len, self.capacity, cap_pool.as_ref());
    }
}

impl fmt::Debug for CudaBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaBuffer")
            .field("ordinal", &self.ordinal)
            .field("byte_len", &self.byte_len)
            .field("ptr", &format_args!("0x{:x}", self.ptr))
            .field("capacity", &self.capacity)
            .finish()
    }
}
