//! Power-of-2 bucketed CUDA VRAM slab pool (`CudaSlabPool`) and RAII device buffer (`CudaBuffer`).

pub mod plan;

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};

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
                pool: Arc::clone(self),
            });
        }
        let slot = plan::poll(self, bytes)?;
        if let Some(view) = slot.as_ref().and_then(|s| s.view(bytes)) {
            return Ok(view);
        }
        let (ptr, cap, hit) = self.checkout_ptr(bytes)?;
        self.tracker.record_alloc(bytes, hit);
        Ok(CudaBuffer {
            ordinal: self.handle.ordinal,
            byte_len: bytes,
            ptr,
            capacity: cap,
            slot,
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
                pool: Arc::clone(self),
            });
        }
        let slot = plan::poll(self, bytes)?;
        if let Some(view) = slot.as_ref().and_then(|s| s.view(bytes)) {
            self.memset_zero(view.ptr, bytes)?;
            return Ok(view);
        }
        let (ptr, cap, hit) = self.checkout_ptr(bytes)?;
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
                pool: Arc::clone(self),
            });
        }
        let (ptr, cap, hit) = self.checkout_ptr(bytes)?;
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
                pool: Arc::clone(self),
            });
        }
        let (ptr, cap, hit) = self.checkout_ptr(bytes)?;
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

    fn checkout_ptr(&self, bytes: usize) -> FireResult<(CuDevicePtr, usize, bool)> {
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

        let reused = {
            let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
            let popped = guard.get_mut(&bucket).and_then(Vec::pop);
            if popped.is_some() {
                self.tracker.record_pool_release(bucket);
            }
            popped
        };
        if let Some(ptr) = reused {
            let cur = crate::cuda::async_rt::current_cuda_stream(self.handle.ordinal);
            if !cur.is_default() && !cur.is_capturing() {
                // Default-stream launches are asynchronous, so a recycled slab may still have
                // pending work on `*self.handle.stream`. Sync the default stream before handing
                // the slab to a non-default (`CU_STREAM_NON_BLOCKING`) stream.
                let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
                self.handle.bind_context()?;
                self.sync_stream_locked(*stream_guard)?;
            }
            return Ok((ptr, bucket, true));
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
        if res == CUDA_ERROR_OUT_OF_MEMORY && self.training_reuse {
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
        Ok((dptr, bucket, false))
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

    fn recycle_ptr(&self, ptr: CuDevicePtr, logical_len: usize, cap: usize) {
        if ptr == 0 || cap == 0 {
            self.tracker.record_free(logical_len, 0);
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
        self.pool.recycle_ptr(ptr, self.byte_len, self.capacity);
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

#[cfg(test)]
pub(crate) mod mock_vram {
    use std::collections::HashMap;
    use std::ffi::{c_char, c_int, c_uint, c_void};
    use std::ptr;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    use crate::cuda::driver::{
        CUevent, CUgraph, CUgraphExec, CuContext, CuDevice, CuDevicePtr, CuFunction, CuModule,
        CuResult, CuStream, CuStreamCaptureMode, CudaAsyncSymbols, CudaRuntimeSymbols,
        LoadedCudaDriver, TotalMemFn, CUDA_SUCCESS,
    };

    const POISON_BYTE: u8 = 0xCC;

    static NEXT_PTR: AtomicU64 = AtomicU64::new(0x1000_0000);
    static NEXT_HANDLE: AtomicUsize = AtomicUsize::new(0x2000);
    pub(crate) static LAUNCH_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static SYNC_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static MODULE_LOAD_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static MODULE_UNLOAD_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static STREAM_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static CTX_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static MOCK_ASYNC_TEST_LOCK: Mutex<()> = Mutex::new(());
    pub(crate) static ASYNC_HTOD_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static ASYNC_DTOH_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static STREAM_PRIORITY_CREATE_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static STREAM_QUERY_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static STREAM_WAIT_EVENT_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static EVENT_CREATE_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static EVENT_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static EVENT_RECORD_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static EVENT_SYNC_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static EVENT_QUERY_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static EVENT_ELAPSED_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static PINNED_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static PINNED_FREE_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static GRAPH_BEGIN_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static GRAPH_END_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static GRAPH_INSTANTIATE_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static GRAPH_INSTANTIATE_V2_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static GRAPH_LAUNCH_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static GRAPH_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static GRAPH_EXEC_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);

    fn vram_table() -> &'static Mutex<HashMap<CuDevicePtr, Vec<u8>>> {
        static TABLE: OnceLock<Mutex<HashMap<CuDevicePtr, Vec<u8>>>> = OnceLock::new();
        TABLE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    fn pinned_table() -> &'static Mutex<HashMap<usize, std::alloc::Layout>> {
        static TABLE: OnceLock<Mutex<HashMap<usize, std::alloc::Layout>>> = OnceLock::new();
        TABLE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub(crate) fn is_live_ptr(ptr: CuDevicePtr) -> bool {
        vram_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&ptr)
    }

    unsafe extern "system" fn mock_cu_init(_flags: c_uint) -> CuResult {
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_driver_ver(ver: *mut c_int) -> CuResult {
        if ver.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *ver = 12060 };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_device_count(count: *mut c_int) -> CuResult {
        if count.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *count = 1 };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_device_get(dev: *mut CuDevice, ordinal: c_int) -> CuResult {
        if dev.is_null() || !(0..1).contains(&ordinal) {
            return 101;
        }
        // SAFETY: Checked non-null.
        unsafe { *dev = ordinal };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_device_name(
        name: *mut c_char,
        len: c_int,
        _dev: CuDevice,
    ) -> CuResult {
        if name.is_null() || len <= 0 {
            return 1;
        }
        let label = b"Mock CUDA RTX 5090\0";
        let n = label.len().min(len as usize);
        // SAFETY: `name` has at least `len` writable bytes and `n <= len`.
        unsafe {
            ptr::copy_nonoverlapping(label.as_ptr(), name.cast::<u8>(), n);
        }
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_total_mem_v2(bytes: *mut usize, _dev: CuDevice) -> CuResult {
        if bytes.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *bytes = 24 * 1024 * 1024 * 1024usize };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_ctx_create(
        pctx: *mut CuContext,
        _flags: c_uint,
        _dev: CuDevice,
    ) -> CuResult {
        if pctx.is_null() {
            return 1;
        }
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *pctx = id as CuContext };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_ctx_destroy(ctx: CuContext) -> CuResult {
        if ctx.is_null() {
            return 1;
        }
        CTX_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_ctx_set_current(_ctx: CuContext) -> CuResult {
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_mem_alloc(
        dptr: *mut CuDevicePtr,
        bytesize: usize,
    ) -> CuResult {
        if dptr.is_null() || bytesize == 0 {
            return 1;
        }
        let addr = NEXT_PTR.fetch_add(0x10_0000, Ordering::Relaxed);
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        table.insert(addr, vec![POISON_BYTE; bytesize]);
        // SAFETY: Checked non-null.
        unsafe { *dptr = addr };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_mem_free(dptr: CuDevicePtr) -> CuResult {
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        if table.remove(&dptr).is_some() {
            CUDA_SUCCESS
        } else {
            1
        }
    }

    unsafe extern "system" fn mock_cu_memcpy_htod(
        dst_device: CuDevicePtr,
        src_host: *const c_void,
        byte_count: usize,
    ) -> CuResult {
        if src_host.is_null() && byte_count > 0 {
            return 1;
        }
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        let Some(buf) = table.get_mut(&dst_device) else {
            return 1;
        };
        if byte_count > buf.len() {
            return 1;
        }
        // SAFETY: `src_host` is non-null with `byte_count` readable bytes; `buf` has >= `byte_count`.
        unsafe {
            ptr::copy_nonoverlapping(src_host.cast::<u8>(), buf.as_mut_ptr(), byte_count);
        }
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_memcpy_dtoh(
        dst_host: *mut c_void,
        src_device: CuDevicePtr,
        byte_count: usize,
    ) -> CuResult {
        if dst_host.is_null() && byte_count > 0 {
            return 1;
        }
        let table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        let Some(buf) = table.get(&src_device) else {
            return 1;
        };
        if byte_count > buf.len() {
            return 1;
        }
        // SAFETY: `dst_host` is non-null with `byte_count` writable bytes; `buf` has >= `byte_count`.
        unsafe {
            ptr::copy_nonoverlapping(buf.as_ptr(), dst_host.cast::<u8>(), byte_count);
        }
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_memcpy_dtod(
        dst_device: CuDevicePtr,
        src_device: CuDevicePtr,
        byte_count: usize,
    ) -> CuResult {
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        fn locate(
            table: &HashMap<CuDevicePtr, Vec<u8>>,
            address: CuDevicePtr,
            byte_count: usize,
        ) -> Option<(CuDevicePtr, std::ops::Range<usize>)> {
            table
                .iter()
                .filter_map(|(&base, bytes)| {
                    let start = usize::try_from(address.checked_sub(base)?).ok()?;
                    let end = start.checked_add(byte_count)?;
                    (end <= bytes.len()).then_some((base, start..end))
                })
                .max_by_key(|(base, _)| *base)
        }
        let Some((src_base, src_range)) = locate(&table, src_device, byte_count) else {
            return 1;
        };
        let Some((dst_base, dst_range)) = locate(&table, dst_device, byte_count) else {
            return 1;
        };
        let src_copy = table[&src_base][src_range].to_vec();
        table.get_mut(&dst_base).expect("located buffer")[dst_range].copy_from_slice(&src_copy);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_memcpy_dtod_async(
        dst_device: CuDevicePtr,
        src_device: CuDevicePtr,
        byte_count: usize,
        stream: CuStream,
    ) -> CuResult {
        if stream.is_null() {
            return 1;
        }
        // SAFETY: The mock validates that both ranges exist before copying their bytes.
        unsafe { mock_cu_memcpy_dtod(dst_device, src_device, byte_count) }
    }

    unsafe extern "system" fn mock_cu_memset_d8_async(
        dst_device: CuDevicePtr,
        uc: u8,
        n: usize,
        stream: CuStream,
    ) -> CuResult {
        if stream.is_null() {
            return 1;
        }
        // SAFETY: The mock validates range ownership before filling bytes.
        unsafe { mock_cu_memset_d8(dst_device, uc, n) }
    }

    unsafe extern "system" fn mock_cu_memset_d8(
        dst_device: CuDevicePtr,
        uc: u8,
        n: usize,
    ) -> CuResult {
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        let Some(buf) = table.get_mut(&dst_device) else {
            return 1;
        };
        if n > buf.len() {
            return 1;
        }
        buf[..n].fill(uc);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_module_load_data(
        module: *mut CuModule,
        image: *const c_void,
    ) -> CuResult {
        if module.is_null() || image.is_null() {
            return 1;
        }
        MODULE_LOAD_CALLS.fetch_add(1, Ordering::Relaxed);
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *module = id as CuModule };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_module_unload(hmod: CuModule) -> CuResult {
        if hmod.is_null() {
            return 1;
        }
        MODULE_UNLOAD_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_module_get_function(
        hfunc: *mut CuFunction,
        hmod: CuModule,
        name: *const c_char,
    ) -> CuResult {
        if hfunc.is_null() || hmod.is_null() || name.is_null() {
            return 1;
        }
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *hfunc = id as CuFunction };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_launch_kernel(
        f: CuFunction,
        grid_dim_x: c_uint,
        grid_dim_y: c_uint,
        grid_dim_z: c_uint,
        block_dim_x: c_uint,
        block_dim_y: c_uint,
        block_dim_z: c_uint,
        _shared_mem_bytes: c_uint,
        _h_stream: CuStream,
        _kernel_params: *mut *mut c_void,
        _extra: *mut *mut c_void,
    ) -> CuResult {
        if f.is_null()
            || grid_dim_x == 0
            || grid_dim_y == 0
            || grid_dim_z == 0
            || block_dim_x == 0
            || block_dim_y == 0
            || block_dim_z == 0
        {
            return 1;
        }
        LAUNCH_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_stream_create(
        ph_stream: *mut CuStream,
        _flags: c_uint,
    ) -> CuResult {
        if ph_stream.is_null() {
            return 1;
        }
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *ph_stream = id as CuStream };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_stream_destroy(h_stream: CuStream) -> CuResult {
        if h_stream.is_null() {
            return 1;
        }
        STREAM_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_stream_synchronize(h_stream: CuStream) -> CuResult {
        if h_stream.is_null() {
            return 1;
        }
        SYNC_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_ctx_synchronize() -> CuResult {
        SYNC_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    pub(crate) fn mock_runtime_symbols() -> CudaRuntimeSymbols {
        CudaRuntimeSymbols {
            cu_init: mock_cu_init,
            cu_driver_get_version: Some(mock_cu_driver_ver),
            cu_device_get_count: mock_cu_device_count,
            cu_device_get: mock_cu_device_get,
            cu_device_get_name: mock_cu_device_name,
            cu_device_total_mem: Some(TotalMemFn::V2(mock_cu_total_mem_v2)),
            cu_ctx_create: mock_cu_ctx_create,
            cu_ctx_destroy: mock_cu_ctx_destroy,
            cu_ctx_set_current: mock_cu_ctx_set_current,
            cu_mem_alloc: mock_cu_mem_alloc,
            cu_mem_free: mock_cu_mem_free,
            cu_memcpy_htod: mock_cu_memcpy_htod,
            cu_memcpy_dtoh: mock_cu_memcpy_dtoh,
            cu_memcpy_dtod: mock_cu_memcpy_dtod,
            cu_memset_d8: mock_cu_memset_d8,
            cu_module_load_data: mock_cu_module_load_data,
            cu_module_unload: mock_cu_module_unload,
            cu_module_get_function: mock_cu_module_get_function,
            cu_launch_kernel: mock_cu_launch_kernel,
            cu_stream_create: mock_cu_stream_create,
            cu_stream_destroy: mock_cu_stream_destroy,
            cu_stream_synchronize: mock_cu_stream_synchronize,
            cu_ctx_synchronize: mock_cu_ctx_synchronize,
        }
    }

    unsafe extern "system" fn mock_cu_stream_create_with_priority(
        ph_stream: *mut CuStream,
        _flags: c_uint,
        _priority: c_int,
    ) -> CuResult {
        if ph_stream.is_null() {
            return 1;
        }
        STREAM_PRIORITY_CREATE_CALLS.fetch_add(1, Ordering::Relaxed);
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *ph_stream = id as CuStream };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_stream_query(_h_stream: CuStream) -> CuResult {
        STREAM_QUERY_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_stream_wait_event(
        _h_stream: CuStream,
        h_event: CUevent,
        _flags: c_uint,
    ) -> CuResult {
        if h_event.is_null() {
            return 1;
        }
        STREAM_WAIT_EVENT_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_event_create(
        ph_event: *mut CUevent,
        _flags: c_uint,
    ) -> CuResult {
        if ph_event.is_null() {
            return 1;
        }
        EVENT_CREATE_CALLS.fetch_add(1, Ordering::Relaxed);
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *ph_event = id as CUevent };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_event_destroy(h_event: CUevent) -> CuResult {
        if h_event.is_null() {
            return 1;
        }
        EVENT_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_event_record(
        h_event: CUevent,
        _h_stream: CuStream,
    ) -> CuResult {
        if h_event.is_null() {
            return 1;
        }
        EVENT_RECORD_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_event_synchronize(h_event: CUevent) -> CuResult {
        if h_event.is_null() {
            return 1;
        }
        EVENT_SYNC_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_event_query(h_event: CUevent) -> CuResult {
        if h_event.is_null() {
            return 1;
        }
        EVENT_QUERY_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_event_elapsed_time(
        p_ms: *mut f32,
        h_start: CUevent,
        h_end: CUevent,
    ) -> CuResult {
        if p_ms.is_null() || h_start.is_null() || h_end.is_null() {
            return 1;
        }
        EVENT_ELAPSED_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *p_ms = 1.25f32 };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_mem_alloc_host(
        pp: *mut *mut c_void,
        bytesize: usize,
    ) -> CuResult {
        if pp.is_null() || bytesize == 0 {
            return 1;
        }
        let Ok(layout) = std::alloc::Layout::from_size_align(bytesize, 64) else {
            return 2;
        };
        // SAFETY: `bytesize > 0` and alignment 64 is a valid power of two.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        if raw.is_null() {
            return 2;
        }
        pinned_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(raw as usize, layout);
        PINNED_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *pp = raw.cast::<c_void>() };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_mem_free_host(p: *mut c_void) -> CuResult {
        if p.is_null() {
            return CUDA_SUCCESS;
        }
        let layout = pinned_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(p as usize));
        let Some(layout) = layout else {
            return 1;
        };
        PINNED_FREE_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `p` was allocated via `std::alloc::alloc_zeroed(layout)` and removed once here.
        unsafe { std::alloc::dealloc(p.cast::<u8>(), layout) };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_memcpy_htod_async(
        dst_device: CuDevicePtr,
        src_host: *const c_void,
        byte_count: usize,
        _h_stream: CuStream,
    ) -> CuResult {
        ASYNC_HTOD_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarding validated host/device copy parameters to mock H2D handler.
        unsafe { mock_cu_memcpy_htod(dst_device, src_host, byte_count) }
    }

    unsafe extern "system" fn mock_cu_memcpy_dtoh_async(
        dst_host: *mut c_void,
        src_device: CuDevicePtr,
        byte_count: usize,
        _h_stream: CuStream,
    ) -> CuResult {
        ASYNC_DTOH_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarding validated host/device copy parameters to mock D2H handler.
        unsafe { mock_cu_memcpy_dtoh(dst_host, src_device, byte_count) }
    }

    unsafe extern "system" fn mock_cu_stream_begin_capture(
        h_stream: CuStream,
        _mode: CuStreamCaptureMode,
    ) -> CuResult {
        if h_stream.is_null() {
            return 1;
        }
        GRAPH_BEGIN_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_stream_end_capture(
        h_stream: CuStream,
        ph_graph: *mut CUgraph,
    ) -> CuResult {
        if h_stream.is_null() || ph_graph.is_null() {
            return 1;
        }
        GRAPH_END_CALLS.fetch_add(1, Ordering::Relaxed);
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *ph_graph = id as CUgraph };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_graph_instantiate_with_flags(
        ph_exec: *mut CUgraphExec,
        h_graph: CUgraph,
        _flags: u64,
    ) -> CuResult {
        if ph_exec.is_null() || h_graph.is_null() {
            return 1;
        }
        GRAPH_INSTANTIATE_CALLS.fetch_add(1, Ordering::Relaxed);
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *ph_exec = id as CUgraphExec };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_graph_instantiate_v2(
        ph_exec: *mut CUgraphExec,
        h_graph: CUgraph,
        _ph_err: *mut *mut c_void,
        _log: *mut c_char,
        _buf_sz: usize,
    ) -> CuResult {
        if ph_exec.is_null() || h_graph.is_null() {
            return 1;
        }
        GRAPH_INSTANTIATE_V2_CALLS.fetch_add(1, Ordering::Relaxed);
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *ph_exec = id as CUgraphExec };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_graph_launch(
        h_exec: CUgraphExec,
        _h_stream: CuStream,
    ) -> CuResult {
        if h_exec.is_null() {
            return 1;
        }
        GRAPH_LAUNCH_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_graph_destroy(h_graph: CUgraph) -> CuResult {
        if h_graph.is_null() {
            return 1;
        }
        GRAPH_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_graph_exec_destroy(h_exec: CUgraphExec) -> CuResult {
        if h_exec.is_null() {
            return 1;
        }
        GRAPH_EXEC_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    pub(crate) fn mock_async_symbols() -> CudaAsyncSymbols {
        CudaAsyncSymbols {
            cu_stream_create_with_priority: Some(mock_cu_stream_create_with_priority),
            cu_stream_query: Some(mock_cu_stream_query),
            cu_stream_wait_event: Some(mock_cu_stream_wait_event),
            cu_event_create: Some(mock_cu_event_create),
            cu_event_destroy: Some(mock_cu_event_destroy),
            cu_event_record: Some(mock_cu_event_record),
            cu_event_synchronize: Some(mock_cu_event_synchronize),
            cu_event_query: Some(mock_cu_event_query),
            cu_event_elapsed_time: Some(mock_cu_event_elapsed_time),
            cu_mem_alloc_host: Some(mock_cu_mem_alloc_host),
            cu_mem_free_host: Some(mock_cu_mem_free_host),
            cu_memcpy_htod_async: Some(mock_cu_memcpy_htod_async),
            cu_memcpy_dtoh_async: Some(mock_cu_memcpy_dtoh_async),
            cu_memcpy_dtod_async: Some(mock_cu_memcpy_dtod_async),
            cu_memset_d8_async: Some(mock_cu_memset_d8_async),
            cu_stream_begin_capture: Some(mock_cu_stream_begin_capture),
            cu_stream_end_capture: Some(mock_cu_stream_end_capture),
            cu_graph_instantiate_with_flags: Some(mock_cu_graph_instantiate_with_flags),
            cu_graph_instantiate_v2: Some(mock_cu_graph_instantiate_v2),
            cu_graph_launch: Some(mock_cu_graph_launch),
            cu_graph_destroy: Some(mock_cu_graph_destroy),
            cu_graph_exec_destroy: Some(mock_cu_graph_exec_destroy),
        }
    }

    pub(crate) fn mock_driver() -> std::sync::Arc<LoadedCudaDriver> {
        std::sync::Arc::new(LoadedCudaDriver::from_symbols(mock_runtime_symbols()))
    }

    pub(crate) fn mock_driver_with_async() -> std::sync::Arc<LoadedCudaDriver> {
        std::sync::Arc::new(LoadedCudaDriver::from_symbols_with_async(
            mock_runtime_symbols(),
            mock_async_symbols(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::mock_vram::{is_live_ptr, mock_driver};
    use super::*;

    #[test]
    fn cuda_buffer_copy_device_range_respects_offsets_and_logical_lengths() {
        let handle = CudaRuntimeHandle::new(
            0,
            mock_vram::mock_driver_with_async(),
            0xCAFEusize as CuContext,
            0xF00Dusize as CuStream,
        );
        let pool = CudaSlabPool::new(handle);
        let source = pool.alloc_from_bytes(&[10, 20, 30, 40]).expect("source");
        let mut destination = pool
            .alloc_from_bytes(&[1, 2, 3, 4, 5])
            .expect("destination");
        assert!(destination.can_copy_async_on_default_stream());

        destination
            .copy_from_device_range(2, &source, 1, 2)
            .expect("copy middle of source into destination");
        assert_eq!(
            destination.read_to_host_bytes().expect("read destination"),
            [1, 2, 20, 30, 5]
        );

        assert!(matches!(
            destination.copy_from_device_range(4, &source, 1, 2),
            Err(FireError::OutOfBounds(_))
        ));
        assert!(matches!(
            destination.copy_from_device_range(0, &source, 3, 2),
            Err(FireError::OutOfBounds(_))
        ));
        assert!(matches!(
            destination.copy_from_device_range(usize::MAX, &source, 0, 2),
            Err(FireError::OutOfBounds(_))
        ));
        destination
            .copy_from_device_range(5, &source, 4, 0)
            .expect("empty copy at end of buffers");
        assert_eq!(
            destination.read_to_host_bytes().expect("read destination"),
            [1, 2, 20, 30, 5]
        );
    }

    #[test]
    fn training_pool_reuses_aligned_slabs_within_idle_cap() {
        let handle = CudaRuntimeHandle::new(
            0,
            mock_driver(),
            0xCAFEusize as CuContext,
            0xF00Dusize as CuStream,
        );
        let quantum = 256 * 1024;
        let pool = CudaSlabPool::configured(handle, 3 * quantum, true);
        let first = pool.alloc_uninit(2 * quantum + 1).unwrap();
        let second = pool.alloc_uninit(3 * quantum).unwrap();
        let ptr = first.device_ptr();
        assert_eq!(first.capacity(), 3 * quantum);
        drop(first);
        drop(second);
        assert_eq!(pool.stats().reserved_pooled_bytes, 3 * quantum);
        let reused = pool.alloc_uninit(3 * quantum - 1).unwrap();
        assert_eq!(reused.device_ptr(), ptr);
        assert_eq!(reused.len(), 3 * quantum - 1);
        assert_eq!(pool.stats().reserved_pooled_bytes, 0);
        assert!(pool.alloc_uninit(usize::MAX).is_err());
    }

    #[test]
    fn cuda_slab_pool_reuses_slabs_zeroes_memory_and_empties_cache() {
        let driver = mock_driver();
        let handle =
            CudaRuntimeHandle::new(0, driver, 0xCAFEusize as CuContext, 0xF00Dusize as CuStream);
        let pool = CudaSlabPool::new(handle);

        // 1) Initial alloc_zeroed clears uninitialized poison bytes (0xCC -> 0x00).
        let mut buf1 = pool.alloc_zeroed(300).expect("alloc_zeroed 300");
        let ptr1 = buf1.device_ptr();
        assert_ne!(ptr1, 0);
        assert_eq!(buf1.len(), 300);
        assert_eq!(buf1.capacity(), 512);
        assert!(is_live_ptr(ptr1));
        assert!(buf1
            .read_to_host_bytes()
            .expect("d2h")
            .iter()
            .all(|&b| b == 0));

        // 2) Write non-zero pattern H2D -> verify D2H round-trip byte integrity.
        let pattern: Vec<u8> = (0..300).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        buf1.write_from_host_bytes(&pattern).expect("h2d");
        assert_eq!(buf1.read_to_host_bytes().expect("d2h"), pattern);

        let st_live = pool.stats();
        assert_eq!(st_live.active_bytes, 300);
        assert_eq!(st_live.peak_active_bytes, 300);
        assert_eq!(st_live.reserved_pooled_bytes, 0);
        assert_eq!(st_live.alloc_calls, 1);
        assert_eq!(st_live.pool_hits, 0);

        // 3) Drop returns slab to pool (remains live in mock VRAM, tracked as reserved).
        drop(buf1);
        assert!(is_live_ptr(ptr1));
        let st_pooled = pool.stats();
        assert_eq!(st_pooled.active_bytes, 0);
        assert_eq!(st_pooled.reserved_pooled_bytes, 512);

        // 4) Next alloc_zeroed in same 512B bucket reuses exact `ptr1` AND zeroes stale bytes!
        let buf2 = pool.alloc_zeroed(400).expect("reused alloc_zeroed 400");
        assert_eq!(
            buf2.device_ptr(),
            ptr1,
            "slab pool must reuse freed CuDevicePtr"
        );
        assert_eq!(pool.stats().pool_hits, 1);
        assert_eq!(pool.stats().active_bytes, 400);
        assert_eq!(pool.stats().peak_active_bytes, 400);
        assert_eq!(pool.stats().reserved_pooled_bytes, 0);
        assert!(
            buf2.read_to_host_bytes()
                .expect("d2h zeroed")
                .iter()
                .all(|&b| b == 0),
            "reused slab must be freshly zeroed via cuMemsetD8_v2"
        );

        // 5) reset_peak lowers peak to current active bytes.
        drop(buf2);
        assert_eq!(pool.stats().active_bytes, 0);
        assert_eq!(pool.stats().reserved_pooled_bytes, 512);
        pool.reset_peak();
        assert_eq!(pool.stats().peak_active_bytes, 0);

        // 6) empty_cache invokes cuMemFree_v2 on all pooled slabs and drops reserved bytes to 0.
        pool.empty_cache();
        assert!(
            !is_live_ptr(ptr1),
            "empty_cache must free pooled VRAM pointer"
        );
        let st_empty = pool.stats();
        assert_eq!(st_empty.active_bytes, 0);
        assert_eq!(st_empty.reserved_pooled_bytes, 0);
    }

    #[test]
    fn cuda_buffer_h2d_d2d_d2h_and_validation_checks() {
        let driver = mock_driver();
        let handle0 = CudaRuntimeHandle::new(
            0,
            Arc::clone(&driver),
            0xBEEFusize as CuContext,
            0x1111usize as CuStream,
        );
        let handle0_other = CudaRuntimeHandle::new(
            0,
            Arc::clone(&driver),
            0xBEE2usize as CuContext,
            0x2222usize as CuStream,
        );
        let handle1 =
            CudaRuntimeHandle::new(1, driver, 0xBEE3usize as CuContext, 0x3333usize as CuStream);
        let pool0 = CudaSlabPool::new(handle0);
        let pool0_other = CudaSlabPool::new(handle0_other);
        let pool1 = CudaSlabPool::new(handle1);

        let payload: Vec<u8> = (0..1024).map(|i| (i ^ 0x5A) as u8).collect();
        let src = pool0.alloc_from_bytes(&payload).expect("alloc_from_bytes");
        assert_eq!(src.ordinal(), 0);
        assert_eq!(src.read_to_host_bytes().expect("d2h src"), payload);

        let mut dst = pool0.alloc_zeroed(1024).expect("alloc_zeroed dst");
        assert_ne!(src.device_ptr(), dst.device_ptr());
        dst.copy_from_device(&src).expect("d2d copy");
        assert_eq!(dst.read_to_host_bytes().expect("d2h dst"), payload);

        // Self-copy is a safe no-op.
        let mut self_copy = pool0.alloc_from_bytes(&[1, 2, 3, 4]).expect("small");
        assert!(self_copy.write_from_host_bytes(&[9, 8]).is_err());
        let mut wrong_len = pool0.alloc_zeroed(8).expect("8B");
        assert!(matches!(
            wrong_len.copy_from_device(&self_copy),
            Err(FireError::ShapeMismatch(_))
        ));
        let mut wrong_dev = pool1.alloc_zeroed(4).expect("dev1");
        assert!(matches!(
            wrong_dev.copy_from_device(&self_copy),
            Err(FireError::DeviceMismatch(_))
        ));
        // Distinct pool/context on the SAME ordinal must also be rejected!
        let mut same_ord_diff_pool = pool0_other.alloc_zeroed(4).expect("dev0 other pool");
        assert!(matches!(
            same_ord_diff_pool.copy_from_device(&self_copy),
            Err(FireError::DeviceMismatch(_))
        ));

        // Zero-length allocations work cleanly without touching cuMemAlloc.
        let mut empty = pool0.alloc_zeroed(0).expect("zero-len");
        assert!(empty.is_empty());
        assert_eq!(empty.device_ptr(), 0);
        assert!(empty.read_to_host_bytes().expect("empty d2h").is_empty());
        empty.write_from_host_bytes(&[]).expect("empty h2d");
        let empty2 = pool0.alloc_from_bytes(&[]).expect("empty from_bytes");
        empty.copy_from_device(&empty2).expect("empty d2d");

        let src_ptr = src.device_ptr();
        let dst_ptr = dst.device_ptr();
        drop((
            src,
            dst,
            self_copy,
            wrong_len,
            wrong_dev,
            same_ord_diff_pool,
            empty,
            empty2,
        ));
        pool0.empty_cache();
        pool0_other.empty_cache();
        pool1.empty_cache();
        assert!(!is_live_ptr(src_ptr));
        assert!(!is_live_ptr(dst_ptr));
    }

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
}
