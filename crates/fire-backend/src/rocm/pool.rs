//! Power-of-2 bucketed AMD ROCm HIP VRAM slab pool (`RocmSlabPool`), shared runtime handle
//! (`RocmRuntimeHandle`), RAII device buffer (`RocmBuffer`), and host-RAM-backed `mock_vram`
//! test harness.

use std::collections::BTreeMap;
use std::ffi::c_int;
use std::fmt;
use std::ptr;
use std::sync::{Arc, Mutex};

use fire_alloc::{MemoryStatsSnapshot, MemoryTracker};
use fire_types::{FireError, FireResult};

use crate::rocm::driver::{hip_check, HipDevicePtr, HipStream, LoadedHipDriver};

/// Minimum non-zero VRAM slab bucket size (256 bytes, matching AMD ROCm HIP device alignment).
pub const ROCM_MIN_SLAB_BYTES: usize = 256;

/// Maximum idle slabs retained per power-of-2 size bucket.
const MAX_SLABS_PER_BUCKET: usize = 64;

/// Default cap on idle pooled VRAM bytes retained per pool (512 MiB).
const DEFAULT_MAX_ROCM_POOLED_BYTES: usize = 512 * 1024 * 1024;

/// Shared AMD ROCm HIP runtime & stream owner ensuring `hipStream_t` and the active device
/// binding outlive every [`crate::rocm::RocmContext`], [`RocmSlabPool`], and [`RocmBuffer`].
///
/// Lock ordering invariant across the ROCm backend: always acquire `handle.stream` BEFORE any
/// `RocmContext::modules`, `RocmContext::hsaco_cache`, or `RocmContext::hipblas` lock. Never hold
/// `RocmSlabPool::buckets` while acquiring `handle.stream`.
pub struct RocmRuntimeHandle {
    pub(crate) driver: Arc<LoadedHipDriver>,
    pub(crate) ordinal: usize,
    pub(crate) device_id: c_int,
    pub(crate) stream: Mutex<HipStream>,
}

// SAFETY: AMD HIP runtime device selection is bound via `hipSetDevice` before calls; `stream`
// access is strictly serialized by `Mutex<HipStream>`, and `driver` is `Send + Sync`.
unsafe impl Send for RocmRuntimeHandle {}
// SAFETY: Interior mutation of `stream` is synchronized by `Mutex`; all other fields are immutable.
unsafe impl Sync for RocmRuntimeHandle {}

impl RocmRuntimeHandle {
    /// Creates a shared [`RocmRuntimeHandle`] owning `stream` on `rocm:<ordinal>`.
    pub fn new(
        ordinal: usize,
        driver: Arc<LoadedHipDriver>,
        stream: HipStream,
    ) -> FireResult<Arc<Self>> {
        let device_id = c_int::try_from(ordinal).map_err(|_| {
            FireError::InvalidArgument(format!("ROCm device ordinal {ordinal} overflows c_int"))
        })?;
        Ok(Self::new_with_device_id(ordinal, device_id, driver, stream))
    }

    pub(crate) fn new_with_device_id(
        ordinal: usize,
        device_id: c_int,
        driver: Arc<LoadedHipDriver>,
        stream: HipStream,
    ) -> Arc<Self> {
        Arc::new(Self {
            driver,
            ordinal,
            device_id,
            stream: Mutex::new(stream),
        })
    }

    /// Returns the zero-based ROCm device ordinal (`rocm:<ordinal>`).
    #[inline]
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// Binds this handle's AMD HIP device as the current thread's active device (`hipSetDevice`).
    pub fn set_device(&self) -> FireResult<()> {
        // SAFETY: `self.device_id` was validated when creating `self` and `self.driver` stays alive.
        let res = unsafe { (self.driver.symbols.hip_set_device)(self.device_id) };
        hip_check(res, "hipSetDevice")
    }
}

impl fmt::Debug for RocmRuntimeHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RocmRuntimeHandle")
            .field("ordinal", &self.ordinal)
            .field("device_id", &self.device_id)
            .finish()
    }
}

impl Drop for RocmRuntimeHandle {
    fn drop(&mut self) {
        // SAFETY: Bind owning device prior to synchronizing and destroying the HIP stream.
        unsafe {
            let _ = (self.driver.symbols.hip_set_device)(self.device_id);
        }
        let stream = {
            let mut guard = self.stream.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::replace(&mut *guard, ptr::null_mut())
        };
        if !stream.is_null() {
            // SAFETY: Synchronize and destroy `stream` once after all pools and buffers have dropped.
            unsafe {
                let _ = (self.driver.symbols.hip_stream_synchronize)(stream);
                let _ = (self.driver.symbols.hip_stream_destroy)(stream);
            }
        }
    }
}

/// Power-of-2 bucketed AMD ROCm HIP VRAM slab pool reusing freed `HipDevicePtr` allocations.
pub struct RocmSlabPool {
    handle: Arc<RocmRuntimeHandle>,
    buckets: Mutex<BTreeMap<usize, Vec<HipDevicePtr>>>,
    tracker: MemoryTracker,
    max_pooled_bytes: usize,
}

// SAFETY: `handle` is `Send + Sync`, `buckets` is protected by `Mutex`, and `tracker` is atomic.
unsafe impl Send for RocmSlabPool {}
// SAFETY: All interior mutation of `buckets` is synchronized by `Mutex`; `tracker` is atomic.
unsafe impl Sync for RocmSlabPool {}

impl RocmSlabPool {
    /// Creates a new ROCm VRAM slab pool sharing `handle`.
    pub fn new(handle: Arc<RocmRuntimeHandle>) -> Arc<Self> {
        Self::with_max_pooled_bytes(handle, DEFAULT_MAX_ROCM_POOLED_BYTES)
    }

    /// Creates a new ROCm VRAM slab pool sharing `handle` with an explicit idle VRAM byte cap.
    pub fn with_max_pooled_bytes(
        handle: Arc<RocmRuntimeHandle>,
        max_pooled_bytes: usize,
    ) -> Arc<Self> {
        Arc::new(Self {
            handle,
            buckets: Mutex::new(BTreeMap::new()),
            tracker: MemoryTracker::new(),
            max_pooled_bytes,
        })
    }

    /// Returns the zero-based ROCm device ordinal (`rocm:<ordinal>`) served by this pool.
    #[inline]
    pub fn ordinal(&self) -> usize {
        self.handle.ordinal
    }

    /// Allocates an uninitialized pooled ROCm VRAM buffer of `bytes` logical bytes.
    pub fn alloc_uninit(self: &Arc<Self>, bytes: usize) -> FireResult<RocmBuffer> {
        if bytes == 0 {
            self.tracker.record_alloc(0, false);
            return Ok(RocmBuffer {
                ordinal: self.handle.ordinal,
                byte_len: 0,
                ptr: ptr::null_mut(),
                capacity: 0,
                pool: Arc::clone(self),
            });
        }
        let (dptr, cap, hit) = self.checkout_ptr(bytes)?;
        self.tracker.record_alloc(bytes, hit);
        Ok(RocmBuffer {
            ordinal: self.handle.ordinal,
            byte_len: bytes,
            ptr: dptr,
            capacity: cap,
            pool: Arc::clone(self),
        })
    }

    /// Allocates a zero-initialized pooled ROCm VRAM buffer of `bytes` logical bytes.
    pub fn alloc_zeroed(self: &Arc<Self>, bytes: usize) -> FireResult<RocmBuffer> {
        if bytes == 0 {
            self.tracker.record_alloc(0, false);
            return Ok(RocmBuffer {
                ordinal: self.handle.ordinal,
                byte_len: 0,
                ptr: ptr::null_mut(),
                capacity: 0,
                pool: Arc::clone(self),
            });
        }
        let (dptr, cap, hit) = self.checkout_ptr(bytes)?;
        if let Err(err) = self.memset_zero(dptr, bytes) {
            self.free_ptr_raw(dptr);
            return Err(err);
        }
        self.tracker.record_alloc(bytes, hit);
        Ok(RocmBuffer {
            ordinal: self.handle.ordinal,
            byte_len: bytes,
            ptr: dptr,
            capacity: cap,
            pool: Arc::clone(self),
        })
    }

    /// Allocates a pooled ROCm VRAM buffer initialized from host slice `data`.
    pub fn alloc_from_bytes(self: &Arc<Self>, data: &[u8]) -> FireResult<RocmBuffer> {
        let bytes = data.len();
        if bytes == 0 {
            self.tracker.record_alloc(0, false);
            return Ok(RocmBuffer {
                ordinal: self.handle.ordinal,
                byte_len: 0,
                ptr: ptr::null_mut(),
                capacity: 0,
                pool: Arc::clone(self),
            });
        }
        let (dptr, cap, hit) = self.checkout_ptr(bytes)?;
        if let Err(err) = self.write_htod(dptr, data) {
            self.free_ptr_raw(dptr);
            return Err(err);
        }
        self.tracker.record_alloc(bytes, hit);
        Ok(RocmBuffer {
            ordinal: self.handle.ordinal,
            byte_len: bytes,
            ptr: dptr,
            capacity: cap,
            pool: Arc::clone(self),
        })
    }

    /// Releases every idle cached `HipDevicePtr` slab back to the HIP runtime via `hipFree`.
    pub fn empty_cache(&self) {
        let drained: BTreeMap<usize, Vec<HipDevicePtr>> = {
            let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
            let drained = std::mem::take(&mut *guard);
            let mut released_bytes = 0usize;
            for (cap, ptrs) in &drained {
                released_bytes = released_bytes.saturating_add(cap.saturating_mul(ptrs.len()));
            }
            if released_bytes > 0 {
                self.tracker.record_pool_release(released_bytes);
            }
            drained
        };
        for (_, ptrs) in drained {
            for dptr in ptrs {
                self.free_ptr_raw(dptr);
            }
        }
    }

    /// Returns a point-in-time snapshot of ROCm VRAM allocator telemetry.
    pub fn stats(&self) -> MemoryStatsSnapshot {
        self.tracker.snapshot()
    }

    /// Resets the peak active VRAM byte counter to the current active byte level.
    pub fn reset_peak(&self) {
        self.tracker.reset_peak();
    }

    fn sync_stream_locked(&self, stream: HipStream) -> FireResult<()> {
        if stream.is_null() {
            return Ok(());
        }
        // SAFETY: Device is bound and caller holds `self.handle.stream` lock.
        let res = unsafe { (self.handle.driver.symbols.hip_stream_synchronize)(stream) };
        hip_check(res, "hipStreamSynchronize")
    }

    fn checkout_ptr(&self, bytes: usize) -> FireResult<(HipDevicePtr, usize, bool)> {
        let bucket = bytes
            .max(ROCM_MIN_SLAB_BYTES)
            .checked_next_power_of_two()
            .ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "ROCm allocation size {bytes} overflows power-of-2 slab bucket"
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
        if let Some(dptr) = reused {
            return Ok((dptr, bucket, true));
        }

        let _stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.set_device()?;
        let mut dptr: HipDevicePtr = ptr::null_mut();
        // SAFETY: Device is bound, stream lock is held, `&mut dptr` is valid, and `bucket > 0`.
        let res = unsafe { (self.handle.driver.symbols.hip_malloc)(&mut dptr, bucket) };
        hip_check(res, "hipMalloc")?;
        if dptr.is_null() {
            return Err(FireError::BackendError(
                "hipMalloc returned null device pointer".into(),
            ));
        }
        Ok((dptr, bucket, false))
    }

    pub(crate) fn memset_zero(&self, dptr: HipDevicePtr, bytes: usize) -> FireResult<()> {
        if bytes == 0 || dptr.is_null() {
            return Ok(());
        }
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.set_device()?;
        let stream = *stream_guard;
        // SAFETY: `dptr` is a live HIP device allocation with capacity >= `bytes` on active device.
        let res =
            unsafe { (self.handle.driver.symbols.hip_memset_d8_async)(dptr, 0, bytes, stream) };
        hip_check(res, "hipMemsetD8Async")?;
        self.sync_stream_locked(stream)
    }

    pub(crate) fn write_htod(&self, dptr: HipDevicePtr, data: &[u8]) -> FireResult<()> {
        if data.is_empty() || dptr.is_null() {
            return Ok(());
        }
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.set_device()?;
        let stream = *stream_guard;
        // SAFETY: `dptr` has capacity >= `data.len()` and `data.as_ptr()` stays valid until
        // `sync_stream_locked(stream)` completes before returning.
        let res = unsafe {
            (self.handle.driver.symbols.hip_memcpy_htod_async)(
                dptr,
                data.as_ptr().cast(),
                data.len(),
                stream,
            )
        };
        hip_check(res, "hipMemcpyHtoDAsync")?;
        self.sync_stream_locked(stream)
    }

    pub(crate) fn read_dtoh(&self, dptr: HipDevicePtr, bytes: usize) -> FireResult<Vec<u8>> {
        if bytes == 0 || dptr.is_null() {
            return Ok(Vec::new());
        }
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.set_device()?;
        let stream = *stream_guard;
        let mut out = vec![0u8; bytes];
        // SAFETY: `out` has `bytes` writable bytes and `dptr` has capacity >= `bytes`; we
        // synchronize `stream` before returning `out` to the caller.
        let res = unsafe {
            (self.handle.driver.symbols.hip_memcpy_dtoh_async)(
                out.as_mut_ptr().cast(),
                dptr,
                bytes,
                stream,
            )
        };
        hip_check(res, "hipMemcpyDtoHAsync")?;
        self.sync_stream_locked(stream)?;
        Ok(out)
    }

    /// # Safety
    /// `dptr` must be a valid HIP device allocation with capacity >= `data.len()`, `stream` must
    /// be null or a valid `hipStream_t` on this device, and both `data` and `dptr` must stay valid
    /// and unaliased until `stream` completes.
    pub(crate) unsafe fn write_htod_async(
        &self,
        dptr: HipDevicePtr,
        data: &[u8],
        stream: HipStream,
    ) -> FireResult<()> {
        if data.is_empty() || dptr.is_null() {
            return Ok(());
        }
        self.handle.set_device()?;
        // SAFETY: Device is bound and caller upholds `dptr`, `data`, and `stream` async DMA
        // lifetime and capacity invariants.
        let res = unsafe {
            (self.handle.driver.symbols.hip_memcpy_htod_async)(
                dptr,
                data.as_ptr().cast(),
                data.len(),
                stream,
            )
        };
        hip_check(res, "hipMemcpyHtoDAsync")
    }

    /// # Safety
    /// `dptr` must be a valid HIP device allocation with capacity >= `dst.len()`, `stream` must be
    /// null or a valid `hipStream_t` on this device, and both `dst` and `dptr` must stay valid and
    /// exclusively reserved until `stream` completes.
    pub(crate) unsafe fn read_dtoh_async(
        &self,
        dptr: HipDevicePtr,
        dst: &mut [u8],
        stream: HipStream,
    ) -> FireResult<()> {
        if dst.is_empty() || dptr.is_null() {
            return Ok(());
        }
        self.handle.set_device()?;
        // SAFETY: Device is bound and caller upholds `dptr`, `dst`, and `stream` async DMA
        // lifetime and capacity invariants.
        let res = unsafe {
            (self.handle.driver.symbols.hip_memcpy_dtoh_async)(
                dst.as_mut_ptr().cast(),
                dptr,
                dst.len(),
                stream,
            )
        };
        hip_check(res, "hipMemcpyDtoHAsync")
    }

    pub(crate) fn copy_dtod(
        &self,
        dst: HipDevicePtr,
        src: HipDevicePtr,
        bytes: usize,
    ) -> FireResult<()> {
        if bytes == 0 || dst == src || dst.is_null() || src.is_null() {
            return Ok(());
        }
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.set_device()?;
        let stream = *stream_guard;
        // SAFETY: Both `dst` and `src` are valid HIP device allocations on this device with
        // capacity >= `bytes`.
        let res =
            unsafe { (self.handle.driver.symbols.hip_memcpy_dtod_async)(dst, src, bytes, stream) };
        hip_check(res, "hipMemcpyDtoDAsync")?;
        self.sync_stream_locked(stream)
    }

    fn recycle_ptr(&self, dptr: HipDevicePtr, logical_len: usize, cap: usize) {
        if !dptr.is_null() && cap > 0 {
            let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
            let current_pooled = self.tracker.snapshot().reserved_pooled_bytes;
            if current_pooled.saturating_add(cap) <= self.max_pooled_bytes {
                let bucket = guard.entry(cap).or_default();
                if bucket.len() < MAX_SLABS_PER_BUCKET {
                    bucket.push(dptr);
                    self.tracker.record_free(logical_len, cap);
                    return;
                }
            }
            drop(guard);
            self.free_ptr_raw(dptr);
        }
        self.tracker.record_free(logical_len, 0);
    }

    fn free_ptr_raw(&self, dptr: HipDevicePtr) {
        if dptr.is_null() {
            return;
        }
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self.handle.set_device();
        let _ = self.sync_stream_locked(*stream_guard);
        // SAFETY: `dptr` was allocated via `hipMalloc` on this device and stream work completed.
        unsafe {
            let _ = (self.handle.driver.symbols.hip_free)(dptr);
        }
    }
}

impl Drop for RocmSlabPool {
    fn drop(&mut self) {
        self.empty_cache();
    }
}

impl fmt::Debug for RocmSlabPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RocmSlabPool")
            .field("ordinal", &self.handle.ordinal)
            .field("stats", &self.stats())
            .finish()
    }
}

/// RAII handle to a slab-pooled AMD ROCm HIP device VRAM buffer (`Device::Rocm(ordinal)`).
///
/// Dropping this handle returns the underlying `HipDevicePtr` slab to [`RocmSlabPool`].
/// Every `RocmBuffer` transitively retains [`RocmRuntimeHandle`] via its [`RocmSlabPool`] so
/// the owning HIP stream and device binding stay valid until the final buffer drops.
pub struct RocmBuffer {
    ordinal: usize,
    byte_len: usize,
    ptr: HipDevicePtr,
    capacity: usize,
    pool: Arc<RocmSlabPool>,
}

// SAFETY: `HipDevicePtr` is an opaque GPU virtual address and `pool: Arc<RocmSlabPool>` is
// `Send + Sync`, binding the ROCm device and serializing stream transfers on every call.
unsafe impl Send for RocmBuffer {}
// SAFETY: All device reads/writes serialize through `pool`'s stream mutex without unsynchronized mutation.
unsafe impl Sync for RocmBuffer {}

impl RocmBuffer {
    /// Returns the zero-based ROCm device ordinal (`rocm:<ordinal>`) owning this buffer.
    #[inline]
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// Returns the logical byte length of this ROCm buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.byte_len
    }

    /// Returns `true` if this ROCm buffer has zero logical bytes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    /// Returns the raw HIP device pointer (`null` for zero-length buffers).
    #[inline]
    pub fn device_ptr(&self) -> HipDevicePtr {
        self.ptr
    }

    /// Returns the 64-bit numeric device address (`0` for zero-length buffers).
    #[inline]
    pub fn device_addr(&self) -> u64 {
        self.ptr as usize as u64
    }

    /// Returns the backing power-of-2 slab capacity in bytes.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns `true` iff this buffer belongs to the exact same [`RocmSlabPool`] / runtime handle.
    #[inline]
    pub(crate) fn belongs_to_pool(&self, pool: &Arc<RocmSlabPool>) -> bool {
        Arc::ptr_eq(&self.pool, pool)
    }

    /// Copies all logical bytes from ROCm VRAM to a host `Vec<u8>` via `hipMemcpyDtoHAsync`.
    pub fn read_to_host_bytes(&self) -> FireResult<Vec<u8>> {
        if self.byte_len == 0 || self.ptr.is_null() {
            return Ok(Vec::new());
        }
        self.pool.read_dtoh(self.ptr, self.byte_len)
    }

    /// Overwrites all logical bytes of this device buffer from host slice `bytes` via `hipMemcpyHtoDAsync`.
    pub fn write_from_host_bytes(&self, bytes: &[u8]) -> FireResult<()> {
        if bytes.len() != self.byte_len {
            return Err(FireError::ShapeMismatch(format!(
                "RocmBuffer::write_from_host_bytes length mismatch: buffer {} bytes vs input {} bytes",
                self.byte_len,
                bytes.len()
            )));
        }
        if self.byte_len == 0 || self.ptr.is_null() {
            return Ok(());
        }
        self.pool.write_htod(self.ptr, bytes)
    }

    /// Asynchronously copies all logical bytes from host slice `src` to ROCm VRAM on `stream`
    /// via `hipMemcpyHtoDAsync` without synchronizing the host thread.
    ///
    /// # Safety
    /// - `stream` must be null (HIP default stream) or a valid, live `hipStream_t` belonging to
    ///   `self.ordinal()`.
    /// - Because the DMA transfer is asynchronous, the memory backing `src` must remain valid and
    ///   unmodified and `self` must remain live (not dropped or recycled) until `stream` completes.
    pub unsafe fn write_from_host_async(
        &mut self,
        src: &[u8],
        stream: HipStream,
    ) -> FireResult<()> {
        if src.len() != self.byte_len {
            return Err(FireError::ShapeMismatch(format!(
                "RocmBuffer::write_from_host_async length mismatch: buffer {} bytes vs input {} bytes",
                self.byte_len,
                src.len()
            )));
        }
        if self.byte_len == 0 || self.ptr.is_null() {
            return Ok(());
        }
        // SAFETY: Length matches `self.byte_len <= self.capacity` and caller upholds `stream`,
        // `src`, and `self` async DMA lifetime invariants.
        unsafe { self.pool.write_htod_async(self.ptr, src, stream) }
    }

    /// Asynchronously copies all logical bytes from ROCm VRAM into host slice `dst` on `stream`
    /// via `hipMemcpyDtoHAsync` without synchronizing the host thread.
    ///
    /// # Safety
    /// - `stream` must be null (HIP default stream) or a valid, live `hipStream_t` belonging to
    ///   `self.ordinal()`.
    /// - Because the DMA transfer is asynchronous, the memory backing `dst` must remain valid and
    ///   exclusively reserved (neither read nor written) and `self` must remain live until `stream`
    ///   completes.
    pub unsafe fn read_to_host_async(&self, dst: &mut [u8], stream: HipStream) -> FireResult<()> {
        if dst.len() != self.byte_len {
            return Err(FireError::ShapeMismatch(format!(
                "RocmBuffer::read_to_host_async length mismatch: buffer {} bytes vs output {} bytes",
                self.byte_len,
                dst.len()
            )));
        }
        if self.byte_len == 0 || self.ptr.is_null() {
            return Ok(());
        }
        // SAFETY: Length matches `self.byte_len <= self.capacity` and caller upholds `stream`,
        // `dst`, and `self` async DMA lifetime invariants.
        unsafe { self.pool.read_dtoh_async(self.ptr, dst, stream) }
    }

    /// Copies all logical bytes from `src` on the same ROCm pool/device via `hipMemcpyDtoDAsync`.
    pub fn copy_from_device(&mut self, src: &RocmBuffer) -> FireResult<()> {
        if !Arc::ptr_eq(&self.pool, &src.pool) {
            return Err(FireError::DeviceMismatch(format!(
                "RocmBuffer::copy_from_device pool mismatch: dst rocm:{} vs src rocm:{}",
                self.ordinal, src.ordinal
            )));
        }
        if self.byte_len != src.byte_len {
            return Err(FireError::ShapeMismatch(format!(
                "RocmBuffer::copy_from_device byte mismatch: dst {} vs src {}",
                self.byte_len, src.byte_len
            )));
        }
        if self.byte_len == 0 {
            return Ok(());
        }
        self.pool.copy_dtod(self.ptr, src.ptr, self.byte_len)
    }
}

impl Drop for RocmBuffer {
    fn drop(&mut self) {
        let dptr = std::mem::replace(&mut self.ptr, ptr::null_mut());
        self.pool.recycle_ptr(dptr, self.byte_len, self.capacity);
    }
}

impl fmt::Debug for RocmBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RocmBuffer")
            .field("ordinal", &self.ordinal)
            .field("byte_len", &self.byte_len)
            .field("ptr", &format_args!("0x{:x}", self.ptr as usize))
            .field("capacity", &self.capacity)
            .finish()
    }
}

/// Host-RAM-backed mock AMD ROCm HIP VRAM and runtime C-ABI symbol table enabling deterministic
/// allocation, pooling, H2D/D2H/D2D transfer, kernel launch, and teardown tests without AMD GPUs.
pub mod mock_vram {
    use std::alloc::{alloc, dealloc, Layout};
    use std::collections::HashMap;
    use std::ffi::{c_char, c_int, c_uint, c_void};
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};

    use crate::rocm::driver::{
        HipAsyncSymbols, HipDevicePtr, HipError, HipEvent, HipFunction, HipGraphExecRaw,
        HipGraphRaw, HipModule, HipRuntimeSymbols, HipStream, HipStreamCaptureMode, HipblasHandle,
        HipblasOperation, HipblasStatus, HipblasSymbols, LoadedHipDriver, LoadedHipblas,
        HIPBLAS_OP_C, HIPBLAS_OP_N, HIPBLAS_OP_T, HIPBLAS_STATUS_SUCCESS, HIP_ERROR_INVALID_DEVICE,
        HIP_SUCCESS,
    };

    const POISON_BYTE: u8 = 0xCD;
    const HOST_PINNED_POISON_BYTE: u8 = 0xA7;
    const MOCK_DEVICE_COUNT: c_int = 2;

    const MOCK_TOTAL_MEM_BYTES: usize = if usize::BITS >= 64 {
        64 * 1024 * 1024 * 1024
    } else {
        1024 * 1024 * 1024
    };

    static NEXT_PTR: AtomicUsize = AtomicUsize::new(0x2000_0000);
    static NEXT_HANDLE: AtomicUsize = AtomicUsize::new(0x4000);
    pub static LAUNCH_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub static SYNC_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub static MODULE_LOAD_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub static MODULE_UNLOAD_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub static STREAM_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub static STREAM_WAIT_EVENT_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub static EVENT_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub static HOST_FREE_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub static GRAPH_LAUNCH_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub static GRAPH_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub static GRAPH_EXEC_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub static HIPBLAS_SGEMM_CALLS: AtomicUsize = AtomicUsize::new(0);

    fn vram_table() -> &'static Mutex<HashMap<usize, Vec<u8>>> {
        static TABLE: OnceLock<Mutex<HashMap<usize, Vec<u8>>>> = OnceLock::new();
        TABLE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    fn host_pinned_table() -> &'static Mutex<HashMap<usize, Layout>> {
        static TABLE: OnceLock<Mutex<HashMap<usize, Layout>>> = OnceLock::new();
        TABLE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    /// Returns `true` if `ptr` currently corresponds to a live mock HIP pinned host allocation.
    pub fn is_live_host_pinned_ptr(ptr: *const u8) -> bool {
        let addr = ptr as usize;
        if addr == 0 {
            return false;
        }
        host_pinned_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&addr)
    }

    /// Returns `true` if `ptr` currently corresponds to a live mock HIP VRAM allocation.
    pub fn is_live_ptr(ptr: HipDevicePtr) -> bool {
        let addr = ptr as usize;
        if addr == 0 {
            return false;
        }
        vram_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&addr)
    }

    unsafe extern "C" fn mock_hip_init(_flags: c_uint) -> HipError {
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_get_device_count(count: *mut c_int) -> HipError {
        if count.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *count = MOCK_DEVICE_COUNT };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_set_device(device_id: c_int) -> HipError {
        if (0..MOCK_DEVICE_COUNT).contains(&device_id) {
            HIP_SUCCESS
        } else {
            HIP_ERROR_INVALID_DEVICE
        }
    }

    unsafe extern "C" fn mock_hip_device_get_name(
        name: *mut c_char,
        len: c_int,
        device: c_int,
    ) -> HipError {
        if name.is_null() || len <= 0 {
            return 1;
        }
        if !(0..MOCK_DEVICE_COUNT).contains(&device) {
            return HIP_ERROR_INVALID_DEVICE;
        }
        let label: &[u8] = if device == 0 {
            b"Mock AMD Instinct MI300X\0"
        } else {
            b"Mock AMD Radeon RX 7900 XTX\0"
        };
        let n = label.len().min(len as usize);
        // SAFETY: `name` has at least `len` writable bytes and `n <= len`.
        unsafe {
            ptr::copy_nonoverlapping(label.as_ptr(), name.cast::<u8>(), n);
        }
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_get_device_properties(
        prop: *mut c_void,
        device_id: c_int,
    ) -> HipError {
        if prop.is_null() {
            return 1;
        }
        if !(0..MOCK_DEVICE_COUNT).contains(&device_id) {
            return HIP_ERROR_INVALID_DEVICE;
        }
        let label: &[u8] = if device_id == 0 {
            b"Mock AMD Instinct MI300X\0"
        } else {
            b"Mock AMD Radeon RX 7900 XTX\0"
        };
        // SAFETY: Caller supplies a >= 256-byte writable `hipDeviceProp_t` buffer; `label.len() < 256`.
        unsafe {
            ptr::copy_nonoverlapping(label.as_ptr(), prop.cast::<u8>(), label.len());
        }
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_driver_get_version(ver: *mut c_int) -> HipError {
        if ver.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *ver = 60241133 };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_mem_get_info(free: *mut usize, total: *mut usize) -> HipError {
        if !free.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *free = MOCK_TOTAL_MEM_BYTES / 2 };
        }
        if !total.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *total = MOCK_TOTAL_MEM_BYTES };
        }
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_malloc(out_ptr: *mut HipDevicePtr, size: usize) -> HipError {
        if out_ptr.is_null() || size == 0 {
            return 1;
        }
        let addr = NEXT_PTR.fetch_add(0x10_0000, Ordering::Relaxed);
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        table.insert(addr, vec![POISON_BYTE; size]);
        // SAFETY: Checked non-null.
        unsafe { *out_ptr = addr as HipDevicePtr };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_free(dptr: HipDevicePtr) -> HipError {
        let addr = dptr as usize;
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        if table.remove(&addr).is_some() {
            HIP_SUCCESS
        } else {
            1
        }
    }

    unsafe extern "C" fn mock_hip_memcpy_htod_async(
        dst_device: HipDevicePtr,
        src_host: *const c_void,
        size_bytes: usize,
        _stream: HipStream,
    ) -> HipError {
        if src_host.is_null() && size_bytes > 0 {
            return 1;
        }
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        let Some(buf) = table.get_mut(&(dst_device as usize)) else {
            return 1;
        };
        if size_bytes > buf.len() {
            return 1;
        }
        if size_bytes > 0 {
            // SAFETY: `src_host` is non-null with `size_bytes` readable bytes; `buf` has >= `size_bytes`.
            unsafe {
                ptr::copy_nonoverlapping(src_host.cast::<u8>(), buf.as_mut_ptr(), size_bytes);
            }
        }
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_memcpy_dtoh_async(
        dst_host: *mut c_void,
        src_device: HipDevicePtr,
        size_bytes: usize,
        _stream: HipStream,
    ) -> HipError {
        if dst_host.is_null() && size_bytes > 0 {
            return 1;
        }
        let table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        let Some(buf) = table.get(&(src_device as usize)) else {
            return 1;
        };
        if size_bytes > buf.len() {
            return 1;
        }
        if size_bytes > 0 {
            // SAFETY: `dst_host` is non-null with `size_bytes` writable bytes; `buf` has >= `size_bytes`.
            unsafe {
                ptr::copy_nonoverlapping(buf.as_ptr(), dst_host.cast::<u8>(), size_bytes);
            }
        }
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_memcpy_dtod_async(
        dst_device: HipDevicePtr,
        src_device: HipDevicePtr,
        size_bytes: usize,
        _stream: HipStream,
    ) -> HipError {
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        let Some(src_copy) = table
            .get(&(src_device as usize))
            .and_then(|s| s.get(..size_bytes).map(|sl| sl.to_vec()))
        else {
            return 1;
        };
        let Some(dst_buf) = table.get_mut(&(dst_device as usize)) else {
            return 1;
        };
        if size_bytes > dst_buf.len() {
            return 1;
        }
        dst_buf[..size_bytes].copy_from_slice(&src_copy);
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_memset_d8_async(
        dst_device: HipDevicePtr,
        value: u8,
        count: usize,
        _stream: HipStream,
    ) -> HipError {
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        let Some(buf) = table.get_mut(&(dst_device as usize)) else {
            return 1;
        };
        if count > buf.len() {
            return 1;
        }
        buf[..count].fill(value);
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_stream_create(stream: *mut HipStream) -> HipError {
        if stream.is_null() {
            return 1;
        }
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *stream = id as HipStream };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_stream_destroy(stream: HipStream) -> HipError {
        if stream.is_null() {
            return 1;
        }
        STREAM_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_stream_synchronize(stream: HipStream) -> HipError {
        if stream.is_null() {
            return 1;
        }
        SYNC_CALLS.fetch_add(1, Ordering::Relaxed);
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_module_load_data(
        module: *mut HipModule,
        image: *const c_void,
    ) -> HipError {
        if module.is_null() || image.is_null() {
            return 1;
        }
        MODULE_LOAD_CALLS.fetch_add(1, Ordering::Relaxed);
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *module = id as HipModule };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_module_unload(module: HipModule) -> HipError {
        if module.is_null() {
            return 1;
        }
        MODULE_UNLOAD_CALLS.fetch_add(1, Ordering::Relaxed);
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_module_get_function(
        function: *mut HipFunction,
        module: HipModule,
        name: *const c_char,
    ) -> HipError {
        if function.is_null() || module.is_null() || name.is_null() {
            return 1;
        }
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *function = id as HipFunction };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_module_launch_kernel(
        f: HipFunction,
        grid_dim_x: c_uint,
        grid_dim_y: c_uint,
        grid_dim_z: c_uint,
        block_dim_x: c_uint,
        block_dim_y: c_uint,
        block_dim_z: c_uint,
        _shared_mem_bytes: c_uint,
        _stream: HipStream,
        _kernel_params: *mut *mut c_void,
        _extra: *mut *mut c_void,
    ) -> HipError {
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
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hipblas_create(handle: *mut HipblasHandle) -> HipblasStatus {
        if handle.is_null() {
            return 1;
        }
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *handle = id as HipblasHandle };
        HIPBLAS_STATUS_SUCCESS
    }

    unsafe extern "C" fn mock_hipblas_destroy(handle: HipblasHandle) -> HipblasStatus {
        if handle.is_null() {
            return 1;
        }
        HIPBLAS_STATUS_SUCCESS
    }

    unsafe extern "C" fn mock_hipblas_set_stream(
        handle: HipblasHandle,
        stream: HipStream,
    ) -> HipblasStatus {
        if handle.is_null() || stream.is_null() {
            return 1;
        }
        HIPBLAS_STATUS_SUCCESS
    }

    unsafe extern "C" fn mock_hipblas_sgemm(
        handle: HipblasHandle,
        transa: HipblasOperation,
        transb: HipblasOperation,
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
    ) -> HipblasStatus {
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
            || (transa != HIPBLAS_OP_N && transa != HIPBLAS_OP_T && transa != HIPBLAS_OP_C)
            || (transb != HIPBLAS_OP_N && transb != HIPBLAS_OP_T && transb != HIPBLAS_OP_C)
        {
            return 4;
        }
        HIPBLAS_SGEMM_CALLS.fetch_add(1, Ordering::Relaxed);
        HIPBLAS_STATUS_SUCCESS
    }

    /// Returns a full host-RAM-backed [`HipRuntimeSymbols`] table for unit testing without AMD GPUs.
    pub fn mock_runtime_symbols() -> HipRuntimeSymbols {
        HipRuntimeSymbols {
            hip_init: mock_hip_init,
            hip_get_device_count: mock_hip_get_device_count,
            hip_set_device: mock_hip_set_device,
            hip_device_get_name: Some(mock_hip_device_get_name),
            hip_get_device_properties: Some(mock_hip_get_device_properties),
            hip_driver_get_version: Some(mock_hip_driver_get_version),
            hip_mem_get_info: Some(mock_hip_mem_get_info),
            hip_malloc: mock_hip_malloc,
            hip_free: mock_hip_free,
            hip_memcpy_htod_async: mock_hip_memcpy_htod_async,
            hip_memcpy_dtoh_async: mock_hip_memcpy_dtoh_async,
            hip_memcpy_dtod_async: mock_hip_memcpy_dtod_async,
            hip_memset_d8_async: mock_hip_memset_d8_async,
            hip_stream_create: mock_hip_stream_create,
            hip_stream_destroy: mock_hip_stream_destroy,
            hip_stream_synchronize: mock_hip_stream_synchronize,
            hip_module_load_data: mock_hip_module_load_data,
            hip_module_unload: mock_hip_module_unload,
            hip_module_get_function: mock_hip_module_get_function,
            hip_module_launch_kernel: mock_hip_module_launch_kernel,
        }
    }

    unsafe extern "C" fn mock_hip_stream_create_with_flags(
        stream: *mut HipStream,
        _flags: c_uint,
    ) -> HipError {
        if stream.is_null() {
            return 1;
        }
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *stream = id as HipStream };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_stream_create_with_priority(
        stream: *mut HipStream,
        _flags: c_uint,
        _priority: c_int,
    ) -> HipError {
        if stream.is_null() {
            return 1;
        }
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *stream = id as HipStream };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_stream_synchronize_any(_stream: HipStream) -> HipError {
        SYNC_CALLS.fetch_add(1, Ordering::Relaxed);
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_stream_query(_stream: HipStream) -> HipError {
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_stream_wait_event(
        _stream: HipStream,
        event: HipEvent,
        _flags: c_uint,
    ) -> HipError {
        if event.is_null() {
            return 1;
        }
        STREAM_WAIT_EVENT_CALLS.fetch_add(1, Ordering::Relaxed);
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_event_create_with_flags(
        event: *mut HipEvent,
        _flags: c_uint,
    ) -> HipError {
        if event.is_null() {
            return 1;
        }
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *event = id as HipEvent };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_event_destroy(event: HipEvent) -> HipError {
        if event.is_null() {
            return 1;
        }
        EVENT_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_event_record(event: HipEvent, _stream: HipStream) -> HipError {
        if event.is_null() {
            return 1;
        }
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_event_synchronize(event: HipEvent) -> HipError {
        if event.is_null() {
            return 1;
        }
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_event_query(event: HipEvent) -> HipError {
        if event.is_null() {
            return 1;
        }
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_event_elapsed_time(
        ms: *mut f32,
        start: HipEvent,
        stop: HipEvent,
    ) -> HipError {
        if ms.is_null() || start.is_null() || stop.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *ms = 1.25f32 };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_host_malloc(
        out_ptr: *mut *mut c_void,
        size: usize,
        _flags: c_uint,
    ) -> HipError {
        if out_ptr.is_null() || size == 0 {
            return 1;
        }
        let Ok(layout) = Layout::from_size_align(size, 64) else {
            return 2;
        };
        // SAFETY: `layout` has non-zero size (`size > 0`) and power-of-2 alignment `64`.
        let raw = unsafe { alloc(layout) };
        if raw.is_null() {
            return 2;
        }
        // SAFETY: `raw` is non-null with `size` writable bytes; poison to verify callers initialize it.
        unsafe {
            ptr::write_bytes(raw, HOST_PINNED_POISON_BYTE, size);
        }
        host_pinned_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(raw as usize, layout);
        // SAFETY: Checked non-null.
        unsafe { *out_ptr = raw.cast::<c_void>() };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_host_free(raw_ptr: *mut c_void) -> HipError {
        if raw_ptr.is_null() {
            return HIP_SUCCESS;
        }
        let removed = host_pinned_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(raw_ptr as usize));
        let Some(layout) = removed else {
            return 1;
        };
        // SAFETY: `raw_ptr` was allocated via `alloc(layout)` in `mock_hip_host_malloc` and removed once.
        unsafe { dealloc(raw_ptr.cast::<u8>(), layout) };
        HOST_FREE_CALLS.fetch_add(1, Ordering::Relaxed);
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_stream_begin_capture(
        _stream: HipStream,
        _mode: HipStreamCaptureMode,
    ) -> HipError {
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_stream_end_capture(
        _stream: HipStream,
        p_graph: *mut HipGraphRaw,
    ) -> HipError {
        if p_graph.is_null() {
            return 1;
        }
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *p_graph = id as HipGraphRaw };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_graph_instantiate(
        p_graph_exec: *mut HipGraphExecRaw,
        graph: HipGraphRaw,
        _p_error_node: *mut *mut c_void,
        _p_log_buffer: *mut c_char,
        _buffer_size: usize,
    ) -> HipError {
        if p_graph_exec.is_null() || graph.is_null() {
            return 1;
        }
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *p_graph_exec = id as HipGraphExecRaw };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_graph_launch(
        graph_exec: HipGraphExecRaw,
        _stream: HipStream,
    ) -> HipError {
        if graph_exec.is_null() {
            return 1;
        }
        GRAPH_LAUNCH_CALLS.fetch_add(1, Ordering::Relaxed);
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_graph_destroy(graph: HipGraphRaw) -> HipError {
        if graph.is_null() {
            return 1;
        }
        GRAPH_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_graph_exec_destroy(graph_exec: HipGraphExecRaw) -> HipError {
        if graph_exec.is_null() {
            return 1;
        }
        GRAPH_EXEC_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        HIP_SUCCESS
    }

    /// Returns a full host-RAM-backed [`HipAsyncSymbols`] table for unit testing without AMD GPUs.
    pub fn mock_async_symbols() -> HipAsyncSymbols {
        HipAsyncSymbols {
            hip_stream_create_with_flags: Some(mock_hip_stream_create_with_flags),
            hip_stream_create_with_priority: Some(mock_hip_stream_create_with_priority),
            hip_stream_destroy: Some(mock_hip_stream_destroy),
            hip_stream_synchronize: Some(mock_hip_stream_synchronize_any),
            hip_stream_query: Some(mock_hip_stream_query),
            hip_stream_wait_event: Some(mock_hip_stream_wait_event),
            hip_event_create_with_flags: Some(mock_hip_event_create_with_flags),
            hip_event_destroy: Some(mock_hip_event_destroy),
            hip_event_record: Some(mock_hip_event_record),
            hip_event_synchronize: Some(mock_hip_event_synchronize),
            hip_event_query: Some(mock_hip_event_query),
            hip_event_elapsed_time: Some(mock_hip_event_elapsed_time),
            hip_host_malloc: Some(mock_hip_host_malloc),
            hip_host_free: Some(mock_hip_host_free),
            hip_memcpy_htod_async: Some(mock_hip_memcpy_htod_async),
            hip_memcpy_dtoh_async: Some(mock_hip_memcpy_dtoh_async),
            hip_stream_begin_capture: Some(mock_hip_stream_begin_capture),
            hip_stream_end_capture: Some(mock_hip_stream_end_capture),
            hip_graph_instantiate: Some(mock_hip_graph_instantiate),
            hip_graph_launch: Some(mock_hip_graph_launch),
            hip_graph_destroy: Some(mock_hip_graph_destroy),
            hip_graph_exec_destroy: Some(mock_hip_graph_exec_destroy),
        }
    }

    /// Constructs a [`LoadedHipDriver`] backed by [`mock_runtime_symbols`].
    pub fn mock_driver() -> Arc<LoadedHipDriver> {
        Arc::new(LoadedHipDriver::from_symbols(mock_runtime_symbols()))
    }

    /// Constructs a [`LoadedHipDriver`] backed by both [`mock_runtime_symbols`] and [`mock_async_symbols`].
    pub fn mock_driver_with_async() -> Arc<LoadedHipDriver> {
        Arc::new(LoadedHipDriver::from_symbols_with_async(
            mock_runtime_symbols(),
            mock_async_symbols(),
        ))
    }

    /// Returns a mock [`HipblasSymbols`] table for unit testing without AMD GPUs.
    pub fn mock_hipblas_symbols() -> HipblasSymbols {
        HipblasSymbols {
            hipblas_create: mock_hipblas_create,
            hipblas_destroy: mock_hipblas_destroy,
            hipblas_set_stream: Some(mock_hipblas_set_stream),
            hipblas_sgemm: mock_hipblas_sgemm,
        }
    }

    /// Constructs a [`LoadedHipblas`] backed by [`mock_hipblas_symbols`].
    pub fn mock_hipblas() -> LoadedHipblas {
        LoadedHipblas::from_symbols(mock_hipblas_symbols())
    }
}

#[cfg(test)]
mod tests {
    use super::mock_vram::{is_live_ptr, mock_driver};
    use super::*;

    #[test]
    fn rocm_slab_pool_reuses_slabs_zeroes_memory_and_empties_cache() {
        let driver = mock_driver();
        let handle = RocmRuntimeHandle::new(0, driver, 0xF00Dusize as HipStream)
            .expect("create mock RocmRuntimeHandle");
        let pool = RocmSlabPool::new(handle);

        // 1) Initial alloc_zeroed clears uninitialized poison bytes (0xCD -> 0x00).
        let buf1 = pool.alloc_zeroed(300).expect("alloc_zeroed 300");
        let ptr1 = buf1.device_ptr();
        assert!(!ptr1.is_null());
        assert_eq!(buf1.len(), 300);
        assert_eq!(buf1.capacity(), 512);
        assert!(is_live_ptr(ptr1));
        assert!(buf1
            .read_to_host_bytes()
            .expect("d2h")
            .iter()
            .all(|&b| b == 0));

        // 2) Write non-zero pattern H2D -> verify D2H round-trip byte integrity.
        let pattern: Vec<u8> = (0..300).map(|i| ((i * 41 + 7) & 0xFF) as u8).collect();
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
            "slab pool must reuse freed HipDevicePtr"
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
            "reused slab must be freshly zeroed via hipMemsetD8Async"
        );

        // 5) reset_peak lowers peak to current active bytes.
        drop(buf2);
        assert_eq!(pool.stats().active_bytes, 0);
        assert_eq!(pool.stats().reserved_pooled_bytes, 512);
        pool.reset_peak();
        assert_eq!(pool.stats().peak_active_bytes, 0);

        // 6) empty_cache invokes hipFree on all pooled slabs and drops reserved bytes to 0.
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
    fn rocm_buffer_h2d_d2d_d2h_and_validation_checks() {
        let driver = mock_driver();
        let handle0 =
            RocmRuntimeHandle::new(0, Arc::clone(&driver), 0x1111usize as HipStream).expect("h0");
        let handle0_other =
            RocmRuntimeHandle::new(0, Arc::clone(&driver), 0x2222usize as HipStream)
                .expect("h0_other");
        let handle1 = RocmRuntimeHandle::new(1, driver, 0x3333usize as HipStream).expect("h1");
        let pool0 = RocmSlabPool::new(handle0);
        let pool0_other = RocmSlabPool::new(handle0_other);
        let pool1 = RocmSlabPool::new(handle1);

        let payload: Vec<u8> = (0..1024).map(|i| (i ^ 0xA5) as u8).collect();
        let src = pool0.alloc_from_bytes(&payload).expect("alloc_from_bytes");
        assert_eq!(src.ordinal(), 0);
        assert_eq!(src.read_to_host_bytes().expect("d2h src"), payload);

        let mut dst = pool0.alloc_zeroed(1024).expect("alloc_zeroed dst");
        assert_ne!(src.device_ptr(), dst.device_ptr());
        dst.copy_from_device(&src).expect("d2d copy");
        assert_eq!(dst.read_to_host_bytes().expect("d2h dst"), payload);

        let small = pool0.alloc_from_bytes(&[1, 2, 3, 4]).expect("small");
        assert!(small.write_from_host_bytes(&[9, 8]).is_err());

        let mut wrong_len = pool0.alloc_zeroed(8).expect("8B");
        assert!(matches!(
            wrong_len.copy_from_device(&small),
            Err(FireError::ShapeMismatch(_))
        ));

        let mut wrong_dev = pool1.alloc_zeroed(4).expect("dev1");
        assert!(matches!(
            wrong_dev.copy_from_device(&small),
            Err(FireError::DeviceMismatch(_))
        ));

        let mut same_ord_diff_pool = pool0_other.alloc_zeroed(4).expect("dev0 other pool");
        assert!(matches!(
            same_ord_diff_pool.copy_from_device(&small),
            Err(FireError::DeviceMismatch(_))
        ));

        // Zero-length allocations work cleanly without touching hipMalloc.
        let mut empty = pool0.alloc_zeroed(0).expect("zero-len");
        assert!(empty.is_empty());
        assert!(empty.device_ptr().is_null());
        assert_eq!(empty.device_addr(), 0);
        assert!(empty.read_to_host_bytes().expect("empty d2h").is_empty());
        empty.write_from_host_bytes(&[]).expect("empty h2d");
        let empty2 = pool0.alloc_from_bytes(&[]).expect("empty from_bytes");
        empty.copy_from_device(&empty2).expect("empty d2d");

        let src_ptr = src.device_ptr();
        let dst_ptr = dst.device_ptr();
        drop((
            src,
            dst,
            small,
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
    fn rocm_buffer_async_h2d_and_d2h_transfers() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static LOCAL_SYNCS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn track_sync(stream: HipStream) -> crate::rocm::driver::HipError {
            LOCAL_SYNCS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_vram::mock_runtime_symbols().hip_stream_synchronize)(stream) }
        }

        let mut syms = mock_vram::mock_runtime_symbols();
        syms.hip_stream_synchronize = track_sync;
        let driver = Arc::new(LoadedHipDriver::from_symbols_with_async(
            syms,
            mock_vram::mock_async_symbols(),
        ));
        let handle = RocmRuntimeHandle::new(0, driver, 0x7777usize as HipStream)
            .expect("create mock handle");
        let pool = RocmSlabPool::new(handle);

        let mut buf = pool.alloc_zeroed(64).expect("alloc 64B");
        let payload: Vec<u8> = (0..64).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
        let custom_stream = 0x8888usize as HipStream;

        let syncs_before = LOCAL_SYNCS.load(Ordering::Relaxed);
        // SAFETY: Mock HIP memcpy executes synchronously inline while `payload` and `buf` are live.
        unsafe {
            buf.write_from_host_async(&payload, custom_stream)
                .expect("async h2d");
        }
        let mut out = vec![0u8; 64];
        // SAFETY: Mock HIP memcpy executes synchronously inline while `out` and `buf` are live.
        unsafe {
            buf.read_to_host_async(&mut out, custom_stream)
                .expect("async d2h");
        }
        assert_eq!(out, payload);
        assert_eq!(
            LOCAL_SYNCS.load(Ordering::Relaxed),
            syncs_before,
            "async H2D/D2H must not invoke synchronous hipStreamSynchronize"
        );

        // Default (null) stream also transfers cleanly.
        let mut out_default = vec![0u8; 64];
        // SAFETY: Mock HIP memcpy executes synchronously inline on null default stream.
        unsafe {
            buf.read_to_host_async(&mut out_default, ptr::null_mut())
                .expect("async d2h on default stream");
        }
        assert_eq!(out_default, payload);

        // Length mismatches return ShapeMismatch.
        // SAFETY: Length mismatch errors out before issuing any DMA transfer.
        unsafe {
            assert!(matches!(
                buf.write_from_host_async(&[1, 2, 3], custom_stream),
                Err(FireError::ShapeMismatch(_))
            ));
        }
        let mut wrong_dst = vec![0u8; 16];
        // SAFETY: Length mismatch errors out before issuing any DMA transfer.
        unsafe {
            assert!(matches!(
                buf.read_to_host_async(&mut wrong_dst, custom_stream),
                Err(FireError::ShapeMismatch(_))
            ));
        }

        // Zero-length async H2D/D2H succeeds cleanly.
        let mut empty = pool.alloc_zeroed(0).expect("empty");
        // SAFETY: Zero-length transfer is a no-op.
        unsafe {
            empty
                .write_from_host_async(&[], custom_stream)
                .expect("empty async h2d");
            empty
                .read_to_host_async(&mut [], custom_stream)
                .expect("empty async d2h");
        }
    }
}
