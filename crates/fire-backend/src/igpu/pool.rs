//! OpenCL iGPU slab-pooled memory allocator with unified-memory (`CL_MEM_ALLOC_HOST_PTR`) support.

use std::collections::BTreeMap;
use std::fmt;
use std::ptr;
use std::sync::{Arc, Mutex};

use fire_alloc::{MemoryStatsSnapshot, MemoryTracker, ALIGNMENT};
use fire_types::{FireError, FireResult};

use crate::igpu::ffi::{
    cl_check, ClCommandQueue, ClContext, ClDeviceId, ClInt, ClMem, OpenClLib,
    CL_MEM_ALLOC_HOST_PTR, CL_MEM_READ_WRITE, CL_TRUE,
};

const MAX_SLABS_PER_BUCKET: usize = 64;
const MAX_IGPU_POOLED_BYTES: usize = 256 * 1024 * 1024;

/// Shared OpenCL device/context/queue owner ensuring OpenCL handles outlive all pooled buffers and caches.
pub(crate) struct OpenClHandle {
    pub(crate) lib: Arc<OpenClLib>,
    pub(crate) device: ClDeviceId,
    pub(crate) context: ClContext,
    pub(crate) queue: Mutex<ClCommandQueue>,
    pub(crate) device_name: String,
    pub(crate) driver_version: String,
    pub(crate) host_unified: bool,
    pub(crate) max_work_group_size: usize,
}

// SAFETY: OpenCL device and context handles are immutable and thread-safe; command queue access is
// strictly serialized through `self.queue: Mutex<ClCommandQueue>`.
unsafe impl Send for OpenClHandle {}
// SAFETY: All interior mutation of `queue` is protected by a Mutex; other fields are immutable.
unsafe impl Sync for OpenClHandle {}

impl Drop for OpenClHandle {
    fn drop(&mut self) {
        let queue = *self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if !queue.is_null() {
            // SAFETY: `queue` was created on `self.context` and is released once on handle teardown.
            unsafe {
                let _ = (self.lib.cl_finish)(queue);
                let _ = (self.lib.cl_release_command_queue)(queue);
            }
        }
        if !self.context.is_null() {
            // SAFETY: `self.context` was created via `clCreateContext` and is released once after queue release.
            unsafe {
                let _ = (self.lib.cl_release_context)(self.context);
            }
        }
    }
}

/// Power-of-2 bucketed slab pool for OpenCL `cl_mem` buffers with independent [`MemoryTracker`].
pub(crate) struct IgpuSlabPool {
    handle: Arc<OpenClHandle>,
    buckets: Mutex<BTreeMap<usize, Vec<ClMem>>>,
    tracker: MemoryTracker,
}

// SAFETY: ClMem handles stored in `buckets` are protected by a Mutex; `handle` is Send+Sync and
// `tracker` uses atomic operations.
unsafe impl Send for IgpuSlabPool {}
// SAFETY: Shared references synchronize bucket access via `Mutex` and queue ops via `handle.queue`.
unsafe impl Sync for IgpuSlabPool {}

impl IgpuSlabPool {
    pub(crate) fn new(handle: Arc<OpenClHandle>) -> Arc<Self> {
        Arc::new(Self {
            handle,
            buckets: Mutex::new(BTreeMap::new()),
            tracker: MemoryTracker::new(),
        })
    }

    /// Allocates an uninitialized pooled OpenCL buffer (for kernels that overwrite every byte).
    pub(crate) fn alloc_uninit(self: &Arc<Self>, bytes: usize) -> FireResult<IgpuBuffer> {
        if bytes == 0 {
            self.tracker.record_alloc(0, false);
            return Ok(IgpuBuffer {
                mem: None,
                len: 0,
                capacity: 0,
                pool: Arc::clone(self),
            });
        }
        let (mem, cap, hit) = self.checkout_mem(bytes)?;
        self.tracker.record_alloc(bytes, hit);
        Ok(IgpuBuffer {
            mem: Some(mem),
            len: bytes,
            capacity: cap,
            pool: Arc::clone(self),
        })
    }

    /// Allocates a zero-filled pooled OpenCL buffer of `bytes` logical bytes.
    pub(crate) fn alloc_zeroed(self: &Arc<Self>, bytes: usize) -> FireResult<IgpuBuffer> {
        if bytes == 0 {
            self.tracker.record_alloc(0, false);
            return Ok(IgpuBuffer {
                mem: None,
                len: 0,
                capacity: 0,
                pool: Arc::clone(self),
            });
        }
        let (mem, cap, hit) = self.checkout_mem(bytes)?;
        if let Err(err) = self.fill_zero_range(mem, bytes) {
            self.release_mem_raw(mem);
            return Err(err);
        }
        self.tracker.record_alloc(bytes, hit);
        Ok(IgpuBuffer {
            mem: Some(mem),
            len: bytes,
            capacity: cap,
            pool: Arc::clone(self),
        })
    }

    /// Allocates a pooled OpenCL buffer populated from host `data`.
    pub(crate) fn alloc_from_bytes(self: &Arc<Self>, data: &[u8]) -> FireResult<IgpuBuffer> {
        let bytes = data.len();
        if bytes == 0 {
            self.tracker.record_alloc(0, false);
            return Ok(IgpuBuffer {
                mem: None,
                len: 0,
                capacity: 0,
                pool: Arc::clone(self),
            });
        }
        let (mem, cap, hit) = self.checkout_mem(bytes)?;
        if let Err(err) = self.write_range(mem, data) {
            self.release_mem_raw(mem);
            return Err(err);
        }
        self.tracker.record_alloc(bytes, hit);
        Ok(IgpuBuffer {
            mem: Some(mem),
            len: bytes,
            capacity: cap,
            pool: Arc::clone(self),
        })
    }

    /// Copies all bytes directly between two equal-length OpenCL buffers on device.
    pub(crate) fn copy_buffer(
        self: &Arc<Self>,
        src: &IgpuBuffer,
        dst: &mut IgpuBuffer,
    ) -> FireResult<()> {
        if src.len != dst.len {
            return Err(FireError::ShapeMismatch(format!(
                "copy_buffer byte mismatch: src {} vs dst {}",
                src.len, dst.len
            )));
        }
        if src.len == 0 {
            return Ok(());
        }
        self.copy_buffer_range(src, 0, dst, 0, src.len)
    }

    /// Device-to-device copy between two OpenCL buffers without host round-trips.
    ///
    /// Automatically stages partial same-buffer overlapping copies through a pooled scratch buffer
    /// to avoid `CL_MEM_COPY_OVERLAP`.
    pub(crate) fn copy_buffer_range(
        self: &Arc<Self>,
        src: &IgpuBuffer,
        src_offset: usize,
        dst: &IgpuBuffer,
        dst_offset: usize,
        bytes: usize,
    ) -> FireResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        let src_end = src_offset
            .checked_add(bytes)
            .ok_or_else(|| FireError::OutOfBounds("Source copy range overflows usize".into()))?;
        let dst_end = dst_offset.checked_add(bytes).ok_or_else(|| {
            FireError::OutOfBounds("Destination copy range overflows usize".into())
        })?;
        if src_end > src.len || dst_end > dst.len {
            return Err(FireError::OutOfBounds(format!(
                "iGPU copy_buffer_range out of bounds: src {src_offset}..{src_end} (len {}), dst {dst_offset}..{dst_end} (len {})",
                src.len, dst.len
            )));
        }
        let src_mem = src
            .raw_mem()
            .ok_or_else(|| FireError::OutOfBounds("Source iGPU buffer is empty".into()))?;
        let dst_mem = dst
            .raw_mem()
            .ok_or_else(|| FireError::OutOfBounds("Destination iGPU buffer is empty".into()))?;
        if src_mem == dst_mem && src_offset == dst_offset {
            return Ok(());
        }
        if src_mem == dst_mem && src_offset < dst_end && dst_offset < src_end {
            let scratch = self.alloc_uninit(bytes)?;
            self.copy_buffer_range(src, src_offset, &scratch, 0, bytes)?;
            return self.copy_buffer_range(&scratch, 0, dst, dst_offset, bytes);
        }
        let queue_guard = self.handle.queue.lock().unwrap_or_else(|e| e.into_inner());
        let queue = *queue_guard;
        // SAFETY: `src_mem` and `dst_mem` are valid OpenCL buffers belonging to `self.handle.context`
        // with bounds-checked byte ranges; queue access is serialized by holding `queue_guard`.
        let status = unsafe {
            (self.handle.lib.cl_enqueue_copy_buffer)(
                queue,
                src_mem,
                dst_mem,
                src_offset,
                dst_offset,
                bytes,
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        cl_check(status, "clEnqueueCopyBuffer")?;
        // SAFETY: Valid OpenCL command queue still serialized by `queue_guard`.
        let fin = unsafe { (self.handle.lib.cl_finish)(queue) };
        drop(queue_guard);
        cl_check(fin, "clFinish(copy)")
    }

    /// Reads a single 4-byte little-endian `u32` scalar (such as an atomic status flag) from device.
    pub(crate) fn read_u32_scalar(&self, buf: &IgpuBuffer) -> FireResult<u32> {
        if buf.len < 4 {
            return Err(FireError::OutOfBounds(format!(
                "Cannot read u32 scalar from iGPU buffer of {} bytes",
                buf.len
            )));
        }
        let mem = buf
            .raw_mem()
            .ok_or_else(|| FireError::OutOfBounds("iGPU scalar buffer is empty".into()))?;
        let bytes = self.read_range(mem, 4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// Reads a single 4-byte little-endian `f32` scalar from device.
    pub(crate) fn read_f32_scalar(&self, buf: &IgpuBuffer) -> FireResult<f32> {
        Ok(f32::from_bits(self.read_u32_scalar(buf)?))
    }

    /// Releases all idle cached `cl_mem` slabs back to the OpenCL driver.
    pub(crate) fn empty_cache(&self) {
        let drained: BTreeMap<usize, Vec<ClMem>> = {
            let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
            let drained = std::mem::take(&mut *guard);
            let mut released_bytes = 0usize;
            for (cap, handles) in &drained {
                released_bytes = released_bytes.saturating_add(cap.saturating_mul(handles.len()));
            }
            if released_bytes > 0 {
                self.tracker.record_pool_release(released_bytes);
            }
            drained
        };
        for (_, handles) in drained {
            for mem in handles {
                self.release_mem_raw(mem);
            }
        }
    }

    pub(crate) fn stats(&self) -> MemoryStatsSnapshot {
        self.tracker.snapshot()
    }

    pub(crate) fn reset_peak(&self) {
        self.tracker.reset_peak();
    }

    fn checkout_mem(&self, bytes: usize) -> FireResult<(ClMem, usize, bool)> {
        let bucket = bytes
            .max(ALIGNMENT)
            .checked_next_power_of_two()
            .ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "iGPU allocation size {bytes} overflows power-of-2 bucket"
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
        if let Some(mem) = reused {
            return Ok((mem, bucket, true));
        }

        let flags = if self.handle.host_unified {
            CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR
        } else {
            CL_MEM_READ_WRITE
        };
        let mut err: ClInt = 0;
        // SAFETY: `self.handle.context` is a valid OpenCL context and `bucket > 0`.
        let mem = unsafe {
            (self.handle.lib.cl_create_buffer)(
                self.handle.context,
                flags,
                bucket,
                ptr::null_mut(),
                &mut err,
            )
        };
        cl_check(err, "clCreateBuffer")?;
        if mem.is_null() {
            return Err(FireError::BackendError(
                "clCreateBuffer returned null cl_mem handle".into(),
            ));
        }
        Ok((mem, bucket, false))
    }

    fn fill_zero_range(&self, mem: ClMem, bytes: usize) -> FireResult<()> {
        let queue_guard = self.handle.queue.lock().unwrap_or_else(|e| e.into_inner());
        let queue = *queue_guard;
        if let Some(fill_fn) = self.handle.lib.cl_enqueue_fill_buffer {
            let zero: u8 = 0;
            // SAFETY: `mem` has capacity >= `bytes`; `queue_guard` serializes queue access.
            let status = unsafe {
                fill_fn(
                    queue,
                    mem,
                    (&zero as *const u8).cast(),
                    1,
                    0,
                    bytes,
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                )
            };
            if status == 0 {
                // SAFETY: Valid OpenCL command queue still serialized by `queue_guard`.
                let fin = unsafe { (self.handle.lib.cl_finish)(queue) };
                drop(queue_guard);
                return cl_check(fin, "clFinish(fill)");
            }
        }
        let zeros = vec![0u8; bytes];
        // SAFETY: `zeros` has length `bytes <= capacity`, `queue_guard` serializes queue access,
        // and `blocking_write = CL_TRUE` completes before return.
        let status = unsafe {
            (self.handle.lib.cl_enqueue_write_buffer)(
                queue,
                mem,
                CL_TRUE,
                0,
                bytes,
                zeros.as_ptr().cast(),
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        drop(queue_guard);
        cl_check(status, "clEnqueueWriteBuffer(zero)")
    }

    fn write_range(&self, mem: ClMem, data: &[u8]) -> FireResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        let queue_guard = self.handle.queue.lock().unwrap_or_else(|e| e.into_inner());
        let queue = *queue_guard;
        // SAFETY: `mem` has capacity >= `data.len()`, `queue_guard` serializes queue access,
        // and blocking write completes before `data` reference ends.
        let status = unsafe {
            (self.handle.lib.cl_enqueue_write_buffer)(
                queue,
                mem,
                CL_TRUE,
                0,
                data.len(),
                data.as_ptr().cast(),
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        drop(queue_guard);
        cl_check(status, "clEnqueueWriteBuffer")
    }

    fn read_range(&self, mem: ClMem, bytes: usize) -> FireResult<Vec<u8>> {
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0u8; bytes];
        let queue_guard = self.handle.queue.lock().unwrap_or_else(|e| e.into_inner());
        let queue = *queue_guard;
        // SAFETY: `out` has length `bytes <= mem capacity`, `queue_guard` serializes queue access,
        // and blocking read completes before `out` is returned.
        let status = unsafe {
            (self.handle.lib.cl_enqueue_read_buffer)(
                queue,
                mem,
                CL_TRUE,
                0,
                bytes,
                out.as_mut_ptr().cast(),
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        drop(queue_guard);
        cl_check(status, "clEnqueueReadBuffer")?;
        Ok(out)
    }

    fn recycle_mem(&self, mem: ClMem, logical_len: usize, cap: usize) {
        if cap > 0 {
            let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
            let current_pooled = self.tracker.snapshot().reserved_pooled_bytes;
            if current_pooled.saturating_add(cap) <= MAX_IGPU_POOLED_BYTES {
                let bucket = guard.entry(cap).or_default();
                if bucket.len() < MAX_SLABS_PER_BUCKET {
                    bucket.push(mem);
                    self.tracker.record_free(logical_len, cap);
                    return;
                }
            }
        }
        self.release_mem_raw(mem);
        self.tracker.record_free(logical_len, 0);
    }

    fn release_mem_raw(&self, mem: ClMem) {
        if !mem.is_null() {
            // SAFETY: `mem` was allocated by `clCreateBuffer` and is no longer referenced elsewhere.
            unsafe {
                let _ = (self.handle.lib.cl_release_mem_object)(mem);
            }
        }
    }
}

impl Drop for IgpuSlabPool {
    fn drop(&mut self) {
        self.empty_cache();
    }
}

/// RAII handle to a slab-pooled OpenCL device buffer (`Device::Igpu`).
///
/// Dropping this handle returns the underlying `cl_mem` object to the iGPU slab pool.
pub struct IgpuBuffer {
    mem: Option<ClMem>,
    len: usize,
    capacity: usize,
    pool: Arc<IgpuSlabPool>,
}

// SAFETY: `cl_mem` handles are safe to move between threads; all host reads/writes serialize on the
// `IgpuSlabPool`'s Mutex-guarded OpenCL command queue.
unsafe impl Send for IgpuBuffer {}
// SAFETY: Shared read access serializes through the command queue mutex and never mutates `self`.
unsafe impl Sync for IgpuBuffer {}

impl IgpuBuffer {
    /// Returns the logical byte length of this OpenCL buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if this buffer has zero logical bytes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Copies all logical bytes from OpenCL memory to a newly allocated host `Vec<u8>`.
    pub fn read_to_host_bytes(&self) -> FireResult<Vec<u8>> {
        match self.mem {
            Some(mem) if self.len > 0 => self.pool.read_range(mem, self.len),
            _ => Ok(Vec::new()),
        }
    }

    /// Overwrites the logical bytes of this OpenCL buffer from host slice `data`.
    pub fn write_from_host_bytes(&self, data: &[u8]) -> FireResult<()> {
        if data.len() != self.len {
            return Err(FireError::ShapeMismatch(format!(
                "write_from_host_bytes length mismatch: buffer {} bytes vs input {} bytes",
                self.len,
                data.len()
            )));
        }
        match self.mem {
            Some(mem) if self.len > 0 => self.pool.write_range(mem, data),
            _ => Ok(()),
        }
    }

    /// Returns the raw OpenCL `cl_mem` handle address as a `usize`, or `0` when empty.
    #[inline]
    pub fn raw_handle(&self) -> usize {
        self.mem.map_or(0, |m| m as usize)
    }

    #[inline]
    pub(crate) fn raw_mem(&self) -> Option<ClMem> {
        self.mem
    }
}

impl Drop for IgpuBuffer {
    fn drop(&mut self) {
        if let Some(mem) = self.mem.take() {
            self.pool.recycle_mem(mem, self.len, self.capacity);
        } else {
            self.pool.tracker.record_free(self.len, 0);
        }
    }
}

impl fmt::Debug for IgpuBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IgpuBuffer")
            .field("len", &self.len)
            .field("capacity", &self.capacity)
            .finish()
    }
}
