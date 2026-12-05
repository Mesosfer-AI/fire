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

    /// Device-to-device copy between two OpenCL buffers without host round-trips.
    pub(crate) fn copy_buffer_range(
        &self,
        src: &IgpuBuffer,
        src_offset: usize,
        dst: &IgpuBuffer,
        dst_offset: usize,
        bytes: usize,
    ) -> FireResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        let src_mem = src
            .raw_mem()
            .ok_or_else(|| FireError::OutOfBounds("Source iGPU buffer is empty".into()))?;
        let dst_mem = dst
            .raw_mem()
            .ok_or_else(|| FireError::OutOfBounds("Destination iGPU buffer is empty".into()))?;
        let queue_guard = self.handle.queue.lock().unwrap_or_else(|e| e.into_inner());
        let queue = *queue_guard;
        // SAFETY: `src_mem` and `dst_mem` are valid OpenCL buffers belonging to `self.handle.context`
        // with caller-verified byte ranges; queue access is serialized by holding `queue_guard`.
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

    /// Releases all idle cached `cl_mem` slabs back to the OpenCL driver.
    pub(crate) fn empty_cache(&self) {
        let drained: BTreeMap<usize, Vec<ClMem>> = {
            let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        let mut released_bytes = 0usize;
        for (cap, handles) in drained {
            for mem in handles {
                released_bytes = released_bytes.saturating_add(cap);
                self.release_mem_raw(mem);
            }
        }
        self.tracker.record_pool_release(released_bytes);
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
            guard.get_mut(&bucket).and_then(Vec::pop)
        };
        if let Some(mem) = reused {
            self.tracker.record_pool_release(bucket);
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
        let current_pooled = self.tracker.snapshot().reserved_pooled_bytes;
        if cap > 0 && current_pooled.saturating_add(cap) <= MAX_IGPU_POOLED_BYTES {
            let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
            let bucket = guard.entry(cap).or_default();
            if bucket.len() < MAX_SLABS_PER_BUCKET {
                bucket.push(mem);
                drop(guard);
                self.tracker.record_free(logical_len, cap);
                return;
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
