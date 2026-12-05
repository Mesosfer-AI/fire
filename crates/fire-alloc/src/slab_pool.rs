//! Power-of-2 bucketed CPU slab pool with deterministic RAII buffer recycling.

use std::collections::BTreeMap;
use std::fmt;
use std::mem::{align_of, size_of};
use std::sync::{Arc, Mutex};

use fire_types::{FireError, FireResult};

use crate::aligned::{AlignedBuf, ALIGNMENT};
use crate::stats::{MemoryStatsSnapshot, MemoryTracker};

/// Maximum number of idle slabs retained per size bucket.
const MAX_SLABS_PER_BUCKET: usize = 64;

/// Upper bound on total idle pooled CPU bytes (256 MiB) to keep RAM usage predictable on small hosts.
const MAX_POOLED_BYTES: usize = 256 * 1024 * 1024;

/// Thread-safe power-of-2 bucketed slab pool for 64-byte aligned CPU buffers.
pub struct CpuSlabPool {
    buckets: Mutex<BTreeMap<usize, Vec<AlignedBuf>>>,
    tracker: MemoryTracker,
}

impl CpuSlabPool {
    /// Creates a new empty CPU slab pool wrapped in an `Arc`.
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            buckets: Mutex::new(BTreeMap::new()),
            tracker: MemoryTracker::new(),
        })
    }

    /// Allocates a zero-initialized pooled buffer of `bytes` logical bytes.
    pub fn alloc_zeroed(self: &Arc<Self>, bytes: usize) -> FireResult<PooledCpuBuffer> {
        let (mut buf, hit) = self.checkout_slab(bytes)?;
        if hit && bytes > 0 {
            buf.as_mut_slice()[..bytes].fill(0);
        }
        self.tracker.record_alloc(bytes, hit);
        Ok(PooledCpuBuffer {
            buf: Some(buf),
            len: bytes,
            pool: Arc::clone(self),
        })
    }

    /// Allocates a pooled buffer initialized with a copy of `data`.
    pub fn alloc_from_bytes(self: &Arc<Self>, data: &[u8]) -> FireResult<PooledCpuBuffer> {
        let bytes = data.len();
        let (mut buf, hit) = self.checkout_slab(bytes)?;
        if bytes > 0 {
            buf.as_mut_slice()[..bytes].copy_from_slice(data);
        }
        self.tracker.record_alloc(bytes, hit);
        Ok(PooledCpuBuffer {
            buf: Some(buf),
            len: bytes,
            pool: Arc::clone(self),
        })
    }

    /// Releases all idle cached slabs back to the operating system.
    pub fn empty_cache(&self) {
        let drained: BTreeMap<usize, Vec<AlignedBuf>> = {
            let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        let mut released_bytes = 0usize;
        for slabs in drained.values() {
            for slab in slabs {
                released_bytes = released_bytes.saturating_add(slab.capacity());
            }
        }
        self.tracker.record_pool_release(released_bytes);
        drop(drained);
    }

    /// Returns a point-in-time snapshot of CPU allocator memory statistics.
    pub fn stats(&self) -> MemoryStatsSnapshot {
        self.tracker.snapshot()
    }

    /// Resets the peak active byte counter to the current active byte level.
    pub fn reset_peak(&self) {
        self.tracker.reset_peak();
    }

    fn checkout_slab(&self, bytes: usize) -> FireResult<(AlignedBuf, bool)> {
        if bytes == 0 {
            return Ok((AlignedBuf::new_zeroed(0)?, false));
        }

        let bucket = bytes
            .max(ALIGNMENT)
            .checked_next_power_of_two()
            .ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "Allocation size {bytes} overflows power-of-2 bucket"
                ))
            })?;

        let reused = {
            let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
            guard.get_mut(&bucket).and_then(Vec::pop)
        };

        if let Some(buf) = reused {
            self.tracker.record_pool_release(buf.capacity());
            return Ok((buf, true));
        }

        let buf = AlignedBuf::new_zeroed(bucket)?;
        Ok((buf, false))
    }

    fn recycle_slab(&self, buf: AlignedBuf, logical_len: usize) {
        let cap = buf.capacity();
        if cap == 0 {
            self.tracker.record_free(logical_len, 0);
            return;
        }

        let current_pooled = self.tracker.snapshot().reserved_pooled_bytes;
        if current_pooled.saturating_add(cap) <= MAX_POOLED_BYTES {
            let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
            let entry = guard.entry(cap).or_default();
            if entry.len() < MAX_SLABS_PER_BUCKET {
                entry.push(buf);
                drop(guard);
                self.tracker.record_free(logical_len, cap);
                return;
            }
        }

        // Pool cap reached: drop allocation back to the OS immediately.
        drop(buf);
        self.tracker.record_free(logical_len, 0);
    }
}

impl fmt::Debug for CpuSlabPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuSlabPool")
            .field("stats", &self.stats())
            .finish()
    }
}

/// RAII handle to a 64-byte aligned CPU buffer checked out from a [`CpuSlabPool`].
///
/// Dropping this handle automatically returns the backing [`AlignedBuf`] to the pool.
pub struct PooledCpuBuffer {
    buf: Option<AlignedBuf>,
    len: usize,
    pool: Arc<CpuSlabPool>,
}

impl PooledCpuBuffer {
    /// Returns the logical byte length of this buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the logical byte length is zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns an immutable byte slice of length `self.len()`.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match &self.buf {
            Some(buf) => &buf.as_slice()[..self.len],
            None => &[],
        }
    }

    /// Returns a mutable byte slice of length `self.len()`.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let len = self.len;
        match &mut self.buf {
            Some(buf) => &mut buf.as_mut_slice()[..len],
            None => &mut [],
        }
    }

    /// Interprets the 64-byte aligned buffer as an immutable `&[f32]` slice.
    ///
    /// # Panics
    /// Panics if `self.len()` is not a multiple of `4`.
    #[inline]
    pub fn as_f32_slice(&self) -> &[f32] {
        assert!(
            self.len.is_multiple_of(size_of::<f32>()),
            "PooledCpuBuffer byte length {} is not a multiple of 4 for f32 slice",
            self.len
        );
        if self.len == 0 {
            return &[];
        }
        let bytes = self.as_slice();
        debug_assert_eq!(bytes.as_ptr() as usize % align_of::<f32>(), 0);
        // SAFETY: Backing AlignedBuf is 64-byte aligned (multiple of align_of::<f32>() == 4),
        // all bytes in 0..self.len are initialized, self.len is a multiple of 4, and every
        // 4-byte pattern is a valid f32 value.
        unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), self.len / size_of::<f32>())
        }
    }

    /// Interprets the 64-byte aligned buffer as a mutable `&mut [f32]` slice.
    ///
    /// # Panics
    /// Panics if `self.len()` is not a multiple of `4`.
    #[inline]
    pub fn as_f32_mut_slice(&mut self) -> &mut [f32] {
        assert!(
            self.len.is_multiple_of(size_of::<f32>()),
            "PooledCpuBuffer byte length {} is not a multiple of 4 for f32 mut slice",
            self.len
        );
        if self.len == 0 {
            return &mut [];
        }
        let len = self.len;
        let bytes = self.as_mut_slice();
        debug_assert_eq!(bytes.as_ptr() as usize % align_of::<f32>(), 0);
        // SAFETY: Backing AlignedBuf is 64-byte aligned (multiple of 4), exclusively borrowed via
        // &mut self, all bytes in 0..len are initialized, and len is a multiple of 4.
        unsafe {
            std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<f32>(), len / size_of::<f32>())
        }
    }

    /// Interprets the 64-byte aligned buffer as an immutable `&[i32]` slice.
    ///
    /// # Panics
    /// Panics if `self.len()` is not a multiple of `4`.
    #[inline]
    pub fn as_i32_slice(&self) -> &[i32] {
        assert!(
            self.len.is_multiple_of(size_of::<i32>()),
            "PooledCpuBuffer byte length {} is not a multiple of 4 for i32 slice",
            self.len
        );
        if self.len == 0 {
            return &[];
        }
        let bytes = self.as_slice();
        debug_assert_eq!(bytes.as_ptr() as usize % align_of::<i32>(), 0);
        // SAFETY: Backing AlignedBuf is 64-byte aligned (multiple of align_of::<i32>() == 4),
        // all bytes in 0..self.len are initialized, self.len is a multiple of 4, and every
        // 4-byte pattern is a valid i32 value.
        unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().cast::<i32>(), self.len / size_of::<i32>())
        }
    }

    /// Interprets the 64-byte aligned buffer as a mutable `&mut [i32]` slice.
    ///
    /// # Panics
    /// Panics if `self.len()` is not a multiple of `4`.
    #[inline]
    pub fn as_i32_mut_slice(&mut self) -> &mut [i32] {
        assert!(
            self.len.is_multiple_of(size_of::<i32>()),
            "PooledCpuBuffer byte length {} is not a multiple of 4 for i32 mut slice",
            self.len
        );
        if self.len == 0 {
            return &mut [];
        }
        let len = self.len;
        let bytes = self.as_mut_slice();
        debug_assert_eq!(bytes.as_ptr() as usize % align_of::<i32>(), 0);
        // SAFETY: Backing AlignedBuf is 64-byte aligned (multiple of 4), exclusively borrowed via
        // &mut self, all bytes in 0..len are initialized, and len is a multiple of 4.
        unsafe {
            std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<i32>(), len / size_of::<i32>())
        }
    }

    /// Interprets the buffer as an immutable `&[i8]` slice.
    #[inline]
    pub fn as_i8_slice(&self) -> &[i8] {
        if self.len == 0 {
            return &[];
        }
        let bytes = self.as_slice();
        // SAFETY: `i8` has alignment 1 and size 1, all bytes in 0..self.len are initialized,
        // and every byte pattern is a valid `i8`.
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<i8>(), self.len) }
    }

    /// Interprets the buffer as a mutable `&mut [i8]` slice.
    #[inline]
    pub fn as_i8_mut_slice(&mut self) -> &mut [i8] {
        if self.len == 0 {
            return &mut [];
        }
        let len = self.len;
        let bytes = self.as_mut_slice();
        // SAFETY: `i8` has alignment 1 and size 1, exclusively borrowed via &mut self,
        // and every byte pattern is a valid `i8`.
        unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<i8>(), len) }
    }
}

impl Drop for PooledCpuBuffer {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.pool.recycle_slab(buf, self.len);
        }
    }
}

impl fmt::Debug for PooledCpuBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PooledCpuBuffer")
            .field("len", &self.len)
            .field(
                "capacity",
                &self.buf.as_ref().map_or(0, AlignedBuf::capacity),
            )
            .finish()
    }
}
