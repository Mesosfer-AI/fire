//! Power-of-2 bucketed CPU slab pool with per-thread TLS fast-path caching and deterministic RAII
//! buffer recycling.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;
use std::mem::{align_of, size_of};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use fire_types::{FireError, FireResult};

use crate::aligned::{AlignedBuf, ALIGNMENT};
use crate::external::ExternalCpuBuffer;
use crate::stats::{MemoryStatsSnapshot, MemoryTracker};

/// Maximum number of idle slabs retained per size bucket in the global pool.
const MAX_SLABS_PER_BUCKET: usize = 64;

/// Upper bound on total idle pooled CPU bytes (256 MiB) to keep RAM usage predictable on small hosts.
const MAX_POOLED_BYTES: usize = 256 * 1024 * 1024;

/// Maximum slab byte capacity (1 MiB) eligible for the per-thread TLS fast-path cache.
const TLS_MAX_SLAB_BYTES: usize = 1024 * 1024;

/// Maximum number of idle slabs retained per size class in each thread's TLS cache.
const TLS_MAX_SLABS_PER_CLASS: usize = 4;

/// Power-of-2 shift for the smallest non-zero slab bucket (`ALIGNMENT == 64 == 2^6`).
const MIN_BUCKET_SHIFT: u32 = ALIGNMENT.trailing_zeros();

/// Power-of-2 shift for the largest TLS-eligible slab bucket (`1 MiB == 2^20`).
const TLS_MAX_BUCKET_SHIFT: u32 = TLS_MAX_SLAB_BYTES.trailing_zeros();

/// Number of power-of-2 size classes in `[ALIGNMENT ..= TLS_MAX_SLAB_BYTES]` (15 classes).
const TLS_NUM_CLASSES: usize = (TLS_MAX_BUCKET_SHIFT - MIN_BUCKET_SHIFT + 1) as usize;

/// Monotonic generator assigning a unique `pool_id` to each [`CpuSlabPool`] instance.
static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn tls_class_index(bucket: usize) -> Option<usize> {
    if !(ALIGNMENT..=TLS_MAX_SLAB_BYTES).contains(&bucket) || !bucket.is_power_of_two() {
        return None;
    }
    Some((bucket.trailing_zeros() - MIN_BUCKET_SHIFT) as usize)
}

/// Per-pool slab buckets stored in a thread's local fast-path cache.
struct TlsPoolEntry {
    tracker: Weak<MemoryTracker>,
    buckets: [Vec<AlignedBuf>; TLS_NUM_CLASSES],
}

impl TlsPoolEntry {
    fn new(tracker: &Arc<MemoryTracker>) -> Self {
        Self {
            tracker: Arc::downgrade(tracker),
            buckets: std::array::from_fn(|_| Vec::new()),
        }
    }

    /// Drops all cached slabs in this entry and returns the total released capacity in bytes.
    fn clear_and_count(&mut self) -> usize {
        let mut released = 0usize;
        for slabs in &mut self.buckets {
            for slab in slabs.drain(..) {
                released = released.saturating_add(slab.capacity());
            }
        }
        released
    }
}

impl Drop for TlsPoolEntry {
    fn drop(&mut self) {
        let released = self.clear_and_count();
        if released == 0 {
            return;
        }
        // When a thread exits, release its TLS-cached bytes from the pool's telemetry atomically
        // so `reserved_pooled_bytes` never drifts after worker threads terminate.
        if let Some(tracker) = self.tracker.upgrade() {
            tracker.record_pool_release(released);
        }
    }
}

/// Per-thread map of `pool_id -> TlsPoolEntry` isolating independent [`CpuSlabPool`] instances.
struct TlsCache {
    pools: BTreeMap<u64, TlsPoolEntry>,
}

impl TlsCache {
    const fn new() -> Self {
        Self {
            pools: BTreeMap::new(),
        }
    }

    fn pop(&mut self, pool_id: u64, class_idx: usize) -> Option<AlignedBuf> {
        self.pools
            .get_mut(&pool_id)
            .and_then(|entry| entry.buckets[class_idx].pop())
    }

    /// Stores `buf` in this thread's TLS cache for `(pool_id, class_idx)` if below the per-class
    /// bound. Returns `(overflow, pruned_dead_entries)` so callers can drop pruned entries outside
    /// the `RefCell` borrow and route overflow slabs to the global pool.
    fn push(
        &mut self,
        pool_id: u64,
        tracker: &Arc<MemoryTracker>,
        class_idx: usize,
        buf: AlignedBuf,
    ) -> (Option<AlignedBuf>, Vec<TlsPoolEntry>) {
        if let Some(entry) = self.pools.get_mut(&pool_id) {
            let class_slabs = &mut entry.buckets[class_idx];
            if class_slabs.len() < TLS_MAX_SLABS_PER_CLASS {
                class_slabs.push(buf);
                return (None, Vec::new());
            }
            return (Some(buf), Vec::new());
        }

        // Cold path: first slab cached for `pool_id` on this thread; prune entries from dead pools.
        let mut pruned = Vec::new();
        let dead_ids: Vec<u64> = self
            .pools
            .iter()
            .filter_map(|(&id, entry)| (entry.tracker.strong_count() == 0).then_some(id))
            .collect();
        for id in dead_ids {
            if let Some(entry) = self.pools.remove(&id) {
                pruned.push(entry);
            }
        }

        let mut entry = TlsPoolEntry::new(tracker);
        entry.buckets[class_idx].push(buf);
        self.pools.insert(pool_id, entry);
        (None, pruned)
    }

    fn remove(&mut self, pool_id: u64) -> Option<TlsPoolEntry> {
        self.pools.remove(&pool_id)
    }
}

thread_local! {
    static TLS_CACHE: RefCell<TlsCache> = const { RefCell::new(TlsCache::new()) };
}

/// Thread-safe power-of-2 bucketed slab pool for 64-byte aligned CPU buffers with a lock-free
/// per-thread TLS fast-path cache.
pub struct CpuSlabPool {
    pool_id: u64,
    buckets: Mutex<BTreeMap<usize, Vec<AlignedBuf>>>,
    tracker: Arc<MemoryTracker>,
}

impl CpuSlabPool {
    /// Creates a new empty CPU slab pool wrapped in an `Arc`.
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            pool_id: NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed),
            buckets: Mutex::new(BTreeMap::new()),
            tracker: Arc::new(MemoryTracker::new()),
        })
    }

    /// Returns the unique pool identifier used to isolate per-thread TLS slab caches.
    #[inline]
    pub fn pool_id(&self) -> u64 {
        self.pool_id
    }

    /// Allocates a zero-initialized pooled buffer of `bytes` logical bytes.
    pub fn alloc_zeroed(self: &Arc<Self>, bytes: usize) -> FireResult<PooledCpuBuffer> {
        let (mut buf, hit) = self.checkout_slab(bytes)?;
        if hit && bytes > 0 {
            buf.as_mut_slice()[..bytes].fill(0);
        }
        self.tracker.record_alloc(bytes, hit);
        Ok(PooledCpuBuffer {
            backing: CpuBufferBacking::Owned {
                buf: Some(buf),
                pool: Arc::clone(self),
            },
            len: bytes,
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
            backing: CpuBufferBacking::Owned {
                buf: Some(buf),
                pool: Arc::clone(self),
            },
            len: bytes,
        })
    }

    /// Allocates a page-aligned (`4096`-byte) pinned host buffer zero-initialized to `byte_len`
    /// bytes.
    ///
    /// Pinned buffers bypass the 64-byte TLS/global slab freelist on drop and deallocate directly
    /// with their exact page-aligned [`std::alloc::Layout`], while accurately updating
    /// [`MemoryTracker`] active and peak byte counters.
    pub fn alloc_pinned_zeroed(&self, byte_len: usize) -> FireResult<PooledCpuBuffer> {
        let buf = AlignedBuf::alloc_page_aligned_zeroed(byte_len)?;
        self.tracker.record_alloc(byte_len, false);
        Ok(PooledCpuBuffer {
            backing: CpuBufferBacking::PinnedOwned {
                buf,
                tracker: Arc::clone(&self.tracker),
            },
            len: byte_len,
        })
    }

    /// Allocates a page-aligned (`4096`-byte) pinned host buffer initialized with a copy of `bytes`.
    pub fn alloc_pinned_from_bytes(&self, bytes: &[u8]) -> FireResult<PooledCpuBuffer> {
        let byte_len = bytes.len();
        let mut buf = AlignedBuf::alloc_page_aligned_zeroed(byte_len)?;
        if byte_len > 0 {
            buf.as_mut_slice()[..byte_len].copy_from_slice(bytes);
        }
        self.tracker.record_alloc(byte_len, false);
        Ok(PooledCpuBuffer {
            backing: CpuBufferBacking::PinnedOwned {
                buf,
                tracker: Arc::clone(&self.tracker),
            },
            len: byte_len,
        })
    }

    /// Releases all idle cached slabs in the calling thread's TLS cache (for this pool) and in
    /// the global pool back to the operating system.
    pub fn empty_cache(&self) {
        let mut tls_entry = TLS_CACHE
            .try_with(|cell| cell.borrow_mut().remove(self.pool_id))
            .ok()
            .flatten();
        let tls_released = tls_entry.as_mut().map_or(0, TlsPoolEntry::clear_and_count);
        drop(tls_entry);
        if tls_released > 0 {
            self.tracker.record_pool_release(tls_released);
        }

        let drained: BTreeMap<usize, Vec<AlignedBuf>> = {
            let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
            let drained = std::mem::take(&mut *guard);
            let mut global_released = 0usize;
            for slabs in drained.values() {
                for slab in slabs {
                    global_released = global_released.saturating_add(slab.capacity());
                }
            }
            if global_released > 0 {
                self.tracker.record_pool_release(global_released);
            }
            drained
        };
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

        if let Some(class_idx) = tls_class_index(bucket) {
            let tls_hit = TLS_CACHE
                .try_with(|cell| cell.borrow_mut().pop(self.pool_id, class_idx))
                .ok()
                .flatten();
            if let Some(buf) = tls_hit {
                debug_assert_eq!(buf.capacity(), bucket);
                self.tracker.record_pool_release(buf.capacity());
                return Ok((buf, true));
            }
        }

        let reused = {
            let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
            let buf = guard.get_mut(&bucket).and_then(Vec::pop);
            if let Some(ref slab) = buf {
                self.tracker.record_pool_release(slab.capacity());
            }
            buf
        };

        if let Some(buf) = reused {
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
            let mut maybe_buf = Some(buf);

            if let Some(class_idx) = tls_class_index(cap) {
                let mut pruned = Vec::new();
                let cached_in_tls = TLS_CACHE
                    .try_with(|cell| {
                        let mut cache = cell.borrow_mut();
                        if let Some(slab) = maybe_buf.take() {
                            let (overflow, dead) =
                                cache.push(self.pool_id, &self.tracker, class_idx, slab);
                            pruned = dead;
                            maybe_buf = overflow;
                            maybe_buf.is_none()
                        } else {
                            false
                        }
                    })
                    .unwrap_or(false);
                drop(pruned);
                if cached_in_tls {
                    self.tracker.record_free(logical_len, cap);
                    return;
                }
            }

            if let Some(slab) = maybe_buf.take() {
                let mut guard = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
                let entry = guard.entry(cap).or_default();
                if entry.len() < MAX_SLABS_PER_BUCKET {
                    entry.push(slab);
                    self.tracker.record_free(logical_len, cap);
                    return;
                }
                drop(guard);
                // Global bucket cap reached: release slab back to the OS outside the mutex.
                drop(slab);
            }
        } else {
            // Pool cap reached: drop allocation back to the OS immediately.
            drop(buf);
        }

        self.tracker.record_free(logical_len, 0);
    }
}

impl Drop for CpuSlabPool {
    fn drop(&mut self) {
        let tls_entry = TLS_CACHE
            .try_with(|cell| cell.borrow_mut().remove(self.pool_id))
            .ok()
            .flatten();
        drop(tls_entry);
    }
}

impl fmt::Debug for CpuSlabPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuSlabPool")
            .field("pool_id", &self.pool_id)
            .field("stats", &self.stats())
            .finish()
    }
}

/// Backing storage variant inside [`PooledCpuBuffer`].
enum CpuBufferBacking {
    Owned {
        buf: Option<AlignedBuf>,
        pool: Arc<CpuSlabPool>,
    },
    PinnedOwned {
        buf: AlignedBuf,
        tracker: Arc<MemoryTracker>,
    },
    External(ExternalCpuBuffer),
}

/// RAII handle to a CPU byte buffer either checked out from a [`CpuSlabPool`], allocated as
/// page-aligned pinned host memory, or backed by a zero-copy [`ExternalCpuBuffer`] (e.g. DLPack /
/// NumPy / driver-pinned host memory).
///
/// Dropping a pool-owned handle automatically returns its [`AlignedBuf`] to the thread-local
/// cache (overflowing to the global pool when full). Dropping a pinned owned handle updates
/// allocator telemetry and deallocates its page-aligned buffer directly without entering the
/// 64-byte slab freelist. Dropping an externally owned handle invokes its custom deleter directly
/// without touching any slab freelist or allocator telemetry.
pub struct PooledCpuBuffer {
    backing: CpuBufferBacking,
    len: usize,
}

impl PooledCpuBuffer {
    /// Wraps an externally owned CPU buffer with zero copy and no slab-pool registration,
    /// preserving its [`ExternalCpuBuffer::is_pinned`] flag.
    #[inline]
    pub fn from_external(ext: ExternalCpuBuffer) -> Self {
        let len = ext.len();
        Self {
            backing: CpuBufferBacking::External(ext),
            len,
        }
    }

    /// Returns `true` if this buffer is backed by an externally owned allocation.
    #[inline]
    pub fn is_external(&self) -> bool {
        matches!(self.backing, CpuBufferBacking::External(_))
    }

    /// Returns `true` if this buffer resides in pinned (page-aligned or driver-pinned) host memory.
    #[inline]
    pub fn is_pinned(&self) -> bool {
        match &self.backing {
            CpuBufferBacking::Owned { .. } => false,
            CpuBufferBacking::PinnedOwned { .. } => true,
            CpuBufferBacking::External(ext) => ext.is_pinned(),
        }
    }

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

    /// Returns a raw immutable pointer to the start of the backing byte buffer.
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        match &self.backing {
            CpuBufferBacking::Owned { buf: Some(buf), .. }
            | CpuBufferBacking::PinnedOwned { buf, .. } => buf.as_slice().as_ptr(),
            CpuBufferBacking::Owned { buf: None, .. } => {
                std::ptr::NonNull::<u8>::dangling().as_ptr()
            }
            CpuBufferBacking::External(ext) => ext.as_ptr(),
        }
    }

    /// Returns a raw mutable pointer to the start of the backing byte buffer.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        match &mut self.backing {
            CpuBufferBacking::Owned { buf: Some(buf), .. }
            | CpuBufferBacking::PinnedOwned { buf, .. } => buf.as_mut_slice().as_mut_ptr(),
            CpuBufferBacking::Owned { buf: None, .. } => {
                std::ptr::NonNull::<u8>::dangling().as_ptr()
            }
            CpuBufferBacking::External(ext) => ext.as_mut_ptr(),
        }
    }

    /// Returns an immutable byte slice of length `self.len()`.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match &self.backing {
            CpuBufferBacking::Owned { buf: Some(buf), .. }
            | CpuBufferBacking::PinnedOwned { buf, .. } => &buf.as_slice()[..self.len],
            CpuBufferBacking::Owned { buf: None, .. } => &[],
            CpuBufferBacking::External(ext) => &ext.as_slice()[..self.len],
        }
    }

    /// Returns a mutable byte slice of length `self.len()`.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let len = self.len;
        match &mut self.backing {
            CpuBufferBacking::Owned { buf: Some(buf), .. }
            | CpuBufferBacking::PinnedOwned { buf, .. } => &mut buf.as_mut_slice()[..len],
            CpuBufferBacking::Owned { buf: None, .. } => &mut [],
            CpuBufferBacking::External(ext) => &mut ext.as_mut_slice()[..len],
        }
    }

    /// Interprets the buffer as an immutable `&[f32]` slice.
    ///
    /// # Panics
    /// Panics if `self.len()` is not a multiple of `4` or the base pointer is not 4-byte aligned.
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
        assert!(
            (bytes.as_ptr() as usize).is_multiple_of(align_of::<f32>()),
            "PooledCpuBuffer base pointer {:p} is not 4-byte aligned for f32 slice",
            bytes.as_ptr()
        );
        // SAFETY: Alignment to align_of::<f32>() == 4 and length divisibility by 4 are asserted
        // above, all bytes in 0..self.len are initialized, and every 4-byte pattern is a valid f32.
        unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), self.len / size_of::<f32>())
        }
    }

    /// Interprets the buffer as a mutable `&mut [f32]` slice.
    ///
    /// # Panics
    /// Panics if `self.len()` is not a multiple of `4` or the base pointer is not 4-byte aligned.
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
        assert!(
            (bytes.as_ptr() as usize).is_multiple_of(align_of::<f32>()),
            "PooledCpuBuffer base pointer {:p} is not 4-byte aligned for f32 mut slice",
            bytes.as_ptr()
        );
        // SAFETY: Alignment to 4 and length divisibility by 4 are asserted above, exclusively
        // borrowed via &mut self, and all bytes in 0..len are initialized.
        unsafe {
            std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<f32>(), len / size_of::<f32>())
        }
    }

    /// Interprets the buffer as an immutable `&[i32]` slice.
    ///
    /// # Panics
    /// Panics if `self.len()` is not a multiple of `4` or the base pointer is not 4-byte aligned.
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
        assert!(
            (bytes.as_ptr() as usize).is_multiple_of(align_of::<i32>()),
            "PooledCpuBuffer base pointer {:p} is not 4-byte aligned for i32 slice",
            bytes.as_ptr()
        );
        // SAFETY: Alignment to align_of::<i32>() == 4 and length divisibility by 4 are asserted
        // above, all bytes in 0..self.len are initialized, and every 4-byte pattern is a valid i32.
        unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().cast::<i32>(), self.len / size_of::<i32>())
        }
    }

    /// Interprets the buffer as a mutable `&mut [i32]` slice.
    ///
    /// # Panics
    /// Panics if `self.len()` is not a multiple of `4` or the base pointer is not 4-byte aligned.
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
        assert!(
            (bytes.as_ptr() as usize).is_multiple_of(align_of::<i32>()),
            "PooledCpuBuffer base pointer {:p} is not 4-byte aligned for i32 mut slice",
            bytes.as_ptr()
        );
        // SAFETY: Alignment to 4 and length divisibility by 4 are asserted above, exclusively
        // borrowed via &mut self, and all bytes in 0..len are initialized.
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
        match &mut self.backing {
            CpuBufferBacking::Owned { buf, pool } => {
                if let Some(buf) = buf.take() {
                    pool.recycle_slab(buf, self.len);
                }
            }
            CpuBufferBacking::PinnedOwned { tracker, .. } => {
                // Pinned buffers do not enter the 64-byte slab freelist; `AlignedBuf::drop`
                // frees the page-aligned allocation using its stored `PINNED_ALIGNMENT` layout.
                tracker.record_free(self.len, 0);
            }
            CpuBufferBacking::External(_) => {
                // `CpuBufferBacking::External(ext)` is dropped automatically when `self.backing`
                // drops, invoking its external deleter without touching any slab pool or telemetry.
            }
        }
    }
}

impl fmt::Debug for PooledCpuBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.backing {
            CpuBufferBacking::Owned { buf, .. } => f
                .debug_struct("PooledCpuBuffer")
                .field("len", &self.len)
                .field("capacity", &buf.as_ref().map_or(0, AlignedBuf::capacity))
                .field("external", &false)
                .field("pinned", &false)
                .finish(),
            CpuBufferBacking::PinnedOwned { buf, .. } => f
                .debug_struct("PooledCpuBuffer")
                .field("len", &self.len)
                .field("capacity", &buf.capacity())
                .field("external", &false)
                .field("pinned", &true)
                .finish(),
            CpuBufferBacking::External(ext) => f
                .debug_struct("PooledCpuBuffer")
                .field("len", &self.len)
                .field("ptr", &ext.as_ptr())
                .field("external", &true)
                .field("pinned", &ext.is_pinned())
                .finish(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tls_class_index_bounds() {
        assert_eq!(tls_class_index(0), None);
        assert_eq!(tls_class_index(32), None);
        assert_eq!(tls_class_index(ALIGNMENT), Some(0));
        assert_eq!(tls_class_index(128), Some(1));
        assert_eq!(tls_class_index(100), None);
        assert_eq!(
            tls_class_index(TLS_MAX_SLAB_BYTES),
            Some(TLS_NUM_CLASSES - 1)
        );
        assert_eq!(tls_class_index(TLS_MAX_SLAB_BYTES * 2), None);
    }

    #[test]
    fn tls_cache_hit_and_zeroing() {
        let pool = CpuSlabPool::new();
        {
            let mut buf = pool.alloc_zeroed(200).expect("initial alloc");
            assert_eq!(pool.stats().active_bytes, 200);
            assert_eq!(pool.stats().reserved_pooled_bytes, 0);
            assert_eq!(pool.stats().pool_hits, 0);
            buf.as_mut_slice().fill(0xAB);
        }

        // 200 rounds up to a 256-byte bucket cached in this thread's TLS.
        let after_drop = pool.stats();
        assert_eq!(after_drop.active_bytes, 0);
        assert_eq!(after_drop.reserved_pooled_bytes, 256);

        let reused = pool.alloc_zeroed(200).expect("reused alloc");
        assert_eq!(pool.stats().pool_hits, 1);
        assert_eq!(pool.stats().active_bytes, 200);
        assert_eq!(pool.stats().reserved_pooled_bytes, 0);
        assert!(reused.as_slice().iter().all(|&b| b == 0));

        drop(reused);
        assert_eq!(pool.stats().reserved_pooled_bytes, 256);
        pool.empty_cache();
        assert_eq!(pool.stats().active_bytes, 0);
        assert_eq!(pool.stats().reserved_pooled_bytes, 0);
    }

    #[test]
    fn tls_overflow_to_global_and_large_slabs() {
        let pool = CpuSlabPool::new();

        // Allocate more slabs than TLS_MAX_SLABS_PER_CLASS (4) in the 1024-byte class.
        let total_slabs = TLS_MAX_SLABS_PER_CLASS + 2;
        let mut held = Vec::with_capacity(total_slabs);
        for _ in 0..total_slabs {
            held.push(pool.alloc_zeroed(1024).expect("alloc 1024"));
        }
        assert_eq!(pool.stats().active_bytes, total_slabs * 1024);
        assert_eq!(pool.stats().reserved_pooled_bytes, 0);

        // Dropping all 6 fills the 4-slot TLS cache and overflows 2 slabs into the global pool.
        drop(held);
        assert_eq!(pool.stats().active_bytes, 0);
        assert_eq!(pool.stats().reserved_pooled_bytes, total_slabs * 1024);

        // A worker thread starts with an empty TLS cache and hits the 2 global overflow slabs.
        let pool_bg = Arc::clone(&pool);
        let handle = std::thread::spawn(move || {
            let b1 = pool_bg.alloc_zeroed(1024).expect("bg alloc 1");
            let b2 = pool_bg.alloc_zeroed(1024).expect("bg alloc 2");
            assert_eq!(b1.len(), 1024);
            assert_eq!(b2.len(), 1024);
        });
        handle.join().expect("join worker thread");

        assert_eq!(pool.stats().pool_hits, 2);
        // 4 slabs remain in the calling thread's TLS; the 2 worker TLS slabs were released on exit.
        assert_eq!(
            pool.stats().reserved_pooled_bytes,
            TLS_MAX_SLABS_PER_CLASS * 1024
        );

        // Slabs > TLS_MAX_SLAB_BYTES (2 MiB) bypass TLS and go directly to the global pool.
        let big_size = TLS_MAX_SLAB_BYTES * 2;
        let big = pool.alloc_zeroed(big_size).expect("alloc 2 MiB");
        drop(big);

        let hits_before = pool.stats().pool_hits;
        let pool_bg2 = Arc::clone(&pool);
        let handle2 = std::thread::spawn(move || {
            let big2 = pool_bg2.alloc_zeroed(big_size).expect("bg alloc 2 MiB");
            assert_eq!(big2.len(), big_size);
        });
        handle2.join().expect("join large-slab worker");
        assert_eq!(pool.stats().pool_hits, hits_before + 1);

        pool.empty_cache();
        assert_eq!(pool.stats().active_bytes, 0);
        assert_eq!(pool.stats().reserved_pooled_bytes, 0);
    }

    #[test]
    fn multithreaded_tls_cache_hits_and_thread_exit_cleanup() {
        let pool = CpuSlabPool::new();
        let num_threads = 4usize;
        let iters = 32usize;

        let mut handles = Vec::with_capacity(num_threads);
        for tid in 0..num_threads {
            let p = Arc::clone(&pool);
            handles.push(std::thread::spawn(move || {
                let small_seed = vec![(tid as u8).wrapping_add(1); 512];
                let med_seed = vec![(tid as u8).wrapping_add(0x40); 4096];
                for _ in 0..iters {
                    let s = p.alloc_from_bytes(&small_seed).expect("small alloc");
                    assert_eq!(s.as_slice(), small_seed.as_slice());
                    drop(s);

                    let m = p.alloc_from_bytes(&med_seed).expect("med alloc");
                    assert_eq!(m.as_slice(), med_seed.as_slice());
                    drop(m);
                }
            }));
        }

        for h in handles {
            h.join().expect("worker panicked");
        }

        let stats = pool.stats();
        assert_eq!(stats.active_bytes, 0);
        assert_eq!(stats.alloc_calls, (num_threads * iters * 2) as u64);
        // Each thread misses once per size class on iteration 0 and hits TLS on all remaining iters.
        assert_eq!(stats.pool_hits, (num_threads * (iters - 1) * 2) as u64);
        // Thread-exit destructors must release every worker thread's TLS slabs accurately.
        assert_eq!(stats.reserved_pooled_bytes, 0);

        // Calling empty_cache again must never underflow.
        pool.empty_cache();
        assert_eq!(pool.stats().active_bytes, 0);
        assert_eq!(pool.stats().reserved_pooled_bytes, 0);
    }

    #[test]
    fn pool_id_isolation_prevents_cross_contamination() {
        let pool_a = CpuSlabPool::new();
        let pool_b = CpuSlabPool::new();
        assert_ne!(pool_a.pool_id(), pool_b.pool_id());

        // Populate pool_a's TLS cache on this thread.
        let buf_a = pool_a.alloc_from_bytes(&[0x5Au8; 512]).expect("alloc a");
        drop(buf_a);
        assert_eq!(pool_a.stats().reserved_pooled_bytes, 512);
        assert_eq!(pool_b.stats().reserved_pooled_bytes, 0);

        // Allocating the same size from pool_b on the same thread must miss pool_a's TLS entry.
        let buf_b = pool_b.alloc_zeroed(512).expect("alloc b");
        assert_eq!(pool_b.stats().pool_hits, 0);
        assert_eq!(pool_a.stats().reserved_pooled_bytes, 512);
        assert!(buf_b.as_slice().iter().all(|&x| x == 0));

        // Cache buf_b in pool_b's TLS entry, then empty only pool_a.
        drop(buf_b);
        assert_eq!(pool_b.stats().reserved_pooled_bytes, 512);

        pool_a.empty_cache();
        assert_eq!(pool_a.stats().reserved_pooled_bytes, 0);
        assert_eq!(pool_b.stats().reserved_pooled_bytes, 512);

        // pool_b's TLS slab must still be intact and produce a cache hit.
        let buf_b2 = pool_b.alloc_zeroed(512).expect("alloc b2");
        assert_eq!(pool_b.stats().pool_hits, 1);
        assert_eq!(pool_b.stats().reserved_pooled_bytes, 0);
        drop(buf_b2);

        pool_b.empty_cache();
        assert_eq!(pool_a.stats().active_bytes, 0);
        assert_eq!(pool_a.stats().reserved_pooled_bytes, 0);
        assert_eq!(pool_b.stats().active_bytes, 0);
        assert_eq!(pool_b.stats().reserved_pooled_bytes, 0);
    }

    #[test]
    fn empty_cache_telemetry_accuracy_and_no_underflow() {
        let pool = CpuSlabPool::new();

        // Keep one buffer live while caching multiple TLS and global classes.
        let live = pool.alloc_zeroed(300).expect("live alloc");
        let t1 = pool.alloc_zeroed(64).expect("t1");
        let t2 = pool.alloc_zeroed(4096).expect("t2");
        let large = pool.alloc_zeroed(TLS_MAX_SLAB_BYTES * 2).expect("large");
        let zero = pool.alloc_zeroed(0).expect("zero");

        let expected_peak = 300 + 64 + 4096 + TLS_MAX_SLAB_BYTES * 2;
        assert_eq!(pool.stats().active_bytes, expected_peak);
        assert_eq!(pool.stats().peak_active_bytes, expected_peak);

        drop((t1, t2, large, zero));
        let expected_cached = 64 + 4096 + TLS_MAX_SLAB_BYTES * 2;
        assert_eq!(pool.stats().active_bytes, 300);
        assert_eq!(pool.stats().reserved_pooled_bytes, expected_cached);

        // Emptying cache clears TLS + global slabs while keeping live active_bytes intact.
        pool.empty_cache();
        assert_eq!(pool.stats().active_bytes, 300);
        assert_eq!(pool.stats().reserved_pooled_bytes, 0);
        assert_eq!(pool.stats().peak_active_bytes, expected_peak);

        // Repeated empty_cache on an empty pool must stay at 0 without underflow.
        pool.empty_cache();
        assert_eq!(pool.stats().active_bytes, 300);
        assert_eq!(pool.stats().reserved_pooled_bytes, 0);

        pool.reset_peak();
        assert_eq!(pool.stats().peak_active_bytes, 300);

        // Dropping the remaining live buffer caches its 512B slab; empty_cache returns to 0.
        drop(live);
        assert_eq!(pool.stats().active_bytes, 0);
        assert_eq!(pool.stats().reserved_pooled_bytes, 512);

        pool.empty_cache();
        assert_eq!(pool.stats().active_bytes, 0);
        assert_eq!(pool.stats().reserved_pooled_bytes, 0);
    }

    #[test]
    fn external_buffer_zero_copy_pointer_identity_mutation_and_single_deleter() {
        use std::sync::atomic::AtomicUsize;

        unsafe extern "C" fn test_deleter(ctx: *mut core::ffi::c_void) {
            // SAFETY: Test passes a valid pointer to a live `AtomicUsize` that outlives `buf`.
            let counter = unsafe { &*(ctx as *const AtomicUsize) };
            counter.fetch_add(1, Ordering::SeqCst);
        }

        let pool = CpuSlabPool::new();
        let before = pool.stats();

        let mut host_data: Vec<f32> = vec![1.25, -2.5, 3.75, 4.0];
        let raw_ptr = host_data.as_mut_ptr().cast::<u8>();
        let byte_len = host_data.len() * size_of::<f32>();
        let drop_count = AtomicUsize::new(0);
        let ctx = (&drop_count as *const AtomicUsize) as *mut core::ffi::c_void;

        {
            // SAFETY: `host_data` and `drop_count` outlive `buf` and no aliased references exist
            // while `buf` is borrowed.
            let ext =
                unsafe { ExternalCpuBuffer::from_raw(raw_ptr, byte_len, ctx, Some(test_deleter)) };
            let mut buf = PooledCpuBuffer::from_external(ext);

            assert!(buf.is_external());
            assert_eq!(buf.len(), byte_len);
            assert!(!buf.is_empty());

            // Zero-copy pointer identity across raw pointer and slice views.
            assert_eq!(buf.as_ptr(), raw_ptr as *const u8);
            assert_eq!(buf.as_mut_ptr(), raw_ptr);
            assert_eq!(buf.as_slice().as_ptr(), raw_ptr as *const u8);
            assert_eq!(buf.as_mut_slice().as_mut_ptr(), raw_ptr);
            assert_eq!(buf.as_f32_slice(), &[1.25, -2.5, 3.75, 4.0]);

            // Mutation through PooledCpuBuffer is immediately visible in external backing.
            buf.as_f32_mut_slice()[1] = 42.5;
            buf.as_f32_mut_slice()[3] = -9.0;
            assert_eq!(drop_count.load(Ordering::SeqCst), 0);
        }

        // Deleter invoked exactly once on drop, mutations preserved, and slab pool untouched.
        assert_eq!(drop_count.load(Ordering::SeqCst), 1);
        assert_eq!(host_data, vec![1.25, 42.5, 3.75, -9.0]);
        assert_eq!(pool.stats(), before);

        // Allocate from `pool` of the same size class to prove external buffer was NOT pushed
        // into the TLS or global freelist.
        let owned = pool.alloc_zeroed(byte_len).expect("pool alloc");
        assert!(!owned.is_external());
        assert_ne!(owned.as_ptr(), raw_ptr as *const u8);
        assert_eq!(pool.stats().pool_hits, 0);
        assert_eq!(pool.stats().active_bytes, byte_len);
        drop(owned);
        pool.empty_cache();
    }

    #[test]
    fn owned_and_empty_external_raw_pointers() {
        use std::sync::atomic::AtomicUsize;

        unsafe extern "C" fn count_deleter(ctx: *mut core::ffi::c_void) {
            // SAFETY: Test passes a valid pointer to a live `AtomicUsize` that outlives `empty`.
            let counter = unsafe { &*(ctx as *const AtomicUsize) };
            counter.fetch_add(1, Ordering::SeqCst);
        }

        let pool = CpuSlabPool::new();
        let mut owned = pool.alloc_from_bytes(&[7u8, 8, 9, 10]).expect("alloc");
        assert!(!owned.is_external());
        assert_eq!(owned.as_ptr(), owned.as_slice().as_ptr());
        let mut_ptr = owned.as_mut_ptr();
        assert_eq!(mut_ptr, owned.as_mut_slice().as_mut_ptr());
        assert_eq!(mut_ptr as usize % ALIGNMENT, 0);
        drop(owned);
        pool.empty_cache();

        let drop_count = AtomicUsize::new(0);
        let ctx = (&drop_count as *const AtomicUsize) as *mut core::ffi::c_void;
        {
            // SAFETY: Zero-length external buffer never dereferences pointer; `drop_count` outlives it.
            let ext = unsafe {
                ExternalCpuBuffer::from_raw(core::ptr::null_mut(), 0, ctx, Some(count_deleter))
            };
            let mut empty = PooledCpuBuffer::from_external(ext);
            assert!(empty.is_external());
            assert!(empty.is_empty());
            assert!(empty.as_ptr().is_null());
            assert!(empty.as_mut_ptr().is_null());
            assert!(empty.as_slice().is_empty());
            assert!(empty.as_mut_slice().is_empty());
            assert!(empty.as_f32_slice().is_empty());
            assert!(empty.as_f32_mut_slice().is_empty());
        }
        assert_eq!(drop_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    #[should_panic(expected = "not 4-byte aligned")]
    fn external_buffer_unaligned_f32_slice_panics() {
        let mut backing = [0u8; 8];
        // Offset by 1 byte from a 4-byte aligned address (or find an odd address inside `backing`).
        let base = backing.as_mut_ptr();
        let unaligned_ptr = if (base as usize).is_multiple_of(align_of::<f32>()) {
            // SAFETY: `backing` has 8 bytes so `base.add(1)` is valid for 4 bytes.
            unsafe { base.add(1) }
        } else {
            base
        };
        // SAFETY: `unaligned_ptr` points to 4 valid initialized bytes inside `backing`.
        let ext =
            unsafe { ExternalCpuBuffer::from_raw(unaligned_ptr, 4, core::ptr::null_mut(), None) };
        let buf = PooledCpuBuffer::from_external(ext);
        let _ = buf.as_f32_slice();
    }

    #[test]
    fn pinned_alloc_alignment_accounting_and_external_pinned_interop() {
        use crate::aligned::PINNED_ALIGNMENT;
        use std::sync::atomic::AtomicUsize;

        unsafe extern "C" fn pinned_deleter(ctx: *mut core::ffi::c_void) {
            // SAFETY: Test passes a valid pointer to a live `AtomicUsize` that outlives `buf`.
            let counter = unsafe { &*(ctx as *const AtomicUsize) };
            counter.fetch_add(1, Ordering::SeqCst);
        }

        let pool = CpuSlabPool::new();
        assert_eq!(pool.stats().active_bytes, 0);

        {
            let mut z = pool.alloc_pinned_zeroed(300).expect("alloc_pinned_zeroed");
            assert!(z.is_pinned());
            assert!(!z.is_external());
            assert_eq!(z.len(), 300);
            assert_eq!(z.as_ptr() as usize % PINNED_ALIGNMENT, 0);
            assert_eq!(z.as_mut_ptr() as usize % PINNED_ALIGNMENT, 0);
            assert!(z.as_slice().iter().all(|&b| b == 0));
            assert_eq!(pool.stats().active_bytes, 300);
            assert_eq!(pool.stats().peak_active_bytes, 300);
            assert_eq!(pool.stats().reserved_pooled_bytes, 0);

            let payload = [1u8, 2, 3, 4, 5, 6, 7, 8];
            let mut copied = pool
                .alloc_pinned_from_bytes(&payload)
                .expect("alloc_pinned_from_bytes");
            assert!(copied.is_pinned());
            assert!(!copied.is_external());
            assert_eq!(copied.as_ptr() as usize % PINNED_ALIGNMENT, 0);
            assert_eq!(copied.as_slice(), &payload);
            copied.as_mut_slice()[0] = 99;
            assert_eq!(copied.as_slice()[0], 99);
            assert_eq!(pool.stats().active_bytes, 308);
            assert_eq!(pool.stats().peak_active_bytes, 308);

            let empty_z = pool.alloc_pinned_zeroed(0).expect("empty pinned zeroed");
            let empty_b = pool
                .alloc_pinned_from_bytes(&[])
                .expect("empty pinned bytes");
            assert!(empty_z.is_pinned());
            assert!(empty_z.is_empty());
            assert!(empty_b.is_pinned());
            assert!(empty_b.is_empty());
        }

        // Dropping pinned owned buffers frees them directly (never enters 64B slab freelist).
        let after_drop = pool.stats();
        assert_eq!(after_drop.active_bytes, 0);
        assert_eq!(after_drop.peak_active_bytes, 308);
        assert_eq!(after_drop.reserved_pooled_bytes, 0);

        // Regular alloc after pinned drop must not hit a stale pinned slab.
        let unpinned = pool.alloc_zeroed(300).expect("unpinned alloc");
        assert!(!unpinned.is_pinned());
        assert_eq!(pool.stats().pool_hits, 0);
        drop(unpinned);
        pool.empty_cache();

        // External pinned buffer preserves `is_pinned() == true` and invokes its deleter once.
        let mut backing = vec![42u8; 64];
        let raw_ptr = backing.as_mut_ptr();
        let drops = AtomicUsize::new(0);
        let ctx = (&drops as *const AtomicUsize) as *mut core::ffi::c_void;
        let stats_before_ext = pool.stats();
        {
            // SAFETY: `backing` and `drops` strictly outlive `buf` in this test block.
            let ext = unsafe {
                ExternalCpuBuffer::new_pinned(raw_ptr, backing.len(), ctx, Some(pinned_deleter))
            }
            .expect("new_pinned");
            let buf = PooledCpuBuffer::from_external(ext);
            assert!(buf.is_pinned());
            assert!(buf.is_external());
            assert_eq!(buf.as_ptr(), raw_ptr as *const u8);
            assert_eq!(buf.as_slice(), &[42u8; 64]);
            assert_eq!(drops.load(Ordering::SeqCst), 0);
        }
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(pool.stats(), stats_before_ext);
    }
}
