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

/// RAII handle to a 64-byte aligned CPU buffer checked out from a [`CpuSlabPool`].
///
/// Dropping this handle automatically returns the backing [`AlignedBuf`] to the thread-local
/// cache (overflowing to the global pool when full).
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
}
