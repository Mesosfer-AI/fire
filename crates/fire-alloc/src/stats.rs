//! Atomic memory telemetry for CPU and iGPU slab allocators.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Point-in-time snapshot of allocator memory usage and slab reuse telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryStatsSnapshot {
    /// Bytes currently held by live allocations.
    pub active_bytes: usize,
    /// High-water mark of `active_bytes` since creation or the last `reset_peak()`.
    pub peak_active_bytes: usize,
    /// Bytes currently retained in idle slab-pool buckets for reuse.
    pub reserved_pooled_bytes: usize,
    /// Total number of allocation requests served.
    pub alloc_calls: u64,
    /// Number of allocation requests satisfied by reusing a pooled slab.
    pub pool_hits: u64,
}

/// Lock-free atomic tracker for active, peak, and pooled memory bytes.
#[derive(Debug, Default)]
pub struct MemoryTracker {
    active_bytes: AtomicUsize,
    peak_active_bytes: AtomicUsize,
    reserved_pooled_bytes: AtomicUsize,
    alloc_calls: AtomicU64,
    pool_hits: AtomicU64,
}

impl MemoryTracker {
    /// Creates a new zero-initialized memory tracker.
    pub const fn new() -> Self {
        Self {
            active_bytes: AtomicUsize::new(0),
            peak_active_bytes: AtomicUsize::new(0),
            reserved_pooled_bytes: AtomicUsize::new(0),
            alloc_calls: AtomicU64::new(0),
            pool_hits: AtomicU64::new(0),
        }
    }

    /// Records a new allocation of `bytes` logical bytes, updating peak active memory.
    pub fn record_alloc(&self, bytes: usize, pool_hit: bool) {
        let prev = self.active_bytes.fetch_add(bytes, Ordering::Relaxed);
        let current = prev.saturating_add(bytes);
        self.peak_active_bytes.fetch_max(current, Ordering::Relaxed);
        self.alloc_calls.fetch_add(1, Ordering::Relaxed);
        if pool_hit {
            self.pool_hits.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Records freeing `bytes` active bytes, with `cached_bytes` retained in the slab pool.
    pub fn record_free(&self, bytes: usize, cached_bytes: usize) {
        saturating_sub_atomic(&self.active_bytes, bytes);
        if cached_bytes > 0 {
            self.reserved_pooled_bytes
                .fetch_add(cached_bytes, Ordering::Relaxed);
        }
    }

    /// Records releasing `bytes` from idle slab-pool buckets (either on reuse or cache purge).
    pub fn record_pool_release(&self, bytes: usize) {
        if bytes > 0 {
            saturating_sub_atomic(&self.reserved_pooled_bytes, bytes);
        }
    }

    /// Resets `peak_active_bytes` to the current `active_bytes` level.
    pub fn reset_peak(&self) {
        let current = self.active_bytes.load(Ordering::Relaxed);
        self.peak_active_bytes.store(current, Ordering::Relaxed);
    }

    /// Captures a point-in-time snapshot of all memory metrics.
    pub fn snapshot(&self) -> MemoryStatsSnapshot {
        MemoryStatsSnapshot {
            active_bytes: self.active_bytes.load(Ordering::Relaxed),
            peak_active_bytes: self.peak_active_bytes.load(Ordering::Relaxed),
            reserved_pooled_bytes: self.reserved_pooled_bytes.load(Ordering::Relaxed),
            alloc_calls: self.alloc_calls.load(Ordering::Relaxed),
            pool_hits: self.pool_hits.load(Ordering::Relaxed),
        }
    }
}

#[inline]
fn saturating_sub_atomic(atom: &AtomicUsize, val: usize) {
    let mut cur = atom.load(Ordering::Relaxed);
    while let Err(next) = atom.compare_exchange_weak(
        cur,
        cur.saturating_sub(val),
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        cur = next;
    }
}
