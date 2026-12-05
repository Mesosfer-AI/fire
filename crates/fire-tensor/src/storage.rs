//! Shared ref-counted tensor storage with storage-level version tracking (matching PyTorch `StorageImpl`).

use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use fire_backend::StorageBuffer;
use fire_types::{DType, Device, FireError, FireResult};

static NEXT_STORAGE_ID: AtomicU64 = AtomicU64::new(1);

struct StorageInner {
    id: u64,
    version: AtomicUsize,
    device: Device,
    byte_len: usize,
    buf: RwLock<StorageBuffer>,
}

/// Ref-counted backing storage shared across all zero-copy views of a tensor.
///
/// The atomic version counter lives at the storage level so any in-place mutation through
/// a base tensor or any aliased view invalidates every `SavedTensor` captured earlier.
#[derive(Clone)]
pub struct Storage {
    inner: Arc<StorageInner>,
}

impl Storage {
    /// Wraps a backend `StorageBuffer` into a new versioned `Storage` with version `0`.
    pub fn from_buffer(buf: StorageBuffer) -> Self {
        let device = buf.device();
        let byte_len = buf.byte_len();
        let id = NEXT_STORAGE_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            inner: Arc::new(StorageInner {
                id,
                version: AtomicUsize::new(0),
                device,
                byte_len,
                buf: RwLock::new(buf),
            }),
        }
    }

    /// Unique monotonically increasing identifier for this underlying storage allocation.
    #[inline]
    pub fn storage_id(&self) -> u64 {
        self.inner.id
    }

    /// Current storage mutation version counter (shared across all views of this storage).
    #[inline]
    pub fn version(&self) -> usize {
        self.inner.version.load(Ordering::Acquire)
    }

    /// Increments the storage version counter and returns the new version.
    #[inline]
    pub fn bump_version(&self) -> usize {
        self.inner.version.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Device on which this storage resides.
    #[inline]
    pub fn device(&self) -> Device {
        self.inner.device
    }

    /// Total allocated size in bytes.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.inner.byte_len
    }

    /// Number of scalar elements of `dtype` that fit in this storage buffer.
    #[inline]
    pub fn numel_for_dtype(&self, dtype: DType) -> usize {
        self.inner.byte_len / dtype.byte_size()
    }

    /// Borrows the underlying `StorageBuffer` for read-only backend kernel execution.
    pub fn with_buffer<F, R>(&self, f: F) -> FireResult<R>
    where
        F: FnOnce(&StorageBuffer) -> FireResult<R>,
    {
        let guard = self
            .inner
            .buf
            .read()
            .map_err(|_| FireError::BackendError("Storage read lock poisoned".into()))?;
        f(&guard)
    }

    /// Mutably borrows the underlying `StorageBuffer` for in-place updates.
    pub fn with_buffer_mut<F, R>(&self, f: F) -> FireResult<R>
    where
        F: FnOnce(&mut StorageBuffer) -> FireResult<R>,
    {
        let mut guard = self
            .inner
            .buf
            .write()
            .map_err(|_| FireError::BackendError("Storage write lock poisoned".into()))?;
        f(&mut guard)
    }
}

impl fmt::Debug for Storage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Storage")
            .field("id", &self.inner.id)
            .field("version", &self.version())
            .field("device", &self.inner.device)
            .field("byte_len", &self.inner.byte_len)
            .finish()
    }
}
