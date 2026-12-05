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
    read_only: bool,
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
    /// Wraps a backend `StorageBuffer` into a new writable versioned `Storage` with version `0`.
    pub fn from_buffer(buf: StorageBuffer) -> Self {
        Self::from_buffer_with_readonly(buf, false)
    }

    /// Wraps a backend `StorageBuffer` into a read-only versioned `Storage` that rejects all
    /// in-place writes.
    pub fn from_buffer_read_only(buf: StorageBuffer) -> Self {
        Self::from_buffer_with_readonly(buf, true)
    }

    fn from_buffer_with_readonly(buf: StorageBuffer, read_only: bool) -> Self {
        let device = buf.device();
        let byte_len = buf.byte_len();
        let id = NEXT_STORAGE_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            inner: Arc::new(StorageInner {
                id,
                version: AtomicUsize::new(0),
                device,
                byte_len,
                read_only,
                buf: RwLock::new(buf),
            }),
        }
    }

    /// Returns `true` if this storage backs a read-only external buffer.
    #[inline]
    pub fn is_read_only(&self) -> bool {
        self.inner.read_only
    }

    /// Rejects in-place writes when this storage is read-only.
    #[inline]
    pub(crate) fn ensure_writable(&self) -> FireResult<()> {
        if self.inner.read_only {
            return Err(FireError::InvalidArgument(
                "Cannot modify a read-only external tensor in place".into(),
            ));
        }
        Ok(())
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
        self.ensure_writable()?;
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
            .field("read_only", &self.inner.read_only)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use fire_backend::StorageBuffer;
    use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

    use super::*;
    use crate::ops::foreach::foreach_zero_;
    use crate::tensor::Tensor;

    #[test]
    fn read_only_storage_rejects_all_inplace_writes_and_preserves_version() -> FireResult<()> {
        let mut bytes = Vec::new();
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let storage =
            Storage::from_buffer_read_only(StorageBuffer::from_bytes(Device::Cpu, &bytes)?);
        assert!(storage.is_read_only());

        let t = Tensor::from_storage_with_meta(
            storage,
            Shape::new(&[4]),
            Strides::new(&[1]),
            0,
            DType::F32,
        );
        assert!(t.is_read_only());
        let v0 = t.storage_version();

        let ones = Tensor::ones(&[4], DType::F32, Device::Cpu)?;
        let mask = Tensor::from_bool(&[true, false, true, false], &[4], Device::Cpu)?;
        let idx = Tensor::from_i32(&[0, 1], &[2], Device::Cpu)?;

        assert!(matches!(t.fill_(9.0), Err(FireError::InvalidArgument(_))));
        assert!(matches!(t.zero_(), Err(FireError::InvalidArgument(_))));
        assert!(matches!(
            t.add_scaled_(&ones, 1.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(t.copy_(&ones), Err(FireError::InvalidArgument(_))));
        assert!(matches!(
            t.copy_from_f32_(&[0.0; 4]),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            t.masked_fill_(&mask, 0.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            t.scatter_scalar_(0, &idx, 0.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            foreach_zero_(std::slice::from_ref(&t)),
            Err(FireError::InvalidArgument(_))
        ));

        // Zero-copy view inherits read-only protection; clone_tensor creates a writable copy.
        let view = t.narrow(0, 1, 2)?;
        assert!(view.is_read_only());
        assert!(matches!(
            view.fill_(5.0),
            Err(FireError::InvalidArgument(_))
        ));

        assert_eq!(t.storage_version(), v0);
        assert_eq!(t.to_f32_vec()?, vec![1.0, 2.0, 3.0, 4.0]);

        let cloned = t.clone_tensor()?;
        assert!(!cloned.is_read_only());
        cloned.fill_(7.0)?;
        assert_eq!(cloned.to_f32_vec()?, vec![7.0; 4]);
        Ok(())
    }

    #[test]
    fn is_dense_packed_checks_exact_byte_length_on_unaligned_external_buffer() -> FireResult<()> {
        // 10-byte buffer holding 2 F32 elements (8 bytes) + 2 trailing bytes:
        // byte_len (10) != numel * elem_size (8), so is_dense_packed() must be false.
        let mut bytes = Vec::with_capacity(10);
        bytes.extend_from_slice(&1.5f32.to_le_bytes());
        bytes.extend_from_slice(&(-2.5f32).to_le_bytes());
        bytes.extend_from_slice(&[0xAA, 0xBB]);
        let storage = Storage::from_buffer(StorageBuffer::from_bytes(Device::Cpu, &bytes)?);
        let t = Tensor::from_storage_with_meta(
            storage,
            Shape::new(&[2]),
            Strides::new(&[1]),
            0,
            DType::F32,
        );
        assert!(!t.is_dense_packed());
        assert_eq!(t.to_bytes()?.len(), 8);
        assert_eq!(t.to_f32_vec()?, vec![1.5, -2.5]);
        Ok(())
    }
}
