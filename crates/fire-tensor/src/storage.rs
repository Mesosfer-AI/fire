//! Shared ref-counted tensor storage with storage-level version tracking (matching PyTorch `StorageImpl`).

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard, Weak};

use fire_backend::StorageBuffer;
use fire_types::{DType, Device, FireError, FireResult};

static NEXT_STORAGE_ID: AtomicU64 = AtomicU64::new(1);

const DEV_TAG_SHIFT: u32 = 56;
const DEV_IDX_MASK: u64 = (1u64 << DEV_TAG_SHIFT) - 1;
const DEV_TAG_CPU: u64 = 0;
const DEV_TAG_IGPU: u64 = 1;
const DEV_TAG_CUDA: u64 = 2;
const DEV_TAG_ROCM: u64 = 3;
const DEV_TAG_META: u64 = 4;

#[inline]
fn encode_device(device: Device) -> u64 {
    match device {
        Device::Cpu => DEV_TAG_CPU << DEV_TAG_SHIFT,
        Device::Igpu => DEV_TAG_IGPU << DEV_TAG_SHIFT,
        Device::Cuda(idx) => (DEV_TAG_CUDA << DEV_TAG_SHIFT) | ((idx as u64) & DEV_IDX_MASK),
        Device::Rocm(idx) => (DEV_TAG_ROCM << DEV_TAG_SHIFT) | ((idx as u64) & DEV_IDX_MASK),
        Device::Meta => DEV_TAG_META << DEV_TAG_SHIFT,
    }
}

#[inline]
fn decode_device(bits: u64) -> Device {
    let idx = (bits & DEV_IDX_MASK) as usize;
    match bits >> DEV_TAG_SHIFT {
        DEV_TAG_CPU => Device::Cpu,
        DEV_TAG_IGPU => Device::Igpu,
        DEV_TAG_CUDA => Device::Cuda(idx),
        DEV_TAG_ROCM => Device::Rocm(idx),
        _ => Device::Meta,
    }
}

struct StorageInner {
    id: u64,
    version: AtomicUsize,
    device: AtomicU64,
    pinned: AtomicBool,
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
        Self::from_buffer_inner(buf, false, 0)
    }

    /// Wraps a backend `StorageBuffer` into a new writable versioned `Storage` initialized to
    /// `version` in O(1) time.
    pub fn from_buffer_with_version(buf: StorageBuffer, version: usize) -> Self {
        Self::from_buffer_inner(buf, false, version)
    }

    /// Wraps a backend `StorageBuffer` into a read-only versioned `Storage` that rejects all
    /// in-place writes.
    pub fn from_buffer_read_only(buf: StorageBuffer) -> Self {
        Self::from_buffer_inner(buf, true, 0)
    }

    fn from_buffer_inner(buf: StorageBuffer, read_only: bool, version: usize) -> Self {
        let device = buf.device();
        let pinned = buf.is_pinned();
        let byte_len = buf.byte_len();
        let id = NEXT_STORAGE_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            inner: Arc::new(StorageInner {
                id,
                version: AtomicUsize::new(version),
                device: AtomicU64::new(encode_device(device)),
                pinned: AtomicBool::new(pinned),
                byte_len,
                read_only,
                buf: RwLock::new(buf),
            }),
        }
    }

    /// Creates a weak handle retaining immutable storage metadata without pinning the buffer.
    pub(crate) fn downgrade(&self) -> WeakStorage {
        WeakStorage {
            inner: Arc::downgrade(&self.inner),
            id: self.inner.id,
            byte_len: self.inner.byte_len,
            read_only: self.inner.read_only,
            last_device: self.device(),
        }
    }

    /// Returns `true` if more than one `Storage` handle currently shares this allocation.
    #[inline]
    pub fn is_shared(&self) -> bool {
        Arc::strong_count(&self.inner) > 1
    }

    /// Returns `true` if this storage resides in page-locked (pinned) CPU host memory.
    #[inline]
    pub fn is_pinned(&self) -> bool {
        self.inner.pinned.load(Ordering::Acquire)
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
        decode_device(self.inner.device.load(Ordering::Acquire))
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
        let guard = self.lock_buffer()?;
        f(&guard)
    }

    /// Mutably borrows the underlying `StorageBuffer` for in-place updates.
    pub fn with_buffer_mut<F, R>(&self, f: F) -> FireResult<R>
    where
        F: FnOnce(&mut StorageBuffer) -> FireResult<R>,
    {
        let mut guard = self.lock_buffer_mut()?;
        f(&mut guard)
    }

    pub(crate) fn lock_buffer(&self) -> FireResult<RwLockReadGuard<'_, StorageBuffer>> {
        self.inner
            .buf
            .read()
            .map_err(|_| FireError::BackendError("Storage read lock poisoned".into()))
    }

    pub(crate) fn lock_buffer_mut(&self) -> FireResult<RwLockWriteGuard<'_, StorageBuffer>> {
        self.ensure_writable()?;
        self.inner
            .buf
            .write()
            .map_err(|_| FireError::BackendError("Storage write lock poisoned".into()))
    }

    /// Replaces the backing allocation with a zero-byte `StorageBuffer::Meta`, immediately freeing
    /// any physical host or device memory while preserving `storage_id` and logical `byte_len`.
    ///
    /// Rejects read-only external storage and increments the storage version counter.
    pub fn release_to_meta(&self) -> FireResult<()> {
        self.ensure_writable()?;
        let meta_buf = StorageBuffer::alloc_zeroed(Device::Meta, self.inner.byte_len)?;
        let old_buf = {
            let mut guard = self
                .inner
                .buf
                .write()
                .map_err(|_| FireError::BackendError("Storage write lock poisoned".into()))?;
            let old = std::mem::replace(&mut *guard, meta_buf);
            self.inner
                .device
                .store(encode_device(Device::Meta), Ordering::Release);
            self.inner.pinned.store(false, Ordering::Release);
            self.bump_version();
            old
        };
        drop(old_buf);
        Ok(())
    }

    /// Replaces the backing `StorageBuffer` with `new_buf` (which must have identical `byte_len`),
    /// updating `device()` atomically under the write lock and bumping the storage version counter.
    pub fn replace_buffer(&self, new_buf: StorageBuffer) -> FireResult<()> {
        self.ensure_writable()?;
        if new_buf.byte_len() != self.inner.byte_len {
            return Err(FireError::ShapeMismatch(format!(
                "Storage::replace_buffer byte length mismatch: expected {}, got {}",
                self.inner.byte_len,
                new_buf.byte_len()
            )));
        }
        let new_device = new_buf.device();
        let new_pinned = new_buf.is_pinned();
        let old_buf = {
            let mut guard = self
                .inner
                .buf
                .write()
                .map_err(|_| FireError::BackendError("Storage write lock poisoned".into()))?;
            let old = std::mem::replace(&mut *guard, new_buf);
            self.inner
                .device
                .store(encode_device(new_device), Ordering::Release);
            self.inner.pinned.store(new_pinned, Ordering::Release);
            self.bump_version();
            old
        };
        drop(old_buf);
        Ok(())
    }
}

/// Non-owning handle to a [`Storage`] used by autograd graph edges so edge metadata stays valid
/// after the underlying buffer has been freed.
#[derive(Clone)]
pub(crate) struct WeakStorage {
    inner: Weak<StorageInner>,
    id: u64,
    byte_len: usize,
    read_only: bool,
    last_device: Device,
}

impl WeakStorage {
    #[inline]
    pub(crate) fn upgrade(&self) -> Option<Storage> {
        self.inner.upgrade().map(|inner| Storage { inner })
    }

    #[inline]
    pub(crate) fn storage_id(&self) -> u64 {
        self.id
    }

    #[inline]
    pub(crate) fn byte_len(&self) -> usize {
        self.byte_len
    }

    #[inline]
    pub(crate) fn numel_for_dtype(&self, dtype: DType) -> usize {
        self.byte_len / dtype.byte_size()
    }

    #[inline]
    pub(crate) fn is_read_only(&self) -> bool {
        self.read_only
    }

    #[inline]
    pub(crate) fn ensure_writable(&self) -> FireResult<()> {
        if self.read_only {
            return Err(FireError::InvalidArgument(
                "Cannot modify a read-only external tensor in place".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn device(&self) -> Device {
        self.upgrade()
            .map_or(self.last_device, |storage| storage.device())
    }

    #[inline]
    pub(crate) fn is_pinned(&self) -> bool {
        self.upgrade().is_some_and(|storage| storage.is_pinned())
    }

    #[inline]
    pub(crate) fn try_version(&self) -> Option<usize> {
        self.upgrade().map(|storage| storage.version())
    }
}

impl fmt::Debug for Storage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Storage")
            .field("id", &self.inner.id)
            .field("version", &self.version())
            .field("device", &self.device())
            .field("pinned", &self.is_pinned())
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

    #[test]
    fn release_to_meta_and_materialize_from_roundtrip_and_guards() -> FireResult<()> {
        let orig =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let tied = orig.clone();
        let sid = orig.storage_id();
        let v0 = orig.storage_version();

        // Releasing moves shared storage to Device::Meta, frees physical memory, and bumps version.
        orig.release_to_meta_()?;
        assert_eq!(orig.device(), Device::Meta);
        assert_eq!(tied.device(), Device::Meta);
        assert_eq!(orig.storage_id(), sid);
        assert_eq!(orig.storage_version(), v0 + 1);
        assert!(orig.requires_grad());

        // Materializing from Meta source is rejected.
        let meta_src = Tensor::zeros(&[2, 2], DType::F32, Device::Meta)?;
        assert!(matches!(
            orig.materialize_from_(&meta_src),
            Err(FireError::InvalidArgument(_))
        ));

        // DType and numel mismatches are rejected.
        let wrong_dtype = Tensor::zeros(&[2, 2], DType::F64, Device::Cpu)?;
        assert!(matches!(
            orig.materialize_from_(&wrong_dtype),
            Err(FireError::DTypeMismatch(_))
        ));
        let wrong_numel = Tensor::zeros(&[2, 3], DType::F32, Device::Cpu)?;
        assert!(matches!(
            orig.materialize_from_(&wrong_numel),
            Err(FireError::ShapeMismatch(_))
        ));

        // Materializing from a materialized tensor restores both tied handles and bumps version.
        let src = Tensor::from_f32(&[5.0, 6.0, 7.0, 8.0], &[2, 2], Device::Cpu)?;
        orig.materialize_from_(&src)?;
        assert_eq!(orig.device(), Device::Cpu);
        assert_eq!(tied.device(), Device::Cpu);
        assert_eq!(orig.storage_id(), sid);
        assert_eq!(orig.storage_version(), v0 + 2);
        assert!(orig.requires_grad());
        assert_eq!(orig.to_f32_vec()?, vec![5.0, 6.0, 7.0, 8.0]);
        assert_eq!(tied.to_f32_vec()?, vec![5.0, 6.0, 7.0, 8.0]);

        // Self-aliasing materialize_from_ on dense alias is deadlock-free and bumps version.
        orig.materialize_from_(&tied)?;
        assert_eq!(orig.storage_version(), v0 + 3);
        assert_eq!(orig.to_f32_vec()?, vec![5.0, 6.0, 7.0, 8.0]);

        // Self-aliasing materialize_from_ on non-contiguous transposed & expanded views must materialize data.
        let transposed = orig.t()?;
        orig.materialize_from_(&transposed)?;
        assert_eq!(orig.storage_version(), v0 + 4);
        assert_eq!(orig.to_f32_vec()?, vec![5.0, 7.0, 6.0, 8.0]);

        let expanded = orig.narrow(0, 0, 1)?.expand(&[2, 2])?;
        orig.materialize_from_(&expanded)?;
        assert_eq!(orig.storage_version(), v0 + 5);
        assert_eq!(orig.to_f32_vec()?, vec![5.0, 7.0, 5.0, 7.0]);

        // Non-dense-packed view is rejected by materialize_from_.
        let view = orig.narrow(0, 0, 1)?;
        let small = Tensor::from_f32(&[9.0, 10.0], &[1, 2], Device::Cpu)?;
        assert!(matches!(
            view.materialize_from_(&small),
            Err(FireError::InvalidArgument(_))
        ));

        // Read-only external storage is rejected by both release_to_meta_ and materialize_from_.
        let mut ro_bytes = Vec::new();
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            ro_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let ro_storage =
            Storage::from_buffer_read_only(StorageBuffer::from_bytes(Device::Cpu, &ro_bytes)?);
        let ro = Tensor::from_storage_with_meta(
            ro_storage,
            Shape::new(&[2, 2]),
            Strides::new(&[2, 1]),
            0,
            DType::F32,
        );
        assert!(matches!(
            ro.release_to_meta_(),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ro.materialize_from_(&src),
            Err(FireError::InvalidArgument(_))
        ));

        // Autograd SavedTensor detects release_to_meta_ before backward with VersionMismatch.
        let x = Tensor::from_f32(&[2.0, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let y = x.mul(&x)?.sum_dims(&[], false)?;
        x.release_to_meta_()?;
        assert!(matches!(y.backward(), Err(FireError::VersionMismatch(_))));
        Ok(())
    }
}
