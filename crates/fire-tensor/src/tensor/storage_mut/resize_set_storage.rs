use fire_backend::StorageBuffer;
use fire_types::{
    compute_strides_for_memory_format, suggest_memory_format, Device, FireError, FireResult,
    MemoryFormat, Shape, Strides,
};

use super::required_storage_elems;
use crate::autograd::{is_grad_enabled, is_inference_mode};
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::storage::Storage;
use crate::tensor::{checked_byte_len, Tensor};

impl Tensor {
    /// Resizes `self` in place to `new_dims` with strides matching `memory_format` (defaulting to
    /// [`MemoryFormat::Contiguous`], matching `torch.Tensor.resize_`).
    ///
    /// Rejects read-only storage, inference tensors outside `inference_mode()`, non-leaf tensors
    /// with a `grad_fn`, `requires_grad` tensors while grad is enabled, non-base views, non-zero
    /// `storage_offset`, shared storage on growth, and [`MemoryFormat::Preserve`]. If
    /// `required_bytes > storage.byte_len()`, allocates larger storage and copies existing prefix
    /// bytes; otherwise reuses existing storage without shrinking it. Sets `storage_offset = 0`,
    /// clears stale leaf `.grad` on shape mismatch, and increments `storage_version()`.
    pub fn resize_(
        &mut self,
        new_dims: &[usize],
        memory_format: Option<MemoryFormat>,
    ) -> FireResult<()> {
        self.ensure_writable()?;
        if self.is_inference() && !is_inference_mode() {
            return Err(FireError::InvalidArgument(
                "resize_: in-place update to inference tensor outside inference_mode is not allowed"
                    .into(),
            ));
        }
        if self.has_grad_fn() {
            return Err(FireError::InvalidArgument(
                "resize_: cannot resize a non-leaf tensor that has a grad_fn".into(),
            ));
        }
        if is_grad_enabled() {
            if self.requires_grad() {
                return Err(FireError::InvalidArgument(
                    "cannot resize variables that require grad".into(),
                ));
            }
            if self.is_view() && self.view_base_is_leaf_req_grad() {
                return Err(FireError::InvalidArgument(
                    "cannot resize a view of a variable that requires grad".into(),
                ));
            }
        }
        if self.is_view() {
            return Err(FireError::InvalidArgument(
                "resize_: cannot resize a non-base view tensor".into(),
            ));
        }
        if self.storage_offset() != 0 {
            return Err(FireError::InvalidArgument(format!(
                "resize_: cannot resize tensor with non-zero storage_offset ({})",
                self.storage_offset()
            )));
        }
        let fmt = match memory_format {
            Some(MemoryFormat::Preserve) => {
                return Err(FireError::InvalidArgument(
                    "resize_: Preserve memory format is unsupported".into(),
                ));
            }
            Some(f) => f,
            None => MemoryFormat::Contiguous,
        };

        let target_shape = Shape::try_new(new_dims)?;
        let target_strides = compute_strides_for_memory_format(new_dims, fmt)?;
        let required_bytes = checked_byte_len(target_shape.checked_numel()?, self.dtype())?;
        let old_bytes = self.storage().byte_len();

        if required_bytes <= old_bytes {
            let storage = self.storage().clone();
            storage.bump_version();
            self.apply_inplace_storage_and_layout(
                storage,
                target_shape,
                target_strides,
                0,
                false,
                false,
            );
            self.clear_mismatched_leaf_grad();
            return Ok(());
        }

        if self.storage().is_shared() {
            return Err(FireError::InvalidArgument(
                "resize_: cannot grow tensor whose storage is shared by another tensor or view"
                    .into(),
            ));
        }

        let dev = self.device();
        let new_buf = match dev {
            Device::Meta => StorageBuffer::alloc_zeroed(Device::Meta, required_bytes)?,
            Device::Cpu => {
                let mut buf = if self.is_pinned() {
                    StorageBuffer::alloc_pinned_zeroed(required_bytes)?
                } else {
                    StorageBuffer::alloc_zeroed(Device::Cpu, required_bytes)?
                };
                if old_bytes > 0 {
                    self.storage().with_buffer(|old_buf| {
                        let src_bytes = old_buf.cpu_bytes()?;
                        let dst_bytes = buf.cpu_bytes_mut()?;
                        dst_bytes[..old_bytes].copy_from_slice(src_bytes);
                        Ok(())
                    })?;
                }
                buf
            }
            Device::Igpu | Device::Cuda(_) | Device::Rocm(_) => {
                if old_bytes == 0 {
                    StorageBuffer::alloc_zeroed(dev, required_bytes)?
                } else {
                    crate::record_host_fallback(dev);
                    let prefix = self
                        .storage()
                        .with_buffer(StorageBuffer::copy_to_host_bytes)?;
                    let mut full = vec![0u8; required_bytes];
                    full[..old_bytes].copy_from_slice(&prefix);
                    StorageBuffer::from_bytes(dev, &full)?
                }
            }
        };

        let next_ver = self.storage().bump_version();
        let new_storage = Storage::from_buffer_with_version(new_buf, next_ver);
        self.apply_inplace_storage_and_layout(
            new_storage,
            target_shape,
            target_strides,
            0,
            false,
            false,
        );
        self.clear_mismatched_leaf_grad();
        Ok(())
    }

    /// Resizes `self` in place to match `other`'s shape and optional `memory_format`
    /// (`Preserve` resolves to `other`'s suggested memory format, matching `torch.Tensor.resize_as_`).
    pub fn resize_as_(
        &mut self,
        other: &Tensor,
        memory_format: Option<MemoryFormat>,
    ) -> FireResult<()> {
        let resolved_fmt = match memory_format {
            Some(MemoryFormat::Preserve) => {
                Some(suggest_memory_format(other.dims(), other.strides()))
            }
            other_fmt => other_fmt,
        };
        self.resize_(other.dims(), resolved_fmt)
    }

    /// Rebinds `self` in place to `source`'s underlying storage at `(storage_offset, dims, strides)`
    /// (defaulting to contiguous strides when `strides` is `None`, matching `torch.Tensor.set_`).
    ///
    /// Validates writability, inference/autograd guards, matching device and dtype, stride rank,
    /// and strict storage byte bounds before updating `self`, bumping only `self`'s storage
    /// version, and clearing stale leaf `.grad` on shape mismatch.
    pub fn set_storage_(
        &mut self,
        source: &Tensor,
        storage_offset: usize,
        dims: &[usize],
        strides: Option<&[usize]>,
    ) -> FireResult<()> {
        self.ensure_writable()?;
        if self.is_inference() && !is_inference_mode() {
            return Err(FireError::InvalidArgument(
                "set_storage_: in-place update to inference tensor outside inference_mode is not allowed"
                    .into(),
            ));
        }
        if source.is_inference() && !is_inference_mode() {
            return Err(FireError::InvalidArgument(
                "set_storage_: cannot rebind to an inference tensor's storage outside inference_mode"
                    .into(),
            ));
        }
        if !self.is_inference() && source.is_inference() {
            return Err(FireError::InvalidArgument(
                "set_storage_: cannot rebind a non-inference tensor to an inference tensor's storage"
                    .into(),
            ));
        }
        if self.has_grad_fn() {
            return Err(FireError::InvalidArgument(
                "set_storage_: cannot rebind storage of a non-leaf tensor that has a grad_fn"
                    .into(),
            ));
        }
        if is_grad_enabled() {
            if self.requires_grad() {
                return Err(FireError::InvalidArgument(
                    "set_storage_: cannot rebind storage of a tensor that requires grad while grad is enabled"
                        .into(),
                ));
            }
            if self.is_view() && self.view_base_is_leaf_req_grad() {
                return Err(FireError::InvalidArgument(
                    "set_storage_: cannot rebind storage of a view of a leaf Variable that requires grad"
                        .into(),
                ));
            }
        }
        validate_same_device("set_storage_", self, source)?;
        validate_same_dtype("set_storage_", self, source)?;

        let target_shape = Shape::try_new(dims)?;
        let target_strides = match strides {
            Some(s) => {
                if s.len() != dims.len() {
                    return Err(FireError::InvalidArgument(format!(
                        "set_storage_(): dims length ({}) must match strides length ({})",
                        dims.len(),
                        s.len()
                    )));
                }
                Strides::new(s)
            }
            None => compute_strides_for_memory_format(dims, MemoryFormat::Contiguous)?,
        };

        let src_bytes = source.storage().byte_len();
        let numel = target_shape.checked_numel()?;
        if numel > 0 {
            let min_elems = required_storage_elems(
                dims,
                target_strides.as_slice(),
                storage_offset,
                "set_storage_",
            )?;
            let required_bytes = checked_byte_len(min_elems, self.dtype())?;
            if required_bytes > src_bytes {
                return Err(FireError::OutOfBounds(format!(
                    "set_storage_(): view requires {required_bytes} bytes, but source storage has {src_bytes} bytes"
                )));
            }
        } else {
            let offset_bytes = checked_byte_len(storage_offset, self.dtype())?;
            if offset_bytes > src_bytes {
                return Err(FireError::OutOfBounds(format!(
                    "set_storage_(): storage_offset {storage_offset} ({offset_bytes} bytes) exceeds source storage size {src_bytes} bytes"
                )));
            }
        }

        let same_storage = self.storage_id() == source.storage_id();
        self.storage().bump_version();
        let source_leaf_req = if source.is_view() {
            source.view_base_is_leaf_req_grad() || (source.requires_grad() && source.is_leaf())
        } else {
            source.requires_grad() && source.is_leaf()
        };
        let same_tensor = self.id() == source.id();
        let is_view = if same_storage {
            self.is_view() || (!same_tensor && source_leaf_req)
        } else {
            true
        };
        let view_base_leaf = if same_storage {
            self.view_base_is_leaf_req_grad() || (!same_tensor && source_leaf_req)
        } else {
            source_leaf_req
        };

        self.apply_inplace_storage_and_layout(
            source.storage().clone(),
            target_shape,
            target_strides,
            storage_offset,
            is_view,
            view_base_leaf,
        );
        self.clear_mismatched_leaf_grad();
        Ok(())
    }
}
