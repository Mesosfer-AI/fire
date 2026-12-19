//! Memory-format conversions (`is_contiguous_format`, `to_memory_format`), strided/permuted
//! factories (`empty_strided`, `new_empty_strided`, `empty_permuted`), untyped storage inspection
//! (`UntypedStorageInfo`, `untyped_storage_info`), strided scatter (`as_strided_scatter`), and
//! dynamic in-place layout/storage mutators (`as_strided_`, `resize_`, `resize_as_`, `set_storage_`).

use std::sync::Arc;

use fire_backend::StorageBuffer;
use fire_types::{
    compute_strides_for_memory_format, is_channels_last_strides_2d, is_channels_last_strides_3d,
    is_contiguous_for_format, suggest_memory_format, DType, Device, FireError, FireResult,
    MemoryFormat, Shape, Strides,
};

use crate::autograd::{is_grad_enabled, is_inference_mode, no_grad, GradNode, SavedSlot};
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::storage::Storage;
use crate::tensor::{checked_byte_len, Tensor};

/// Snapshot of a tensor's underlying untyped storage metadata (matching
/// `torch.Tensor.untyped_storage()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UntypedStorageInfo {
    pub nbytes: usize,
    pub device: Device,
    pub data_ptr: usize,
    pub is_pinned: bool,
}

/// Computes the minimum number of storage elements required to index `(dims, strides)` starting at
/// `storage_offset` (`0` when `dims` has zero elements; `storage_offset + 1 + sum((d_i - 1) * s_i)`
/// otherwise), with checked arithmetic.
fn required_storage_elems(
    dims: &[usize],
    strides: &[usize],
    storage_offset: usize,
    op: &str,
) -> FireResult<usize> {
    if dims.len() != strides.len() {
        return Err(FireError::InvalidArgument(format!(
            "{op}(): dims length ({}) must match strides length ({})",
            dims.len(),
            strides.len()
        )));
    }
    let shape = Shape::try_new(dims)?;
    let numel = shape.checked_numel()?;
    if numel == 0 {
        return Ok(0);
    }
    let mut max_idx = storage_offset;
    for (&d, &s) in dims.iter().zip(strides.iter()) {
        let span = d.saturating_sub(1).checked_mul(s).ok_or_else(|| {
            FireError::InvalidArgument(format!("{op}(): stride span overflow for dims {dims:?}"))
        })?;
        max_idx = max_idx.checked_add(span).ok_or_else(|| {
            FireError::InvalidArgument(format!("{op}(): storage index overflow for dims {dims:?}"))
        })?;
    }
    max_idx.checked_add(1).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{op}(): storage element count overflow for dims {dims:?}"
        ))
    })
}

/// Clones `t` while preserving its exact storage capacity, strides, and `storage_offset` when it
/// has no internal memory overlap (zero CPU fallback on GPU backends), falling back to a dense
/// contiguous clone for overlapping views.
fn clone_preserve_strides_for_scatter(t: &Tensor) -> FireResult<Tensor> {
    if t.is_dense_packed() || t.has_internal_overlap() {
        return no_grad(|| t.clone_tensor());
    }
    let dev = t.device();
    let cloned_buf = t
        .storage()
        .with_buffer(|buf| buf.copy_to_device_async(dev, false))?;
    Ok(Tensor::from_buffer_with_layout_and_grad(
        cloned_buf,
        t.shape().clone(),
        t.strides().clone(),
        t.storage_offset(),
        t.dtype(),
        None,
    ))
}

/// Builds a 1-D `I64` (or `I32` when storage fits) index tensor mapping each logical flat index
/// of `(shape, strides, offset)` to its physical storage slot.
fn build_physical_indices(
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    storage_numel: usize,
    device: Device,
) -> FireResult<Tensor> {
    let numel = shape.numel();
    if device == Device::Meta {
        let dt = if storage_numel <= i32::MAX as usize {
            DType::I32
        } else {
            DType::I64
        };
        return Tensor::zeros(&[numel], dt, Device::Meta);
    }
    if storage_numel <= i32::MAX as usize {
        let mut idx = Vec::with_capacity(numel);
        for flat in 0..numel {
            idx.push(strides.offset_for_flat(shape, offset, flat) as i32);
        }
        Tensor::from_i32(&idx, &[numel], device)
    } else {
        let mut idx = Vec::with_capacity(numel);
        for flat in 0..numel {
            let pos =
                i64::try_from(strides.offset_for_flat(shape, offset, flat)).map_err(|_| {
                    FireError::InvalidArgument(
                        "as_strided_scatter backward: physical index overflows i64".into(),
                    )
                })?;
            idx.push(pos);
        }
        Tensor::from_i64(&idx, &[numel], device)
    }
}

struct ToMemoryFormatBackward {
    input: SavedSlot<Tensor>,
    input_format: MemoryFormat,
}

impl GradNode for ToMemoryFormatBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let g = if self.input_format == MemoryFormat::Preserve {
            grad_output.clone()
        } else {
            grad_output.to_memory_format(self.input_format)?
        };
        Ok(vec![Some(g)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

/// Analytical reverse-mode autograd node for [`Tensor::as_strided_scatter`].
///
/// Propagates `grad_self` with zeros scattered into the overwritten view indices and `grad_src`
/// gathered from the same strided view, supporting contiguous, transposed/offset, complex, and
/// higher-order (`create_graph = true`) differentiation.
struct AsStridedScatterBackward {
    inputs: SavedSlot<Vec<Tensor>>,
    self_req: bool,
    src_req: bool,
    out_shape: Shape,
    out_strides: Strides,
    out_offset: usize,
    out_storage_numel: usize,
    view_shape: Shape,
    view_strides: Strides,
    view_offset: usize,
}

impl AsStridedScatterBackward {
    fn backward_real(&self, grad_real: &Tensor) -> FireResult<(Option<Tensor>, Option<Tensor>)> {
        let dt = grad_real.dtype();
        let dev = grad_real.device();

        if self.view_shape.numel() == 0 {
            let g_self = self.self_req.then(|| grad_real.clone());
            let g_src = if self.src_req {
                Some(Tensor::zeros(self.view_shape.dims(), dt, dev)?)
            } else {
                None
            };
            return Ok((g_self, g_src));
        }

        if self.out_shape.numel() == 0 {
            let g_self = if self.self_req {
                Some(Tensor::zeros(self.out_shape.dims(), dt, dev)?)
            } else {
                None
            };
            let g_src = if self.src_req {
                Some(Tensor::zeros(self.view_shape.dims(), dt, dev)?)
            } else {
                None
            };
            return Ok((g_self, g_src));
        }

        let is_dense = self.out_offset == 0
            && self.out_strides.is_contiguous(&self.out_shape)
            && self.out_shape.numel() == self.out_storage_numel;

        if is_dense {
            let grad_c = grad_real.contiguous()?;
            let g_self = if self.self_req {
                let zeros_src = Tensor::zeros(self.view_shape.dims(), dt, dev)?;
                Some(grad_c.as_strided_scatter(
                    &zeros_src,
                    self.view_shape.dims(),
                    self.view_strides.as_slice(),
                    Some(self.view_offset),
                )?)
            } else {
                None
            };
            let g_src = if self.src_req {
                Some(
                    grad_c
                        .as_strided(
                            self.view_shape.dims(),
                            self.view_strides.as_slice(),
                            Some(self.view_offset),
                        )?
                        .contiguous()?,
                )
            } else {
                None
            };
            return Ok((g_self, g_src));
        }

        let in_phys = build_physical_indices(
            &self.out_shape,
            &self.out_strides,
            self.out_offset,
            self.out_storage_numel,
            dev,
        )?;
        let grad_flat = grad_real.reshape(&[self.out_shape.numel()])?;
        let grad_storage = Tensor::zeros(&[self.out_storage_numel], dt, dev)?
            .scatter_add(0, &in_phys, &grad_flat)?;

        let g_src = if self.src_req {
            Some(
                grad_storage
                    .as_strided(
                        self.view_shape.dims(),
                        self.view_strides.as_slice(),
                        Some(self.view_offset),
                    )?
                    .contiguous()?,
            )
        } else {
            None
        };

        let g_self = if self.self_req {
            let zeros_src = Tensor::zeros(self.view_shape.dims(), dt, dev)?;
            let zeroed_storage = grad_storage.as_strided_scatter(
                &zeros_src,
                self.view_shape.dims(),
                self.view_strides.as_slice(),
                Some(self.view_offset),
            )?;
            Some(
                zeroed_storage
                    .as_strided(
                        self.out_shape.dims(),
                        self.out_strides.as_slice(),
                        Some(self.out_offset),
                    )?
                    .contiguous()?,
            )
        } else {
            None
        };

        Ok((g_self, g_src))
    }
}

impl GradNode for AsStridedScatterBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.inputs.with_ref(Clone::clone).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        if grad_output.dtype().is_complex() {
            let (re_self, re_src) = self.backward_real(&grad_output.real()?)?;
            let (im_self, im_src) = self.backward_real(&grad_output.imag()?)?;
            let g_self = match (re_self, im_self) {
                (Some(r), Some(i)) => Some(crate::ops::complex_fft::complex(&r, &i)?),
                _ => None,
            };
            let g_src = match (re_src, im_src) {
                (Some(r), Some(i)) => Some(crate::ops::complex_fft::complex(&r, &i)?),
                _ => None,
            };
            return Ok(vec![g_self, g_src]);
        }
        let (g_self, g_src) = self.backward_real(grad_output)?;
        Ok(vec![g_self, g_src])
    }

    fn release_variables(&self) {
        self.inputs.release();
    }
}

impl Tensor {
    /// Returns metadata describing this tensor's backing untyped storage (`nbytes`, `device`,
    /// base `data_ptr`, and `is_pinned`), matching `torch.Tensor.untyped_storage()`.
    pub fn untyped_storage_info(&self) -> UntypedStorageInfo {
        let storage = self.storage();
        storage
            .with_buffer(|buf| {
                let data_ptr = match buf {
                    StorageBuffer::Cpu(b) => {
                        if b.is_empty() {
                            0
                        } else {
                            b.as_ptr() as usize
                        }
                    }
                    StorageBuffer::Cuda(b) => b.device_ptr() as usize,
                    StorageBuffer::Rocm(b) => b.device_addr() as usize,
                    StorageBuffer::Igpu(b) => {
                        if b.is_empty() {
                            0
                        } else {
                            b.raw_handle()
                        }
                    }
                    StorageBuffer::Meta { .. } => 0,
                };
                Ok(UntypedStorageInfo {
                    nbytes: buf.byte_len(),
                    device: buf.device(),
                    data_ptr,
                    is_pinned: buf.is_pinned(),
                })
            })
            .unwrap_or_else(|_| UntypedStorageInfo {
                nbytes: storage.byte_len(),
                device: self.device(),
                data_ptr: 0,
                is_pinned: self.is_pinned(),
            })
    }

    /// Returns the raw memory address of element 0 (including `storage_offset`) across CPU,
    /// CUDA, ROCm, and Meta tensors, returning `0` for `Device::Meta` and empty backing storages,
    /// and `DeviceMismatch` for OpenCL iGPU buffer handles.
    pub fn raw_data_ptr(&self) -> FireResult<usize> {
        let base_ptr = self.storage().with_buffer(|buf| match buf {
            StorageBuffer::Cpu(b) => Ok(if b.is_empty() { 0 } else { b.as_ptr() as usize }),
            StorageBuffer::Cuda(b) => Ok(b.device_ptr() as usize),
            StorageBuffer::Rocm(b) => Ok(b.device_addr() as usize),
            StorageBuffer::Meta { .. } => Ok(0),
            StorageBuffer::Igpu(_) => Err(FireError::DeviceMismatch(
                "data_ptr() is not supported for OpenCL buffer handles".into(),
            )),
        })?;
        if base_ptr == 0 {
            return Ok(0);
        }
        let byte_off = checked_byte_len(self.storage_offset(), self.dtype())?;
        base_ptr
            .checked_add(byte_off)
            .ok_or_else(|| FireError::OutOfBounds("raw_data_ptr(): pointer offset overflow".into()))
    }

    /// Returns `true` if this tensor's strides are contiguous under `fmt` (matching PyTorch
    /// `Tensor.is_contiguous(memory_format=fmt)`).
    #[inline]
    pub fn is_contiguous_format(&self, fmt: MemoryFormat) -> bool {
        is_contiguous_for_format(self.dims(), self.strides(), fmt)
    }

    /// Converts this tensor to the requested [`MemoryFormat`] with reverse-mode autograd support.
    ///
    /// - `Preserve`: returns `self.clone()` keeping the existing layout.
    /// - `Contiguous`: materializes dense C-contiguous layout if not already canonically packed.
    /// - `ChannelsLast` / `ChannelsLast3d`: validates rank 4 / 5 and materializes physical NHWC /
    ///   NDHWC storage with exact logical element values and target physical strides (zero CPU
    ///   fallback across CPU, OpenCL iGPU, CUDA, ROCm, and Meta).
    pub fn to_memory_format(&self, fmt: MemoryFormat) -> FireResult<Self> {
        if fmt == MemoryFormat::Preserve {
            return Ok(self.clone());
        }
        let target_strides = compute_strides_for_memory_format(self.dims(), fmt)?;
        let expected_bytes = checked_byte_len(self.numel(), self.dtype())?;
        if self.strides() == &target_strides
            && self.storage_offset() == 0
            && self.storage().byte_len() == expected_bytes
        {
            return Ok(self.clone());
        }

        let buf = if self.numel() == 0 {
            StorageBuffer::alloc_zeroed(self.device(), 0)?
        } else {
            match fmt {
                MemoryFormat::Contiguous | MemoryFormat::Preserve => {
                    self.with_view(fire_backend::materialize_contiguous)?
                }
                MemoryFormat::ChannelsLast => {
                    let nhwc = no_grad(|| self.permute(&[0, 2, 3, 1]))?;
                    nhwc.with_view(fire_backend::materialize_contiguous)?
                }
                MemoryFormat::ChannelsLast3d => {
                    let ndhwc = no_grad(|| self.permute(&[0, 2, 3, 4, 1]))?;
                    ndhwc.with_view(fire_backend::materialize_contiguous)?
                }
            }
        };

        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().supports_autograd() {
                let input_format = if is_channels_last_strides_2d(self.dims(), self.strides()) {
                    MemoryFormat::ChannelsLast
                } else if is_channels_last_strides_3d(self.dims(), self.strides()) {
                    MemoryFormat::ChannelsLast3d
                } else if self.is_contiguous() {
                    MemoryFormat::Contiguous
                } else {
                    MemoryFormat::Preserve
                };
                Some(Arc::new(ToMemoryFormatBackward {
                    input: SavedSlot::new(self.clone()),
                    input_format,
                }))
            } else {
                None
            };

        Ok(Self::from_buffer_with_layout_and_grad(
            buf,
            self.shape().clone(),
            target_strides,
            0,
            self.dtype(),
            grad_fn,
        ))
    }

    /// Allocates a safely zeroed tensor with explicit `dims` and `strides` on `device`
    /// (matching `torch.empty_strided`), sizing backing storage to `1 + sum((d_i - 1) * s_i)`
    /// elements when `numel > 0`, or `0` elements when any dimension is `0`.
    pub fn empty_strided(
        dims: &[usize],
        strides: &[usize],
        dtype: DType,
        device: Device,
    ) -> FireResult<Self> {
        let shape = Shape::try_new(dims)?;
        let storage_elems = required_storage_elems(dims, strides, 0, "empty_strided")?;
        let byte_len = checked_byte_len(storage_elems, dtype)?;
        let buf = StorageBuffer::alloc_zeroed(device, byte_len)?;
        Ok(Self::from_buffer_with_layout_and_grad(
            buf,
            shape,
            Strides::new(strides),
            0,
            dtype,
            None,
        ))
    }

    /// Allocates a safely zeroed strided tensor inheriting `self`'s dtype and device by default
    /// (matching `torch.Tensor.new_empty_strided`).
    pub fn new_empty_strided(
        &self,
        dims: &[usize],
        strides: &[usize],
        dtype: Option<DType>,
        device: Option<Device>,
    ) -> FireResult<Self> {
        Self::empty_strided(
            dims,
            strides,
            dtype.unwrap_or_else(|| self.dtype()),
            device.unwrap_or_else(|| self.device()),
        )
    }

    /// Allocates a safely zeroed tensor of logical shape `dims` whose physical memory ordering
    /// follows `physical_layout` (a permutation of `0..dims.len()`, matching
    /// `torch.empty_permuted`).
    pub fn empty_permuted(
        dims: &[usize],
        physical_layout: &[usize],
        dtype: DType,
        device: Device,
    ) -> FireResult<Self> {
        let rank = dims.len();
        if physical_layout.len() != rank {
            return Err(FireError::InvalidArgument(format!(
                "empty_permuted(): dims length ({rank}) must match physical_layout length ({})",
                physical_layout.len()
            )));
        }
        let mut seen = vec![false; rank];
        let mut phys_dims = Vec::with_capacity(rank);
        for (i, &axis) in physical_layout.iter().enumerate() {
            if axis >= rank {
                return Err(FireError::InvalidArgument(format!(
                    "empty_permuted(): physical_layout[{i}] = {axis} out of range for rank {rank}"
                )));
            }
            if seen[axis] {
                return Err(FireError::InvalidArgument(format!(
                    "empty_permuted(): duplicate axis {axis} in physical_layout {physical_layout:?}"
                )));
            }
            seen[axis] = true;
            phys_dims.push(dims[axis]);
        }
        let phys_strides = compute_strides_for_memory_format(&phys_dims, MemoryFormat::Contiguous)?;
        let mut strides = vec![0usize; rank];
        for (i, &axis) in physical_layout.iter().enumerate() {
            strides[axis] = phys_strides.as_slice()[i];
        }
        Self::empty_strided(dims, &strides, dtype, device)
    }

    /// Clears a leaf tensor's stale `.grad` when an in-place metadata or storage mutation changes
    /// `self.shape()` so `.grad` no longer matches `self.shape()`.
    fn clear_mismatched_leaf_grad(&self) {
        if self.is_leaf() && self.grad().is_some_and(|g| g.shape() != self.shape()) {
            self.zero_grad();
        }
    }

    /// In-place view metadata mutation updating `self`'s shape, strides, and optional
    /// `storage_offset` within its backing storage (matching `torch.Tensor.as_strided_`).
    ///
    /// Rejects inference tensors outside `inference_mode()`, non-leaf tensors with a `grad_fn`
    /// while grad is disabled, leaf (or view-of-leaf) `requires_grad` tensors under grad mode, and
    /// out-of-bounds layouts; preserves autograd for non-leaf tensors under grad mode, clears
    /// stale leaf `.grad` on shape change under `no_grad()`, and bumps `storage_version()` by 1.
    pub fn as_strided_(
        &mut self,
        dims: &[usize],
        strides: &[usize],
        storage_offset: Option<usize>,
    ) -> FireResult<()> {
        if self.is_inference() && !is_inference_mode() {
            return Err(FireError::InvalidArgument(
                "Inplace update to inference tensor outside InferenceMode is not allowed in as_strided_"
                    .into(),
            ));
        }
        if !is_grad_enabled() && self.has_grad_fn() {
            return Err(FireError::InvalidArgument(
                "as_strided_: cannot mutate a non-leaf tensor with a grad_fn while grad is disabled"
                    .into(),
            ));
        }
        if is_grad_enabled() && self.is_leaf() && self.requires_grad() {
            return Err(FireError::InvalidArgument(
                "a leaf Variable that requires grad is being used in an in-place operation (as_strided_)"
                    .into(),
            ));
        }
        if is_grad_enabled() && self.view_base_is_leaf_req_grad() {
            return Err(FireError::InvalidArgument(
                "a view of a leaf Variable that requires grad is being used in an in-place operation (as_strided_)"
                    .into(),
            ));
        }
        let next = self.as_strided(dims, strides, storage_offset)?;
        self.apply_inplace_view_metadata_with_offset(
            next.shape().clone(),
            next.strides().clone(),
            next.storage_offset(),
            next.grad_fn(),
        )?;
        self.clear_mismatched_leaf_grad();
        Ok(())
    }

    /// Out-of-place inverse of [`Tensor::as_strided`]: clones `self` and scatters `src` into the
    /// strided subview `(dims, strides, storage_offset)` of the clone (matching
    /// `torch.as_strided_scatter`), with analytical reverse-mode autograd for both `self` and `src`.
    pub fn as_strided_scatter(
        &self,
        src: &Tensor,
        dims: &[usize],
        strides: &[usize],
        storage_offset: Option<usize>,
    ) -> FireResult<Self> {
        validate_same_device("as_strided_scatter", self, src)?;
        validate_same_dtype("as_strided_scatter", self, src)?;
        if dims.len() != strides.len() {
            return Err(FireError::InvalidArgument(format!(
                "as_strided_scatter(): dims length ({}) must match strides length ({})",
                dims.len(),
                strides.len()
            )));
        }
        let target_shape = Shape::try_new(dims)?;
        if src.shape() != &target_shape {
            return Err(FireError::ShapeMismatch(format!(
                "as_strided_scatter(): expected src shape {target_shape}, got {}",
                src.shape()
            )));
        }

        let out = clone_preserve_strides_for_scatter(self)?;
        let eff_offset = storage_offset.unwrap_or_else(|| out.storage_offset());
        no_grad(|| -> FireResult<()> {
            let slice = out.as_strided(dims, strides, Some(eff_offset))?;
            slice.copy_(src)
        })?;

        let self_req = self.requires_grad();
        let src_req = src.requires_grad();
        if is_grad_enabled() && self.dtype().supports_autograd() && (self_req || src_req) {
            let grad_fn: Arc<dyn GradNode> = Arc::new(AsStridedScatterBackward {
                inputs: SavedSlot::new(vec![self.clone(), src.clone()]),
                self_req,
                src_req,
                out_shape: out.shape().clone(),
                out_strides: out.strides().clone(),
                out_offset: out.storage_offset(),
                out_storage_numel: out.storage_numel(),
                view_shape: target_shape,
                view_strides: Strides::new(strides),
                view_offset: eff_offset,
            });
            return Ok(out.attach_grad_fn(grad_fn));
        }

        Ok(out)
    }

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

#[cfg(test)]
mod tests {
    use fire_backend::StorageBuffer;
    use fire_types::{
        is_channels_last_strides_2d, is_channels_last_strides_3d, suggest_memory_format, DType,
        Device, FireError, FireResult, MemoryFormat, Shape, Strides,
    };

    use crate::autograd::{grad_ext, inference_mode, no_grad};
    use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
    use crate::storage::Storage;
    use crate::tensor::Tensor;

    fn assert_close_f32(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn storage_mut_untyped_storage_info_cpu_pinned_views_and_meta() -> FireResult<()> {
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?;
        let info = x.untyped_storage_info();
        assert_eq!(info.nbytes, 24);
        assert_eq!(info.device, Device::Cpu);
        assert_eq!(info.data_ptr, x.cpu_data_ptr()?);
        assert_ne!(info.data_ptr, 0);
        assert!(!info.is_pinned);

        // Offset view shares the exact same untyped storage base pointer and byte size.
        let view = x.narrow(0, 1, 1)?;
        assert_eq!(view.untyped_storage_info(), info);
        assert_eq!(view.cpu_data_ptr()?, info.data_ptr + 12);

        // Pinned CPU tensor reports is_pinned == true.
        let pinned = x.pin_memory()?;
        let p_info = pinned.untyped_storage_info();
        assert_eq!(p_info.nbytes, 24);
        assert_eq!(p_info.device, Device::Cpu);
        assert!(p_info.is_pinned);
        assert_ne!(p_info.data_ptr, 0);

        // Empty CPU & Meta tensors report data_ptr == 0.
        let empty_cpu = Tensor::empty(&[0, 3], DType::F32, Device::Cpu)?;
        assert_eq!(empty_cpu.untyped_storage_info().nbytes, 0);
        assert_eq!(empty_cpu.untyped_storage_info().data_ptr, 0);

        let meta = Tensor::empty(&[2, 3], DType::F32, Device::Meta)?;
        let m_info = meta.untyped_storage_info();
        assert_eq!(m_info.nbytes, 24);
        assert_eq!(m_info.device, Device::Meta);
        assert_eq!(m_info.data_ptr, 0);
        assert!(!m_info.is_pinned);
        Ok(())
    }

    #[test]
    fn storage_mut_memory_format_conversion_c1_edge_cases_and_gradcheck() -> FireResult<()> {
        // 1. Standard 4D [2, 3, 2, 2]: NCHW <-> NHWC physical layout & logical values
        let vals: Vec<f32> = (0..24).map(|v| v as f32 * 0.25 - 1.5).collect();
        let x = Tensor::from_f32(&vals, &[2, 3, 2, 2], Device::Cpu)?;
        assert!(x.is_contiguous_format(MemoryFormat::Contiguous));
        assert!(!x.is_contiguous_format(MemoryFormat::ChannelsLast));

        let cl = x.to_memory_format(MemoryFormat::ChannelsLast)?;
        assert_eq!(cl.dims(), &[2, 3, 2, 2]);
        assert_eq!(cl.strides().as_slice(), &[12, 1, 6, 3]);
        assert!(!cl.is_view());
        assert!(!cl.is_contiguous_format(MemoryFormat::Contiguous));
        assert!(cl.is_contiguous_format(MemoryFormat::ChannelsLast));
        assert_close_f32("cl logical", &cl.to_f32_vec()?, &vals, 1e-6);

        // Verify physical NHWC buffer order directly
        let phys = cl.storage().with_buffer(StorageBuffer::copy_to_host_f32)?;
        // n=0, h=0, w=0 -> c=0,1,2 -> logical indices 0, 4, 8
        assert_close_f32(
            "cl physical prefix",
            &phys[0..6],
            &[vals[0], vals[4], vals[8], vals[1], vals[5], vals[9]],
            1e-6,
        );

        // Preserve keeps ChannelsLast format without copying
        let preserved = cl.to_memory_format(MemoryFormat::Preserve)?;
        assert_eq!(preserved.storage_id(), cl.storage_id());
        assert_eq!(preserved.strides().as_slice(), &[12, 1, 6, 3]);

        // Converting back to Contiguous restores NCHW strides & exact values
        let back = cl.to_memory_format(MemoryFormat::Contiguous)?;
        assert_eq!(back.strides().as_slice(), &[12, 4, 2, 1]);
        assert!(back.is_contiguous_format(MemoryFormat::Contiguous));
        assert_close_f32("back logical", &back.to_f32_vec()?, &vals, 1e-6);

        // 2. ChannelsLast C == 1 edge case: [2, 1, 3, 4]
        let c1_vals: Vec<f32> = (0..24).map(|v| v as f32).collect();
        let c1 = Tensor::from_f32(&c1_vals, &[2, 1, 3, 4], Device::Cpu)?;
        assert_eq!(c1.strides().as_slice(), &[12, 12, 4, 1]);
        assert!(c1.is_contiguous_format(MemoryFormat::Contiguous));
        assert!(c1.is_contiguous_format(MemoryFormat::ChannelsLast));
        assert!(!is_channels_last_strides_2d(c1.dims(), c1.strides()));

        let c1_cl = c1.to_memory_format(MemoryFormat::ChannelsLast)?;
        assert_eq!(c1_cl.strides().as_slice(), &[12, 1, 4, 1]);
        assert!(c1_cl.is_contiguous_format(MemoryFormat::ChannelsLast));
        assert!(c1_cl.is_contiguous_format(MemoryFormat::Contiguous));
        assert!(is_channels_last_strides_2d(c1_cl.dims(), c1_cl.strides()));
        assert_close_f32("c1_cl logical", &c1_cl.to_f32_vec()?, &c1_vals, 1e-6);

        // H == 1, W == 1 and ambiguous N111 edge cases
        let hw1 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3, 1, 1], Device::Cpu)?;
        let hw1_cl = hw1.to_memory_format(MemoryFormat::ChannelsLast)?;
        assert_eq!(hw1_cl.strides().as_slice(), &[3, 1, 3, 3]);
        assert!(is_channels_last_strides_2d(hw1_cl.dims(), hw1_cl.strides()));
        assert_close_f32(
            "hw1_cl",
            &hw1_cl.to_f32_vec()?,
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            1e-6,
        );

        let n111 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4, 1, 1, 1], Device::Cpu)?;
        let n111_cl = n111.to_memory_format(MemoryFormat::ChannelsLast)?;
        assert_eq!(n111_cl.strides().as_slice(), &[1, 1, 1, 1]);
        assert!(!is_channels_last_strides_2d(
            n111_cl.dims(),
            n111_cl.strides()
        ));
        assert!(n111_cl.is_contiguous_format(MemoryFormat::ChannelsLast));

        // 3. ChannelsLast3d [2, 3, 2, 2, 2] & C == 1 [2, 1, 2, 3, 2]
        let vals5: Vec<f32> = (0..48).map(|v| v as f32 * 0.1).collect();
        let x5 = Tensor::from_f32(&vals5, &[2, 3, 2, 2, 2], Device::Cpu)?;
        let cl5 = x5.to_memory_format(MemoryFormat::ChannelsLast3d)?;
        assert_eq!(cl5.strides().as_slice(), &[24, 1, 12, 6, 3]);
        assert!(cl5.is_contiguous_format(MemoryFormat::ChannelsLast3d));
        assert!(!cl5.is_contiguous_format(MemoryFormat::Contiguous));
        assert_close_f32("cl5 logical", &cl5.to_f32_vec()?, &vals5, 1e-6);

        let c1_5d = Tensor::from_f32(&vals[..24], &[2, 1, 2, 3, 2], Device::Cpu)?;
        let c1_5d_cl = c1_5d.to_memory_format(MemoryFormat::ChannelsLast3d)?;
        assert_eq!(c1_5d_cl.strides().as_slice(), &[12, 1, 6, 2, 1]);
        assert!(is_channels_last_strides_3d(
            c1_5d_cl.dims(),
            c1_5d_cl.strides()
        ));
        assert_close_f32("c1_5d_cl logical", &c1_5d_cl.to_f32_vec()?, &vals, 1e-6);

        // 4. Meta & zero-sized tensors & rank errors
        let meta4 = Tensor::empty(&[2, 3, 4, 5], DType::F32, Device::Meta)?;
        let meta4_cl = meta4.to_memory_format(MemoryFormat::ChannelsLast)?;
        assert_eq!(meta4_cl.device(), Device::Meta);
        assert_eq!(meta4_cl.strides().as_slice(), &[60, 1, 15, 3]);
        assert!(meta4_cl.is_contiguous_format(MemoryFormat::ChannelsLast));

        let zero_c = Tensor::empty(&[2, 0, 3, 4], DType::F32, Device::Cpu)?;
        let zero_c_cl = zero_c.to_memory_format(MemoryFormat::ChannelsLast)?;
        assert_eq!(zero_c_cl.strides().as_slice(), &[0, 1, 0, 0]);
        assert!(zero_c_cl.is_contiguous_format(MemoryFormat::ChannelsLast));

        let t2d = Tensor::zeros(&[2, 3], DType::F32, Device::Cpu)?;
        assert!(matches!(
            t2d.to_memory_format(MemoryFormat::ChannelsLast),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            x.to_memory_format(MemoryFormat::ChannelsLast3d),
            Err(FireError::InvalidArgument(_))
        ));

        // 5. F64 gradcheck on to_memory_format (ChannelsLast & ChannelsLast3d) + 2nd-order autograd
        let d4_vals: Vec<f64> = (0..24).map(|i| (i as f64) * 0.13 - 0.7).collect();
        let x4_f64 =
            Tensor::from_f64(&d4_vals, &[2, 3, 2, 2], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |xs| {
                let cl_t = xs[0].to_memory_format(MemoryFormat::ChannelsLast)?;
                cl_t.mul(&cl_t)?.add(&cl_t)
            },
            &[&x4_f64],
            GradcheckConfig::default(),
        )?;

        let d5_vals: Vec<f64> = (0..24).map(|i| (i as f64) * 0.11 - 0.5).collect();
        let x5_f64 =
            Tensor::from_f64(&d5_vals, &[1, 3, 2, 2, 2], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |xs| {
                let cl_t = xs[0].to_memory_format(MemoryFormat::ChannelsLast3d)?;
                cl_t.mul(&cl_t)
            },
            &[&x5_f64],
            GradcheckConfig::default(),
        )?;

        // 2nd-order create_graph check
        let y_cl = x4_f64.to_memory_format(MemoryFormat::ChannelsLast)?;
        let loss = y_cl.mul(&y_cl)?.sum_dims(&[], false)?;
        let g1 = grad_ext(
            &[loss],
            std::slice::from_ref(&x4_f64),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("g1");
        assert!(g1.requires_grad());
        let g2 = grad_ext(
            &[g1.sum_dims(&[], false)?],
            std::slice::from_ref(&x4_f64),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("g2");
        for &v in &g2.to_f64_vec()? {
            assert!((v - 2.0).abs() < 1e-12, "expected 2.0, got {v}");
        }
        Ok(())
    }

    #[test]
    fn storage_mut_empty_strided_new_empty_strided_and_empty_permuted() -> FireResult<()> {
        // Exact required storage: 1 + (2-1)*10 + (3-1)*2 = 15 elements => 60 bytes for F32
        let t = Tensor::empty_strided(&[2, 3], &[10, 2], DType::F32, Device::Cpu)?;
        assert_eq!(t.dims(), &[2, 3]);
        assert_eq!(t.strides().as_slice(), &[10, 2]);
        assert_eq!(t.untyped_storage_info().nbytes, 15 * 4);
        assert!(!t.is_view());

        // Zero-sized dim allocates 0 bytes
        let z = Tensor::empty_strided(&[2, 0, 3], &[10, 5, 1], DType::F64, Device::Cpu)?;
        assert_eq!(z.untyped_storage_info().nbytes, 0);

        // 0-D scalar allocates 1 element
        let sc = Tensor::empty_strided(&[], &[], DType::F64, Device::Cpu)?;
        assert_eq!(sc.dims(), &[] as &[usize]);
        assert_eq!(sc.untyped_storage_info().nbytes, 8);

        // Zero-stride broadcast allocates 1 element
        let zs = Tensor::empty_strided(&[4, 5], &[0, 0], DType::I32, Device::Cpu)?;
        assert_eq!(zs.untyped_storage_info().nbytes, 4);

        // new_empty_strided inherits dtype & device, allows overrides
        let base = Tensor::zeros(&[2], DType::F64, Device::Cpu)?;
        let inherited = base.new_empty_strided(&[2, 2], &[4, 1], None, None)?;
        assert_eq!(inherited.dtype(), DType::F64);
        assert_eq!(inherited.device(), Device::Cpu);
        assert_eq!(inherited.untyped_storage_info().nbytes, 6 * 8);

        let overridden =
            base.new_empty_strided(&[3, 2], &[1, 3], Some(DType::I16), Some(Device::Meta))?;
        assert_eq!(overridden.dtype(), DType::I16);
        assert_eq!(overridden.device(), Device::Meta);
        assert_eq!(overridden.untyped_storage_info().nbytes, 6 * 2);

        // empty_permuted: NHWC layout [0, 2, 3, 1] on [2, 3, 4, 5] => strides [60, 1, 15, 3]
        let ep = Tensor::empty_permuted(&[2, 3, 4, 5], &[0, 2, 3, 1], DType::F32, Device::Cpu)?;
        assert_eq!(ep.dims(), &[2, 3, 4, 5]);
        assert_eq!(ep.strides().as_slice(), &[60, 1, 15, 3]);
        assert!(ep.is_contiguous_format(MemoryFormat::ChannelsLast));
        assert_eq!(ep.untyped_storage_info().nbytes, 120 * 4);

        // empty_permuted 3D [2, 3, 4] with [2, 0, 1] => phys [4, 2, 3] => phys_strides [6, 3, 1] => [3, 1, 6]
        let ep3 = Tensor::empty_permuted(&[2, 3, 4], &[2, 0, 1], DType::F32, Device::Cpu)?;
        assert_eq!(ep3.strides().as_slice(), &[3, 1, 6]);
        assert_eq!(ep3.untyped_storage_info().nbytes, 24 * 4);

        // Invalid permutations rejected
        assert!(matches!(
            Tensor::empty_permuted(&[2, 3], &[0, 0], DType::F32, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Tensor::empty_permuted(&[2, 3], &[0, 2], DType::F32, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Tensor::empty_permuted(&[2, 3], &[0], DType::F32, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Tensor::empty_strided(&[2, 3], &[1], DType::F32, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn storage_mut_as_strided_inplace_and_autograd_guards() -> FireResult<()> {
        let mut t = Tensor::from_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[6], Device::Cpu)?;
        let sid = t.storage_id();
        let v0 = t.storage_version();

        t.as_strided_(&[2, 2], &[2, 1], Some(1))?;
        assert_eq!(t.storage_id(), sid);
        assert_eq!(t.dims(), &[2, 2]);
        assert_eq!(t.strides().as_slice(), &[2, 1]);
        assert_eq!(t.storage_offset(), 1);
        assert_eq!(t.storage_version(), v0 + 1);
        assert_close_f32("as_strided_", &t.to_f32_vec()?, &[1.0, 2.0, 3.0, 4.0], 1e-6);

        // Out-of-bounds rejected without changing metadata or version
        let v1 = t.storage_version();
        assert!(matches!(
            t.as_strided_(&[3, 3], &[3, 1], Some(0)),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(t.storage_version(), v1);
        assert_eq!(t.dims(), &[2, 2]);

        // Leaf requiring grad is rejected under grad mode, allowed under no_grad
        let mut leaf =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?.with_requires_grad(true);
        assert!(matches!(
            leaf.as_strided_(&[2, 2], &[2, 1], Some(0)),
            Err(FireError::InvalidArgument(_))
        ));
        no_grad(|| leaf.as_strided_(&[2, 2], &[2, 1], Some(0)))?;
        assert_eq!(leaf.dims(), &[2, 2]);

        // Non-leaf requiring grad preserves autograd chain and retain_grad
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[6], Device::Cpu)?
            .with_requires_grad(true);
        let two = Tensor::full(&[6], 2.0, Device::Cpu)?;
        let mut y = x.mul(&two)?;
        y.retain_grad()?;
        y.as_strided_(&[2, 2], &[2, 1], Some(1))?;
        assert!(y.retains_grad());
        let w = Tensor::from_f32(&[1.0, 10.0, 100.0, 1000.0], &[2, 2], Device::Cpu)?;
        y.mul(&w)?.sum_dims(&[], false)?.backward()?;
        assert_close_f32(
            "nonleaf as_strided_ x.grad",
            &x.grad().expect("x.grad").to_f32_vec()?,
            &[0.0, 2.0, 20.0, 200.0, 2000.0, 0.0],
            1e-4,
        );
        assert_close_f32(
            "nonleaf as_strided_ y.grad",
            &y.grad().expect("y.grad").to_f32_vec()?,
            &[1.0, 10.0, 100.0, 1000.0],
            1e-4,
        );
        Ok(())
    }

    #[test]
    fn storage_mut_as_strided_scatter_forward_errors_and_f64_gradcheck() -> FireResult<()> {
        // 1. Forward correctness on contiguous tensor with non-zero offset and strided pattern
        let base = Tensor::from_f64(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            &[3, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let src = Tensor::from_f64(&[10.0, 20.0, 30.0, 40.0], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let v_base = base.storage_version();

        // Scatter into positions: offset=1, strides=[4, 2] => slots 1, 3, 5, 7
        let out = base.as_strided_scatter(&src, &[2, 2], &[4, 2], Some(1))?;
        assert_eq!(base.storage_version(), v_base);
        assert_eq!(
            out.to_f64_vec()?,
            vec![1.0, 10.0, 3.0, 20.0, 5.0, 30.0, 7.0, 40.0, 9.0]
        );

        // 2. F64 gradcheck on BOTH `self` and `src` simultaneously (contiguous self)
        gradcheck(
            |xs| xs[0].as_strided_scatter(&xs[1], &[2, 2], &[4, 2], Some(1)),
            &[&base, &src],
            GradcheckConfig::default(),
        )?;

        // 3. F64 gradcheck with non-contiguous transposed `self`
        let mat = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let src2 = Tensor::from_f64(&[9.0, 11.0], &[2], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |xs| {
                let tr = xs[0].transpose(0, 1)?;
                tr.as_strided_scatter(&xs[1], &[2], &[2], Some(1))
            },
            &[&mat, &src2],
            GradcheckConfig::default(),
        )?;

        // 4. 2nd-order autograd (create_graph = true)
        let sq = out.mul(&out)?.sum_dims(&[], false)?;
        let grads1 = grad_ext(
            &[sq],
            &[base.clone(), src.clone()],
            None,
            false,
            true,
            false,
        )?;
        let g1_base = grads1[0].clone().expect("g1_base");
        let g1_src = grads1[1].clone().expect("g1_src");
        assert!(g1_base.requires_grad());
        assert!(g1_src.requires_grad());
        let g2_base = grad_ext(
            &[g1_base.sum_dims(&[], false)?],
            std::slice::from_ref(&base),
            None,
            true,
            false,
            false,
        )?[0]
            .clone()
            .expect("g2_base");
        assert_eq!(
            g2_base.to_f64_vec()?,
            vec![2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0]
        );
        let g2_src = grad_ext(
            &[g1_src.sum_dims(&[], false)?],
            std::slice::from_ref(&src),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("g2_src");
        assert_eq!(g2_src.to_f64_vec()?, vec![2.0, 2.0, 2.0, 2.0]);

        // 5. Complex64 autograd, zero-element slice, and Meta support
        let c_base = Tensor::from_c64(
            &[(1.0, 2.0), (3.0, 4.0), (5.0, 6.0), (7.0, 8.0)],
            &[4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let c_src = Tensor::from_c64(&[(10.0, -1.0), (20.0, -2.0)], &[2], Device::Cpu)?
            .with_requires_grad(true);
        let c_out = c_base.as_strided_scatter(&c_src, &[2], &[2], Some(1))?;
        assert_eq!(
            c_out.to_c64_vec()?,
            vec![(1.0, 2.0), (10.0, -1.0), (5.0, 6.0), (20.0, -2.0)]
        );
        let c_go = Tensor::from_c64(
            &[(1.0, 0.5), (2.0, 1.5), (3.0, 2.5), (4.0, 3.5)],
            &[4],
            Device::Cpu,
        )?;
        c_out.backward_with_options(Some(c_go), false, false)?;
        assert_eq!(
            c_base.grad().expect("c_base.grad").to_c64_vec()?,
            vec![(1.0, 0.5), (0.0, 0.0), (3.0, 2.5), (0.0, 0.0)]
        );
        assert_eq!(
            c_src.grad().expect("c_src.grad").to_c64_vec()?,
            vec![(2.0, 1.5), (4.0, 3.5)]
        );

        let empty_src = Tensor::zeros(&[0], DType::F64, Device::Cpu)?.with_requires_grad(true);
        let empty_out = base.as_strided_scatter(&empty_src, &[0], &[1], Some(0))?;
        assert_eq!(empty_out.to_f64_vec()?, base.to_f64_vec()?);

        let meta_base = Tensor::empty(&[3, 3], DType::F32, Device::Meta)?;
        let meta_src = Tensor::empty(&[2, 2], DType::F32, Device::Meta)?;
        let meta_out = meta_base.as_strided_scatter(&meta_src, &[2, 2], &[4, 2], Some(1))?;
        assert_eq!(meta_out.device(), Device::Meta);
        assert_eq!(meta_out.dims(), &[3, 3]);

        // 6. Validation errors: overlapping destination view, shape mismatch, out of bounds
        assert!(matches!(
            base.as_strided_scatter(&src, &[2, 2], &[0, 1], Some(0)),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            base.as_strided_scatter(&src, &[2, 1], &[2, 1], Some(0)),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            base.as_strided_scatter(&src, &[2, 2], &[5, 5], Some(0)),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn storage_mut_resize_grow_shrink_prefix_preserve_and_guards() -> FireResult<()> {
        let mut t = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let sid0 = t.storage_id();
        let v0 = t.storage_version();

        // Shrink: reuses storage without freeing capacity and preserves prefix elements
        t.resize_(&[2], None)?;
        assert_eq!(t.dims(), &[2]);
        assert_eq!(t.strides().as_slice(), &[1]);
        assert_eq!(t.storage_id(), sid0);
        assert_eq!(t.untyped_storage_info().nbytes, 16);
        assert_eq!(t.storage_version(), v0 + 1);
        assert_close_f32("resize shrink", &t.to_f32_vec()?, &[1.0, 2.0], 1e-6);

        // Regrow within existing storage capacity restores elements 2 and 3
        t.resize_(&[4], None)?;
        assert_eq!(t.storage_id(), sid0);
        assert_eq!(t.storage_version(), v0 + 2);
        assert_close_f32(
            "resize regrow in capacity",
            &t.to_f32_vec()?,
            &[1.0, 2.0, 3.0, 4.0],
            1e-6,
        );

        // Grow beyond existing capacity allocates larger storage & preserves prefix bytes
        t.resize_(&[6], None)?;
        assert_ne!(t.storage_id(), sid0);
        assert_eq!(t.untyped_storage_info().nbytes, 24);
        assert_eq!(t.storage_version(), v0 + 3);
        assert_close_f32(
            "resize grow prefix",
            &t.to_f32_vec()?,
            &[1.0, 2.0, 3.0, 4.0, 0.0, 0.0],
            1e-6,
        );

        // resize_ with ChannelsLast & resize_as_ with Preserve
        t.resize_(&[1, 2, 2, 2], Some(MemoryFormat::ChannelsLast))?;
        assert_eq!(t.dims(), &[1, 2, 2, 2]);
        assert_eq!(t.strides().as_slice(), &[8, 1, 4, 2]);
        assert!(t.is_contiguous_format(MemoryFormat::ChannelsLast));

        let mut other = Tensor::zeros(&[2], DType::F32, Device::Cpu)?;
        other.resize_as_(&t, Some(MemoryFormat::Preserve))?;
        assert_eq!(other.dims(), &[1, 2, 2, 2]);
        assert_eq!(other.strides().as_slice(), &[8, 1, 4, 2]);
        assert_eq!(
            suggest_memory_format(other.dims(), other.strides()),
            MemoryFormat::ChannelsLast
        );

        // resize_ with ChannelsLast3d & Meta device
        let mut t5 = Tensor::zeros(&[2], DType::F32, Device::Cpu)?;
        t5.resize_(&[1, 2, 2, 2, 2], Some(MemoryFormat::ChannelsLast3d))?;
        assert_eq!(t5.strides().as_slice(), &[16, 1, 8, 4, 2]);
        assert!(t5.is_contiguous_format(MemoryFormat::ChannelsLast3d));

        let mut meta_r = Tensor::empty(&[2], DType::F32, Device::Meta)?;
        meta_r.resize_(&[2, 3, 4], None)?;
        assert_eq!(meta_r.device(), Device::Meta);
        assert_eq!(meta_r.dims(), &[2, 3, 4]);
        assert_eq!(meta_r.untyped_storage_info().nbytes, 24 * 4);

        // Preserve is rejected in resize_ directly
        assert!(matches!(
            other.resize_(&[2, 2], Some(MemoryFormat::Preserve)),
            Err(FireError::InvalidArgument(_))
        ));

        // Guard: requires_grad rejected under grad mode, allowed under no_grad
        let mut rg = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        assert!(matches!(
            rg.resize_(&[4], None),
            Err(FireError::InvalidArgument(_))
        ));
        no_grad(|| rg.resize_(&[4], None))?;
        assert_eq!(rg.dims(), &[4]);

        // Guard: non-base view rejected
        let base = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?;
        let mut view = base.narrow(0, 1, 2)?;
        assert!(matches!(
            view.resize_(&[8], None),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            view.resize_(&[2], None),
            Err(FireError::InvalidArgument(_))
        ));

        // Guard: read-only storage rejected
        let ro_storage =
            Storage::from_buffer_read_only(StorageBuffer::from_bytes(Device::Cpu, &[0u8; 16])?);
        let mut ro = Tensor::from_storage_with_meta(
            ro_storage,
            Shape::new(&[4]),
            Strides::new(&[1]),
            0,
            DType::F32,
        );
        assert!(matches!(
            ro.resize_(&[8], None),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn storage_mut_set_storage_rebinding_aliasing_and_checks() -> FireResult<()> {
        let src = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], &[6], Device::Cpu)?;
        let mut dst = Tensor::empty(&[0], DType::F32, Device::Cpu)?;
        let old_dst = dst.clone();
        let v_src0 = src.storage_version();
        let v_dst0 = dst.storage_version();

        dst.set_storage_(&src, 1, &[2, 2], Some(&[2, 1]))?;
        assert_eq!(dst.storage_id(), src.storage_id());
        assert_eq!(dst.dims(), &[2, 2]);
        assert_eq!(dst.strides().as_slice(), &[2, 1]);
        assert_eq!(dst.storage_offset(), 1);
        assert!(dst.is_view());
        assert_eq!(src.storage_version(), v_src0);
        assert_eq!(dst.storage_version(), v_src0);
        assert_eq!(old_dst.storage_version(), v_dst0 + 1);
        assert_close_f32(
            "set_storage_ values",
            &dst.to_f32_vec()?,
            &[20.0, 30.0, 40.0, 50.0],
            1e-6,
        );

        // Mutating through dst mutates src's shared storage
        dst.fill_(99.0)?;
        assert_close_f32(
            "shared mutation",
            &src.to_f32_vec()?,
            &[10.0, 99.0, 99.0, 99.0, 99.0, 60.0],
            1e-6,
        );

        // Default contiguous strides when strides == None and single bump on same storage
        let v_same = dst.storage_version();
        dst.set_storage_(&src, 2, &[2, 2], None)?;
        assert_eq!(dst.strides().as_slice(), &[2, 1]);
        assert_eq!(dst.storage_offset(), 2);
        assert_eq!(dst.storage_version(), v_same + 1);

        // Bounds, dtype, device, stride-rank, and autograd checks
        assert!(matches!(
            dst.set_storage_(&src, 3, &[2, 2], None),
            Err(FireError::OutOfBounds(_))
        ));
        let wrong_dt = Tensor::zeros(&[6], DType::F64, Device::Cpu)?;
        assert!(matches!(
            dst.set_storage_(&wrong_dt, 0, &[2], None),
            Err(FireError::DTypeMismatch(_))
        ));
        let wrong_dev = Tensor::zeros(&[6], DType::F32, Device::Meta)?;
        assert!(matches!(
            dst.set_storage_(&wrong_dev, 0, &[2], None),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            dst.set_storage_(&src, 0, &[2, 2], Some(&[1])),
            Err(FireError::InvalidArgument(_))
        ));

        let mut rg = Tensor::zeros(&[2], DType::F32, Device::Cpu)?.with_requires_grad(true);
        assert!(matches!(
            rg.set_storage_(&src, 0, &[2], None),
            Err(FireError::InvalidArgument(_))
        ));
        no_grad(|| rg.set_storage_(&src, 0, &[2], None))?;
        assert_eq!(rg.storage_id(), src.storage_id());
        Ok(())
    }

    #[test]
    fn storage_mut_r14_set_storage_version_inference_and_view_flags() -> FireResult<()> {
        // 1. Rebinding dst to src must NOT bump src's storage version or invalidate SavedTensor.
        let src =
            Tensor::from_f32(&[2.0, 3.0, 4.0, 5.0], &[4], Device::Cpu)?.with_requires_grad(true);
        let y = src.mul(&src)?.sum_dims(&[], false)?;
        let v_src0 = src.storage_version();

        let mut dst = Tensor::zeros(&[4], DType::F32, Device::Cpu)?;
        let old_dst = dst.clone();
        let v_dst0 = dst.storage_version();

        dst.set_storage_(&src, 0, &[4], None)?;
        assert_eq!(src.storage_version(), v_src0);
        assert_eq!(old_dst.storage_version(), v_dst0 + 1);
        assert!(dst.is_view());
        assert!(dst.view_base_is_leaf_req_grad());
        // Backward through src succeeds cleanly (no spurious VersionMismatch).
        y.backward()?;
        assert_close_f32(
            "src grad intact after set_storage_",
            &src.grad().expect("src.grad").to_f32_vec()?,
            &[4.0, 6.0, 8.0, 10.0],
            1e-5,
        );

        // 2. While bound to requires_grad leaf `src`, guarded in-place write on `dst` is rejected;
        //    rebinding to a different plain tensor clears stale `view_base_is_leaf_req_grad`.
        assert!(matches!(
            dst.add_scalar_(1.0),
            Err(FireError::InvalidArgument(_))
        ));
        let plain = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?;
        no_grad(|| dst.set_storage_(&plain, 0, &[4], None))?;
        assert!(dst.is_view());
        assert!(!dst.view_base_is_leaf_req_grad());
        dst.add_scalar_(6.0)?;
        assert_close_f32(
            "plain rebound add_scalar_",
            &plain.to_f32_vec()?,
            &[7.0, 8.0, 9.0, 10.0],
            1e-6,
        );

        // 3. Rebinding on same_storage preserves view_base_is_leaf_req_grad.
        let mut same_view = Tensor::zeros(&[4], DType::F32, Device::Cpu)?;
        same_view.set_storage_(&src, 0, &[4], None)?;
        let src_detached = src.detach();
        no_grad(|| same_view.set_storage_(&src_detached, 0, &[2, 2], None))?;
        assert!(same_view.is_view());
        assert!(same_view.view_base_is_leaf_req_grad());

        // 4. Inference guards on set_storage_:
        //    - source.is_inference() rejected outside inference_mode()
        //    - non-inference self rejected from binding to inference source even inside inference_mode()
        //    - inference self binding to inference source inside inference_mode() succeeds
        let inf_src =
            inference_mode(|| Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu))?;
        assert!(inf_src.is_inference());
        let mut normal_dst = Tensor::zeros(&[4], DType::F32, Device::Cpu)?;
        assert!(matches!(
            normal_dst.set_storage_(&inf_src, 0, &[4], None),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            inference_mode(|| normal_dst.set_storage_(&inf_src, 0, &[4], None)),
            Err(FireError::InvalidArgument(_))
        ));
        let mut inf_dst = inference_mode(|| Tensor::zeros(&[2], DType::F32, Device::Cpu))?;
        assert!(matches!(
            inf_dst.set_storage_(&inf_src, 0, &[4], None),
            Err(FireError::InvalidArgument(_))
        ));
        inference_mode(|| inf_dst.set_storage_(&inf_src, 0, &[2, 2], None))?;
        assert!(inf_dst.is_inference());
        assert_eq!(inf_dst.storage_id(), inf_src.storage_id());
        assert_eq!(inf_dst.dims(), &[2, 2]);
        Ok(())
    }

    #[test]
    fn storage_mut_r14_grad_fn_guards_and_leaf_stale_grad_clearing() -> FireResult<()> {
        // 1. Non-leaf tensor with grad_fn is unconditionally rejected in resize_ and set_storage_,
        //    and rejected under no_grad()/inference_mode() in as_strided_.
        let x =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?.with_requires_grad(true);
        let mut non_leaf = x.mul(&x)?;
        assert!(non_leaf.has_grad_fn());
        let src = Tensor::from_f32(&[5.0, 6.0, 7.0, 8.0, 9.0, 10.0], &[6], Device::Cpu)?;

        assert!(matches!(
            non_leaf.resize_(&[2, 2], None),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            no_grad(|| non_leaf.resize_(&[2, 2], None)),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            non_leaf.set_storage_(&src, 0, &[4], None),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            no_grad(|| non_leaf.set_storage_(&src, 0, &[4], None)),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            no_grad(|| non_leaf.as_strided_(&[2, 2], &[2, 1], Some(0))),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            inference_mode(|| non_leaf.as_strided_(&[2, 2], &[2, 1], Some(0))),
            Err(FireError::InvalidArgument(_))
        ));

        // 2. Mutating a leaf under no_grad() preserves .grad when shape is unchanged and clears
        //    stale .grad whenever target_shape differs.
        let mut leaf =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?.with_requires_grad(true);
        leaf.mul(&leaf)?.sum_dims(&[], false)?.backward()?;
        assert_eq!(leaf.grad().expect("initial grad").dims(), &[4]);

        // Same shape in resize_ preserves existing .grad
        no_grad(|| leaf.resize_(&[4], None))?;
        assert_eq!(leaf.grad().expect("preserved grad").dims(), &[4]);

        // Different shape in resize_ (shrink/reshape within capacity) clears stale .grad
        no_grad(|| leaf.resize_(&[2, 2], None))?;
        assert!(leaf.grad().is_none());

        // Subsequent backward on new shape succeeds cleanly
        leaf.mul(&leaf)?.sum_dims(&[], false)?.backward()?;
        assert_eq!(leaf.grad().expect("new [2,2] grad").dims(), &[2, 2]);

        // Different shape in resize_ (grow) clears stale .grad
        no_grad(|| leaf.resize_(&[6], None))?;
        assert!(leaf.grad().is_none());

        // Different shape in as_strided_ clears stale .grad
        leaf.mul(&leaf)?.sum_dims(&[], false)?.backward()?;
        assert_eq!(leaf.grad().expect("grad before as_strided_").dims(), &[6]);
        no_grad(|| leaf.as_strided_(&[2, 3], &[3, 1], Some(0)))?;
        assert!(leaf.grad().is_none());

        // Different shape in set_storage_ clears stale .grad
        leaf.mul(&leaf)?.sum_dims(&[], false)?.backward()?;
        assert_eq!(
            leaf.grad().expect("grad before set_storage_").dims(),
            &[2, 3]
        );
        no_grad(|| leaf.set_storage_(&src, 0, &[3, 2], None))?;
        assert!(leaf.grad().is_none());
        Ok(())
    }

    #[test]
    fn storage_mut_r14_resize_offset_shared_growth_o1_version_and_preserve() -> FireResult<()> {
        // 1. Non-zero storage_offset rejected by resize_ (both shrink and grow)
        let storage = Storage::from_buffer(StorageBuffer::from_bytes(Device::Cpu, &[0u8; 24])?);
        let mut off_t = Tensor::from_storage_with_meta(
            storage,
            Shape::new(&[4]),
            Strides::new(&[1]),
            1,
            DType::F32,
        );
        assert!(!off_t.is_view());
        assert_eq!(off_t.storage_offset(), 1);
        assert!(matches!(
            off_t.resize_(&[2], None),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            off_t.resize_(&[8], None),
            Err(FireError::InvalidArgument(_))
        ));

        let mut strided_off = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?;
        strided_off.as_strided_(&[2], &[1], Some(1))?;
        assert!(matches!(
            strided_off.resize_(&[2], None),
            Err(FireError::InvalidArgument(_))
        ));

        // 2. Shared storage rejected on growth, allowed on shrink, allowed after alias dropped
        let mut base = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?;
        let alias = base.detach();
        assert!(base.storage().is_shared());
        let v_before = base.storage_version();
        assert!(matches!(
            base.resize_(&[8], None),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(base.storage_version(), v_before);
        assert_eq!(base.dims(), &[4]);
        // Shrink within capacity succeeds even while shared
        base.resize_(&[2], None)?;
        assert_eq!(base.dims(), &[2]);
        drop(alias);
        assert!(!base.storage().is_shared());
        // Growth succeeds once sole storage owner
        base.resize_(&[8], None)?;
        assert_eq!(base.dims(), &[8]);
        assert_close_f32(
            "shared dropped then grown",
            &base.to_f32_vec()?,
            &[1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0],
            1e-6,
        );

        // 3. O(1) version initialization on growth even at high version counter
        let high_ver: usize = 1_000_000_000;
        let hi_storage = Storage::from_buffer_with_version(
            StorageBuffer::alloc_zeroed(Device::Cpu, 16)?,
            high_ver,
        );
        let mut hi_t = Tensor::from_storage_with_meta(
            hi_storage,
            Shape::new(&[4]),
            Strides::new(&[1]),
            0,
            DType::F32,
        );
        assert_eq!(hi_t.storage_version(), high_ver);
        hi_t.resize_(&[8], None)?;
        assert_eq!(hi_t.storage_version(), high_ver + 1);
        assert_eq!(hi_t.untyped_storage_info().nbytes, 32);

        // 4. Atomic untyped_storage_info consistency across release_to_meta_ & Preserve contiguity
        let mut x4 = Tensor::from_f32(
            &(0..24).map(|i| i as f32).collect::<Vec<_>>(),
            &[2, 3, 2, 2],
            Device::Cpu,
        )?;
        let cl4 = x4.to_memory_format(MemoryFormat::ChannelsLast)?;
        assert!(cl4.is_contiguous_format(MemoryFormat::Preserve));
        assert!(!cl4.is_contiguous_format(MemoryFormat::Contiguous));

        let cpu_info = x4.untyped_storage_info();
        assert_eq!(cpu_info.device, Device::Cpu);
        assert_eq!(cpu_info.nbytes, 96);
        assert_ne!(cpu_info.data_ptr, 0);
        x4.release_to_meta_()?;
        let meta_info = x4.untyped_storage_info();
        assert_eq!(meta_info.device, Device::Meta);
        assert_eq!(meta_info.nbytes, 96);
        assert_eq!(meta_info.data_ptr, 0);
        assert!(!meta_info.is_pinned);
        x4.resize_(&[2], None)?;
        assert_eq!(x4.device(), Device::Meta);
        Ok(())
    }

    #[test]
    fn storage_mut_raw_data_ptr_cpu_sliced_empty_and_meta() -> FireResult<()> {
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?;
        let base_ptr = x.raw_data_ptr()?;
        assert_ne!(base_ptr, 0);
        assert_eq!(base_ptr, x.cpu_data_ptr()?);
        assert_eq!(base_ptr, x.untyped_storage_info().data_ptr);

        let view = x.narrow(0, 1, 1)?;
        assert_eq!(view.storage_offset(), 3);
        assert_eq!(
            view.raw_data_ptr()?,
            base_ptr + 3 * std::mem::size_of::<f32>()
        );
        assert_eq!(view.raw_data_ptr()?, view.cpu_data_ptr()?);

        let empty_cpu = Tensor::empty(&[0, 3], DType::F32, Device::Cpu)?;
        assert_eq!(empty_cpu.raw_data_ptr()?, 0);

        let meta = Tensor::empty(&[2, 3], DType::F32, Device::Meta)?;
        assert_eq!(meta.raw_data_ptr()?, 0);
        let meta_view = meta.narrow(0, 1, 1)?;
        assert_eq!(meta_view.raw_data_ptr()?, 0);
        Ok(())
    }
}
