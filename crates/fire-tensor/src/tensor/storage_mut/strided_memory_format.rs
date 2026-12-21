use std::sync::Arc;

use fire_backend::StorageBuffer;
use fire_types::{
    compute_strides_for_memory_format, is_channels_last_strides_2d, is_channels_last_strides_3d,
    is_contiguous_for_format, DType, Device, FireError, FireResult, MemoryFormat, Shape, Strides,
};

use super::{required_storage_elems, UntypedStorageInfo};
use crate::autograd::{is_grad_enabled, is_inference_mode, no_grad, GradNode, SavedSlot};
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::tensor::{checked_byte_len, Tensor};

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
}
