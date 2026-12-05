//! Materializing shape operations (`cat`, `stack`, `chunk`, `split`, `repeat_interleave`,
//! `triu`, `tril`) and their differentiable autograd backward nodes.

use std::sync::Arc;

use fire_backend::StorageBuffer;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, GradNode, SavedSlot};
use crate::tensor::{checked_byte_len, Tensor};

struct CatBackward {
    inputs: SavedSlot<Vec<Tensor>>,
    dim: usize,
    sizes: Vec<usize>,
}

impl GradNode for CatBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.inputs.with_ref(Clone::clone).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let inputs = self.inputs.get()?;
        let mut grads = Vec::with_capacity(inputs.len());
        let mut offset = 0usize;
        for (inp, &len) in inputs.iter().zip(&self.sizes) {
            if inp.requires_grad() {
                grads.push(Some(grad_output.narrow(self.dim as isize, offset, len)?));
            } else {
                grads.push(None);
            }
            offset += len;
        }
        Ok(grads)
    }

    fn release_variables(&self) {
        self.inputs.release();
    }
}

struct RepeatInterleaveBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    dim: usize,
    repeats: usize,
}

impl GradNode for RepeatInterleaveBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        if self.repeats == 0 || self.input_shape.numel() == 0 {
            let z = Tensor::zeros(
                self.input_shape.dims(),
                grad_output.dtype(),
                grad_output.device(),
            )?;
            return Ok(vec![Some(z)]);
        }
        let mut reshaped_dims = self.input_shape.dims().to_vec();
        reshaped_dims.insert(self.dim + 1, self.repeats);
        let grad_in = grad_output
            .reshape(&reshaped_dims)?
            .sum_dim((self.dim + 1) as isize, false)?;
        Ok(vec![Some(grad_in)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct TriuTrilBackward {
    input: SavedSlot<Tensor>,
    diagonal: isize,
    is_upper: bool,
}

impl GradNode for TriuTrilBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let grad_in = if self.is_upper {
            grad_output.triu(self.diagonal)?
        } else {
            grad_output.tril(self.diagonal)?
        };
        Ok(vec![Some(grad_in)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

impl Tensor {
    /// Concatenates `tensors` along existing dimension `dim` for any dtype and device.
    pub fn cat(tensors: &[&Tensor], dim: isize) -> FireResult<Tensor> {
        let Some(&first) = tensors.first() else {
            return Err(FireError::InvalidArgument(
                "cat() expects a non-empty list of tensors".into(),
            ));
        };
        let device = first.device();
        let rank = first.rank();
        if rank == 0 {
            return Err(FireError::InvalidArgument(
                "cat() cannot concatenate 0-dim tensors".into(),
            ));
        }

        // Under active AMP autocast, promote mixed floating-point inputs to the widest dtype
        // (matching PyTorch `autocast_mode.cpp` promote policy for `cat`).
        let promoted_storage: Vec<Tensor> = if crate::ops::amp::is_autocast_enabled()
            && tensors.iter().all(|t| t.dtype().is_floating_point())
            && tensors.iter().any(|t| t.dtype() != first.dtype())
        {
            let target_dt = tensors
                .iter()
                .fold(first.dtype(), |acc, t| DType::promote(acc, t.dtype()));
            let mut cast_vec = Vec::with_capacity(tensors.len());
            for &t in tensors {
                if t.device() != device {
                    return Err(FireError::DeviceMismatch(format!(
                        "cat(): device mismatch ({device} vs {})",
                        t.device()
                    )));
                }
                if t.dtype() == target_dt {
                    cast_vec.push(t.clone());
                } else {
                    cast_vec.push(t.to_dtype(target_dt)?);
                }
            }
            cast_vec
        } else {
            Vec::new()
        };
        let active_refs: Vec<&Tensor> = if promoted_storage.is_empty() {
            tensors.to_vec()
        } else {
            promoted_storage.iter().collect()
        };
        let tensors = active_refs.as_slice();
        let first = tensors[0];
        let dtype = first.dtype();
        let d = first.shape().resolve_dim(dim)?;
        let ref_dims = first.dims();

        let mut axis_total = 0usize;
        let mut sizes = Vec::with_capacity(tensors.len());
        for &t in tensors {
            if t.device() != device {
                return Err(FireError::DeviceMismatch(format!(
                    "cat(): device mismatch ({device} vs {})",
                    t.device()
                )));
            }
            if t.dtype() != dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "cat(): dtype mismatch ({dtype} vs {})",
                    t.dtype()
                )));
            }
            if t.rank() != rank {
                return Err(FireError::ShapeMismatch(format!(
                    "cat(): rank mismatch (expected {rank}, got {})",
                    t.rank()
                )));
            }
            for (axis, (&expected, &actual)) in ref_dims.iter().zip(t.dims()).enumerate() {
                if axis != d && expected != actual {
                    return Err(FireError::ShapeMismatch(format!(
                        "cat(): size mismatch at dim {axis} (expected {expected}, got {actual})"
                    )));
                }
            }
            let sz = t.dims()[d];
            axis_total = axis_total
                .checked_add(sz)
                .ok_or_else(|| FireError::InvalidArgument("cat(): output dim overflow".into()))?;
            sizes.push(sz);
        }

        let mut out_dims = ref_dims.to_vec();
        out_dims[d] = axis_total;
        let out_shape = Shape::try_new(&out_dims)?;
        let total_bytes = checked_byte_len(out_shape.numel(), dtype)?;

        let buf = if device == Device::Meta {
            StorageBuffer::alloc_zeroed(Device::Meta, total_bytes)?
        } else if out_shape.numel() == 0 {
            StorageBuffer::alloc_zeroed(device, 0)?
        } else {
            let (_shape, buf) =
                Tensor::with_views(tensors, |views| fire_backend::run_cat(views, d))?;
            buf
        };

        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled()
            && dtype.is_floating_point()
            && tensors.iter().any(|t| t.requires_grad())
        {
            Some(Arc::new(CatBackward {
                inputs: SavedSlot::new(tensors.iter().copied().cloned().collect()),
                dim: d,
                sizes,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(buf, out_shape, dtype, grad_fn))
    }

    /// Stacks equal-shape `tensors` along a newly inserted dimension `dim`.
    pub fn stack(tensors: &[&Tensor], dim: isize) -> FireResult<Tensor> {
        let Some(&first) = tensors.first() else {
            return Err(FireError::InvalidArgument(
                "stack() expects a non-empty list of tensors".into(),
            ));
        };
        let d = first.shape().resolve_insertion_dim(dim)?;
        let mut unsqueezed = Vec::with_capacity(tensors.len());
        for &t in tensors {
            if t.shape() != first.shape() {
                return Err(FireError::ShapeMismatch(format!(
                    "stack(): expected all tensors to have shape {}, got {}",
                    first.shape(),
                    t.shape()
                )));
            }
            unsqueezed.push(t.unsqueeze(d as isize)?);
        }
        let refs: Vec<&Tensor> = unsqueezed.iter().collect();
        Tensor::cat(&refs, d as isize)
    }

    /// Splits this tensor into at most `chunks` zero-copy views along `dim`.
    pub fn chunk(&self, chunks: usize, dim: isize) -> FireResult<Vec<Tensor>> {
        if chunks == 0 {
            return Err(FireError::InvalidArgument(
                "chunk() expects chunks > 0".into(),
            ));
        }
        let d = self.shape().resolve_dim(dim)?;
        let dim_size = self.dims()[d];
        if dim_size == 0 {
            return (0..chunks).map(|_| self.narrow(d as isize, 0, 0)).collect();
        }
        let chunk_size = dim_size.div_ceil(chunks);
        self.split(chunk_size, d as isize)
    }

    /// Splits this tensor into zero-copy views of size `split_size` along `dim`.
    pub fn split(&self, split_size: usize, dim: isize) -> FireResult<Vec<Tensor>> {
        if split_size == 0 {
            return Err(FireError::InvalidArgument(
                "split() expects split_size > 0".into(),
            ));
        }
        let d = self.shape().resolve_dim(dim)?;
        let dim_size = self.dims()[d];
        if dim_size == 0 {
            return Ok(vec![self.narrow(d as isize, 0, 0)?]);
        }
        let mut out = Vec::with_capacity(dim_size.div_ceil(split_size));
        let mut start = 0usize;
        while start < dim_size {
            let len = (dim_size - start).min(split_size);
            out.push(self.narrow(d as isize, start, len)?);
            start += len;
        }
        Ok(out)
    }

    /// Repeats each slice along `dim` `repeats` times (supporting all dtypes and `Meta`).
    pub fn repeat_interleave(&self, repeats: usize, dim: isize) -> FireResult<Tensor> {
        let d = self.shape().resolve_dim(dim)?;
        let mut out_dims = self.dims().to_vec();
        let axis = out_dims[d];
        let out_axis = axis.checked_mul(repeats).ok_or_else(|| {
            FireError::InvalidArgument("repeat_interleave(): output dim overflow".into())
        })?;
        out_dims[d] = out_axis;
        let out_shape = Shape::try_new(&out_dims)?;
        let dtype = self.dtype();
        let device = self.device();
        let total_bytes = checked_byte_len(out_shape.numel(), dtype)?;

        let buf = if device == Device::Meta {
            StorageBuffer::alloc_zeroed(Device::Meta, total_bytes)?
        } else if out_shape.numel() == 0 {
            StorageBuffer::alloc_zeroed(device, 0)?
        } else {
            crate::record_host_fallback(device);
            let src = self.to_bytes()?;
            let elem_size = dtype.byte_size();
            let outer: usize = self.dims()[..d].iter().copied().product();
            let inner: usize = self.dims()[d + 1..].iter().copied().product();
            let inner_bytes = inner * elem_size;
            let mut dst = Vec::with_capacity(total_bytes);

            for o in 0..outer {
                for a in 0..axis {
                    let s_off = (o * axis + a) * inner_bytes;
                    let slice = &src[s_off..s_off + inner_bytes];
                    for _ in 0..repeats {
                        dst.extend_from_slice(slice);
                    }
                }
            }
            StorageBuffer::from_bytes(device, &dst)?
        };

        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && dtype.is_floating_point() {
                Some(Arc::new(RepeatInterleaveBackward {
                    input: SavedSlot::new(self.clone()),
                    input_shape: self.shape().clone(),
                    dim: d,
                    repeats,
                }))
            } else {
                None
            };
        Ok(Self::from_buffer_with_grad(buf, out_shape, dtype, grad_fn))
    }

    /// Returns the upper triangular part of the last two dimensions above `diagonal`.
    pub fn triu(&self, diagonal: isize) -> FireResult<Tensor> {
        self.tri_impl(diagonal, true)
    }

    /// Returns the lower triangular part of the last two dimensions below `diagonal`.
    pub fn tril(&self, diagonal: isize) -> FireResult<Tensor> {
        self.tri_impl(diagonal, false)
    }

    fn tri_impl(&self, diagonal: isize, is_upper: bool) -> FireResult<Tensor> {
        if self.rank() < 2 {
            let name = if is_upper { "triu" } else { "tril" };
            return Err(FireError::ShapeMismatch(format!(
                "{name}() requires a tensor with at least 2 dimensions, got shape {}",
                self.shape()
            )));
        }
        let dims = self.dims();
        let rows = dims[dims.len() - 2];
        let cols = dims[dims.len() - 1];
        let batch: usize = dims[..dims.len() - 2].iter().copied().product();
        let dtype = self.dtype();
        let device = self.device();
        let total_bytes = checked_byte_len(self.numel(), dtype)?;

        let buf = if device == Device::Meta {
            StorageBuffer::alloc_zeroed(Device::Meta, total_bytes)?
        } else if self.numel() == 0 {
            StorageBuffer::alloc_zeroed(device, 0)?
        } else {
            crate::record_host_fallback(device);
            let mut bytes = self.to_bytes()?;
            let elem_size = dtype.byte_size();
            let mat_elems = rows * cols;
            let diag = diagonal as i128;

            for b in 0..batch {
                let batch_base = b * mat_elems;
                for r in 0..rows {
                    let row_base = batch_base + r * cols;
                    for c in 0..cols {
                        let diff = c as i128 - r as i128;
                        let keep = if is_upper { diff >= diag } else { diff <= diag };
                        if !keep {
                            let off = (row_base + c) * elem_size;
                            bytes[off..off + elem_size].fill(0);
                        }
                    }
                }
            }
            StorageBuffer::from_bytes(device, &bytes)?
        };

        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && dtype.is_floating_point() {
                Some(Arc::new(TriuTrilBackward {
                    input: SavedSlot::new(self.clone()),
                    diagonal,
                    is_upper,
                }))
            } else {
                None
            };
        Ok(Self::from_buffer_with_grad(
            buf,
            self.shape().clone(),
            dtype,
            grad_fn,
        ))
    }
}
