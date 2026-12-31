//! Materializing shape operations (`cat`, `stack`, `chunk`, `split`, `split_with_sizes`,
//! `sum_to_size`, `isreal`, `repeat_interleave`, `triu`, `tril`) and their differentiable
//! autograd backward nodes.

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
        let grad_in = if grad_output.dtype().is_complex() {
            let re = grad_output
                .real()?
                .reshape(&reshaped_dims)?
                .sum_dim((self.dim + 1) as isize, false)?;
            let im = grad_output
                .imag()?
                .reshape(&reshaped_dims)?
                .sum_dim((self.dim + 1) as isize, false)?;
            crate::ops::complex_fft::complex(&re, &im)?
        } else {
            grad_output
                .reshape(&reshaped_dims)?
                .sum_dim((self.dim + 1) as isize, false)?
        };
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
            && dtype.supports_autograd()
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

    /// Splits this tensor along `dim` into zero-copy views whose sizes are specified by
    /// `split_sizes` (allowing `0`-length chunks; matching `torch.Tensor.split_with_sizes`).
    pub fn split_with_sizes(&self, split_sizes: &[usize], dim: isize) -> FireResult<Vec<Self>> {
        let d = self.shape().resolve_dim(dim)?;
        let dim_size = self.dims()[d];
        let mut total = 0usize;
        for &sz in split_sizes {
            total = total.checked_add(sz).ok_or_else(|| {
                FireError::InvalidArgument("split_with_sizes(): split sizes sum overflow".into())
            })?;
        }
        if total != dim_size {
            return Err(FireError::InvalidArgument(format!(
                "split_with_sizes(): expected split_sizes to sum to dim {d} length {dim_size}, got {total}"
            )));
        }
        let mut out = Vec::with_capacity(split_sizes.len());
        let mut offset = 0usize;
        for &sz in split_sizes {
            out.push(self.narrow(d as isize, offset, sz)?);
            offset += sz;
        }
        Ok(out)
    }

    /// Sums this tensor down to `target_dims` (the inverse of broadcasting, matching
    /// `torch.Tensor.sum_to_size`).
    ///
    /// Validates `target_dims.len() <= self.rank()` and that every right-aligned dimension
    /// either matches `self`'s dimension or equals `1`.
    pub fn sum_to_size(&self, target_dims: &[usize]) -> FireResult<Self> {
        let target_shape = Shape::try_new(target_dims)?;
        let self_dims = self.dims();
        if target_dims.len() > self_dims.len() {
            return Err(FireError::ShapeMismatch(format!(
                "sum_to_size: size {target_shape} is not expandable to size {}",
                self.shape()
            )));
        }
        let lead = self_dims.len() - target_dims.len();
        let mut reduce_axes: Vec<isize> = Vec::new();
        for (d, &s_dim) in self_dims.iter().enumerate().take(lead) {
            if s_dim != 1 {
                reduce_axes.push(d as isize);
            }
        }
        for (i, &t_dim) in target_dims.iter().enumerate() {
            let s_dim = self_dims[lead + i];
            if t_dim == s_dim {
                continue;
            }
            if t_dim == 1 {
                reduce_axes.push((lead + i) as isize);
            } else {
                return Err(FireError::ShapeMismatch(format!(
                    "sum_to_size: size {target_shape} is not expandable to size {}",
                    self.shape()
                )));
            }
        }
        if self_dims == target_dims {
            return Ok(self.clone());
        }
        if reduce_axes.is_empty() {
            return self.reshape(target_dims);
        }
        if self.dtype().is_complex() {
            let re = self.real()?.sum_to_size(target_dims)?;
            let im = self.imag()?.sum_to_size(target_dims)?;
            return crate::ops::complex_fft::complex(&re, &im);
        }
        if target_dims.is_empty() {
            return self.sum_dims(&[], false);
        }
        let summed = self.sum_dims(&reduce_axes, true)?;
        if summed.dims() == target_dims {
            Ok(summed)
        } else {
            summed.reshape(target_dims)
        }
    }

    /// Returns a `DType::Bool` tensor indicating which elements are real-valued
    /// (always `true` for non-complex dtypes; `imag == 0` for `Complex64`/`Complex128`,
    /// matching `torch.isreal`).
    pub fn isreal(&self) -> FireResult<Self> {
        if self.dtype().is_complex() {
            crate::autograd::no_grad(|| self.imag())?.eq_scalar(0.0)
        } else {
            Tensor::ones(self.dims(), DType::Bool, self.device())
        }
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
            if is_grad_enabled() && self.requires_grad() && dtype.supports_autograd() {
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
        } else if matches!(device, Device::Cuda(_)) {
            self.with_view(|vx| fire_backend::run_tril_triu_cuda(vx, diagonal, is_upper))?
        } else if device == Device::Igpu && !dtype.is_complex() {
            self.with_view(|vx| fire_backend::run_tril_triu_igpu(vx, diagonal, is_upper))?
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
            if is_grad_enabled() && self.requires_grad() && dtype.supports_autograd() {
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

#[cfg(test)]
mod longtail_shape_ops_tests {
    use fire_types::{DType, Device, FireError, FireResult};

    use crate::tensor::Tensor;

    #[test]
    fn split_with_sizes_sum_to_size_is_same_size_and_isreal() -> FireResult<()> {
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let chunks = x.split_with_sizes(&[2, 0, 3], 0)?;
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].dims(), &[2]);
        assert_eq!(chunks[1].dims(), &[0]);
        assert_eq!(chunks[2].dims(), &[3]);
        assert_eq!(chunks[0].to_f32_vec()?, vec![1.0, 2.0]);
        assert_eq!(chunks[2].to_f32_vec()?, vec![3.0, 4.0, 5.0]);
        assert!(matches!(
            x.split_with_sizes(&[2, 2], 0),
            Err(FireError::InvalidArgument(_))
        ));

        let m = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let s1 = m.sum_to_size(&[1, 3])?;
        assert_eq!(s1.dims(), &[1, 3]);
        assert_eq!(s1.to_f32_vec()?, vec![5.0, 7.0, 9.0]);
        let s2 = m.sum_to_size(&[3])?;
        assert_eq!(s2.dims(), &[3]);
        assert_eq!(s2.to_f32_vec()?, vec![5.0, 7.0, 9.0]);
        s2.sum_dims(&[], false)?.backward()?;
        assert_eq!(m.grad().expect("grad").to_f32_vec()?, vec![1.0; 6]);
        assert!(matches!(
            m.sum_to_size(&[2, 3, 1]),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            m.sum_to_size(&[2, 2]),
            Err(FireError::ShapeMismatch(_))
        ));

        let same = Tensor::zeros(&[2, 3], DType::I16, Device::Cpu)?;
        assert!(m.is_same_size(&same));
        assert!(!m.is_same_size(&s2));

        let real_t = Tensor::from_i16(&[-2, 0, 5], &[3], Device::Cpu)?;
        assert_eq!(real_t.isreal()?.to_bool_vec()?, vec![true, true, true]);
        let c = Tensor::from_c64(&[(1.0, 0.0), (2.0, -0.0), (3.0, 0.5)], &[3], Device::Cpu)?;
        assert_eq!(c.isreal()?.to_bool_vec()?, vec![true, true, false]);
        Ok(())
    }

    #[test]
    fn complex64_autograd_for_cat_stack_triu_tril_and_repeat_interleave() -> FireResult<()> {
        // 1. cat
        let a = Tensor::from_c64(&[(1.0, 2.0), (3.0, -4.0)], &[1, 2], Device::Cpu)?
            .with_requires_grad(true);
        let b = Tensor::from_c64(&[(5.0, 6.0), (-7.0, 8.0)], &[1, 2], Device::Cpu)?
            .with_requires_grad(true);
        let c = Tensor::cat(&[&a, &b], 0)?;
        assert_eq!(c.dims(), &[2, 2]);
        assert_eq!(c.dtype(), DType::Complex64);
        assert!(c.requires_grad());
        assert_eq!(
            c.to_c64_vec()?,
            vec![(1.0, 2.0), (3.0, -4.0), (5.0, 6.0), (-7.0, 8.0)]
        );
        let go_cat = Tensor::from_c64(
            &[(10.0, -1.0), (20.0, -2.0), (30.0, -3.0), (40.0, -4.0)],
            &[2, 2],
            Device::Cpu,
        )?;
        c.backward_with_options(Some(go_cat), false, false)?;
        assert_eq!(
            a.grad().expect("cat a grad").to_c64_vec()?,
            vec![(10.0, -1.0), (20.0, -2.0)]
        );
        assert_eq!(
            b.grad().expect("cat b grad").to_c64_vec()?,
            vec![(30.0, -3.0), (40.0, -4.0)]
        );

        // 2. stack
        let sa = Tensor::from_c64(&[(1.0, -1.0), (2.0, -2.0)], &[2], Device::Cpu)?
            .with_requires_grad(true);
        let sb = Tensor::from_c64(&[(3.0, 4.0), (5.0, 6.0)], &[2], Device::Cpu)?
            .with_requires_grad(true);
        let st = Tensor::stack(&[&sa, &sb], 1)?;
        assert_eq!(st.dims(), &[2, 2]);
        assert_eq!(st.dtype(), DType::Complex64);
        assert!(st.requires_grad());
        assert_eq!(
            st.to_c64_vec()?,
            vec![(1.0, -1.0), (3.0, 4.0), (2.0, -2.0), (5.0, 6.0)]
        );
        let go_stack = Tensor::from_c64(
            &[(0.5, 1.5), (2.5, -3.5), (4.5, 5.5), (-6.5, 7.5)],
            &[2, 2],
            Device::Cpu,
        )?;
        st.backward_with_options(Some(go_stack), false, false)?;
        assert_eq!(
            sa.grad().expect("stack a grad").to_c64_vec()?,
            vec![(0.5, 1.5), (4.5, 5.5)]
        );
        assert_eq!(
            sb.grad().expect("stack b grad").to_c64_vec()?,
            vec![(2.5, -3.5), (-6.5, 7.5)]
        );

        // 3. triu
        let m_up = Tensor::from_c64(
            &[(1.0, 2.0), (3.0, 4.0), (5.0, 6.0), (7.0, 8.0)],
            &[2, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let u = m_up.triu(0)?;
        assert_eq!(u.dtype(), DType::Complex64);
        assert!(u.requires_grad());
        assert_eq!(
            u.to_c64_vec()?,
            vec![(1.0, 2.0), (3.0, 4.0), (0.0, 0.0), (7.0, 8.0)]
        );
        let go_up = Tensor::from_c64(
            &[(11.0, -1.0), (12.0, -2.0), (13.0, -3.0), (14.0, -4.0)],
            &[2, 2],
            Device::Cpu,
        )?;
        u.backward_with_options(Some(go_up), false, false)?;
        assert_eq!(
            m_up.grad().expect("triu grad").to_c64_vec()?,
            vec![(11.0, -1.0), (12.0, -2.0), (0.0, 0.0), (14.0, -4.0)]
        );

        // 4. tril
        let m_lo = Tensor::from_c64(
            &[(1.0, 2.0), (3.0, 4.0), (5.0, 6.0), (7.0, 8.0)],
            &[2, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let l = m_lo.tril(0)?;
        assert_eq!(l.dtype(), DType::Complex64);
        assert!(l.requires_grad());
        assert_eq!(
            l.to_c64_vec()?,
            vec![(1.0, 2.0), (0.0, 0.0), (5.0, 6.0), (7.0, 8.0)]
        );
        let go_lo = Tensor::from_c64(
            &[(21.0, 1.0), (22.0, 2.0), (23.0, 3.0), (24.0, 4.0)],
            &[2, 2],
            Device::Cpu,
        )?;
        l.backward_with_options(Some(go_lo), false, false)?;
        assert_eq!(
            m_lo.grad().expect("tril grad").to_c64_vec()?,
            vec![(21.0, 1.0), (0.0, 0.0), (23.0, 3.0), (24.0, 4.0)]
        );

        // 5. repeat_interleave
        let r = Tensor::from_c64(
            &[(1.0, -2.0), (3.0, 4.0), (5.0, -6.0), (7.0, 8.0)],
            &[2, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let rep = r.repeat_interleave(2, 1)?;
        assert_eq!(rep.dims(), &[2, 4]);
        assert_eq!(rep.dtype(), DType::Complex64);
        assert!(rep.requires_grad());
        assert_eq!(
            rep.to_c64_vec()?,
            vec![
                (1.0, -2.0),
                (1.0, -2.0),
                (3.0, 4.0),
                (3.0, 4.0),
                (5.0, -6.0),
                (5.0, -6.0),
                (7.0, 8.0),
                (7.0, 8.0),
            ]
        );
        let go_rep = Tensor::from_c64(
            &[
                (1.0, 10.0),
                (2.0, 20.0),
                (3.0, 30.0),
                (4.0, 40.0),
                (5.0, -1.0),
                (6.0, -2.0),
                (7.0, -3.0),
                (8.0, -4.0),
            ],
            &[2, 4],
            Device::Cpu,
        )?;
        rep.backward_with_options(Some(go_rep), false, false)?;
        assert_eq!(
            r.grad().expect("repeat_interleave grad").to_c64_vec()?,
            vec![(3.0, 30.0), (7.0, 70.0), (11.0, -3.0), (15.0, -7.0)]
        );

        Ok(())
    }
}
