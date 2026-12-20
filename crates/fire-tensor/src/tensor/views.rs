//! Zero-copy strided tensor views (`view`, `view_signed`, `reshape`, `reshape_signed`,
//! `transpose`, `t`, `permute`, `narrow`, `narrow_copy`, `expand`, `expand_copy`, `unsqueeze`,
//! `squeeze`, `squeeze_dim`, `flatten`, `unflatten`, `select`, `slice`, `unfold`) and their
//! differentiable autograd backward nodes.

use std::sync::Arc;

use fire_types::{FireError, FireResult, Shape, Strides};

use crate::autograd::{is_grad_enabled, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor};
use crate::tensor::Tensor;

fn maybe_grad<N: GradNode + 'static>(
    t: &Tensor,
    build: impl FnOnce() -> N,
) -> Option<Arc<dyn GradNode>> {
    (is_grad_enabled() && t.requires_grad() && t.dtype().supports_autograd())
        .then(|| Arc::new(build()) as Arc<dyn GradNode>)
}

struct ReshapeBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
}

impl GradNode for ReshapeBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.reshape(self.input_shape.dims())?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }

    fn softcap15_source(&self) -> Option<(Tensor, SavedTensor)> {
        self.input
            .with_ref(|inp| {
                if inp.retains_grad()
                    || inp.has_hooks()
                    || !inp.is_contiguous()
                    || inp.storage_offset() != 0
                {
                    return None;
                }
                inp.grad_fn()?.softcap15_source()
            })
            .flatten()
    }
}

struct TransposeBackward {
    input: SavedSlot<Tensor>,
    dim0: usize,
    dim1: usize,
}

impl GradNode for TransposeBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(
            grad_output.transpose(self.dim0 as isize, self.dim1 as isize)?,
        )])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct PermuteBackward {
    input: SavedSlot<Tensor>,
    inv_dims: Vec<usize>,
}

impl GradNode for PermuteBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.permute(&self.inv_dims)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct NarrowBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    dim: usize,
    start: usize,
    length: usize,
}

impl NarrowBackward {
    fn backward_tensor(&self, grad_output: &Tensor) -> FireResult<Tensor> {
        if self.length == 0 || grad_output.numel() == 0 {
            return Tensor::zeros(
                self.input_shape.dims(),
                grad_output.dtype(),
                grad_output.device(),
            );
        }
        if grad_output.dtype().is_complex() {
            let re = self.backward_tensor(&grad_output.real()?)?;
            let im = self.backward_tensor(&grad_output.imag()?)?;
            return crate::ops::complex_fft::complex(&re, &im);
        }
        if grad_output.dtype().is_floating_point() {
            let rank = self.input_shape.rank();
            let dim_size = self.input_shape.dims()[self.dim];
            let right = dim_size.saturating_sub(self.start + self.length);
            if self.start == 0 && right == 0 {
                return Ok(grad_output.clone());
            }
            let mut pad_pairs = vec![0isize; 2 * (rank - self.dim)];
            let pair_start = pad_pairs.len() - 2;
            pad_pairs[pair_start] = self.start as isize;
            pad_pairs[pair_start + 1] = right as isize;
            return grad_output.pad(&pad_pairs, 0.0);
        }
        let grad_in = Tensor::zeros(
            self.input_shape.dims(),
            grad_output.dtype(),
            grad_output.device(),
        )?;
        let slice = grad_in.narrow(self.dim as isize, self.start, self.length)?;
        slice.add_scaled_(grad_output, 1.0)?;
        Ok(grad_in)
    }
}

impl GradNode for NarrowBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(self.backward_tensor(grad_output)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct ExpandBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
}

impl GradNode for ExpandBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(reduce_grad_to_shape(
            grad_output,
            &self.input_shape,
        )?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct IdentityViewBackward {
    input: SavedSlot<Tensor>,
}

impl GradNode for IdentityViewBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.clone())])
    }

    fn release_variables(&self) {
        self.input.release();
    }

    fn softcap15_source(&self) -> Option<(Tensor, SavedTensor)> {
        self.input
            .with_ref(|inp| {
                if inp.retains_grad()
                    || inp.has_hooks()
                    || !inp.is_contiguous()
                    || inp.storage_offset() != 0
                {
                    return None;
                }
                inp.grad_fn()?.softcap15_source()
            })
            .flatten()
    }
}

struct UnsqueezeBackward {
    input: SavedSlot<Tensor>,
    dim: usize,
}

impl GradNode for UnsqueezeBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.squeeze_dim(self.dim as isize)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct SqueezeBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
}

impl GradNode for SqueezeBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.reshape(self.input_shape.dims())?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct SelectBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    dim: usize,
    index: usize,
}

impl SelectBackward {
    fn backward_tensor(&self, grad_output: &Tensor) -> FireResult<Tensor> {
        if grad_output.numel() == 0 {
            return Tensor::zeros(
                self.input_shape.dims(),
                grad_output.dtype(),
                grad_output.device(),
            );
        }
        if grad_output.dtype().is_complex() {
            let re = self.backward_tensor(&grad_output.real()?)?;
            let im = self.backward_tensor(&grad_output.imag()?)?;
            return crate::ops::complex_fft::complex(&re, &im);
        }
        if grad_output.dtype().is_floating_point() {
            let unsqueezed = grad_output.unsqueeze(self.dim as isize)?;
            let rank = self.input_shape.rank();
            let dim_size = self.input_shape.dims()[self.dim];
            let left = self.index;
            let right = dim_size.saturating_sub(self.index + 1);
            if left == 0 && right == 0 {
                return Ok(unsqueezed);
            }
            let mut pad_pairs = vec![0isize; 2 * (rank - self.dim)];
            let pair_start = pad_pairs.len() - 2;
            pad_pairs[pair_start] = left as isize;
            pad_pairs[pair_start + 1] = right as isize;
            return unsqueezed.pad(&pad_pairs, 0.0);
        }
        let grad_in = Tensor::zeros(
            self.input_shape.dims(),
            grad_output.dtype(),
            grad_output.device(),
        )?;
        let target = grad_in.select(self.dim as isize, self.index as isize)?;
        target.add_scaled_(grad_output, 1.0)?;
        Ok(grad_in)
    }
}

impl GradNode for SelectBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(self.backward_tensor(grad_output)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct SliceBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    dim: usize,
    start: usize,
    end: usize,
    step: usize,
}

impl SliceBackward {
    fn backward_tensor(&self, grad_output: &Tensor) -> FireResult<Tensor> {
        if grad_output.numel() == 0 {
            return Tensor::zeros(
                self.input_shape.dims(),
                grad_output.dtype(),
                grad_output.device(),
            );
        }
        if grad_output.dtype().is_complex() {
            let re = self.backward_tensor(&grad_output.real()?)?;
            let im = self.backward_tensor(&grad_output.imag()?)?;
            return crate::ops::complex_fft::complex(&re, &im);
        }
        if grad_output.dtype().is_floating_point() && (self.step == 1 || is_grad_enabled()) {
            let rank = self.input_shape.rank();
            let dim_size = self.input_shape.dims()[self.dim];
            let out_len = grad_output.dims()[self.dim];
            let mut cur = if self.step == 1 {
                grad_output.clone()
            } else {
                let expanded = grad_output.unsqueeze((self.dim + 1) as isize)?;
                let mut step_pad = vec![0isize; 2 * (rank - self.dim)];
                let step_pair = step_pad.len() - 2;
                step_pad[step_pair + 1] = isize::try_from(self.step - 1).map_err(|_| {
                    FireError::InvalidArgument("slice step exceeds isize::MAX".into())
                })?;
                let dilated = expanded.pad(&step_pad, 0.0)?;
                let mut flat_dims = grad_output.dims().to_vec();
                flat_dims[self.dim] = out_len.checked_mul(self.step).ok_or_else(|| {
                    FireError::InvalidArgument("slice backward dilated size overflow".into())
                })?;
                dilated.reshape(&flat_dims)?
            };
            let avail = dim_size.saturating_sub(self.start);
            if cur.dims()[self.dim] > avail {
                cur = cur.narrow(self.dim as isize, 0, avail)?;
            }
            let right = avail.saturating_sub(cur.dims()[self.dim]);
            if self.start == 0 && right == 0 {
                return Ok(cur);
            }
            let mut pad_pairs = vec![0isize; 2 * (rank - self.dim)];
            let pair_start = pad_pairs.len() - 2;
            pad_pairs[pair_start] = self.start as isize;
            pad_pairs[pair_start + 1] = right as isize;
            return cur.pad(&pad_pairs, 0.0);
        }
        let grad_in = Tensor::zeros(
            self.input_shape.dims(),
            grad_output.dtype(),
            grad_output.device(),
        )?;
        let target = grad_in.slice(
            self.dim as isize,
            Some(self.start as isize),
            Some(self.end as isize),
            self.step,
        )?;
        target.add_scaled_(grad_output, 1.0)?;
        Ok(grad_in)
    }
}

impl GradNode for SliceBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(self.backward_tensor(grad_output)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct UnfoldScalarZeroBackward {
    input: SavedSlot<Tensor>,
}

impl GradNode for UnfoldScalarZeroBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(Tensor::zeros(
            &[],
            grad_output.dtype(),
            grad_output.device(),
        )?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

fn unfold_backward_differentiable(
    grad_output: &Tensor,
    input_shape: &Shape,
    dim: usize,
    size: usize,
    step: usize,
) -> FireResult<Tensor> {
    if grad_output.dtype().is_complex() {
        let re =
            unfold_backward_differentiable(&grad_output.real()?, input_shape, dim, size, step)?;
        let im =
            unfold_backward_differentiable(&grad_output.imag()?, input_shape, dim, size, step)?;
        return crate::ops::complex_fft::complex(&re, &im);
    }

    let in_rank = input_shape.rank();
    let new_len = grad_output.dims()[dim];
    let total_idx = new_len.checked_mul(size).ok_or_else(|| {
        FireError::InvalidArgument("unfold backward: index length overflow".into())
    })?;
    let mut perm = Vec::with_capacity(in_rank + 1);
    for axis in 0..=dim {
        perm.push(axis);
    }
    perm.push(in_rank);
    for axis in (dim + 1)..in_rank {
        perm.push(axis);
    }
    let moved = grad_output.permute(&perm)?;
    let flat_src = moved.flatten(dim as isize, (dim + 1) as isize)?;

    let dim_size = input_shape.dims()[dim];
    let idx = if dim_size <= i32::MAX as usize {
        let mut indices = Vec::with_capacity(total_idx);
        for w in 0..new_len {
            let base = w * step;
            for k in 0..size {
                indices.push((base + k) as i32);
            }
        }
        Tensor::from_i32(&indices, &[total_idx], grad_output.device())?
    } else {
        let mut indices = Vec::with_capacity(total_idx);
        for w in 0..new_len {
            let base = w * step;
            for k in 0..size {
                let pos = i64::try_from(base + k).map_err(|_| {
                    FireError::InvalidArgument("unfold backward: index overflows i64".into())
                })?;
                indices.push(pos);
            }
        }
        Tensor::from_i64(&indices, &[total_idx], grad_output.device())?
    };

    let zeros = Tensor::zeros(
        input_shape.dims(),
        grad_output.dtype(),
        grad_output.device(),
    )?;
    zeros.index_add(dim as isize, &idx, &flat_src, 1.0)
}

struct Unfold1dViewBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    dim: usize,
    size: usize,
    step: usize,
}

impl GradNode for Unfold1dViewBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        if self.size == 0 || grad_output.numel() == 0 || self.input_shape.numel() == 0 {
            let grad_in = Tensor::zeros(
                self.input_shape.dims(),
                grad_output.dtype(),
                grad_output.device(),
            )?;
            return Ok(vec![Some(grad_in)]);
        }
        if is_grad_enabled() {
            let grad_in = unfold_backward_differentiable(
                grad_output,
                &self.input_shape,
                self.dim,
                self.size,
                self.step,
            )?;
            return Ok(vec![Some(grad_in)]);
        }
        let buf = grad_output.with_view(|vg| {
            fire_backend::run_unfold1d_view_backward(
                vg,
                &self.input_shape,
                self.dim,
                self.size,
                self.step,
            )
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            buf,
            self.input_shape.clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

impl Tensor {
    /// Returns a zero-copy reshaped view of a contiguous tensor sharing the same `Storage`.
    pub fn view(&self, shape: &[usize]) -> FireResult<Self> {
        if !self.is_contiguous() {
            return Err(FireError::InvalidArgument(
                "view() requires a contiguous tensor; call contiguous() or reshape()".into(),
            ));
        }
        let target = Shape::try_new(shape)?;
        if target.numel() != self.numel() {
            return Err(FireError::ShapeMismatch(format!(
                "Cannot view tensor of shape {} ({} elements) as {} ({} elements)",
                self.shape(),
                self.numel(),
                target,
                target.numel()
            )));
        }
        let new_strides = Strides::contiguous(&target);
        let grad_fn = maybe_grad(self, || ReshapeBackward {
            input: SavedSlot::new(self.clone()),
            input_shape: self.shape().clone(),
        });
        Ok(self.make_view_tensor(target, new_strides, self.storage_offset(), grad_fn))
    }

    /// Returns a zero-copy reshaped view supporting at most one `-1` inferred dimension.
    pub fn view_signed(&self, shape: &[isize]) -> FireResult<Self> {
        let target = Shape::infer_dims(shape, self.numel())?;
        self.view(target.dims())
    }

    /// Returns a tensor with `shape`, zero-copy if contiguous or materialized first otherwise.
    pub fn reshape(&self, shape: &[usize]) -> FireResult<Self> {
        let target = Shape::try_new(shape)?;
        if target.numel() != self.numel() {
            return Err(FireError::ShapeMismatch(format!(
                "Cannot reshape tensor of shape {} ({} elements) as {} ({} elements)",
                self.shape(),
                self.numel(),
                target,
                target.numel()
            )));
        }
        if self.is_contiguous() {
            self.view(shape)
        } else {
            self.contiguous()?.view(shape)
        }
    }

    /// Returns a reshaped tensor supporting at most one `-1` inferred dimension.
    pub fn reshape_signed(&self, shape: &[isize]) -> FireResult<Self> {
        let target = Shape::infer_dims(shape, self.numel())?;
        self.reshape(target.dims())
    }

    /// Swaps dimensions `dim0` and `dim1` via stride swap (zero-copy, `is_view = true`).
    pub fn transpose(&self, dim0: isize, dim1: isize) -> FireResult<Self> {
        if self.rank() == 0 {
            let _ = self.shape().resolve_dim_or_scalar(dim0)?;
            let _ = self.shape().resolve_dim_or_scalar(dim1)?;
            let grad_fn = maybe_grad(self, || IdentityViewBackward {
                input: SavedSlot::new(self.clone()),
            });
            return Ok(self.make_view_tensor(
                self.shape().clone(),
                self.strides().clone(),
                self.storage_offset(),
                grad_fn,
            ));
        }
        let d0 = self.shape().resolve_dim(dim0)?;
        let d1 = self.shape().resolve_dim(dim1)?;
        let mut new_dims = self.dims().to_vec();
        let mut new_strides = self.strides().as_slice().to_vec();
        new_dims.swap(d0, d1);
        new_strides.swap(d0, d1);
        let grad_fn = maybe_grad(self, || TransposeBackward {
            input: SavedSlot::new(self.clone()),
            dim0: d0,
            dim1: d1,
        });
        Ok(self.make_view_tensor(
            Shape::from(new_dims),
            Strides::new(&new_strides),
            self.storage_offset(),
            grad_fn,
        ))
    }

    /// 2D matrix transpose shorthand (no-op view for rank <= 1, error for rank > 2).
    pub fn t(&self) -> FireResult<Self> {
        match self.rank() {
            0 | 1 => {
                let grad_fn = maybe_grad(self, || IdentityViewBackward {
                    input: SavedSlot::new(self.clone()),
                });
                Ok(self.make_view_tensor(
                    self.shape().clone(),
                    self.strides().clone(),
                    self.storage_offset(),
                    grad_fn,
                ))
            }
            2 => self.transpose(0, 1),
            r => Err(FireError::ShapeMismatch(format!(
                "t() expects a tensor with <= 2 dimensions, got rank {r}"
            ))),
        }
    }

    /// Reorders dimensions according to `dims` via stride permutation (zero-copy).
    pub fn permute(&self, dims: &[usize]) -> FireResult<Self> {
        let rank = self.rank();
        if dims.len() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "permute() expected {rank} dims for rank {rank}, got {}",
                dims.len()
            )));
        }
        let mut seen = vec![false; rank];
        let mut inv_dims = vec![0usize; rank];
        let mut new_dims = Vec::with_capacity(rank);
        let mut new_strides = Vec::with_capacity(rank);
        let old_dims = self.dims();
        let old_strides = self.strides().as_slice();

        for (out_idx, &src_dim) in dims.iter().enumerate() {
            if src_dim >= rank || seen[src_dim] {
                return Err(FireError::InvalidArgument(format!(
                    "Invalid permutation {dims:?} for rank {rank}"
                )));
            }
            seen[src_dim] = true;
            inv_dims[src_dim] = out_idx;
            new_dims.push(old_dims[src_dim]);
            new_strides.push(old_strides[src_dim]);
        }
        let grad_fn = maybe_grad(self, || PermuteBackward {
            input: SavedSlot::new(self.clone()),
            inv_dims,
        });
        Ok(self.make_view_tensor(
            Shape::from(new_dims),
            Strides::new(&new_strides),
            self.storage_offset(),
            grad_fn,
        ))
    }

    /// Returns a zero-copy narrowed slice along `dim` starting at `start` with length `length`.
    pub fn narrow(&self, dim: isize, start: usize, length: usize) -> FireResult<Self> {
        let d = self.shape().resolve_dim(dim)?;
        let dim_size = self.dims()[d];
        let end = start.checked_add(length).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "narrow dim {d}: start={start} + length={length} overflowed"
            ))
        })?;
        if end > dim_size {
            return Err(FireError::OutOfBounds(format!(
                "narrow dim {d}: range [{start}, {end}) out of bounds for size {dim_size}"
            )));
        }
        let delta = start
            .checked_mul(self.strides().as_slice()[d])
            .ok_or_else(|| FireError::OutOfBounds("narrow offset overflow".into()))?;
        let new_offset = self
            .storage_offset()
            .checked_add(delta)
            .ok_or_else(|| FireError::OutOfBounds("narrow offset overflow".into()))?;
        let mut new_dims = self.dims().to_vec();
        new_dims[d] = length;
        let grad_fn = maybe_grad(self, || NarrowBackward {
            input: SavedSlot::new(self.clone()),
            input_shape: self.shape().clone(),
            dim: d,
            start,
            length,
        });
        Ok(self.make_view_tensor(
            Shape::from(new_dims),
            self.strides().clone(),
            new_offset,
            grad_fn,
        ))
    }

    /// Returns a zero-copy narrowed slice along `dim`, supporting negative `start` indexing.
    pub fn narrow_signed(&self, dim: isize, start: isize, length: usize) -> FireResult<Self> {
        let d = self.shape().resolve_dim(dim)?;
        let dim_size = self.dims()[d];
        let size_i128 = dim_size as i128;
        let mut resolved = start as i128;
        if resolved < 0 {
            resolved += size_i128;
        }
        if resolved < 0 || resolved > size_i128 {
            return Err(FireError::OutOfBounds(format!(
                "narrow dim {d}: start={start} out of bounds for size {dim_size}"
            )));
        }
        self.narrow(d as isize, resolved as usize, length)
    }

    /// Returns a fresh, contiguous, non-aliased copy of a narrowed slice along `dim`
    /// (matching `torch.Tensor.narrow_copy`).
    pub fn narrow_copy(&self, dim: isize, start: usize, length: usize) -> FireResult<Self> {
        self.narrow(dim, start, length)?.clone_tensor()
    }

    /// Broadcasts singleton dimensions to `shape` with zero-stride views (zero-copy).
    pub fn expand(&self, shape: &[usize]) -> FireResult<Self> {
        let target = Shape::try_new(shape)?;
        let new_strides = self.strides().expand(self.shape(), &target)?;
        let grad_fn = maybe_grad(self, || ExpandBackward {
            input: SavedSlot::new(self.clone()),
            input_shape: self.shape().clone(),
        });
        Ok(self.make_view_tensor(target, new_strides, self.storage_offset(), grad_fn))
    }

    /// Broadcasts singleton dimensions to signed `shape` (where `-1` preserves input dim size).
    pub fn expand_signed(&self, shape: &[isize]) -> FireResult<Self> {
        let (target, new_strides) = self.strides().expand_signed(self.shape(), shape)?;
        let grad_fn = maybe_grad(self, || ExpandBackward {
            input: SavedSlot::new(self.clone()),
            input_shape: self.shape().clone(),
        });
        Ok(self.make_view_tensor(target, new_strides, self.storage_offset(), grad_fn))
    }

    /// Returns a fresh, contiguous, non-aliased expanded copy of this tensor (where `-1`
    /// preserves the input size along that dimension, matching `torch.Tensor.expand_copy`).
    pub fn expand_copy(&self, sizes: &[isize]) -> FireResult<Self> {
        self.expand_signed(sizes)?.clone_tensor()
    }

    /// Inserts a dimension of size `1` at `dim` (zero-copy view).
    pub fn unsqueeze(&self, dim: isize) -> FireResult<Self> {
        let d = self.shape().resolve_insertion_dim(dim)?;
        let rank = self.rank();
        let old_dims = self.dims();
        let old_strides = self.strides().as_slice();
        let inserted_stride = if d >= rank {
            1
        } else {
            old_dims[d].max(1).saturating_mul(old_strides[d])
        };
        let mut new_dims = Vec::with_capacity(rank + 1);
        new_dims.extend_from_slice(&old_dims[..d]);
        new_dims.push(1);
        new_dims.extend_from_slice(&old_dims[d..]);
        let mut new_strides = Vec::with_capacity(rank + 1);
        new_strides.extend_from_slice(&old_strides[..d]);
        new_strides.push(inserted_stride);
        new_strides.extend_from_slice(&old_strides[d..]);
        let grad_fn = maybe_grad(self, || UnsqueezeBackward {
            input: SavedSlot::new(self.clone()),
            dim: d,
        });
        Ok(self.make_view_tensor(
            Shape::from(new_dims),
            Strides::new(&new_strides),
            self.storage_offset(),
            grad_fn,
        ))
    }

    /// Removes all dimensions of size `1` (zero-copy view).
    pub fn squeeze(&self) -> FireResult<Self> {
        let mut new_dims = Vec::with_capacity(self.rank());
        let mut new_strides = Vec::with_capacity(self.rank());
        for (&sz, &st) in self.dims().iter().zip(self.strides().as_slice()) {
            if sz != 1 {
                new_dims.push(sz);
                new_strides.push(st);
            }
        }
        let grad_fn = maybe_grad(self, || SqueezeBackward {
            input: SavedSlot::new(self.clone()),
            input_shape: self.shape().clone(),
        });
        Ok(self.make_view_tensor(
            Shape::from(new_dims),
            Strides::new(&new_strides),
            self.storage_offset(),
            grad_fn,
        ))
    }

    /// Removes dimension `dim` if its size is `1`, or returns an identity view otherwise (zero-copy).
    pub fn squeeze_dim(&self, dim: isize) -> FireResult<Self> {
        if self.rank() == 0 {
            if !(-1..=0).contains(&dim) {
                return Err(FireError::InvalidArgument(format!(
                    "Dimension {dim} out of range for shape {}",
                    self.shape()
                )));
            }
            let grad_fn = maybe_grad(self, || SqueezeBackward {
                input: SavedSlot::new(self.clone()),
                input_shape: self.shape().clone(),
            });
            return Ok(self.make_view_tensor(
                self.shape().clone(),
                self.strides().clone(),
                self.storage_offset(),
                grad_fn,
            ));
        }
        let d = self.shape().resolve_dim(dim)?;
        let grad_fn = maybe_grad(self, || SqueezeBackward {
            input: SavedSlot::new(self.clone()),
            input_shape: self.shape().clone(),
        });
        if self.dims()[d] != 1 {
            return Ok(self.make_view_tensor(
                self.shape().clone(),
                self.strides().clone(),
                self.storage_offset(),
                grad_fn,
            ));
        }
        let mut new_dims = self.dims().to_vec();
        let mut new_strides = self.strides().as_slice().to_vec();
        new_dims.remove(d);
        new_strides.remove(d);
        Ok(self.make_view_tensor(
            Shape::from(new_dims),
            Strides::new(&new_strides),
            self.storage_offset(),
            grad_fn,
        ))
    }

    /// Flattens dimensions in `[start_dim, end_dim]` into a single axis.
    pub fn flatten(&self, start_dim: isize, end_dim: isize) -> FireResult<Self> {
        if self.rank() == 0 {
            if !(-1..=0).contains(&start_dim) || !(-1..=0).contains(&end_dim) {
                return Err(FireError::InvalidArgument(format!(
                    "flatten(): dims ({start_dim}, {end_dim}) out of range for 0-dim tensor"
                )));
            }
            return self.view(&[1]);
        }
        let start = self.shape().resolve_dim(start_dim)?;
        let end = self.shape().resolve_dim(end_dim)?;
        if start > end {
            return Err(FireError::InvalidArgument(format!(
                "flatten(): start_dim ({start}) must be <= end_dim ({end})"
            )));
        }
        let dims = self.dims();
        let mut flat_size = 1usize;
        for &sz in &dims[start..=end] {
            flat_size = flat_size.checked_mul(sz).ok_or_else(|| {
                FireError::InvalidArgument("flatten(): dimension product overflow".into())
            })?;
        }
        let mut new_dims = Vec::with_capacity(dims.len() - (end - start));
        new_dims.extend_from_slice(&dims[..start]);
        new_dims.push(flat_size);
        new_dims.extend_from_slice(&dims[end + 1..]);
        self.reshape(&new_dims)
    }

    /// Expands dimension `dim` into multiple dimensions given by `sizes` (supporting at most
    /// one `-1` inferred factor, matching `torch.Tensor.unflatten`) as a zero-copy strided view.
    pub fn unflatten(&self, dim: isize, sizes: &[isize]) -> FireResult<Self> {
        if sizes.is_empty() {
            return Err(FireError::InvalidArgument(
                "unflatten(): sizes must be non-empty".into(),
            ));
        }
        let d = self.shape().resolve_dim(dim)?;
        let old_dims = self.dims();
        let old_strides = self.strides().as_slice();
        let resolved = Shape::infer_dims(sizes, old_dims[d])?;
        let new_rank = old_dims.len() - 1 + resolved.rank();

        let mut new_dims = Vec::with_capacity(new_rank);
        new_dims.extend_from_slice(&old_dims[..d]);
        new_dims.extend_from_slice(resolved.dims());
        new_dims.extend_from_slice(&old_dims[d + 1..]);
        let out_shape = Shape::try_new(&new_dims)?;

        let sub_strides = Strides::contiguous(&resolved);
        let base_stride = old_strides[d];
        let mut new_strides = Vec::with_capacity(new_rank);
        new_strides.extend_from_slice(&old_strides[..d]);
        for &s in sub_strides.as_slice() {
            let scaled = s
                .checked_mul(base_stride)
                .ok_or_else(|| FireError::OutOfBounds("unflatten(): stride overflow".into()))?;
            new_strides.push(scaled);
        }
        new_strides.extend_from_slice(&old_strides[d + 1..]);

        let grad_fn = maybe_grad(self, || ReshapeBackward {
            input: SavedSlot::new(self.clone()),
            input_shape: self.shape().clone(),
        });
        Ok(self.make_view_tensor(
            out_shape,
            Strides::new(&new_strides),
            self.storage_offset(),
            grad_fn,
        ))
    }

    /// Slices a single `index` along `dim`, removing that axis (zero-copy view).
    pub fn select(&self, dim: isize, index: isize) -> FireResult<Self> {
        if self.rank() == 0 {
            return Err(FireError::InvalidArgument(
                "select() cannot be applied to a 0-dim tensor".into(),
            ));
        }
        let d = self.shape().resolve_dim(dim)?;
        let dim_size = self.dims()[d];
        let size = dim_size as isize;
        if index < -size || index >= size {
            return Err(FireError::OutOfBounds(format!(
                "select(): index {index} out of range for dimension {d} of size {dim_size}"
            )));
        }
        let idx = if index < 0 {
            (index + size) as usize
        } else {
            index as usize
        };
        let delta = idx
            .checked_mul(self.strides().as_slice()[d])
            .ok_or_else(|| FireError::OutOfBounds("select() offset overflow".into()))?;
        let new_offset = self
            .storage_offset()
            .checked_add(delta)
            .ok_or_else(|| FireError::OutOfBounds("select() offset overflow".into()))?;
        let mut new_dims = self.dims().to_vec();
        let mut new_strides = self.strides().as_slice().to_vec();
        new_dims.remove(d);
        new_strides.remove(d);
        let grad_fn = maybe_grad(self, || SelectBackward {
            input: SavedSlot::new(self.clone()),
            input_shape: self.shape().clone(),
            dim: d,
            index: idx,
        });
        Ok(self.make_view_tensor(
            Shape::from(new_dims),
            Strides::new(&new_strides),
            new_offset,
            grad_fn,
        ))
    }

    /// Returns a zero-copy strided slice along `dim` for `[start, end)` with positive `step`.
    pub fn slice(
        &self,
        dim: isize,
        start: Option<isize>,
        end: Option<isize>,
        step: usize,
    ) -> FireResult<Self> {
        if self.rank() == 0 {
            return Err(FireError::InvalidArgument(
                "slice() cannot be applied to a 0-dim tensor".into(),
            ));
        }
        if step == 0 {
            return Err(FireError::InvalidArgument(
                "slice step must be positive".into(),
            ));
        }
        let d = self.shape().resolve_dim(dim)?;
        let dim_size = self.dims()[d];
        let size = dim_size as i128;
        let resolve_bound = |bound: Option<isize>, default: i128| -> usize {
            let mut v = bound.map_or(default, |b| b as i128);
            if v < 0 {
                v += size;
            }
            v.clamp(0, size) as usize
        };
        let start_val = resolve_bound(start, 0);
        let end_val = resolve_bound(end, size).max(start_val);
        let new_len = (end_val - start_val).div_ceil(step);
        let old_stride = self.strides().as_slice()[d];
        let delta = start_val
            .checked_mul(old_stride)
            .ok_or_else(|| FireError::OutOfBounds("slice() offset overflow".into()))?;
        let new_offset = self
            .storage_offset()
            .checked_add(delta)
            .ok_or_else(|| FireError::OutOfBounds("slice() offset overflow".into()))?;
        let new_stride = old_stride
            .checked_mul(step)
            .ok_or_else(|| FireError::OutOfBounds("slice() stride overflow".into()))?;
        let mut new_dims = self.dims().to_vec();
        let mut new_strides = self.strides().as_slice().to_vec();
        new_dims[d] = new_len;
        new_strides[d] = new_stride;
        let grad_fn = maybe_grad(self, || SliceBackward {
            input: SavedSlot::new(self.clone()),
            input_shape: self.shape().clone(),
            dim: d,
            start: start_val,
            end: end_val,
            step,
        });
        Ok(self.make_view_tensor(
            Shape::from(new_dims),
            Strides::new(&new_strides),
            new_offset,
            grad_fn,
        ))
    }

    /// Returns a zero-copy sliding-window view along `dimension` with window length `size` and
    /// stride `step` (matching `torch.Tensor.unfold`).
    pub fn unfold(&self, dimension: isize, size: usize, step: usize) -> FireResult<Self> {
        if step == 0 {
            return Err(FireError::InvalidArgument(
                "unfold(): step must be > 0".into(),
            ));
        }
        if self.rank() == 0 {
            let _ = self.shape().resolve_dim_or_scalar(dimension)?;
            if size > 1 {
                return Err(FireError::InvalidArgument(format!(
                    "unfold(): maximum size for tensor at dimension 0 is 1 but size is {size}"
                )));
            }
            let grad_fn = if size == 1 {
                maybe_grad(self, || SqueezeBackward {
                    input: SavedSlot::new(self.clone()),
                    input_shape: self.shape().clone(),
                })
            } else {
                maybe_grad(self, || UnfoldScalarZeroBackward {
                    input: SavedSlot::new(self.clone()),
                })
            };
            return Ok(self.make_view_tensor(
                Shape::new(&[size]),
                Strides::new(&[1]),
                self.storage_offset(),
                grad_fn,
            ));
        }

        let d = self.shape().resolve_dim(dimension)?;
        let old_dims = self.dims();
        let dim_size = old_dims[d];
        if size > dim_size {
            return Err(FireError::InvalidArgument(format!(
                "unfold(): maximum size for tensor at dimension {d} is {dim_size} but size is {size}"
            )));
        }
        let new_len = ((dim_size - size) / step)
            .checked_add(1)
            .ok_or_else(|| FireError::OutOfBounds("unfold(): output length overflow".into()))?;

        let old_strides = self.strides().as_slice();
        let stepped_stride = old_strides[d]
            .checked_mul(step)
            .ok_or_else(|| FireError::OutOfBounds("unfold(): stride overflow".into()))?;

        let mut new_dims = Vec::with_capacity(old_dims.len() + 1);
        new_dims.extend_from_slice(old_dims);
        new_dims[d] = new_len;
        new_dims.push(size);
        let out_shape = Shape::try_new(&new_dims)?;

        let mut new_strides = Vec::with_capacity(old_strides.len() + 1);
        new_strides.extend_from_slice(old_strides);
        new_strides[d] = stepped_stride;
        new_strides.push(old_strides[d]);

        let grad_fn = maybe_grad(self, || Unfold1dViewBackward {
            input: SavedSlot::new(self.clone()),
            input_shape: self.shape().clone(),
            dim: d,
            size,
            step,
        });
        Ok(self.make_view_tensor(
            out_shape,
            Strides::new(&new_strides),
            self.storage_offset(),
            grad_fn,
        ))
    }
}

#[cfg(test)]
mod create_graph_tests {
    use fire_types::{Device, FireResult};

    use crate::autograd::grad_ext;
    use crate::tensor::Tensor;

    fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn narrow_select_unbind_slice_preserve_create_graph_second_order() -> FireResult<()> {
        // 1. narrow: y = sum(x[1..4]^2) => g1 = [0, 2x1, 2x2, 2x3, 0] => g2 = [0, 2, 2, 2, 0]
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let n = x.narrow(0, 1, 3)?;
        let y_n = n.mul(&n)?.sum_dims(&[], false)?;
        let gn1 = grad_ext(&[y_n], std::slice::from_ref(&x), None, false, true, false)?[0]
            .clone()
            .expect("gn1");
        assert!(gn1.requires_grad());
        let gn2 = grad_ext(
            &[gn1.sum_dims(&[], false)?],
            std::slice::from_ref(&x),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("gn2");
        assert_close(
            "narrow.g2",
            &gn2.to_f32_vec()?,
            &[0.0, 2.0, 2.0, 2.0, 0.0],
            1e-5,
        );

        // 2. select / unbind: y = sum(row_1^2) on [3, 2] => g2 = [0, 0, 2, 2, 0, 0]
        let x2 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let rows = x2.unbind(0)?;
        let y_s = rows[1].mul(&rows[1])?.sum_dims(&[], false)?;
        let gs1 = grad_ext(&[y_s], std::slice::from_ref(&x2), None, false, true, false)?[0]
            .clone()
            .expect("gs1");
        assert!(gs1.requires_grad());
        let gs2 = grad_ext(
            &[gs1.sum_dims(&[], false)?],
            std::slice::from_ref(&x2),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("gs2");
        assert_close(
            "select_unbind.g2",
            &gs2.to_f32_vec()?,
            &[0.0, 0.0, 2.0, 2.0, 0.0, 0.0],
            1e-5,
        );

        // 3. slice with step = 1 and step = 2 on [5]
        let s1 = x.slice(0, Some(1), Some(4), 1)?;
        let y_sl1 = s1.mul(&s1)?.sum_dims(&[], false)?;
        let gsl1_1 = grad_ext(&[y_sl1], std::slice::from_ref(&x), None, false, true, false)?[0]
            .clone()
            .expect("gsl1_1");
        assert!(gsl1_1.requires_grad());
        let gsl1_2 = grad_ext(
            &[gsl1_1.sum_dims(&[], false)?],
            std::slice::from_ref(&x),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("gsl1_2");
        assert_close(
            "slice_step1.g2",
            &gsl1_2.to_f32_vec()?,
            &[0.0, 2.0, 2.0, 2.0, 0.0],
            1e-5,
        );

        let s2 = x.slice(0, Some(0), Some(5), 2)?; // indices 0, 2, 4
        let y_sl2 = s2.mul(&s2)?.sum_dims(&[], false)?;
        let gsl2_1 = grad_ext(&[y_sl2], std::slice::from_ref(&x), None, false, true, false)?[0]
            .clone()
            .expect("gsl2_1");
        assert!(gsl2_1.requires_grad());
        let gsl2_2 = grad_ext(
            &[gsl2_1.sum_dims(&[], false)?],
            &[x],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("gsl2_2");
        assert_close(
            "slice_step2.g2",
            &gsl2_2.to_f32_vec()?,
            &[2.0, 0.0, 2.0, 0.0, 2.0],
            1e-5,
        );
        Ok(())
    }

    #[test]
    fn slice_backward_create_graph_rejects_step_exceeding_isize_max() -> FireResult<()> {
        use fire_types::FireError;

        let x =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?.with_requires_grad(true);
        let s = x.slice(0, Some(0), Some(4), usize::MAX)?;
        let y = s.mul(&s)?.sum_dims(&[], false)?;
        let err = grad_ext(&[y], &[x], None, false, true, false)
            .expect_err("expected InvalidArgument when slice step exceeds isize::MAX");
        assert!(
            matches!(err, FireError::InvalidArgument(ref msg) if msg.contains("isize::MAX")),
            "expected InvalidArgument mentioning isize::MAX, got {err:?}"
        );
        Ok(())
    }

    #[test]
    fn unfold_unflatten_narrow_copy_and_expand_copy_parity() -> FireResult<()> {
        // 1. unfold 1-D overlapping windows with 1st- and 2nd-order autograd
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let u = x.unfold(0, 3, 1)?;
        assert!(u.is_view());
        assert_eq!(u.storage_id(), x.storage_id());
        assert_eq!(u.dims(), &[3, 3]);
        assert_eq!(u.strides().as_slice(), &[1, 1]);
        assert_close(
            "unfold.vals",
            &u.to_f32_vec()?,
            &[1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 3.0, 4.0, 5.0],
            1e-6,
        );
        // y = sum(u^2) => counts per element are [1, 2, 3, 2, 1] => g1 = 2*counts*x, g2 = 2*counts
        let y = u.mul(&u)?.sum_dims(&[], false)?;
        let g1 = grad_ext(&[y], std::slice::from_ref(&x), None, false, true, false)?[0]
            .clone()
            .expect("g1");
        assert!(g1.requires_grad());
        assert_close(
            "unfold.g1",
            &g1.to_f32_vec()?,
            &[2.0, 8.0, 18.0, 16.0, 10.0],
            1e-5,
        );
        let g2 = grad_ext(
            &[g1.sum_dims(&[], false)?],
            std::slice::from_ref(&x),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("g2");
        assert_close(
            "unfold.g2",
            &g2.to_f32_vec()?,
            &[2.0, 4.0, 6.0, 4.0, 2.0],
            1e-5,
        );

        // 0-D scalar unfold(0, 1, 1) -> shape [1]
        let s0 = Tensor::from_f32(&[7.0], &[], Device::Cpu)?.with_requires_grad(true);
        let us0 = s0.unfold(0, 1, 1)?;
        assert_eq!(us0.dims(), &[1]);
        assert_close("unfold.scalar", &us0.to_f32_vec()?, &[7.0], 1e-6);

        // 2. unflatten with -1 inference and autograd
        let flat = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[6], Device::Cpu)?
            .with_requires_grad(true);
        let uf = flat.unflatten(0, &[2, -1])?;
        assert_eq!(uf.dims(), &[2, 3]);
        assert!(uf.requires_grad());

        // 3. narrow_copy & expand_copy allocate independent contiguous storage and preserve autograd
        let nc = x.narrow_copy(0, 1, 3)?;
        assert!(!nc.is_view());
        assert_ne!(nc.storage_id(), x.storage_id());
        assert!(nc.is_contiguous());
        assert!(nc.requires_grad());
        assert_close("narrow_copy", &nc.to_f32_vec()?, &[2.0, 3.0, 4.0], 1e-6);

        let col = Tensor::from_f32(&[1.0, 2.0], &[2, 1], Device::Cpu)?.with_requires_grad(true);
        let ec = col.expand_copy(&[-1, 3])?;
        assert!(!ec.is_view());
        assert_ne!(ec.storage_id(), col.storage_id());
        assert!(ec.is_contiguous());
        assert!(ec.requires_grad());
        assert_eq!(ec.dims(), &[2, 3]);
        assert_close(
            "expand_copy",
            &ec.to_f32_vec()?,
            &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            1e-6,
        );
        Ok(())
    }

    #[test]
    fn unflatten_non_contiguous_zero_copy_and_complex_slice_view_backwards() -> FireResult<()> {
        // 1. unflatten on non-contiguous transposed tensor returns zero-copy view.
        let vals: Vec<f32> = (1..=12).map(|v| v as f32).collect();
        let base = Tensor::from_f32(&vals, &[2, 6], Device::Cpu)?.with_requires_grad(true);
        let tr = base.transpose(0, 1)?; // shape [6, 2], strides [1, 6], non-contiguous
        assert!(!tr.is_contiguous());
        let uf = tr.unflatten(0, &[2, 3])?;
        assert!(uf.is_view());
        assert_eq!(uf.storage_id(), base.storage_id());
        assert_eq!(uf.dims(), &[2, 3, 2]);
        assert_eq!(uf.strides().as_slice(), &[3, 1, 6]);
        assert_close(
            "unflatten_non_contig",
            &uf.to_f32_vec()?,
            &tr.to_f32_vec()?,
            1e-6,
        );
        uf.mul(&uf)?.sum_dims(&[], false)?.backward()?;
        let expected_g: Vec<f32> = vals.iter().map(|&v| 2.0 * v).collect();
        assert_close(
            "unflatten_non_contig.grad",
            &base.grad().expect("grad").to_f32_vec()?,
            &expected_g,
            1e-5,
        );

        // 2. Complex NarrowBackward, SelectBackward, SliceBackward (step=1 and step=2).
        let x_re = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?;
        let x_im = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0, 50.0], &[5], Device::Cpu)?;
        let cx = crate::ops::complex_fft::complex(&x_re, &x_im)?.with_requires_grad(true);
        let n = cx.narrow(0, 1, 3)?;
        let loss_n = n.real()?.add(&n.imag()?)?.sum_dims(&[], false)?;
        let gn = grad_ext(
            &[loss_n],
            std::slice::from_ref(&cx),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("gn");
        assert_close(
            "complex_narrow.re",
            &gn.real()?.to_f32_vec()?,
            &[0.0, 1.0, 1.0, 1.0, 0.0],
            1e-5,
        );
        assert_close(
            "complex_narrow.im",
            &gn.imag()?.to_f32_vec()?,
            &[0.0, 1.0, 1.0, 1.0, 0.0],
            1e-5,
        );

        let sel = cx.select(0, 2)?;
        let loss_sel = sel.real()?.add(&sel.imag()?)?;
        let gs = grad_ext(
            &[loss_sel],
            std::slice::from_ref(&cx),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("gs");
        assert_close(
            "complex_select.re",
            &gs.real()?.to_f32_vec()?,
            &[0.0, 0.0, 1.0, 0.0, 0.0],
            1e-5,
        );
        assert_close(
            "complex_select.im",
            &gs.imag()?.to_f32_vec()?,
            &[0.0, 0.0, 1.0, 0.0, 0.0],
            1e-5,
        );

        let sl = cx.slice(0, Some(0), Some(5), 2)?;
        let loss_sl = sl.real()?.add(&sl.imag()?)?.sum_dims(&[], false)?;
        let gsl = grad_ext(&[loss_sl], &[cx], None, false, false, false)?[0]
            .clone()
            .expect("gsl");
        assert_close(
            "complex_slice.re",
            &gsl.real()?.to_f32_vec()?,
            &[1.0, 0.0, 1.0, 0.0, 1.0],
            1e-5,
        );
        assert_close(
            "complex_slice.im",
            &gsl.imag()?.to_f32_vec()?,
            &[1.0, 0.0, 1.0, 0.0, 1.0],
            1e-5,
        );
        Ok(())
    }
}
