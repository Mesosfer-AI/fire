//! Zero-copy strided tensor views (`view`, `view_signed`, `reshape`, `reshape_signed`,
//! `transpose`, `t`, `permute`, `narrow`, `expand`, `unsqueeze`, `squeeze`, `squeeze_dim`,
//! `flatten`, `select`, `slice`) and their differentiable autograd backward nodes.

use std::sync::Arc;

use fire_types::{FireError, FireResult, Shape, Strides};

use crate::autograd::{is_grad_enabled, reduce_grad_to_shape, GradNode, SavedSlot};
use crate::tensor::Tensor;

fn maybe_grad<N: GradNode + 'static>(
    t: &Tensor,
    build: impl FnOnce() -> N,
) -> Option<Arc<dyn GradNode>> {
    (is_grad_enabled() && t.requires_grad() && t.dtype().is_floating_point())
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

impl GradNode for NarrowBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        if self.length == 0 || grad_output.numel() == 0 {
            let grad_in = Tensor::zeros(
                self.input_shape.dims(),
                grad_output.dtype(),
                grad_output.device(),
            )?;
            return Ok(vec![Some(grad_in)]);
        }
        if grad_output.dtype().is_floating_point() {
            let rank = self.input_shape.rank();
            let dim_size = self.input_shape.dims()[self.dim];
            let right = dim_size.saturating_sub(self.start + self.length);
            if self.start == 0 && right == 0 {
                return Ok(vec![Some(grad_output.clone())]);
            }
            let mut pad_pairs = vec![0isize; 2 * (rank - self.dim)];
            let pair_start = pad_pairs.len() - 2;
            pad_pairs[pair_start] = self.start as isize;
            pad_pairs[pair_start + 1] = right as isize;
            let grad_in = crate::autograd::no_grad(|| grad_output.pad(&pad_pairs, 0.0))?;
            return Ok(vec![Some(grad_in)]);
        }
        let grad_in = Tensor::zeros(
            self.input_shape.dims(),
            grad_output.dtype(),
            grad_output.device(),
        )?;
        let slice = grad_in.narrow(self.dim as isize, self.start, self.length)?;
        slice.add_scaled_(grad_output, 1.0)?;
        Ok(vec![Some(grad_in)])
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

impl GradNode for SelectBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let grad_in = Tensor::zeros(
            self.input_shape.dims(),
            grad_output.dtype(),
            grad_output.device(),
        )?;
        if grad_output.numel() > 0 {
            let target = grad_in.select(self.dim as isize, self.index as isize)?;
            target.add_scaled_(grad_output, 1.0)?;
        }
        Ok(vec![Some(grad_in)])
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

impl GradNode for SliceBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let grad_in = Tensor::zeros(
            self.input_shape.dims(),
            grad_output.dtype(),
            grad_output.device(),
        )?;
        if grad_output.numel() > 0 {
            let target = grad_in.slice(
                self.dim as isize,
                Some(self.start as isize),
                Some(self.end as isize),
                self.step,
            )?;
            target.add_scaled_(grad_output, 1.0)?;
        }
        Ok(vec![Some(grad_in)])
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
}
