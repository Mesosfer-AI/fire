//! Zero-copy strided tensor views (`view`, `reshape`, `transpose`, `t`, `permute`, `narrow`, `expand`)
//! and their differentiable autograd backward nodes.

use std::sync::Arc;

use fire_types::{FireError, FireResult, Shape, Strides};

use crate::autograd::{is_grad_enabled, reduce_grad_to_shape, GradNode};
use crate::tensor::Tensor;

struct ReshapeBackward {
    input: Tensor,
    input_shape: Shape,
}

impl GradNode for ReshapeBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.reshape(self.input_shape.dims())?)])
    }
}

struct TransposeBackward {
    input: Tensor,
    dim0: usize,
    dim1: usize,
}

impl GradNode for TransposeBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(
            grad_output.transpose(self.dim0 as isize, self.dim1 as isize)?,
        )])
    }
}

struct PermuteBackward {
    input: Tensor,
    inv_dims: Vec<usize>,
}

impl GradNode for PermuteBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.permute(&self.inv_dims)?)])
    }
}

struct NarrowBackward {
    input: Tensor,
    dim: usize,
    start: usize,
    length: usize,
}

impl GradNode for NarrowBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let grad_in = Tensor::zeros(self.input.dims(), grad_output.dtype(), grad_output.device())?;
        if self.length > 0 && grad_output.numel() > 0 {
            let slice = grad_in.narrow(self.dim as isize, self.start, self.length)?;
            slice.add_scaled_(grad_output, 1.0)?;
        }
        Ok(vec![Some(grad_in)])
    }
}

struct ExpandBackward {
    input: Tensor,
    input_shape: Shape,
}

impl GradNode for ExpandBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(reduce_grad_to_shape(
            grad_output,
            &self.input_shape,
        )?)])
    }
}

struct IdentityViewBackward {
    input: Tensor,
}

impl GradNode for IdentityViewBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.clone())])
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
        let target = Shape::new(shape);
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
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(ReshapeBackward {
                input: self.clone(),
                input_shape: self.shape().clone(),
            }))
        } else {
            None
        };
        Ok(self.make_view_tensor(target, new_strides, self.storage_offset(), grad_fn))
    }

    /// Returns a tensor with `shape`, zero-copy if contiguous or materialized first otherwise.
    pub fn reshape(&self, shape: &[usize]) -> FireResult<Self> {
        let target = Shape::new(shape);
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

    /// Swaps dimensions `dim0` and `dim1` via stride swap (zero-copy, `is_view = true`).
    pub fn transpose(&self, dim0: isize, dim1: isize) -> FireResult<Self> {
        let d0 = self.shape().resolve_dim(dim0)?;
        let d1 = self.shape().resolve_dim(dim1)?;
        let mut new_dims = self.dims().to_vec();
        let mut new_strides = self.strides().as_slice().to_vec();
        new_dims.swap(d0, d1);
        new_strides.swap(d0, d1);

        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(TransposeBackward {
                input: self.clone(),
                dim0: d0,
                dim1: d1,
            }))
        } else {
            None
        };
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
                let grad_fn: Option<Arc<dyn GradNode>> =
                    if is_grad_enabled() && self.requires_grad() {
                        Some(Arc::new(IdentityViewBackward {
                            input: self.clone(),
                        }))
                    } else {
                        None
                    };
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
                "permute() expected {} dims for rank {}, got {}",
                rank,
                rank,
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
                    "Invalid permutation {:?} for rank {rank}",
                    dims
                )));
            }
            seen[src_dim] = true;
            inv_dims[src_dim] = out_idx;
            new_dims.push(old_dims[src_dim]);
            new_strides.push(old_strides[src_dim]);
        }

        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(PermuteBackward {
                input: self.clone(),
                inv_dims,
            }))
        } else {
            None
        };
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

        let new_offset = self
            .storage_offset()
            .checked_add(
                start
                    .checked_mul(self.strides().as_slice()[d])
                    .ok_or_else(|| FireError::OutOfBounds("narrow offset overflow".into()))?,
            )
            .ok_or_else(|| FireError::OutOfBounds("narrow offset overflow".into()))?;

        let mut new_dims = self.dims().to_vec();
        new_dims[d] = length;

        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(NarrowBackward {
                input: self.clone(),
                dim: d,
                start,
                length,
            }))
        } else {
            None
        };
        Ok(self.make_view_tensor(
            Shape::from(new_dims),
            self.strides().clone(),
            new_offset,
            grad_fn,
        ))
    }

    /// Broadcasts singleton dimensions to `shape` with zero-stride views (zero-copy).
    pub fn expand(&self, shape: &[usize]) -> FireResult<Self> {
        let target = Shape::new(shape);
        let new_strides = self.strides().expand(self.shape(), &target)?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(ExpandBackward {
                input: self.clone(),
                input_shape: self.shape().clone(),
            }))
        } else {
            None
        };
        Ok(self.make_view_tensor(target, new_strides, self.storage_offset(), grad_fn))
    }
}
