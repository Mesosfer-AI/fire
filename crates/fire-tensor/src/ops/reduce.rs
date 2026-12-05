//! Differentiable dimension reductions (`sum`, `mean`, `var`, `max`, `argmax`) and `softmax`/`log_softmax`.

use std::sync::Arc;

use fire_backend::ReduceOp;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, GradNode, SavedTensor};
use crate::ops::{scalar_const_like, validate_float_dtype};
use crate::tensor::Tensor;

fn unsqueeze_reduced(t: &Tensor, dim: usize, keepdim: bool) -> FireResult<Tensor> {
    if keepdim {
        return Ok(t.clone());
    }
    let mut dims = t.dims().to_vec();
    dims.insert(dim, 1);
    t.reshape(&dims)
}

struct SumMeanBackward {
    input: Tensor,
    input_shape: Shape,
    dim: usize,
    keepdim: bool,
    is_mean: bool,
}

impl GradNode for SumMeanBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let expanded = unsqueeze_reduced(grad_output, self.dim, self.keepdim)?
            .expand(self.input_shape.dims())?;
        let grad_in = if self.is_mean {
            let n = self.input_shape.dims()[self.dim] as f32;
            let scale = scalar_const_like(1.0 / n, &expanded)?;
            expanded.mul(&scale)?
        } else {
            expanded.contiguous()?
        };
        Ok(vec![Some(grad_in)])
    }
}

struct VarBackward {
    input: Tensor,
    saved_x: SavedTensor,
    dim: usize,
    keepdim: bool,
}

impl GradNode for VarBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let x = self.saved_x.check_and_get()?;
        let n = x.dims()[self.dim] as f32;
        let mean = x.mean_dim(self.dim as isize, true)?;
        let centered = x.sub(&mean)?;
        let g = unsqueeze_reduced(grad_output, self.dim, self.keepdim)?;
        let scale = scalar_const_like(2.0 / n, x)?;
        Ok(vec![Some(g.mul(&centered)?.mul(&scale)?)])
    }
}

struct MaxBackward {
    input: Tensor,
    saved_x: SavedTensor,
    dim: usize,
}

impl GradNode for MaxBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let x = self.saved_x.check_and_get()?;
        if x.device() == Device::Meta {
            return Ok(vec![Some(Tensor::zeros(
                x.dims(),
                x.dtype(),
                Device::Meta,
            )?)]);
        }

        let dims = x.dims();
        let outer: usize = dims[..self.dim].iter().copied().product();
        let axis = dims[self.dim];
        let inner: usize = dims[self.dim + 1..].iter().copied().product();

        crate::record_host_fallback(x.device());
        let argmax = x.argmax_dim(self.dim as isize, false)?.to_i32_vec()?;
        let g_vals = grad_output.to_f32_vec()?;
        let mut grad_x = vec![0.0f32; x.numel()];

        for o in 0..outer {
            for i in 0..inner {
                let r_idx = o * inner + i;
                let a = argmax[r_idx];
                if a < 0 || (a as usize) >= axis {
                    return Err(FireError::OutOfBounds(format!(
                        "MaxBackward argmax {a} out of range for axis size {axis}"
                    )));
                }
                let x_idx = (o * axis + a as usize) * inner + i;
                grad_x[x_idx] = g_vals[r_idx];
            }
        }

        let out = Tensor::from_f32(&grad_x, dims, x.device())?;
        let out = if x.dtype() == DType::F32 {
            out
        } else {
            out.to_dtype(x.dtype())?
        };
        Ok(vec![Some(out)])
    }
}

struct SoftmaxBackward {
    input: Tensor,
    saved_y: SavedTensor,
    dim: usize,
    log: bool,
}

impl GradNode for SoftmaxBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let y = self.saved_y.check_and_get()?;
        let grad_in = if self.log {
            let sum_g = grad_output.sum_dim(self.dim as isize, true)?;
            grad_output.sub(&y.exp()?.mul(&sum_g)?)?
        } else {
            let dot = grad_output.mul(y)?.sum_dim(self.dim as isize, true)?;
            y.mul(&grad_output.sub(&dot)?)?
        };
        Ok(vec![Some(grad_in)])
    }
}

impl Tensor {
    /// Sums elements along `dim` (supporting negative Python-style indices).
    pub fn sum_dim(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        validate_float_dtype("sum_dim", self)?;
        let d = self.shape().resolve_dim(dim)?;
        let (out_shape, out_buf) =
            self.with_view(|vx| fire_backend::run_reduce(ReduceOp::Sum, vx, d, keepdim))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(SumMeanBackward {
                input: self.clone(),
                input_shape: self.shape().clone(),
                dim: d,
                keepdim,
                is_mean: false,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// Computes arithmetic mean along `dim`.
    pub fn mean_dim(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        validate_float_dtype("mean_dim", self)?;
        let d = self.shape().resolve_dim(dim)?;
        let (out_shape, out_buf) =
            self.with_view(|vx| fire_backend::run_reduce(ReduceOp::Mean, vx, d, keepdim))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(SumMeanBackward {
                input: self.clone(),
                input_shape: self.shape().clone(),
                dim: d,
                keepdim,
                is_mean: true,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// Computes population variance (`unbiased = false`) along `dim`.
    pub fn var_dim(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        validate_float_dtype("var_dim", self)?;
        let d = self.shape().resolve_dim(dim)?;
        let (out_shape, out_buf) =
            self.with_view(|vx| fire_backend::run_reduce(ReduceOp::Var, vx, d, keepdim))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(VarBackward {
                input: self.clone(),
                saved_x: SavedTensor::save(self),
                dim: d,
                keepdim,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// Computes maximum values along `dim`.
    pub fn max_dim(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        validate_float_dtype("max_dim", self)?;
        let d = self.shape().resolve_dim(dim)?;
        let (out_shape, out_buf) =
            self.with_view(|vx| fire_backend::run_reduce(ReduceOp::Max, vx, d, keepdim))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(MaxBackward {
                input: self.clone(),
                saved_x: SavedTensor::save(self),
                dim: d,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// Returns indices (`DType::I32`) of maximum elements along `dim` (non-differentiable).
    pub fn argmax_dim(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        let d = self.shape().resolve_dim(dim)?;
        let (out_shape, out_buf) = self.with_view(|vx| fire_backend::run_argmax(vx, d, keepdim))?;
        Ok(Self::from_storage_buffer(out_buf, out_shape, DType::I32))
    }

    /// Numerically stable softmax along `dim`.
    pub fn softmax(&self, dim: isize) -> FireResult<Self> {
        self.softmax_impl(dim, false)
    }

    /// Numerically stable log-softmax along `dim`.
    pub fn log_softmax(&self, dim: isize) -> FireResult<Self> {
        self.softmax_impl(dim, true)
    }

    fn softmax_impl(&self, dim: isize, log: bool) -> FireResult<Self> {
        let name = if log { "log_softmax" } else { "softmax" };
        validate_float_dtype(name, self)?;
        let d = self.shape().resolve_dim(dim)?;
        let out_buf = self.with_view(|vx| fire_backend::run_softmax(vx, d, log))?;
        let raw_out = Self::from_storage_buffer(out_buf, self.shape().clone(), self.dtype());

        if !is_grad_enabled() || !self.requires_grad() {
            return Ok(raw_out);
        }
        let node = SoftmaxBackward {
            input: self.clone(),
            saved_y: SavedTensor::save(&raw_out),
            dim: d,
            log,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    }
}
