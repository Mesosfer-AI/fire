//! Differentiable 2D and 3D batched matrix multiplication (`matmul`).

use std::sync::Arc;

use fire_types::{FireResult, Shape};

use crate::autograd::{is_grad_enabled, GradNode, SavedTensor};
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

struct MatmulBackward {
    a: Tensor,
    b: Tensor,
    saved_a: SavedTensor,
    saved_b: SavedTensor,
}

impl GradNode for MatmulBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.a.clone(), self.b.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let ga = if self.a.requires_grad() {
            let b_val = self.saved_b.check_and_get()?;
            let bt = b_val.transpose(-2, -1)?;
            Some(grad_output.matmul(&bt)?)
        } else {
            None
        };
        let gb = if self.b.requires_grad() {
            let a_val = self.saved_a.check_and_get()?;
            let at = a_val.transpose(-2, -1)?;
            Some(at.matmul(grad_output)?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }
}

impl Tensor {
    /// 2D matrix multiplication `[M, K] @ [K, N]` or 3D batched `[B, M, K] @ [B, K, N]`.
    pub fn matmul(&self, other: &Tensor) -> FireResult<Self> {
        validate_same_device("matmul", self, other)?;
        validate_same_dtype("matmul", self, other)?;
        validate_float_dtype("matmul", self)?;
        let _ = Shape::matmul_output(self.shape(), other.shape())?;

        let (out_shape, out_buf) = Tensor::with_two_views(self, other, fire_backend::run_matmul)?;

        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && (self.requires_grad() || other.requires_grad()) {
                Some(Arc::new(MatmulBackward {
                    a: self.clone(),
                    b: other.clone(),
                    saved_a: SavedTensor::save(self),
                    saved_b: SavedTensor::save(other),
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
}
