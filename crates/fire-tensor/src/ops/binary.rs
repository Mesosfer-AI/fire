//! Differentiable broadcasted binary elementwise ops (`add`, `sub`, `mul`, `div`).

use std::sync::Arc;

use fire_backend::BinaryOp;
use fire_types::{FireResult, Shape};

use crate::autograd::{is_grad_enabled, reduce_grad_to_shape, GradNode, SavedTensor};
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

struct AddSubBackward {
    a: Tensor,
    b: Tensor,
    is_sub: bool,
}

impl GradNode for AddSubBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.a.clone(), self.b.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let ga = if self.a.requires_grad() {
            Some(reduce_grad_to_shape(grad_output, self.a.shape())?)
        } else {
            None
        };
        let gb = if self.b.requires_grad() {
            let g = if self.is_sub {
                grad_output.neg()?
            } else {
                grad_output.clone()
            };
            Some(reduce_grad_to_shape(&g, self.b.shape())?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }
}

struct MulBackward {
    a: Tensor,
    b: Tensor,
    saved_a: SavedTensor,
    saved_b: SavedTensor,
}

impl GradNode for MulBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.a.clone(), self.b.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let ga = if self.a.requires_grad() {
            let b_val = self.saved_b.check_and_get()?;
            Some(reduce_grad_to_shape(
                &grad_output.mul(b_val)?,
                self.a.shape(),
            )?)
        } else {
            None
        };
        let gb = if self.b.requires_grad() {
            let a_val = self.saved_a.check_and_get()?;
            Some(reduce_grad_to_shape(
                &grad_output.mul(a_val)?,
                self.b.shape(),
            )?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }
}

struct DivBackward {
    a: Tensor,
    b: Tensor,
    saved_a: SavedTensor,
    saved_b: SavedTensor,
}

impl GradNode for DivBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.a.clone(), self.b.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let ga = if self.a.requires_grad() {
            let b_val = self.saved_b.check_and_get()?;
            Some(reduce_grad_to_shape(
                &grad_output.div(b_val)?,
                self.a.shape(),
            )?)
        } else {
            None
        };
        let gb = if self.b.requires_grad() {
            let a_val = self.saved_a.check_and_get()?;
            let b_val = self.saved_b.check_and_get()?;
            let b_sq = b_val.mul(b_val)?;
            let raw = grad_output.mul(a_val)?.neg()?.div(&b_sq)?;
            Some(reduce_grad_to_shape(&raw, self.b.shape())?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }
}

impl Tensor {
    fn binary_op(&self, other: &Tensor, op: BinaryOp, name: &str) -> FireResult<Self> {
        validate_same_device(name, self, other)?;
        validate_same_dtype(name, self, other)?;
        let out_shape = Shape::broadcast(self.shape(), other.shape())?;
        let out_buf = Tensor::with_two_views(self, other, |va, vb| {
            fire_backend::run_binary(op, va, vb, &out_shape)
        })?;

        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && (self.requires_grad() || other.requires_grad()) {
                match op {
                    BinaryOp::Add => Some(Arc::new(AddSubBackward {
                        a: self.clone(),
                        b: other.clone(),
                        is_sub: false,
                    })),
                    BinaryOp::Sub => Some(Arc::new(AddSubBackward {
                        a: self.clone(),
                        b: other.clone(),
                        is_sub: true,
                    })),
                    BinaryOp::Mul => Some(Arc::new(MulBackward {
                        a: self.clone(),
                        b: other.clone(),
                        saved_a: SavedTensor::save(self),
                        saved_b: SavedTensor::save(other),
                    })),
                    BinaryOp::Div => Some(Arc::new(DivBackward {
                        a: self.clone(),
                        b: other.clone(),
                        saved_a: SavedTensor::save(self),
                        saved_b: SavedTensor::save(other),
                    })),
                    BinaryOp::Maximum | BinaryOp::Minimum => None,
                }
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

    /// Elementwise broadcasted addition `self + other`.
    pub fn add(&self, other: &Tensor) -> FireResult<Self> {
        self.binary_op(other, BinaryOp::Add, "add")
    }

    /// Elementwise broadcasted subtraction `self - other`.
    pub fn sub(&self, other: &Tensor) -> FireResult<Self> {
        self.binary_op(other, BinaryOp::Sub, "sub")
    }

    /// Elementwise broadcasted multiplication `self * other`.
    pub fn mul(&self, other: &Tensor) -> FireResult<Self> {
        self.binary_op(other, BinaryOp::Mul, "mul")
    }

    /// Elementwise broadcasted division `self / other`.
    pub fn div(&self, other: &Tensor) -> FireResult<Self> {
        self.binary_op(other, BinaryOp::Div, "div")
    }
}
