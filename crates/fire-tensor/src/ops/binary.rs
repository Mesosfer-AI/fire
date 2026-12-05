//! Differentiable broadcasted binary elementwise ops (`add`, `sub`, `mul`, `div`, `maximum`, `minimum`).

use std::sync::Arc;

use fire_backend::BinaryOp;
use fire_types::{DType, FireResult, Shape};

use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::{scalar_const_like, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

struct AddSubBackward {
    state: SavedSlot<(Tensor, Tensor)>,
    is_sub: bool,
}

impl GradNode for AddSubBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, b) = self.state.get()?;
        let ga = if a.requires_grad() {
            Some(reduce_grad_to_shape(grad_output, a.shape())?)
        } else {
            None
        };
        let gb = if b.requires_grad() {
            let g = if self.is_sub {
                grad_output.neg()?
            } else {
                grad_output.clone()
            };
            Some(reduce_grad_to_shape(&g, b.shape())?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct MulBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for MulBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, b, saved_a, saved_b) = self.state.get()?;
        let ga = if a.requires_grad() {
            let b_val = saved_b.check_and_get()?;
            Some(reduce_grad_to_shape(&grad_output.mul(b_val)?, a.shape())?)
        } else {
            None
        };
        let gb = if b.requires_grad() {
            let a_val = saved_a.check_and_get()?;
            Some(reduce_grad_to_shape(&grad_output.mul(a_val)?, b.shape())?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct DivBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for DivBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, b, saved_a, saved_b) = self.state.get()?;
        let ga = if a.requires_grad() {
            let b_val = saved_b.check_and_get()?;
            Some(reduce_grad_to_shape(&grad_output.div(b_val)?, a.shape())?)
        } else {
            None
        };
        let gb = if b.requires_grad() {
            let a_val = saved_a.check_and_get()?;
            let b_val = saved_b.check_and_get()?;
            let b_sq = b_val.mul(b_val)?;
            let raw = grad_output.mul(a_val)?.neg()?.div(&b_sq)?;
            Some(reduce_grad_to_shape(&raw, b.shape())?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct MaxMinBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
    is_max: bool,
}

impl GradNode for MaxMinBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, saved_a, saved_b) = self.state.get()?;
        let a = saved_a.check_and_get()?;
        let b = saved_b.check_and_get()?;

        let half = scalar_const_like(0.5, grad_output)?;
        let eq = a.eq_tensor(b)?;
        let tie_or_grad = Tensor::where_cond(&eq, &grad_output.mul(&half)?, grad_output)?;

        let ga = if a_orig.requires_grad() {
            let lose_a = if self.is_max {
                a.lt_tensor(b)?
            } else {
                a.gt_tensor(b)?
            };
            let raw_a = tie_or_grad.masked_fill(&lose_a, 0.0)?;
            Some(reduce_grad_to_shape(&raw_a, a_orig.shape())?)
        } else {
            None
        };

        let gb = if b_orig.requires_grad() {
            let lose_b = if self.is_max {
                a.gt_tensor(b)?
            } else {
                a.lt_tensor(b)?
            };
            let raw_b = tie_or_grad.masked_fill(&lose_b, 0.0)?;
            Some(reduce_grad_to_shape(&raw_b, b_orig.shape())?)
        } else {
            None
        };

        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

impl Tensor {
    fn binary_op(&self, other: &Tensor, op: BinaryOp, name: &str) -> FireResult<Self> {
        validate_same_device(name, self, other)?;
        let (lhs, rhs) = if crate::ops::amp::is_autocast_enabled()
            && self.dtype() != other.dtype()
            && self.dtype().is_floating_point()
            && other.dtype().is_floating_point()
        {
            let target_dt = fire_types::DType::promote(self.dtype(), other.dtype());
            let a = if self.dtype() == target_dt {
                self.clone()
            } else {
                self.to_dtype(target_dt)?
            };
            let b = if other.dtype() == target_dt {
                other.clone()
            } else {
                other.to_dtype(target_dt)?
            };
            (a, b)
        } else {
            validate_same_dtype(name, self, other)?;
            (self.clone(), other.clone())
        };
        let out_shape = Shape::broadcast(lhs.shape(), rhs.shape())?;
        let out_buf = Tensor::with_two_views(&lhs, &rhs, |va, vb| {
            fire_backend::run_binary(op, va, vb, &out_shape)
        })?;

        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && (lhs.requires_grad() || rhs.requires_grad()) {
                match op {
                    BinaryOp::Add => Some(Arc::new(AddSubBackward {
                        state: SavedSlot::new((lhs.clone(), rhs.clone())),
                        is_sub: false,
                    })),
                    BinaryOp::Sub => Some(Arc::new(AddSubBackward {
                        state: SavedSlot::new((lhs.clone(), rhs.clone())),
                        is_sub: true,
                    })),
                    BinaryOp::Mul => Some(Arc::new(MulBackward {
                        state: SavedSlot::new((
                            lhs.clone(),
                            rhs.clone(),
                            SavedTensor::save(&lhs)?,
                            SavedTensor::save(&rhs)?,
                        )),
                    })),
                    BinaryOp::Div => Some(Arc::new(DivBackward {
                        state: SavedSlot::new((
                            lhs.clone(),
                            rhs.clone(),
                            SavedTensor::save(&lhs)?,
                            SavedTensor::save(&rhs)?,
                        )),
                    })),
                    BinaryOp::Maximum | BinaryOp::Minimum => None,
                }
            } else {
                None
            };

        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            lhs.dtype(),
            grad_fn,
        ))
    }

    fn max_min_op(&self, other: &Tensor, is_max: bool) -> FireResult<Self> {
        let name = if is_max { "maximum" } else { "minimum" };
        validate_same_device(name, self, other)?;
        let out_shape = Shape::broadcast(self.shape(), other.shape())?;
        let out_dtype = DType::promote(self.dtype(), other.dtype());

        if !out_dtype.is_floating_point() {
            let a = if self.dtype() == out_dtype {
                self.clone()
            } else {
                no_grad(|| self.to_dtype(out_dtype))?
            };
            let b = if other.dtype() == out_dtype {
                other.clone()
            } else {
                no_grad(|| other.to_dtype(out_dtype))?
            };
            let mask = if is_max {
                a.ge_tensor(&b)?
            } else {
                a.le_tensor(&b)?
            };
            return Tensor::where_cond(&mask, &a, &b);
        }

        let a = if self.dtype() == out_dtype {
            self.clone()
        } else {
            self.to_dtype(out_dtype)?
        };
        let b = if other.dtype() == out_dtype {
            other.clone()
        } else {
            other.to_dtype(out_dtype)?
        };
        let op = if is_max {
            BinaryOp::Maximum
        } else {
            BinaryOp::Minimum
        };
        let out_buf = Tensor::with_two_views(&a, &b, |va, vb| {
            fire_backend::run_binary(op, va, vb, &out_shape)
        })?;

        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && (a.requires_grad() || b.requires_grad()) {
                Some(Arc::new(MaxMinBackward {
                    state: SavedSlot::new((
                        a.clone(),
                        b.clone(),
                        SavedTensor::save(&a)?,
                        SavedTensor::save(&b)?,
                    )),
                    is_max,
                }))
            } else {
                None
            };

        Ok(Self::from_buffer_with_grad(
            out_buf, out_shape, out_dtype, grad_fn,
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

    /// Elementwise broadcasted maximum `max(self, other)` with dtype promotion, NaN propagation,
    /// and PyTorch-parity autograd (0.5 tie-splitting).
    pub fn maximum(&self, other: &Tensor) -> FireResult<Self> {
        self.max_min_op(other, true)
    }

    /// Elementwise broadcasted minimum `min(self, other)` with dtype promotion, NaN propagation,
    /// and PyTorch-parity autograd (0.5 tie-splitting).
    pub fn minimum(&self, other: &Tensor) -> FireResult<Self> {
        self.max_min_op(other, false)
    }
}
