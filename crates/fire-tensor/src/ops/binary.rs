//! Differentiable broadcasted binary elementwise ops (`add`, `sub`, `mul`, `div`, `maximum`,
//! `minimum`, `atan2`, `fmod`, `remainder`, `lerp_scalar`, `lerp_tensor`).

use std::sync::Arc;

use fire_backend::BinaryOp;
use fire_types::{DType, FireError, FireResult, Shape};

use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::{
    scalar_const_f64_like, scalar_const_like, validate_float_dtype, validate_same_device,
    validate_same_dtype,
};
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

pub(super) struct MulBackward {
    state: SavedSlot<(Tensor, Tensor, Option<SavedTensor>, Option<SavedTensor>)>,
}

impl MulBackward {
    pub(super) fn saved(a: &Tensor, b: &Tensor) -> FireResult<Self> {
        let saved_a = b
            .requires_grad()
            .then(|| SavedTensor::save(a))
            .transpose()?;
        let saved_b = a
            .requires_grad()
            .then(|| SavedTensor::save(b))
            .transpose()?;
        Ok(Self {
            state: SavedSlot::new((a.clone(), b.clone(), saved_a, saved_b)),
        })
    }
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
            let b_val = saved_b
                .as_ref()
                .ok_or_else(|| FireError::BackendError("Missing saved rhs in MulBackward".into()))?
                .check_and_get()?;
            Some(reduce_grad_to_shape(&grad_output.mul(b_val)?, a.shape())?)
        } else {
            None
        };
        let gb = if b.requires_grad() {
            let a_val = saved_a
                .as_ref()
                .ok_or_else(|| FireError::BackendError("Missing saved lhs in MulBackward".into()))?
                .check_and_get()?;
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
    state: SavedSlot<(Tensor, Tensor, Option<SavedTensor>, Option<SavedTensor>)>,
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
            let b_val = saved_b
                .as_ref()
                .ok_or_else(|| FireError::BackendError("Missing saved rhs in DivBackward".into()))?
                .check_and_get()?;
            Some(reduce_grad_to_shape(&grad_output.div(b_val)?, a.shape())?)
        } else {
            None
        };
        let gb = if b.requires_grad() {
            let a_val = saved_a
                .as_ref()
                .ok_or_else(|| FireError::BackendError("Missing saved lhs in DivBackward".into()))?
                .check_and_get()?;
            let b_val = saved_b
                .as_ref()
                .ok_or_else(|| FireError::BackendError("Missing saved rhs in DivBackward".into()))?
                .check_and_get()?;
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

struct Atan2Backward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for Atan2Backward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(y, x, _, _)| vec![y.clone(), x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (y, x, saved_y, saved_x) = self.state.get()?;
        let y_saved = saved_y.check_and_get()?;
        let x_saved = saved_x.check_and_get()?;

        if !is_grad_enabled() {
            let (gy_buf, gx_buf) =
                Tensor::with_three_views(grad_output, y_saved, x_saved, |vg, vy, vx| {
                    fire_backend::run_atan2_backward(vg, vy, vx)
                })?;
            let gy = if y.requires_grad() {
                Some(Tensor::from_storage_buffer(
                    gy_buf,
                    y.shape().clone(),
                    y.dtype(),
                ))
            } else {
                None
            };
            let gx = if x.requires_grad() {
                Some(Tensor::from_storage_buffer(
                    gx_buf,
                    x.shape().clone(),
                    x.dtype(),
                ))
            } else {
                None
            };
            return Ok(vec![gy, gx]);
        }

        // Higher-order autograd (`create_graph=True`): build differentiable ops on live inputs.
        let denom = x.square()?.add(&y.square()?)?;
        let gy = if y.requires_grad() {
            let raw = grad_output.mul(&x)?.div(&denom)?;
            Some(reduce_grad_to_shape(&raw, y.shape())?)
        } else {
            None
        };
        let gx = if x.requires_grad() {
            let raw = grad_output.mul(&y)?.neg()?.div(&denom)?;
            Some(reduce_grad_to_shape(&raw, x.shape())?)
        } else {
            None
        };
        Ok(vec![gy, gx])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct FmodRemainderBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
    is_remainder: bool,
}

impl GradNode for FmodRemainderBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, b, saved_a, saved_b) = self.state.get()?;
        let ga = if a.requires_grad() {
            Some(reduce_grad_to_shape(grad_output, a.shape())?)
        } else {
            None
        };
        let gb = if b.requires_grad() {
            let a_saved = saved_a.check_and_get()?;
            let b_saved = saved_b.check_and_get()?;
            let q = if self.is_remainder {
                a_saved.div(b_saved)?.floor()?
            } else {
                a_saved.div(b_saved)?.trunc()?
            };
            let raw = grad_output.mul(&q)?.neg()?;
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

struct LerpScalarBackward {
    state: SavedSlot<(Tensor, Tensor)>,
    weight: f64,
}

impl GradNode for LerpScalarBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(start, end)| vec![start.clone(), end.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (start, end) = self.state.get()?;
        let g_start = if start.requires_grad() {
            let w1 = scalar_const_f64_like(1.0 - self.weight, grad_output)?;
            Some(reduce_grad_to_shape(&grad_output.mul(&w1)?, start.shape())?)
        } else {
            None
        };
        let g_end = if end.requires_grad() {
            let w = scalar_const_f64_like(self.weight, grad_output)?;
            Some(reduce_grad_to_shape(&grad_output.mul(&w)?, end.shape())?)
        } else {
            None
        };
        Ok(vec![g_start, g_end])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

type LerpTensorSavedState = (
    Tensor,
    Tensor,
    Tensor,
    Option<SavedTensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
);

struct LerpTensorBackward {
    state: SavedSlot<LerpTensorSavedState>,
}

impl GradNode for LerpTensorBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(s, e, w, _, _, _)| vec![s.clone(), e.clone(), w.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (start, end, weight, saved_s, saved_e, saved_w) = self.state.get()?;

        let g_start = if start.requires_grad() {
            let w_val = saved_w
                .as_ref()
                .ok_or_else(|| {
                    FireError::BackendError("Missing saved weight in LerpTensorBackward".into())
                })?
                .check_and_get()?;
            let one = scalar_const_like(1.0, w_val)?;
            let raw = grad_output.mul(&one.sub(w_val)?)?;
            Some(reduce_grad_to_shape(&raw, start.shape())?)
        } else {
            None
        };
        let g_end = if end.requires_grad() {
            let w_val = saved_w
                .as_ref()
                .ok_or_else(|| {
                    FireError::BackendError("Missing saved weight in LerpTensorBackward".into())
                })?
                .check_and_get()?;
            let raw = grad_output.mul(w_val)?;
            Some(reduce_grad_to_shape(&raw, end.shape())?)
        } else {
            None
        };
        let g_weight = if weight.requires_grad() {
            let s_val = saved_s
                .as_ref()
                .ok_or_else(|| {
                    FireError::BackendError("Missing saved start in LerpTensorBackward".into())
                })?
                .check_and_get()?;
            let e_val = saved_e
                .as_ref()
                .ok_or_else(|| {
                    FireError::BackendError("Missing saved end in LerpTensorBackward".into())
                })?
                .check_and_get()?;
            let raw = grad_output.mul(&e_val.sub(s_val)?)?;
            Some(reduce_grad_to_shape(&raw, weight.shape())?)
        } else {
            None
        };
        Ok(vec![g_start, g_end, g_weight])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

fn promote_float_pair(op: &str, a: &Tensor, b: &Tensor) -> FireResult<(Tensor, Tensor, DType)> {
    validate_same_device(op, a, b)?;
    validate_float_dtype(op, a)?;
    validate_float_dtype(op, b)?;
    let dt = DType::promote(a.dtype(), b.dtype());
    let a_p = if a.dtype() == dt {
        a.clone()
    } else {
        a.to_dtype(dt)?
    };
    let b_p = if b.dtype() == dt {
        b.clone()
    } else {
        b.to_dtype(dt)?
    };
    Ok((a_p, b_p, dt))
}

fn promote_non_bool_pair(op: &str, a: &Tensor, b: &Tensor) -> FireResult<(Tensor, Tensor, DType)> {
    validate_same_device(op, a, b)?;
    if a.dtype() == DType::Bool || b.dtype() == DType::Bool {
        return Err(FireError::DTypeMismatch(format!(
            "{op} does not support Bool dtype"
        )));
    }
    let dt = DType::promote(a.dtype(), b.dtype());
    let cast = |t: &Tensor| -> FireResult<Tensor> {
        if t.dtype() == dt {
            Ok(t.clone())
        } else if dt.is_floating_point() {
            t.to_dtype(dt)
        } else {
            no_grad(|| t.to_dtype(dt))
        }
    };
    Ok((cast(a)?, cast(b)?, dt))
}

impl Tensor {
    fn binary_op(&self, other: &Tensor, op: BinaryOp, name: &str) -> FireResult<Self> {
        if self.dtype().is_complex() || other.dtype().is_complex() {
            return match op {
                BinaryOp::Add => crate::ops::complex_fft::complex_add(self, other),
                BinaryOp::Sub => crate::ops::complex_fft::complex_sub(self, other),
                BinaryOp::Mul => crate::ops::complex_fft::complex_mul(self, other),
                BinaryOp::Div => crate::ops::complex_fft::complex_div(self, other),
                BinaryOp::Maximum | BinaryOp::Minimum => Err(FireError::DTypeMismatch(format!(
                    "{name} does not support complex dtypes ({}, {})",
                    self.dtype(),
                    other.dtype()
                ))),
            };
        }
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
                    BinaryOp::Mul => Some(Arc::new(MulBackward::saved(&lhs, &rhs)?)),
                    BinaryOp::Div => Some(Arc::new(DivBackward {
                        state: SavedSlot::new((
                            lhs.clone(),
                            rhs.clone(),
                            rhs.requires_grad()
                                .then(|| SavedTensor::save(&lhs))
                                .transpose()?,
                            (lhs.requires_grad() || rhs.requires_grad())
                                .then(|| SavedTensor::save(&rhs))
                                .transpose()?,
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

    /// Elementwise two-argument arc tangent `atan2(self, other)` (`self` is `y`, `other` is `x`),
    /// matching `torch.atan2(y, x)` with full autograd support and zero iGPU fallback.
    pub fn atan2(&self, other: &Tensor) -> FireResult<Self> {
        let (y, x, out_dtype) = promote_float_pair("atan2", self, other)?;
        let out_shape = Shape::broadcast(y.shape(), x.shape())?;
        let out_buf = Tensor::with_two_views(&y, &x, fire_backend::run_atan2)?;

        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && (y.requires_grad() || x.requires_grad()) {
                Some(Arc::new(Atan2Backward {
                    state: SavedSlot::new((
                        y.clone(),
                        x.clone(),
                        SavedTensor::save(&y)?,
                        SavedTensor::save(&x)?,
                    )),
                }))
            } else {
                None
            };
        Ok(Self::from_buffer_with_grad(
            out_buf, out_shape, out_dtype, grad_fn,
        ))
    }

    fn fmod_or_remainder(&self, other: &Tensor, is_remainder: bool) -> FireResult<Self> {
        let op_name = if is_remainder { "remainder" } else { "fmod" };
        let (a, b, out_dtype) = promote_non_bool_pair(op_name, self, other)?;
        let out_shape = Shape::broadcast(a.shape(), b.shape())?;
        let out_buf = Tensor::with_two_views(&a, &b, |va, vb| {
            if is_remainder {
                fire_backend::run_remainder(va, vb)
            } else {
                fire_backend::run_fmod(va, vb)
            }
        })?;

        let grad_fn: Option<Arc<dyn GradNode>> = if out_dtype.is_floating_point()
            && is_grad_enabled()
            && (a.requires_grad() || b.requires_grad())
        {
            Some(Arc::new(FmodRemainderBackward {
                state: SavedSlot::new((
                    a.clone(),
                    b.clone(),
                    SavedTensor::save(&a)?,
                    SavedTensor::save(&b)?,
                )),
                is_remainder,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf, out_shape, out_dtype, grad_fn,
        ))
    }

    /// Elementwise C-style remainder `fmod(self, other)` (same sign as `self`),
    /// matching `torch.fmod`.
    pub fn fmod(&self, other: &Tensor) -> FireResult<Self> {
        self.fmod_or_remainder(other, false)
    }

    /// Elementwise Python-style modulo `remainder(self, other)` (same sign as `other`),
    /// matching `torch.remainder`.
    pub fn remainder(&self, other: &Tensor) -> FireResult<Self> {
        self.fmod_or_remainder(other, true)
    }

    /// Elementwise linear interpolation `lerp(self, end, weight)` with a scalar `weight`,
    /// matching `torch.lerp(start, end, weight)`.
    pub fn lerp_scalar(&self, end: &Tensor, weight: f64) -> FireResult<Self> {
        let (start, end, out_dtype) = promote_float_pair("lerp", self, end)?;
        let out_shape = Shape::broadcast(start.shape(), end.shape())?;
        let out_buf = Tensor::with_two_views(&start, &end, |vs, ve| {
            fire_backend::run_lerp_scalar(vs, ve, weight)
        })?;

        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && (start.requires_grad() || end.requires_grad()) {
                Some(Arc::new(LerpScalarBackward {
                    state: SavedSlot::new((start, end)),
                    weight,
                }))
            } else {
                None
            };
        Ok(Self::from_buffer_with_grad(
            out_buf, out_shape, out_dtype, grad_fn,
        ))
    }

    /// Elementwise linear interpolation `lerp(self, end, weight)` with a broadcasted tensor `weight`,
    /// matching `torch.lerp(start, end, weight)`.
    pub fn lerp_tensor(&self, end: &Tensor, weight: &Tensor) -> FireResult<Self> {
        validate_same_device("lerp", self, end)?;
        validate_same_device("lerp", self, weight)?;
        validate_float_dtype("lerp", self)?;
        validate_float_dtype("lerp", end)?;
        validate_float_dtype("lerp", weight)?;
        let out_dtype = DType::promote(DType::promote(self.dtype(), end.dtype()), weight.dtype());
        let start = if self.dtype() == out_dtype {
            self.clone()
        } else {
            self.to_dtype(out_dtype)?
        };
        let end = if end.dtype() == out_dtype {
            end.clone()
        } else {
            end.to_dtype(out_dtype)?
        };
        let weight = if weight.dtype() == out_dtype {
            weight.clone()
        } else {
            weight.to_dtype(out_dtype)?
        };
        let se_shape = Shape::broadcast(start.shape(), end.shape())?;
        let out_shape = Shape::broadcast(&se_shape, weight.shape())?;

        let out_buf = Tensor::with_three_views(&start, &end, &weight, |vs, ve, vw| {
            fire_backend::run_lerp_tensor(vs, ve, vw)
        })?;

        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled()
            && (start.requires_grad() || end.requires_grad() || weight.requires_grad())
        {
            let need_se = weight.requires_grad();
            let need_w = start.requires_grad() || end.requires_grad();
            Some(Arc::new(LerpTensorBackward {
                state: SavedSlot::new((
                    start.clone(),
                    end.clone(),
                    weight.clone(),
                    need_se.then(|| SavedTensor::save(&start)).transpose()?,
                    need_se.then(|| SavedTensor::save(&end)).transpose()?,
                    need_w.then(|| SavedTensor::save(&weight)).transpose()?,
                )),
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf, out_shape, out_dtype, grad_fn,
        ))
    }
}
