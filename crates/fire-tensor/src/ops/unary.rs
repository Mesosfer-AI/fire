//! Differentiable unary elementwise ops (`neg`, `abs`, `exp`, `log`, `sqrt`, `rsqrt`,
//! `silu`, `gelu`, `relu`, `tanh`, `sigmoid`, `sin`, `cos`, `square`, `reciprocal`,
//! `clamp`, `pow_scalar`, `pow_tensor`).

use std::sync::Arc;

use fire_backend::UnaryOp;
use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::autograd::{is_grad_enabled, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor};
use crate::ops::compare::push_f64;
use crate::ops::{scalar_const_like, validate_float_dtype, validate_same_device};
use crate::tensor::Tensor;

struct UnaryBackward {
    op: UnaryOp,
    /// Saved `(input, saved_tensor)` where `saved_tensor` is:
    /// - `None` for `Neg`
    /// - output (`y`) for `Exp`, `Sqrt`, `Rsqrt`, `Tanh`, `Sigmoid`, `Reciprocal`
    /// - input (`x`) for `Abs`, `Log`, `Silu`, `Gelu`, `Relu`, `Sin`, `Cos`, `Square`
    state: SavedSlot<(Tensor, Option<SavedTensor>)>,
}

impl GradNode for UnaryBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved) = self.state.get()?;
        let gx = match self.op {
            UnaryOp::Neg => grad_output.neg()?,
            UnaryOp::Exp => grad_output.mul(saved_ref(&saved)?)?,
            UnaryOp::Log => grad_output.div(saved_ref(&saved)?)?,
            UnaryOp::Sqrt => {
                let y = saved_ref(&saved)?;
                let two = scalar_const_like(2.0, y)?;
                grad_output.div(&y.mul(&two)?)?
            }
            UnaryOp::Rsqrt => {
                let y = saved_ref(&saved)?;
                let neg_half = scalar_const_like(-0.5, y)?;
                let y3 = y.mul(y)?.mul(y)?;
                grad_output.mul(&y3)?.mul(&neg_half)?
            }
            UnaryOp::Tanh => {
                let y = saved_ref(&saved)?;
                let one = scalar_const_like(1.0, y)?;
                grad_output.mul(&one.sub(&y.mul(y)?)?)?
            }
            UnaryOp::Sigmoid => {
                let y = saved_ref(&saved)?;
                let one = scalar_const_like(1.0, y)?;
                grad_output.mul(y)?.mul(&one.sub(y)?)?
            }
            UnaryOp::Silu => {
                let x = saved_ref(&saved)?;
                let s = x.sigmoid()?;
                let one = scalar_const_like(1.0, x)?;
                let deriv = s.mul(&one.add(&x.mul(&one.sub(&s)?)?)?)?;
                grad_output.mul(&deriv)?
            }
            UnaryOp::Relu | UnaryOp::Abs | UnaryOp::Gelu => {
                let x = saved_ref(&saved)?;
                let gx_buf = Tensor::with_two_views(grad_output, x, |vg, vx| {
                    fire_backend::run_unary_backward(self.op, vg, vx)
                })?;
                Tensor::from_storage_buffer(gx_buf, x.shape().clone(), x.dtype())
            }
            UnaryOp::Sin => {
                let x = saved_ref(&saved)?;
                grad_output.mul(&x.cos()?)?
            }
            UnaryOp::Cos => {
                let x = saved_ref(&saved)?;
                grad_output.mul(&x.sin()?.neg()?)?
            }
            UnaryOp::Square => {
                let x = saved_ref(&saved)?;
                let two = scalar_const_like(2.0, x)?;
                grad_output.mul(&x.mul(&two)?)?
            }
            UnaryOp::Reciprocal => {
                let y = saved_ref(&saved)?;
                grad_output.neg()?.mul(&y.square()?)?
            }
        };
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ClampBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    min: Option<f64>,
    max: Option<f64>,
}

impl GradNode for ClampBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_x) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, x, |vg, vx| {
            fire_backend::run_clamp_backward(vg, vx, self.min, self.max)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            x.shape().clone(),
            x.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

#[inline]
fn pow_elem(x: f64, p: f64) -> f64 {
    if p == 0.0 {
        1.0
    } else if p.fract() == 0.0 && (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&p) {
        x.powi(p as i32)
    } else {
        x.powf(p)
    }
}

#[inline]
fn pow_grad_base(x: f64, exp: f64, g: f64) -> f64 {
    if exp == 0.0 {
        g * 0.0
    } else if exp == 1.0 {
        g
    } else if x == 0.0 && exp > 1.0 {
        g * 0.0
    } else {
        g * exp * pow_elem(x, exp - 1.0)
    }
}

#[inline]
fn pow_grad_exp(a: f64, b: f64, g: f64) -> f64 {
    if a == 0.0 && b >= 0.0 {
        g * 0.0
    } else if b == 0.0 {
        g * a.ln()
    } else {
        g * pow_elem(a, b) * a.ln()
    }
}

fn f64_vec_to_tensor(
    vals: &[f64],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let mut bytes = Vec::with_capacity(vals.len() * dtype.byte_size());
    for &v in vals {
        push_f64(&mut bytes, v, dtype);
    }
    Tensor::from_bytes(&bytes, shape, dtype, device)
}

struct PowScalarBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    exp: f64,
}

impl GradNode for PowScalarBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_x) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        if x.device() == Device::Meta || x.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros(x.dims(), x.dtype(), x.device())?)]);
        }
        if self.exp == 0.0 {
            let zero = scalar_const_like(0.0, grad_output)?;
            return Ok(vec![Some(grad_output.mul(&zero)?)]);
        }
        if self.exp == 1.0 {
            return Ok(vec![Some(grad_output.clone())]);
        }
        crate::record_host_fallback(x.device());
        let xs = x.to_f64_vec()?;
        let gs = grad_output.to_f64_vec()?;
        let out: Vec<f64> = xs
            .iter()
            .zip(&gs)
            .map(|(&xv, &gv)| pow_grad_base(xv, self.exp, gv))
            .collect();
        Ok(vec![Some(f64_vec_to_tensor(
            &out,
            x.dims(),
            x.dtype(),
            x.device(),
        )?)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct PowTensorBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
    out_shape: Shape,
}

impl GradNode for PowTensorBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, saved_a, saved_b) = self.state.get()?;
        let a = saved_a.check_and_get()?;
        let b = saved_b.check_and_get()?;
        let dev = grad_output.device();
        if dev == Device::Meta || self.out_shape.numel() == 0 {
            let ga = a_orig
                .requires_grad()
                .then(|| Tensor::zeros(a_orig.dims(), a_orig.dtype(), dev))
                .transpose()?;
            let gb = b_orig
                .requires_grad()
                .then(|| Tensor::zeros(b_orig.dims(), b_orig.dtype(), dev))
                .transpose()?;
            return Ok(vec![ga, gb]);
        }
        crate::record_host_fallback(dev);
        let a_vals = a.to_f64_vec()?;
        let b_vals = b.to_f64_vec()?;
        let g_vals = grad_output.to_f64_vec()?;
        let numel = self.out_shape.numel();
        let a_st = Strides::contiguous(a.shape()).expand(a.shape(), &self.out_shape)?;
        let b_st = Strides::contiguous(b.shape()).expand(b.shape(), &self.out_shape)?;
        let out_dtype = grad_output.dtype();

        let ga = if a_orig.requires_grad() {
            let mut da = Vec::with_capacity(numel);
            for (flat, &gv) in g_vals.iter().enumerate() {
                let av = a_vals[a_st.offset_for_flat(&self.out_shape, 0, flat)];
                let bv = b_vals[b_st.offset_for_flat(&self.out_shape, 0, flat)];
                da.push(pow_grad_base(av, bv, gv));
            }
            let full = f64_vec_to_tensor(&da, self.out_shape.dims(), out_dtype, dev)?;
            let reduced = reduce_grad_to_shape(&full, a_orig.shape())?;
            Some(reduced.to_dtype(a_orig.dtype())?)
        } else {
            None
        };

        let gb = if b_orig.requires_grad() {
            let mut db = Vec::with_capacity(numel);
            for (flat, &gv) in g_vals.iter().enumerate() {
                let av = a_vals[a_st.offset_for_flat(&self.out_shape, 0, flat)];
                let bv = b_vals[b_st.offset_for_flat(&self.out_shape, 0, flat)];
                db.push(pow_grad_exp(av, bv, gv));
            }
            let full = f64_vec_to_tensor(&db, self.out_shape.dims(), out_dtype, dev)?;
            let reduced = reduce_grad_to_shape(&full, b_orig.shape())?;
            Some(reduced.to_dtype(b_orig.dtype())?)
        } else {
            None
        };

        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

fn saved_ref(saved: &Option<SavedTensor>) -> FireResult<&Tensor> {
    match saved {
        Some(s) => s.check_and_get(),
        None => Err(FireError::BackendError(
            "Missing saved tensor in UnaryBackward".into(),
        )),
    }
}

impl Tensor {
    fn unary_op(&self, op: UnaryOp, name: &str) -> FireResult<Self> {
        validate_float_dtype(name, self)?;
        let out_buf = self.with_view(|vx| fire_backend::run_unary(op, vx))?;
        let raw_out = Self::from_storage_buffer(out_buf, self.shape().clone(), self.dtype());

        if !is_grad_enabled() || !self.requires_grad() {
            return Ok(raw_out);
        }

        let saved = match op {
            UnaryOp::Neg => None,
            UnaryOp::Exp
            | UnaryOp::Sqrt
            | UnaryOp::Rsqrt
            | UnaryOp::Tanh
            | UnaryOp::Sigmoid
            | UnaryOp::Reciprocal => Some(SavedTensor::save(&raw_out)?),
            UnaryOp::Abs
            | UnaryOp::Log
            | UnaryOp::Silu
            | UnaryOp::Gelu
            | UnaryOp::Relu
            | UnaryOp::Sin
            | UnaryOp::Cos
            | UnaryOp::Square => Some(SavedTensor::save(self)?),
        };
        let node = UnaryBackward {
            op,
            state: SavedSlot::new((self.clone(), saved)),
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    }

    /// Elementwise negation `-self`.
    pub fn neg(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Neg, "neg")
    }

    /// Elementwise absolute value `|self|`.
    pub fn abs(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Abs, "abs")
    }

    /// Elementwise natural exponential `exp(self)`.
    pub fn exp(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Exp, "exp")
    }

    /// Elementwise natural logarithm `ln(self)`.
    pub fn log(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Log, "log")
    }

    /// Elementwise square root `sqrt(self)`.
    pub fn sqrt(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Sqrt, "sqrt")
    }

    /// Elementwise reciprocal square root `1 / sqrt(self)`.
    pub fn rsqrt(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Rsqrt, "rsqrt")
    }

    /// Elementwise SiLU activation `self * sigmoid(self)`.
    pub fn silu(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Silu, "silu")
    }

    /// Elementwise exact GELU activation `0.5 * x * (1 + erf(x / sqrt(2)))`.
    pub fn gelu(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Gelu, "gelu")
    }

    /// Elementwise ReLU activation `max(self, 0)`.
    pub fn relu(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Relu, "relu")
    }

    /// Elementwise hyperbolic tangent `tanh(self)`.
    pub fn tanh(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Tanh, "tanh")
    }

    /// Elementwise logistic sigmoid `1 / (1 + exp(-self))`.
    pub fn sigmoid(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Sigmoid, "sigmoid")
    }

    /// Elementwise sine `sin(self)`.
    pub fn sin(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Sin, "sin")
    }

    /// Elementwise cosine `cos(self)`.
    pub fn cos(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Cos, "cos")
    }

    /// Elementwise square `self * self`.
    pub fn square(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Square, "square")
    }

    /// Elementwise reciprocal `1 / self`.
    pub fn reciprocal(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Reciprocal, "reciprocal")
    }

    /// Elementwise clamping to `[min, max]` (at least one bound required), matching `torch.clamp`.
    pub fn clamp(&self, min: Option<f64>, max: Option<f64>) -> FireResult<Self> {
        validate_float_dtype("clamp", self)?;
        if min.is_none() && max.is_none() {
            return Err(FireError::InvalidArgument(
                "clamp requires at least one of min or max".into(),
            ));
        }
        let out_buf = self.with_view(|vx| fire_backend::run_clamp(vx, min, max))?;
        let raw_out = Self::from_storage_buffer(out_buf, self.shape().clone(), self.dtype());
        if !is_grad_enabled() || !self.requires_grad() {
            return Ok(raw_out);
        }
        let node = ClampBackward {
            state: SavedSlot::new((self.clone(), SavedTensor::save(self)?)),
            min,
            max,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    }

    /// Elementwise scalar power `self ** exp` with exact integer-exponent and autograd support.
    pub fn pow_scalar(&self, exp: f64) -> FireResult<Self> {
        validate_float_dtype("pow", self)?;
        let raw_out = if self.device() == Device::Meta || self.numel() == 0 {
            Tensor::zeros(self.dims(), self.dtype(), self.device())?
        } else {
            crate::record_host_fallback(self.device());
            let vals: Vec<f64> = self
                .to_f64_vec()?
                .into_iter()
                .map(|x| pow_elem(x, exp))
                .collect();
            f64_vec_to_tensor(&vals, self.dims(), self.dtype(), self.device())?
        };
        if !is_grad_enabled() || !self.requires_grad() {
            return Ok(raw_out);
        }
        let node = PowScalarBackward {
            state: SavedSlot::new((self.clone(), SavedTensor::save(self)?)),
            exp,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    }

    /// Elementwise broadcasted tensor power `self ** exp` with exact autograd wrt both operands.
    pub fn pow_tensor(&self, exp: &Tensor) -> FireResult<Self> {
        validate_same_device("pow", self, exp)?;
        validate_float_dtype("pow", self)?;
        validate_float_dtype("pow", exp)?;
        let out_shape = Shape::broadcast(self.shape(), exp.shape())?;
        let out_dtype = DType::promote(self.dtype(), exp.dtype());
        let raw_out = if self.device() == Device::Meta || out_shape.numel() == 0 {
            Tensor::zeros(out_shape.dims(), out_dtype, self.device())?
        } else {
            crate::record_host_fallback(self.device());
            let a_vals = self.to_f64_vec()?;
            let b_vals = exp.to_f64_vec()?;
            let out_vals: Vec<f64> = if self.shape() == &out_shape && exp.shape() == &out_shape {
                a_vals
                    .iter()
                    .zip(&b_vals)
                    .map(|(&av, &bv)| pow_elem(av, bv))
                    .collect()
            } else {
                let a_st = Strides::contiguous(self.shape()).expand(self.shape(), &out_shape)?;
                let b_st = Strides::contiguous(exp.shape()).expand(exp.shape(), &out_shape)?;
                (0..out_shape.numel())
                    .map(|flat| {
                        let av = a_vals[a_st.offset_for_flat(&out_shape, 0, flat)];
                        let bv = b_vals[b_st.offset_for_flat(&out_shape, 0, flat)];
                        pow_elem(av, bv)
                    })
                    .collect()
            };
            f64_vec_to_tensor(&out_vals, out_shape.dims(), out_dtype, self.device())?
        };
        if !is_grad_enabled() || !(self.requires_grad() || exp.requires_grad()) {
            return Ok(raw_out);
        }
        let node = PowTensorBackward {
            state: SavedSlot::new((
                self.clone(),
                exp.clone(),
                SavedTensor::save(self)?,
                SavedTensor::save(exp)?,
            )),
            out_shape,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    }
}
