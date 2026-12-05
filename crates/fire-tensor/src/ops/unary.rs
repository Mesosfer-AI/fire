//! Differentiable unary elementwise ops (`neg`, `abs`, `exp`, `log`, `sqrt`, `rsqrt`, `silu`, `gelu`, `relu`, `tanh`, `sigmoid`).

use std::sync::Arc;

use fire_backend::UnaryOp;
use fire_types::{DType, Device, FireError, FireResult};

use crate::autograd::{is_grad_enabled, GradNode, SavedTensor};
use crate::ops::{erf_f64, scalar_const_like, validate_float_dtype};
use crate::tensor::Tensor;

struct UnaryBackward {
    op: UnaryOp,
    input: Tensor,
    /// Saved input (`Abs`, `Log`, `Silu`, `Gelu`, `Relu`) or output (`Exp`, `Sqrt`, `Rsqrt`, `Tanh`, `Sigmoid`).
    saved: Option<SavedTensor>,
}

impl GradNode for UnaryBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx = match self.op {
            UnaryOp::Neg => grad_output.neg()?,
            UnaryOp::Exp => grad_output.mul(saved_ref(&self.saved)?)?,
            UnaryOp::Log => grad_output.div(saved_ref(&self.saved)?)?,
            UnaryOp::Sqrt => {
                let y = saved_ref(&self.saved)?;
                let two = scalar_const_like(2.0, y)?;
                grad_output.div(&y.mul(&two)?)?
            }
            UnaryOp::Rsqrt => {
                let y = saved_ref(&self.saved)?;
                let neg_half = scalar_const_like(-0.5, y)?;
                let y3 = y.mul(y)?.mul(y)?;
                grad_output.mul(&y3)?.mul(&neg_half)?
            }
            UnaryOp::Tanh => {
                let y = saved_ref(&self.saved)?;
                let one = scalar_const_like(1.0, y)?;
                grad_output.mul(&one.sub(&y.mul(y)?)?)?
            }
            UnaryOp::Sigmoid => {
                let y = saved_ref(&self.saved)?;
                let one = scalar_const_like(1.0, y)?;
                grad_output.mul(y)?.mul(&one.sub(y)?)?
            }
            UnaryOp::Silu => {
                let x = saved_ref(&self.saved)?;
                let s = x.sigmoid()?;
                let one = scalar_const_like(1.0, x)?;
                let deriv = s.mul(&one.add(&x.mul(&one.sub(&s)?)?)?)?;
                grad_output.mul(&deriv)?
            }
            UnaryOp::Relu => {
                let x = saved_ref(&self.saved)?;
                host_elementwise_grad(x, grad_output, |xv, gv| if xv > 0.0 { gv } else { 0.0 })?
            }
            UnaryOp::Abs => {
                let x = saved_ref(&self.saved)?;
                host_elementwise_grad(x, grad_output, |xv, gv| {
                    if xv > 0.0 {
                        gv
                    } else if xv < 0.0 {
                        -gv
                    } else {
                        0.0
                    }
                })?
            }
            UnaryOp::Gelu => {
                let x = saved_ref(&self.saved)?;
                const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
                const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
                host_elementwise_grad(x, grad_output, |xv, gv| {
                    let xd = xv as f64;
                    let cdf = 0.5 * (1.0 + erf_f64(xd * INV_SQRT_2));
                    let pdf = INV_SQRT_2PI * (-0.5 * xd * xd).exp();
                    (gv as f64 * (cdf + xd * pdf)) as f32
                })?
            }
        };
        Ok(vec![Some(gx)])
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

fn host_elementwise_grad<F>(x: &Tensor, grad_output: &Tensor, f: F) -> FireResult<Tensor>
where
    F: Fn(f32, f32) -> f32,
{
    if x.device() == Device::Meta {
        return Tensor::zeros(x.dims(), x.dtype(), Device::Meta);
    }
    crate::record_host_fallback(x.device());
    let xs = x.to_f32_vec()?;
    let gs = grad_output.to_f32_vec()?;
    let out_vals: Vec<f32> = xs.iter().zip(&gs).map(|(&xv, &gv)| f(xv, gv)).collect();
    let t = Tensor::from_f32(&out_vals, x.dims(), x.device())?;
    if x.dtype() == DType::F32 {
        Ok(t)
    } else {
        t.to_dtype(x.dtype())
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
            UnaryOp::Exp | UnaryOp::Sqrt | UnaryOp::Rsqrt | UnaryOp::Tanh | UnaryOp::Sigmoid => {
                Some(SavedTensor::save(&raw_out))
            }
            UnaryOp::Abs | UnaryOp::Log | UnaryOp::Silu | UnaryOp::Gelu | UnaryOp::Relu => {
                Some(SavedTensor::save(self))
            }
        };
        let node = UnaryBackward {
            op,
            input: self.clone(),
            saved,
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
}
