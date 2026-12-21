use std::sync::Arc;

use fire_backend::UnaryOp;
use fire_types::{DType, Device, FireError, FireResult};

use crate::autograd::{is_grad_enabled, GradNode, SavedSlot, SavedTensor};
use crate::ops::{
    scalar_const_f64_like, scalar_const_like, validate_float_dtype, validate_same_device,
};
use crate::tensor::Tensor;

struct UnaryBackward {
    op: UnaryOp,
    /// Storage version of the forward input, validated under `create_graph = true` before
    /// recomputing output-based unary ops (`Exp`, `Sqrt`, `Rsqrt`, `Tanh`, `Sigmoid`, `Reciprocal`).
    saved_input_version: usize,
    /// Saved `(input, saved_tensor)` where `saved_tensor` is:
    /// - `None` for `Neg`, `Floor`, `Ceil`, `Round`, `Trunc`, `Sign`
    /// - output (`y`) for `Exp`, `Sqrt`, `Rsqrt`, `Tanh`, `Sigmoid`, `Reciprocal`
    /// - input (`x`) for `Abs`, `Log`, `Silu`, `Gelu`, `Relu`, `Sin`, `Cos`, `Square`,
    ///   `Asin`, `Acos`, `Atan`, `Sinh`, `Cosh`, `Erf`, `Erfc`, `Expm1`, `Log1p`
    state: SavedSlot<(Tensor, Option<SavedTensor>)>,
}

impl GradNode for UnaryBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (inp, saved) = self.state.get()?;
        if is_grad_enabled() {
            if matches!(
                self.op,
                UnaryOp::Exp
                    | UnaryOp::Sqrt
                    | UnaryOp::Rsqrt
                    | UnaryOp::Tanh
                    | UnaryOp::Sigmoid
                    | UnaryOp::Reciprocal
            ) {
                let checked_y = saved_ref(&saved)?;
                if let Some(cur_ver) = inp.try_storage_version() {
                    if cur_ver != self.saved_input_version {
                        return Err(FireError::VersionMismatch(format!(
                            "Input tensor saved for {:?} higher-order backward was modified in place (saved version {}, current version {})",
                            self.op, self.saved_input_version, cur_ver
                        )));
                    }
                }
                let y = if inp.requires_grad() {
                    checked_y.attach_grad_fn(Arc::new(UnaryBackward {
                        op: self.op,
                        saved_input_version: self.saved_input_version,
                        state: SavedSlot::new((inp.clone(), Some(SavedTensor::save(checked_y)?))),
                    }))
                } else {
                    checked_y.clone()
                };
                let gx = match self.op {
                    UnaryOp::Exp => grad_output.mul(&y)?,
                    UnaryOp::Sqrt => {
                        let two = scalar_const_like(2.0, &y)?;
                        grad_output.div(&y.mul(&two)?)?
                    }
                    UnaryOp::Rsqrt => {
                        let neg_half = scalar_const_like(-0.5, &y)?;
                        let y3 = y.mul(&y)?.mul(&y)?;
                        grad_output.mul(&y3)?.mul(&neg_half)?
                    }
                    UnaryOp::Tanh => {
                        let one = scalar_const_like(1.0, &y)?;
                        grad_output.mul(&one.sub(&y.mul(&y)?)?)?
                    }
                    UnaryOp::Sigmoid => {
                        let one = scalar_const_like(1.0, &y)?;
                        grad_output.mul(&y)?.mul(&one.sub(&y)?)?
                    }
                    UnaryOp::Reciprocal => grad_output.neg()?.mul(&y.mul(&y)?)?,
                    _ => unreachable!(),
                };
                return Ok(vec![Some(gx)]);
            }
            let gx = match self.op {
                UnaryOp::Neg => grad_output.neg()?,
                UnaryOp::Floor
                | UnaryOp::Ceil
                | UnaryOp::Round
                | UnaryOp::Trunc
                | UnaryOp::Sign => Tensor::zeros_like(grad_output)?,
                _ => {
                    let x = saved_ref(&saved)?;
                    match self.op {
                        UnaryOp::Log => grad_output.div(x)?,
                        UnaryOp::Silu => {
                            let s = x.sigmoid()?;
                            let one = scalar_const_like(1.0, x)?;
                            let deriv = s.mul(&one.add(&x.mul(&one.sub(&s)?)?)?)?;
                            grad_output.mul(&deriv)?
                        }
                        UnaryOp::Relu => {
                            let pos = x.gt_scalar(0.0)?;
                            let zero = Tensor::zeros_like(grad_output)?;
                            Tensor::where_cond(&pos, grad_output, &zero)?
                        }
                        UnaryOp::Abs => {
                            let pos = x.gt_scalar(0.0)?;
                            let neg = x.lt_scalar(0.0)?;
                            let zero = Tensor::zeros_like(grad_output)?;
                            let g_neg = grad_output.neg()?;
                            let signed = Tensor::where_cond(
                                &pos,
                                grad_output,
                                &Tensor::where_cond(&neg, &g_neg, &zero)?,
                            )?;
                            Tensor::where_cond(&x.isnan()?, x, &signed)?
                        }
                        UnaryOp::Gelu => {
                            const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
                            let inv_sqrt2 =
                                scalar_const_f64_like(std::f64::consts::FRAC_1_SQRT_2, x)?;
                            let half = scalar_const_f64_like(0.5, x)?;
                            let neg_half = scalar_const_f64_like(-0.5, x)?;
                            let one = scalar_const_f64_like(1.0, x)?;
                            let inv_sqrt_2pi = scalar_const_f64_like(INV_SQRT_2PI, x)?;
                            let cdf = half.mul(&one.add(&x.mul(&inv_sqrt2)?.erf()?)?)?;
                            let is_inf = x.isinf()?;
                            let safe_x = x.masked_fill(&is_inf, 0.0)?;
                            let pdf = safe_x.square()?.mul(&neg_half)?.exp()?.mul(&inv_sqrt_2pi)?;
                            let x_pdf = safe_x.mul(&pdf)?.masked_fill(&is_inf, 0.0)?;
                            grad_output.mul(&cdf.add(&x_pdf)?)?
                        }
                        UnaryOp::Sin => grad_output.mul(&x.cos()?)?,
                        UnaryOp::Cos => grad_output.mul(&x.sin()?.neg()?)?,
                        UnaryOp::Square => {
                            let two = scalar_const_like(2.0, x)?;
                            grad_output.mul(&x.mul(&two)?)?
                        }
                        UnaryOp::Asin => {
                            let one = scalar_const_like(1.0, x)?;
                            grad_output.mul(&one.sub(&x.square()?)?.rsqrt()?)?
                        }
                        UnaryOp::Acos => {
                            let one = scalar_const_like(1.0, x)?;
                            grad_output.neg()?.mul(&one.sub(&x.square()?)?.rsqrt()?)?
                        }
                        UnaryOp::Atan => {
                            let one = scalar_const_like(1.0, x)?;
                            grad_output.div(&one.add(&x.square()?)?)?
                        }
                        UnaryOp::Sinh => grad_output.mul(&x.cosh()?)?,
                        UnaryOp::Cosh => grad_output.mul(&x.sinh()?)?,
                        UnaryOp::Erf => {
                            let c = scalar_const_f64_like(std::f64::consts::FRAC_2_SQRT_PI, x)?;
                            grad_output.mul(&c.mul(&x.square()?.neg()?.exp()?)?)?
                        }
                        UnaryOp::Erfc => {
                            let c = scalar_const_f64_like(-std::f64::consts::FRAC_2_SQRT_PI, x)?;
                            grad_output.mul(&c.mul(&x.square()?.neg()?.exp()?)?)?
                        }
                        UnaryOp::Expm1 => grad_output.mul(&x.exp()?)?,
                        UnaryOp::Log1p => {
                            let one = scalar_const_like(1.0, x)?;
                            grad_output.div(&one.add(x)?)?
                        }
                        UnaryOp::Acosh => {
                            let one = scalar_const_like(1.0, x)?;
                            let zero = scalar_const_f64_like(0.0, x)?;
                            grad_output
                                .mul(&x.sub(&one)?.mul(&x.add(&one)?)?.add(&zero)?.rsqrt()?)?
                        }
                        UnaryOp::Asinh => {
                            let one = scalar_const_like(1.0, x)?;
                            grad_output.mul(&x.square()?.add(&one)?.rsqrt()?)?
                        }
                        UnaryOp::Atanh => {
                            let one = scalar_const_like(1.0, x)?;
                            grad_output.div(&one.sub(&x.square()?)?)?
                        }
                        _ => unreachable!(),
                    }
                }
            };
            return Ok(vec![Some(gx)]);
        }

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
                if matches!(y.device(), Device::Cuda(_))
                    && y.dtype() == DType::F32
                    && grad_output.is_contiguous()
                    && y.is_contiguous()
                {
                    let grad = Tensor::with_two_views(
                        grad_output,
                        y,
                        fire_backend::run_tanh_backward_from_output_cuda,
                    )?;
                    Tensor::from_storage_buffer(grad, y.shape().clone(), y.dtype())
                } else {
                    let one = scalar_const_like(1.0, y)?;
                    grad_output.mul(&one.sub(&y.mul(y)?)?)?
                }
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
            UnaryOp::Asin
            | UnaryOp::Acos
            | UnaryOp::Atan
            | UnaryOp::Sinh
            | UnaryOp::Cosh
            | UnaryOp::Erf
            | UnaryOp::Erfc
            | UnaryOp::Expm1
            | UnaryOp::Log1p
            | UnaryOp::Acosh
            | UnaryOp::Asinh
            | UnaryOp::Atanh => {
                let x = saved_ref(&saved)?;
                let gx_buf = Tensor::with_two_views(grad_output, x, |vg, vx| {
                    fire_backend::run_unary_backward_hp(self.op, vg, vx)
                })?;
                Tensor::from_storage_buffer(gx_buf, x.shape().clone(), x.dtype())
            }
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round | UnaryOp::Trunc | UnaryOp::Sign => {
                Tensor::zeros(
                    grad_output.dims(),
                    grad_output.dtype(),
                    grad_output.device(),
                )?
            }
        };
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

pub(super) struct Softcap15Backward(pub(super) SavedSlot<(Tensor, SavedTensor)>);

impl GradNode for Softcap15Backward {
    fn inputs(&self) -> Vec<Tensor> {
        self.0
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_inp, saved) = self.0.get()?;
        let x = saved.check_and_get()?;
        if is_grad_enabled() {
            let logits = x.to_dtype(DType::F32)?;
            let cap = scalar_const_like(15.0, &logits)?;
            let y = logits.div(&cap)?.tanh()?;
            let one = scalar_const_like(1.0, &y)?;
            let dx = grad.mul(&cap)?.mul(&one.sub(&y.square()?)?)?.div(&cap)?;
            return Ok(vec![Some(dx.to_dtype(x.dtype())?)]);
        }
        let buf = Tensor::with_two_views(x, grad, |vx, vg| {
            fire_backend::run_softcap15_cuda(vx, Some(vg))
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            buf,
            x.shape().clone(),
            x.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.0.release();
    }

    fn softcap15_source(&self) -> Option<(Tensor, SavedTensor)> {
        self.0.with_ref(Clone::clone)
    }
}

struct ScaledRelu2Backward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    scale: f32,
}

impl GradNode for ScaledRelu2Backward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_inp, saved) = self.state.get()?;
        let x = saved.check_and_get()?;
        if is_grad_enabled() {
            let coeff = scalar_const_like(2.0 * self.scale * self.scale, x)?;
            return Ok(vec![Some(grad.mul(&x.relu()?.mul(&coeff)?)?)]);
        }
        let buf = Tensor::with_two_views(x, grad, |vx, vg| {
            if self.scale == 1.0 {
                fire_backend::run_relu2_cuda(vx, Some(vg))
            } else {
                fire_backend::run_scaled_relu2_cuda(vx, Some(vg))
            }
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            buf,
            x.shape().clone(),
            x.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

type SigmoidGatedAddState = (
    Tensor,
    Tensor,
    Tensor,
    Option<SavedTensor>,
    Option<SavedTensor>,
);

struct SigmoidGatedAddBackward {
    state: SavedSlot<SigmoidGatedAddState>,
    scale: f32,
}

impl GradNode for SigmoidGatedAddBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(v, ve, gate, _, _)| vec![v.clone(), ve.clone(), gate.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (v_orig, ve_orig, gate_orig, saved_ve, saved_gate) = self.state.get()?;
        let need_dv = v_orig.requires_grad();
        let need_dve = ve_orig.requires_grad();
        let need_dgate = gate_orig.requires_grad();
        if !need_dve && !need_dgate {
            return Ok(vec![need_dv.then(|| grad_output.clone()), None, None]);
        }
        let gate = saved_gate
            .as_ref()
            .ok_or_else(|| {
                FireError::BackendError("Missing saved gate in SigmoidGatedAddBackward".into())
            })?
            .check_and_get()?;
        let ve = if need_dgate {
            Some(
                saved_ve
                    .as_ref()
                    .ok_or_else(|| {
                        FireError::BackendError(
                            "Missing saved ve in SigmoidGatedAddBackward".into(),
                        )
                    })?
                    .check_and_get()?,
            )
        } else {
            None
        };
        if is_grad_enabled() {
            let dv = need_dv.then(|| grad_output.clone());
            let to_f32 = |t: &Tensor| -> FireResult<Tensor> {
                if t.dtype() == DType::F32 {
                    Ok(t.clone())
                } else {
                    t.to_dtype(DType::F32)
                }
            };
            let cast_back = |t: Tensor, dt: DType| -> FireResult<Tensor> {
                if t.dtype() == dt {
                    Ok(t)
                } else {
                    t.to_dtype(dt)
                }
            };
            let sig = to_f32(gate)?.sigmoid()?;
            let scale_t = scalar_const_like(self.scale, &sig)?;
            let scaled_sig = sig.mul(&scale_t)?;
            let dy_f32 = to_f32(grad_output)?;
            let dve = if need_dve {
                let g_exp = scaled_sig.unsqueeze(-1)?;
                Some(cast_back(dy_f32.mul(&g_exp)?, ve_orig.dtype())?)
            } else {
                None
            };
            let dgate = if need_dgate {
                let ve_t = ve.ok_or_else(|| {
                    FireError::BackendError("Missing saved ve in SigmoidGatedAddBackward".into())
                })?;
                let dot = dy_f32.mul(&to_f32(ve_t)?)?.sum_dim(-1, false)?;
                let one = scalar_const_like(1.0, &sig)?;
                let dg = dot.mul(&scaled_sig)?.mul(&one.sub(&sig)?)?;
                Some(cast_back(dg, gate_orig.dtype())?)
            } else {
                None
            };
            return Ok(vec![dv, dve, dgate]);
        }

        // Materialize non-contiguous grad_output once and reuse for both the CUDA kernel and dv.
        let go_c = (!grad_output.is_contiguous())
            .then(|| grad_output.contiguous())
            .transpose()?;
        let go_ref = go_c.as_ref().unwrap_or(grad_output);
        let (dve_buf, dgate_buf) = match ve {
            Some(ve_t) => Tensor::with_three_views(go_ref, ve_t, gate, |vg, vve, vgate| {
                fire_backend::run_sigmoid_gated_add_bwd_cuda(
                    vg,
                    Some(vve),
                    vgate,
                    need_dve,
                    need_dgate,
                    self.scale,
                )
            })?,
            None => Tensor::with_two_views(go_ref, gate, |vg, vgate| {
                fire_backend::run_sigmoid_gated_add_bwd_cuda(
                    vg, None, vgate, need_dve, need_dgate, self.scale,
                )
            })?,
        };
        let dv = need_dv.then(|| go_c.unwrap_or_else(|| grad_output.clone()));
        let dve = dve_buf
            .map(|buf| Tensor::from_storage_buffer(buf, ve_orig.shape().clone(), ve_orig.dtype()));
        let dgate = dgate_buf.map(|buf| {
            Tensor::from_storage_buffer(buf, gate_orig.shape().clone(), gate_orig.dtype())
        });
        Ok(vec![dv, dve, dgate])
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
    pub(crate) fn unary_op(&self, op: UnaryOp, name: &str) -> FireResult<Self> {
        let i16_supported =
            self.dtype() == DType::I16 && matches!(op, UnaryOp::Neg | UnaryOp::Abs | UnaryOp::Sign);
        if !i16_supported {
            validate_float_dtype(name, self)?;
        }
        let out_buf = self.with_view(|vx| fire_backend::run_unary(op, vx))?;
        let raw_out = Self::from_storage_buffer(out_buf, self.shape().clone(), self.dtype());

        if !is_grad_enabled() || !self.requires_grad() {
            return Ok(raw_out);
        }

        let saved = match op {
            UnaryOp::Neg
            | UnaryOp::Floor
            | UnaryOp::Ceil
            | UnaryOp::Round
            | UnaryOp::Trunc
            | UnaryOp::Sign => None,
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
            | UnaryOp::Square
            | UnaryOp::Asin
            | UnaryOp::Acos
            | UnaryOp::Atan
            | UnaryOp::Sinh
            | UnaryOp::Cosh
            | UnaryOp::Erf
            | UnaryOp::Erfc
            | UnaryOp::Expm1
            | UnaryOp::Log1p
            | UnaryOp::Acosh
            | UnaryOp::Asinh
            | UnaryOp::Atanh => Some(SavedTensor::save(self)?),
        };
        let node = UnaryBackward {
            op,
            saved_input_version: self.storage_version(),
            state: SavedSlot::new((self.clone(), saved)),
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    }

    /// Elementwise negation `-self`.
    pub fn neg(&self) -> FireResult<Self> {
        if self.dtype().is_complex() {
            return crate::ops::complex_fft::complex_neg(self);
        }
        self.unary_op(UnaryOp::Neg, "neg")
    }

    /// Elementwise absolute value `|self|`.
    pub fn abs(&self) -> FireResult<Self> {
        if self.dtype().is_complex() {
            return crate::ops::complex_fft::complex_abs(self);
        }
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

    /// Convert CUDA FP16/BF16 logits to FP32 and apply 15 * tanh(x / 15).
    pub fn softcap15(&self) -> FireResult<Self> {
        let buf = self.with_view(|vx| fire_backend::run_softcap15_cuda(vx, None))?;
        let out = Self::from_storage_buffer(buf, self.shape().clone(), DType::F32);
        if !is_grad_enabled() || !self.requires_grad() {
            return Ok(out);
        }
        let state = SavedSlot::new((self.clone(), SavedTensor::save(self)?));
        Ok(out.attach_grad_fn(Arc::new(Softcap15Backward(state))))
    }

    /// CUDA F16/BF16/F32 `(ReLU(x) / 2)^2` with FP32 arithmetic and a single output cast.
    pub fn scaled_relu2(&self) -> FireResult<Self> {
        self.scaled_relu2_impl(0.5)
    }

    /// CUDA F16/BF16/F32 `ReLU(x)^2` with FP32 arithmetic and a single output cast.
    pub fn relu2(&self) -> FireResult<Self> {
        self.scaled_relu2_impl(1.0)
    }

    fn scaled_relu2_impl(&self, scale: f32) -> FireResult<Self> {
        let buf = self.with_view(|vx| {
            if scale == 1.0 {
                fire_backend::run_relu2_cuda(vx, None)
            } else {
                fire_backend::run_scaled_relu2_cuda(vx, None)
            }
        })?;
        let out = Self::from_storage_buffer(buf, self.shape().clone(), self.dtype());
        if !is_grad_enabled() || !self.requires_grad() {
            return Ok(out);
        }
        let state = SavedSlot::new((self.clone(), SavedTensor::save(self)?));
        Ok(out.attach_grad_fn(Arc::new(ScaledRelu2Backward { state, scale })))
    }

    /// Fused CUDA `self + (scale * sigmoid(gate)).unsqueeze(-1) * ve` across `F32`/`F16`/`BF16`.
    pub fn sigmoid_gated_add(&self, ve: &Tensor, gate: &Tensor, scale: f32) -> FireResult<Self> {
        validate_same_device("sigmoid_gated_add", self, ve)?;
        validate_same_device("sigmoid_gated_add", self, gate)?;
        if !matches!(self.device(), Device::Cuda(_)) {
            return Err(FireError::DeviceMismatch(format!(
                "sigmoid_gated_add expects CUDA tensors, got {}",
                self.device()
            )));
        }
        if !scale.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "sigmoid_gated_add: scale must be finite, got {scale}"
            )));
        }
        validate_float_dtype("sigmoid_gated_add", self)?;
        validate_float_dtype("sigmoid_gated_add", ve)?;
        validate_float_dtype("sigmoid_gated_add", gate)?;
        if self.dtype() != ve.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "sigmoid_gated_add: input dtype {} != ve dtype {}",
                self.dtype(),
                ve.dtype()
            )));
        }
        if !matches!(self.dtype(), DType::F32 | DType::F16 | DType::BF16)
            || !matches!(gate.dtype(), DType::F32 | DType::F16 | DType::BF16)
        {
            return Err(FireError::DTypeMismatch(format!(
                "sigmoid_gated_add supports F32/F16/BF16, got input={}, gate={}",
                self.dtype(),
                gate.dtype()
            )));
        }
        let dims = self.dims();
        if dims.len() < 2 || dims[dims.len() - 1] == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "sigmoid_gated_add expects rank >= 2 with non-empty last dim, got {}",
                self.shape()
            )));
        }
        if self.shape() != ve.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "sigmoid_gated_add: input shape {} != ve shape {}",
                self.shape(),
                ve.shape()
            )));
        }
        if gate.dims() != &dims[..dims.len() - 1] {
            return Err(FireError::ShapeMismatch(format!(
                "sigmoid_gated_add: gate shape {} must match leading dims of {}",
                gate.shape(),
                self.shape()
            )));
        }
        let buf = Tensor::with_three_views(self, ve, gate, |vv, vve, vg| {
            fire_backend::run_sigmoid_gated_add_fwd_cuda(vv, vve, vg, scale)
        })?;
        let out = Self::from_storage_buffer(buf, self.shape().clone(), self.dtype());
        if !is_grad_enabled()
            || !(self.requires_grad() || ve.requires_grad() || gate.requires_grad())
        {
            return Ok(out);
        }
        let saved_ve = gate
            .requires_grad()
            .then(|| SavedTensor::save(ve))
            .transpose()?;
        let saved_gate = (ve.requires_grad() || gate.requires_grad())
            .then(|| SavedTensor::save(gate))
            .transpose()?;
        let node = SigmoidGatedAddBackward {
            state: SavedSlot::new((self.clone(), ve.clone(), gate.clone(), saved_ve, saved_gate)),
            scale,
        };
        Ok(out.attach_grad_fn(Arc::new(node)))
    }

    /// Elementwise square `self * self`.
    pub fn square(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Square, "square")
    }

    /// Elementwise reciprocal `1 / self`.
    pub fn reciprocal(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Reciprocal, "reciprocal")
    }
}
