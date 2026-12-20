//! Differentiable unary elementwise ops (`neg`, `abs`, `exp`, `log`, `sqrt`, `rsqrt`,
//! `silu`, `gelu`, `relu`, `tanh`, `sigmoid`, `sin`, `cos`, `square`, `reciprocal`,
//! `asin`, `acos`, `atan`, `sinh`, `cosh`, `erf`, `erfc`, `expm1`, `log1p`,
//! `floor`, `ceil`, `round`, `trunc`, `sign`, `nan_to_num`, `clamp`, `pow_scalar`, `pow_tensor`).

use std::sync::Arc;

use fire_backend::UnaryOp;
use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::{
    scalar_const_f64_like, scalar_const_like, validate_float_dtype, validate_same_device,
};
use crate::tensor::factories::encode_scalar;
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

struct NanToNumBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
}

impl GradNode for NanToNumBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_x) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        let non_finite = x.isnan()?.logical_or(&x.isinf()?)?;
        let zero = Tensor::zeros_like(grad_output)?;
        Ok(vec![Some(Tensor::where_cond(
            &non_finite,
            &zero,
            grad_output,
        )?)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct Softcap15Backward(SavedSlot<(Tensor, SavedTensor)>);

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
        let (inp, saved_x) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        if is_grad_enabled() {
            if self.min.is_some_and(f64::is_nan)
                || self.max.is_some_and(f64::is_nan)
                || matches!((self.min, self.max), (Some(lo), Some(hi)) if lo >= hi)
            {
                return Ok(vec![Some(Tensor::zeros_like(grad_output)?)]);
            }
            let mask = match (self.min, self.max) {
                (Some(lo), Some(hi)) => inp.gt_scalar(lo)?.logical_and(&inp.lt_scalar(hi)?)?,
                (Some(lo), None) => inp.gt_scalar(lo)?,
                (None, Some(hi)) => inp.lt_scalar(hi)?,
                (None, None) => {
                    return Err(FireError::InvalidArgument(
                        "clamp requires at least one of min or max".into(),
                    ));
                }
            };
            let zero = Tensor::zeros_like(grad_output)?;
            return Ok(vec![Some(Tensor::where_cond(&mask, grad_output, &zero)?)]);
        }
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

fn f64_vec_to_tensor(
    vals: &[f64],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let mut bytes = Vec::with_capacity(vals.len() * dtype.byte_size());
    for &v in vals {
        let (pat, w) = encode_scalar(v, dtype);
        bytes.extend_from_slice(&pat[..w]);
    }
    Tensor::from_bytes(&bytes, shape, dtype, device)
}

fn cuda_cmp_zero(t: &Tensor, cmp_code: u32) -> FireResult<Tensor> {
    let zeros = Tensor::zeros_like(t)?;
    let buf = Tensor::with_two_views(t, &zeros, |vt, vz| {
        fire_backend::dispatch_gpu_spatial_bwd::run_int_compare_gpu(vt, vz, cmp_code)
    })?;
    Ok(Tensor::from_storage_buffer(
        buf,
        t.shape().clone(),
        DType::Bool,
    ))
}

fn cuda_where_same_shape(cond: &Tensor, a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    let buf = Tensor::with_three_views(cond, a, b, |vc, va, vb| {
        fire_backend::dispatch_gpu_spatial_bwd::run_where17_gpu(vc, va, vb)
    })?;
    Ok(Tensor::from_storage_buffer(
        buf,
        a.shape().clone(),
        a.dtype(),
    ))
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
        let (_inp, saved_x) = self.state.get()?;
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
        if is_grad_enabled() {
            let exp_t = scalar_const_f64_like(self.exp, x)?;
            let deriv = x.pow_scalar(self.exp - 1.0)?.mul(&exp_t)?;
            return Ok(vec![Some(grad_output.mul(&deriv)?)]);
        }
        if matches!(x.device(), Device::Cuda(_))
            && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
        {
            if self.exp == 2.0 {
                let two = scalar_const_f64_like(2.0, x)?;
                return Ok(vec![Some(grad_output.mul(&x.mul(&two)?)?)]);
            }
            let exp_t = scalar_const_f64_like(self.exp, x)?;
            let raw = grad_output
                .mul(&exp_t)?
                .mul(&x.pow_scalar(self.exp - 1.0)?)?;
            if self.exp > 1.0 {
                let is_zero = cuda_cmp_zero(x, 0)?;
                let zero_s = scalar_const_f64_like(0.0, grad_output)?;
                let g_zero = grad_output.mul(&zero_s)?;
                return Ok(vec![Some(cuda_where_same_shape(&is_zero, &g_zero, &raw)?)]);
            }
            return Ok(vec![Some(raw)]);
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

        let out_dtype = grad_output.dtype();
        let a_work = if a.dtype() == out_dtype {
            a.clone()
        } else {
            a.to_dtype(out_dtype)?
        };
        let b_work = if b.dtype() == out_dtype {
            b.clone()
        } else {
            b.to_dtype(out_dtype)?
        };
        let zero = scalar_const_f64_like(0.0, grad_output)?;
        let one = scalar_const_f64_like(1.0, grad_output)?;
        let cuda_fast = !is_grad_enabled()
            && matches!(dev, Device::Cuda(_))
            && matches!(out_dtype, DType::F32 | DType::F16 | DType::BF16);

        let ga = if a_orig.requires_grad() {
            let masked = if cuda_fast {
                let b_exp = if b_work.shape() == &self.out_shape {
                    b_work.clone()
                } else {
                    b_work.expand(self.out_shape.dims())?
                };
                let b_is_zero = cuda_cmp_zero(&b_exp, 0)?;
                let ones_full = Tensor::ones(self.out_shape.dims(), out_dtype, dev)?;
                let b_minus_1 = cuda_where_same_shape(&b_is_zero, &ones_full, &b_exp.sub(&one)?)?;
                let raw = grad_output
                    .mul(&b_work)?
                    .mul(&a_work.pow_tensor(&b_minus_1)?)?;
                let g_zero = grad_output.mul(&zero)?;
                cuda_where_same_shape(&b_is_zero, &g_zero, &raw)?
            } else {
                let b_is_zero = b_work.eq_scalar(0.0)?;
                let b_minus_1 = b_work.sub(&one)?.masked_fill(&b_is_zero, 1.0)?;
                let raw = grad_output
                    .mul(&b_work)?
                    .mul(&a_work.pow_tensor(&b_minus_1)?)?;
                let g_zero = grad_output.mul(&zero)?;
                Tensor::where_cond(&b_is_zero, &g_zero, &raw)?
            };
            let reduced = reduce_grad_to_shape(&masked, a_orig.shape())?;
            let cast = if reduced.dtype() == a_orig.dtype() {
                reduced
            } else {
                reduced.to_dtype(a_orig.dtype())?
            };
            Some(cast)
        } else {
            None
        };

        let gb = if b_orig.requires_grad() {
            let masked = if cuda_fast {
                let a_exp = if a_work.shape() == &self.out_shape {
                    a_work.clone()
                } else {
                    a_work.expand(self.out_shape.dims())?
                };
                let b_exp = if b_work.shape() == &self.out_shape {
                    b_work.clone()
                } else {
                    b_work.expand(self.out_shape.dims())?
                };
                let a_is_zero = cuda_cmp_zero(&a_exp, 0)?;
                let b_ge_zero = cuda_cmp_zero(&b_exp, 5)?;
                let all_false = Tensor::zeros(self.out_shape.dims(), DType::Bool, dev)?;
                let a_zero_b_nonneg = cuda_where_same_shape(&a_is_zero, &b_ge_zero, &all_false)?;
                let ones_full = Tensor::ones(self.out_shape.dims(), out_dtype, dev)?;
                let a_safe = cuda_where_same_shape(&a_zero_b_nonneg, &ones_full, &a_exp)?;
                let y = a_work.pow_tensor(&b_work)?;
                let raw = grad_output.mul(&y)?.mul(&a_safe.log()?)?;
                let g_zero = grad_output.mul(&zero)?;
                cuda_where_same_shape(&a_zero_b_nonneg, &g_zero, &raw)?
            } else {
                let a_zero_b_nonneg = a_work
                    .eq_scalar(0.0)?
                    .logical_and(&b_work.ge_scalar(0.0)?)?;
                let a_safe = a_work.masked_fill(&a_zero_b_nonneg, 1.0)?;
                let y = a_work.pow_tensor(&b_work)?;
                let raw = grad_output.mul(&y)?.mul(&a_safe.log()?)?;
                let g_zero = grad_output.mul(&zero)?;
                Tensor::where_cond(&a_zero_b_nonneg, &g_zero, &raw)?
            };
            let reduced = reduce_grad_to_shape(&masked, b_orig.shape())?;
            let cast = if reduced.dtype() == b_orig.dtype() {
                reduced
            } else {
                reduced.to_dtype(b_orig.dtype())?
            };
            Some(cast)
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

    /// Elementwise sine `sin(self)`.
    pub fn sin(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Sin, "sin")
    }

    /// Elementwise cosine `cos(self)`.
    pub fn cos(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Cos, "cos")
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

    /// Elementwise inverse sine `asin(self)`.
    pub fn asin(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Asin, "asin")
    }

    /// Elementwise inverse cosine `acos(self)`.
    pub fn acos(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Acos, "acos")
    }

    /// Elementwise inverse tangent `atan(self)`.
    pub fn atan(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Atan, "atan")
    }

    /// Elementwise hyperbolic sine `sinh(self)`.
    pub fn sinh(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Sinh, "sinh")
    }

    /// Elementwise hyperbolic cosine `cosh(self)`.
    pub fn cosh(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Cosh, "cosh")
    }

    /// Elementwise Gauss error function `erf(self)`.
    pub fn erf(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Erf, "erf")
    }

    /// Elementwise complementary error function `erfc(self) = 1 - erf(self)`.
    pub fn erfc(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Erfc, "erfc")
    }

    /// Elementwise `exp(self) - 1` accurate near zero.
    pub fn expm1(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Expm1, "expm1")
    }

    /// Elementwise `ln(1 + self)` accurate near zero.
    pub fn log1p(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Log1p, "log1p")
    }

    /// Elementwise floor `floor(self)` (zero autograd derivative).
    pub fn floor(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Floor, "floor")
    }

    /// Elementwise ceiling `ceil(self)` (zero autograd derivative).
    pub fn ceil(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Ceil, "ceil")
    }

    /// Elementwise IEEE round-half-to-even `round(self)` (zero autograd derivative).
    pub fn round(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Round, "round")
    }

    /// Elementwise truncation toward zero `trunc(self)` (zero autograd derivative).
    pub fn trunc(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Trunc, "trunc")
    }

    /// Elementwise sign `-1`, `0`, `+1` (propagating `NaN`, zero autograd derivative).
    pub fn sign(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Sign, "sign")
    }

    /// Replaces `NaN`, `+Inf`, and `-Inf` values with `nan`, `posinf`, and `neginf` respectively,
    /// matching `torch.nan_to_num`.
    pub fn nan_to_num(&self, nan: f64, posinf: f64, neginf: f64) -> FireResult<Self> {
        if !self.dtype().is_floating_point() {
            return self.clone_tensor();
        }
        let out_buf = self.with_view(|vx| fire_backend::run_nan_to_num(vx, nan, posinf, neginf))?;
        let raw_out = Self::from_storage_buffer(out_buf, self.shape().clone(), self.dtype());
        if !is_grad_enabled() || !self.requires_grad() {
            return Ok(raw_out);
        }
        let node = NanToNumBackward {
            state: SavedSlot::new((self.clone(), SavedTensor::save(self)?)),
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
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
        } else if matches!(self.device(), Device::Cuda(_))
            && matches!(self.dtype(), DType::F32 | DType::F16 | DType::BF16)
        {
            no_grad(|| -> FireResult<Tensor> {
                if exp == 0.0 {
                    Tensor::ones(self.dims(), self.dtype(), self.device())
                } else if exp == 1.0 {
                    self.clone_tensor()
                } else if exp == 2.0 {
                    self.square()
                } else if exp == 3.0 {
                    self.square()?.mul(self)
                } else if exp == -1.0 {
                    self.reciprocal()
                } else if exp == 0.5 {
                    self.sqrt()
                } else if exp == -0.5 {
                    self.rsqrt()
                } else {
                    let exp_t = scalar_const_f64_like(exp, self)?;
                    let buf = Tensor::with_two_views(self, &exp_t, |va, vb| {
                        fire_backend::run_pow_cuda(va, vb, self.shape())
                    })?;
                    Ok(Tensor::from_storage_buffer(
                        buf,
                        self.shape().clone(),
                        self.dtype(),
                    ))
                }
            })?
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
        } else if matches!(self.device(), Device::Cuda(_))
            && matches!(out_dtype, DType::F32 | DType::F16 | DType::BF16)
        {
            no_grad(|| -> FireResult<Tensor> {
                let a = if self.dtype() == out_dtype {
                    self.clone()
                } else {
                    self.to_dtype(out_dtype)?
                };
                let b = if exp.dtype() == out_dtype {
                    exp.clone()
                } else {
                    exp.to_dtype(out_dtype)?
                };
                let buf = Tensor::with_two_views(&a, &b, |va, vb| {
                    fire_backend::run_pow_cuda(va, vb, &out_shape)
                })?;
                Ok(Tensor::from_storage_buffer(
                    buf,
                    out_shape.clone(),
                    out_dtype,
                ))
            })?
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

#[cfg(test)]
mod tests {
    use fire_types::{Device, FireError, FireResult};

    use crate::autograd::{grad_ext, no_grad};
    use crate::tensor::Tensor;

    fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn unary_create_graph_detects_input_mutation_version_mismatch() -> FireResult<()> {
        let delta = Tensor::from_f32(&[0.5, 0.5], &[2], Device::Cpu)?;
        for name in ["exp", "sqrt", "rsqrt", "tanh", "sigmoid", "reciprocal"] {
            let x = Tensor::from_f32(&[0.8, 1.5], &[2], Device::Cpu)?.with_requires_grad(true);
            let y = match name {
                "exp" => x.exp()?,
                "sqrt" => x.sqrt()?,
                "rsqrt" => x.rsqrt()?,
                "tanh" => x.tanh()?,
                "sigmoid" => x.sigmoid()?,
                "reciprocal" => x.reciprocal()?,
                _ => unreachable!(),
            };
            let loss = y.sum_dims(&[], false)?;
            no_grad(|| x.add_scaled_(&delta, 1.0))?;
            let err = grad_ext(&[loss], &[x], None, false, true, false)
                .expect_err("expected VersionMismatch on mutated input under create_graph=true");
            assert!(
                matches!(err, FireError::VersionMismatch(_)),
                "{name}: expected VersionMismatch, got {err:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn pow_tensor_backward_create_graph_hessian_and_zero_edges() -> FireResult<()> {
        let a = Tensor::from_f32(&[2.0, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let b = Tensor::from_f32(&[3.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let y = a.pow_tensor(&b)?.sum_dims(&[], false)?;
        let g1 = grad_ext(&[y], &[a.clone(), b.clone()], None, false, true, false)?;
        let da = g1[0].as_ref().expect("da");
        let db = g1[1].as_ref().expect("db");
        assert!(da.requires_grad());
        assert!(db.requires_grad());
        assert_close("pow.da", &da.to_f32_vec()?, &[12.0, 6.0], 1e-4);
        assert_close(
            "pow.db",
            &db.to_f32_vec()?,
            &[8.0 * 2.0f32.ln(), 9.0 * 3.0f32.ln()],
            1e-4,
        );

        let h_a = grad_ext(
            &[da.sum_dims(&[], false)?],
            &[a.clone(), b.clone()],
            None,
            false,
            false,
            false,
        )?;
        let d2a = h_a[0].as_ref().expect("d2a").to_f32_vec()?;
        let d2ab = h_a[1].as_ref().expect("d2ab").to_f32_vec()?;
        assert_close("pow.d2a", &d2a, &[12.0, 2.0], 1e-4);
        assert_close(
            "pow.d2ab",
            &d2ab,
            &[
                4.0 * (1.0 + 3.0 * 2.0f32.ln()),
                3.0 * (1.0 + 2.0 * 3.0f32.ln()),
            ],
            1e-4,
        );

        let h_b = grad_ext(
            &[db.sum_dims(&[], false)?],
            &[a, b],
            None,
            false,
            false,
            false,
        )?;
        let d2ba = h_b[0].as_ref().expect("d2ba").to_f32_vec()?;
        let d2b = h_b[1].as_ref().expect("d2b").to_f32_vec()?;
        assert_close("pow.d2ba", &d2ba, &d2ab, 1e-4);
        assert_close(
            "pow.d2b",
            &d2b,
            &[8.0 * 2.0f32.ln().powi(2), 9.0 * 3.0f32.ln().powi(2)],
            1e-4,
        );

        // Edge cases: 0^0, 0^2, 2^0, 0^1 must produce finite zero / 1 gradients without NaN.
        let ea =
            Tensor::from_f32(&[0.0, 0.0, 2.0, 0.0], &[4], Device::Cpu)?.with_requires_grad(true);
        let eb =
            Tensor::from_f32(&[0.0, 2.0, 0.0, 1.0], &[4], Device::Cpu)?.with_requires_grad(true);
        let ey = ea.pow_tensor(&eb)?.sum_dims(&[], false)?;
        ey.backward()?;
        assert_close(
            "pow.edge.ga",
            &ea.grad().expect("ga").to_f32_vec()?,
            &[0.0, 0.0, 0.0, 1.0],
            1e-5,
        );
        assert_close(
            "pow.edge.gb",
            &eb.grad().expect("gb").to_f32_vec()?,
            &[0.0, 0.0, 2.0f32.ln(), 0.0],
            1e-5,
        );
        Ok(())
    }

    #[test]
    fn gelu_create_graph_guards_pos_and_neg_infinity() -> FireResult<()> {
        let x = Tensor::from_f32(&[f32::INFINITY, f32::NEG_INFINITY, 0.0], &[3], Device::Cpu)?
            .with_requires_grad(true);
        let y = x.gelu()?.sum_dims(&[], false)?;
        let g1 = grad_ext(&[y], &[x], None, false, true, false)?[0]
            .clone()
            .expect("g1")
            .to_f32_vec()?;
        assert!(
            g1.iter().all(|v| v.is_finite()),
            "unexpected NaN/Inf in gelu grad: {g1:?}"
        );
        assert_close("gelu.inf_grad", &g1, &[1.0, 0.0, 0.5], 1e-5);
        Ok(())
    }

    #[test]
    fn pow_tensor_second_order_at_zero_base_matches_pow_scalar() -> FireResult<()> {
        // 1. a = 0.0, b = 2.0 => d(a^2)/da = 0.0, d^2(a^2)/da^2 = 2.0 (matching pow_scalar(2.0)).
        let a = Tensor::from_f32(&[0.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let b = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let y_tensor = a.pow_tensor(&b)?.sum_dims(&[], false)?;
        let g1_tensor = grad_ext(
            &[y_tensor],
            std::slice::from_ref(&a),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("g1_tensor");
        assert_close("pow_tensor.0^2.g1", &g1_tensor.to_f32_vec()?, &[0.0], 1e-6);
        let g2_tensor = grad_ext(
            &[g1_tensor.sum_dims(&[], false)?],
            &[a.clone(), b.clone()],
            None,
            false,
            false,
            false,
        )?;
        let g2_a = g2_tensor[0].as_ref().expect("g2_a").to_f32_vec()?;
        let g2_ab = g2_tensor[1].as_ref().expect("g2_ab").to_f32_vec()?;
        assert_close("pow_tensor.0^2.g2_a", &g2_a, &[2.0], 1e-5);
        assert_close("pow_tensor.0^2.g2_ab", &g2_ab, &[0.0], 1e-5);

        // Compare directly with pow_scalar(2.0) at a = 0.0.
        let y_scalar = a.pow_scalar(2.0)?.sum_dims(&[], false)?;
        let g1_scalar = grad_ext(
            &[y_scalar],
            std::slice::from_ref(&a),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("g1_scalar");
        let g2_scalar = grad_ext(
            &[g1_scalar.sum_dims(&[], false)?],
            std::slice::from_ref(&a),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("g2_scalar")
            .to_f32_vec()?;
        assert_close("pow_scalar.0^2.g2", &g2_scalar, &g2_a, 1e-5);

        // 2. b == 0.0 avoids 0^(-1) NaN and b == 1.0 mixed 2nd derivative stays finite (1.0).
        let az = Tensor::from_f32(&[0.0, 0.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let bz = Tensor::from_f32(&[0.0, 1.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let yz = az.pow_tensor(&bz)?.sum_dims(&[], false)?;
        let g1z = grad_ext(&[yz], std::slice::from_ref(&az), None, false, true, false)?[0]
            .clone()
            .expect("g1z");
        assert_close(
            "pow_tensor.0^(0,1).g1",
            &g1z.to_f32_vec()?,
            &[0.0, 1.0],
            1e-5,
        );
        let g2z = grad_ext(
            &[g1z.sum_dims(&[], false)?],
            &[az, bz],
            None,
            false,
            false,
            false,
        )?;
        let g2z_a = g2z[0].as_ref().expect("g2z_a").to_f32_vec()?;
        let g2z_b = g2z[1].as_ref().expect("g2z_b").to_f32_vec()?;
        assert!(
            g2z_a.iter().all(|v| v.is_finite()),
            "non-finite g2z_a: {g2z_a:?}"
        );
        assert!(
            g2z_b.iter().all(|v| v.is_finite()),
            "non-finite g2z_b: {g2z_b:?}"
        );
        assert_close("pow_tensor.0^(0,1).g2_a", &g2z_a, &[0.0, 0.0], 1e-5);
        assert_close("pow_tensor.0^(0,1).g2_b", &g2z_b, &[0.0, 1.0], 1e-5);

        // 3. 3rd-order derivative of a^3 at a = 0.0 is 6.0.
        let a3 = Tensor::from_f32(&[0.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let b3 = Tensor::from_f32(&[3.0], &[1], Device::Cpu)?;
        let y3 = a3.pow_tensor(&b3)?.sum_dims(&[], false)?;
        let d1 = grad_ext(&[y3], std::slice::from_ref(&a3), None, false, true, false)?[0]
            .clone()
            .expect("d1");
        let d2 = grad_ext(
            &[d1.sum_dims(&[], false)?],
            std::slice::from_ref(&a3),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("d2");
        let d3 = grad_ext(
            &[d2.sum_dims(&[], false)?],
            &[a3],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("d3");
        assert_close("pow_tensor.0^3.g3", &d3.to_f32_vec()?, &[6.0], 1e-4);
        Ok(())
    }

    #[test]
    fn acosh_create_graph_neg_one_pos_inf_and_precision() -> FireResult<()> {
        let eps = 1e-12_f64;
        let x = Tensor::from_f64(&[-1.0, 1.0, 1.0 + eps, 2.0], &[4], Device::Cpu)?
            .with_requires_grad(true);
        let y = x.acosh()?;
        let ones = Tensor::ones(&[4], fire_types::DType::F64, Device::Cpu)?;
        let g1 = grad_ext(
            &[y],
            std::slice::from_ref(&x),
            Some(&[ones]),
            false,
            true,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing acosh g1".into()))?;
        let vals = g1.to_f64_vec()?;
        assert_eq!(
            vals[0],
            f64::INFINITY,
            "acosh'(-1.0) under create_graph=true must be +inf"
        );
        assert_eq!(
            vals[1],
            f64::INFINITY,
            "acosh'(1.0) under create_graph=true must be +inf"
        );
        let x_near = 1.0 + eps;
        let dx = x_near - 1.0;
        let expected_near_one = 1.0 / (dx * (x_near + 1.0)).sqrt();
        assert!(
            ((vals[2] - expected_near_one) / expected_near_one).abs() < 1e-14,
            "acosh'(1 + 1e-12): got {}, expected {expected_near_one}",
            vals[2]
        );
        let expected_two = 1.0 / 3.0_f64.sqrt();
        assert!((vals[3] - expected_two).abs() < 1e-12);

        // Second-order derivative at x = 2.0: d^2/dx^2 acosh(x) = -x / (x^2 - 1)^(3/2) = -2 / 3^(3/2).
        let x2 = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let g1_2 = grad_ext(
            &[x2.acosh()?.sum_dims(&[], false)?],
            std::slice::from_ref(&x2),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing acosh g1_2".into()))?;
        let g2_2 = grad_ext(
            &[g1_2.sum_dims(&[], false)?],
            &[x2],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing acosh g2_2".into()))?
            .to_f64_vec()?;
        let expected_d2 = -2.0 / 3.0_f64.powf(1.5);
        assert!(
            (g2_2[0] - expected_d2).abs() < 1e-11,
            "acosh''(2.0): got {}, expected {expected_d2}",
            g2_2[0]
        );
        Ok(())
    }

    #[test]
    fn softcap15_requires_cuda_and_higher_order_preserves_f16_bf16_dtype() -> FireResult<()> {
        use super::Softcap15Backward;
        use crate::autograd::{GradNode, SavedSlot, SavedTensor};
        use fire_types::DType;

        for dt in [DType::F16, DType::BF16] {
            let x = Tensor::from_f32(&[-30.0, -3.0, 0.0, 4.5, 25.0], &[5], Device::Cpu)?
                .to_dtype(dt)?
                .with_requires_grad(true);
            assert!(matches!(x.softcap15(), Err(FireError::DeviceMismatch(_))));

            let grad = Tensor::from_f32(&[0.5, -1.25, 2.0, 0.75, -0.5], &[5], Device::Cpu)?;
            let node = Softcap15Backward(SavedSlot::new((x.clone(), SavedTensor::save(&x)?)));
            let out = node.backward(&grad)?[0]
                .clone()
                .ok_or_else(|| FireError::BackendError("missing softcap15 grad".into()))?;
            assert_eq!(out.dtype(), dt);
            assert_eq!(out.dims(), &[5]);

            let x32 = x.to_f32_vec()?;
            let g32 = grad.to_f32_vec()?;
            let expected: Vec<f32> = x32
                .iter()
                .zip(&g32)
                .map(|(&xv, &gv)| {
                    let y = (xv / 15.0).tanh();
                    gv * (1.0 - y * y)
                })
                .collect();
            assert_close(
                "softcap15.higher_order",
                &out.to_f32_vec()?,
                &expected,
                2e-2,
            );
        }
        Ok(())
    }

    #[test]
    fn relu2_and_scaled_relu2_bf16_f16_f32_mock_cuda_forward_backward_and_nan() -> FireResult<()> {
        use fire_types::DType;

        struct MockCudaGuard(usize);
        impl Drop for MockCudaGuard {
            fn drop(&mut self) {
                let _ = fire_backend::cuda::ops_dispatch::remove_test_cuda_context(self.0);
            }
        }
        let ord = 935usize;
        let ctx = fire_backend::cuda::ops_dispatch::new_mock_cuda_context(ord)?;
        let _ = fire_backend::cuda::ops_dispatch::install_test_cuda_context(ord, ctx);
        let _guard = MockCudaGuard(ord);
        let dev = Device::Cuda(ord);

        for &(dt, tol) in &[
            (DType::BF16, 3e-2f32),
            (DType::F16, 2e-2f32),
            (DType::F32, 1e-5f32),
        ] {
            let raw = [-3.0f32, -0.5, 0.0, 1.5, 3.0, f32::NAN];
            let g_raw = [1.0f32, 2.0, 3.0, 0.5, -1.25, 1.0];
            let x_base = Tensor::from_f32(&raw, &[6], Device::Cpu)?
                .to_dtype(dt)?
                .to_device(dev)?;
            let g_gpu = Tensor::from_f32(&g_raw, &[6], Device::Cpu)?
                .to_dtype(dt)?
                .to_device(dev)?;
            let x_q = x_base.to_device(Device::Cpu)?.to_f32_vec()?;
            let g_q = g_gpu.to_device(Device::Cpu)?.to_f32_vec()?;

            // 1. relu2
            let x1 = x_base.detach().clone_tensor()?.with_requires_grad(true);
            let y1 = x1.relu2()?;
            assert_eq!(y1.dtype(), dt);
            let y1_v = y1.to_device(Device::Cpu)?.to_f32_vec()?;
            assert!(y1_v[5].is_nan());
            let exp_y1: Vec<f32> = x_q[..5].iter().map(|&v| v.max(0.0).powi(2)).collect();
            assert_close("relu2.fwd", &y1_v[..5], &exp_y1, tol);
            y1.backward_with_grad(g_gpu.clone())?;
            let dx1 = x1.grad().expect("relu2 grad");
            assert_eq!(dx1.dtype(), dt);
            let dx1_v = dx1.to_device(Device::Cpu)?.to_f32_vec()?;
            assert!(dx1_v[5].is_nan());
            let exp_dx1: Vec<f32> = x_q[..5]
                .iter()
                .zip(&g_q[..5])
                .map(|(&v, &g)| 2.0 * v.max(0.0) * g)
                .collect();
            assert_close("relu2.bwd", &dx1_v[..5], &exp_dx1, tol);

            // 2. scaled_relu2
            let x2 = x_base.detach().clone_tensor()?.with_requires_grad(true);
            let y2 = x2.scaled_relu2()?;
            assert_eq!(y2.dtype(), dt);
            let y2_v = y2.to_device(Device::Cpu)?.to_f32_vec()?;
            assert!(y2_v[5].is_nan());
            let exp_y2: Vec<f32> = x_q[..5]
                .iter()
                .map(|&v| (0.5 * v.max(0.0)).powi(2))
                .collect();
            assert_close("scaled_relu2.fwd", &y2_v[..5], &exp_y2, tol);
            y2.backward_with_grad(g_gpu)?;
            let dx2 = x2.grad().expect("scaled_relu2 grad");
            assert_eq!(dx2.dtype(), dt);
            let dx2_v = dx2.to_device(Device::Cpu)?.to_f32_vec()?;
            assert!(dx2_v[5].is_nan());
            let exp_dx2: Vec<f32> = x_q[..5]
                .iter()
                .zip(&g_q[..5])
                .map(|(&v, &g)| 0.5 * v.max(0.0) * g)
                .collect();
            assert_close("scaled_relu2.bwd", &dx2_v[..5], &exp_dx2, tol);
        }

        // Higher-order derivative check (create_graph=true) on F32: d^2/dx^2 relu2(2.0) = 2.0.
        let xh = Tensor::from_f32(&[-1.0, 2.0], &[2], dev)?.with_requires_grad(true);
        let yh = xh.relu2()?.sum_dims(&[], false)?;
        let g1 = grad_ext(&[yh], std::slice::from_ref(&xh), None, false, true, false)?[0]
            .clone()
            .expect("relu2 g1");
        assert_close(
            "relu2.g1",
            &g1.to_device(Device::Cpu)?.to_f32_vec()?,
            &[0.0, 4.0],
            1e-5,
        );
        let g2 = grad_ext(
            &[g1.sum_dims(&[], false)?],
            &[xh],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("relu2 g2");
        assert_close(
            "relu2.g2",
            &g2.to_device(Device::Cpu)?.to_f32_vec()?,
            &[0.0, 2.0],
            1e-5,
        );
        Ok(())
    }

    #[test]
    fn sigmoid_gated_add_bf16_f16_f32_partial_and_higher_order_mock_cuda() -> FireResult<()> {
        use fire_types::DType;

        struct MockCudaGuard(usize);
        impl Drop for MockCudaGuard {
            fn drop(&mut self) {
                let _ = fire_backend::cuda::ops_dispatch::remove_test_cuda_context(self.0);
            }
        }
        let ord = 948usize;
        let ctx = fire_backend::cuda::ops_dispatch::new_mock_cuda_context(ord)?;
        let _ = fire_backend::cuda::ops_dispatch::install_test_cuda_context(ord, ctx);
        let _guard = MockCudaGuard(ord);
        let dev = Device::Cuda(ord);

        // CPU tensors are rejected with DeviceMismatch.
        let cpu_v = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let cpu_g = Tensor::from_f32(&[0.5, -0.5], &[2], Device::Cpu)?;
        assert!(matches!(
            cpu_v.sigmoid_gated_add(&cpu_v, &cpu_g, 3.0),
            Err(FireError::DeviceMismatch(_))
        ));

        let v_raw: Vec<f32> = (0..12).map(|i| (i as f32 - 5.5) * 0.25).collect();
        let ve_raw: Vec<f32> = (0..12).map(|i| ((i * 3) % 7) as f32 * 0.2 - 0.6).collect();
        let go_raw: Vec<f32> = (0..12).map(|i| ((i * 5) % 9) as f32 * 0.15 - 0.5).collect();
        let g_raw = [-1.5f32, 0.25, 1.75];
        let scale = 3.0f32;

        for &(dt, g_dt, tol) in &[
            (DType::BF16, DType::BF16, 4e-2f32),
            (DType::BF16, DType::F32, 4e-2f32),
            (DType::F16, DType::F16, 2e-2f32),
            (DType::F32, DType::F32, 1e-5f32),
        ] {
            let v = Tensor::from_f32(&v_raw, &[3, 4], Device::Cpu)?
                .to_dtype(dt)?
                .to_device(dev)?
                .detach()
                .with_requires_grad(true);
            let ve = Tensor::from_f32(&ve_raw, &[3, 4], Device::Cpu)?
                .to_dtype(dt)?
                .to_device(dev)?
                .detach()
                .with_requires_grad(true);
            let gate = Tensor::from_f32(&g_raw, &[3], Device::Cpu)?
                .to_dtype(g_dt)?
                .to_device(dev)?
                .detach()
                .with_requires_grad(true);
            let go = Tensor::from_f32(&go_raw, &[3, 4], Device::Cpu)?
                .to_dtype(dt)?
                .to_device(dev)?;

            let v_q = v.to_device(Device::Cpu)?.to_f32_vec()?;
            let ve_q = ve.to_device(Device::Cpu)?.to_f32_vec()?;
            let g_q = gate.to_device(Device::Cpu)?.to_f32_vec()?;
            let go_q = go.to_device(Device::Cpu)?.to_f32_vec()?;

            let y = v.sigmoid_gated_add(&ve, &gate, scale)?;
            assert_eq!(y.dtype(), dt);
            assert_eq!(y.dims(), &[3, 4]);
            y.backward_with_grad(go)?;

            let y_v = y.to_device(Device::Cpu)?.to_f32_vec()?;
            let dv = v.grad().expect("dv");
            let dve = ve.grad().expect("dve");
            let dgate = gate.grad().expect("dgate");
            assert_eq!(dv.dtype(), dt);
            assert_eq!(dve.dtype(), dt);
            assert_eq!(dgate.dtype(), g_dt);

            let mut exp_y = vec![0.0f32; 12];
            let mut exp_dve = vec![0.0f32; 12];
            let mut exp_dg = vec![0.0f32; 3];
            for r in 0..3 {
                let sig = 1.0f32 / (1.0f32 + (-g_q[r]).exp());
                let g = scale * sig;
                let mut dot = 0.0f32;
                for d in 0..4 {
                    let i = r * 4 + d;
                    exp_y[i] = v_q[i] + g * ve_q[i];
                    exp_dve[i] = go_q[i] * g;
                    dot += go_q[i] * ve_q[i];
                }
                exp_dg[r] = dot * g * (1.0f32 - sig);
            }
            assert_close("sga.fwd", &y_v, &exp_y, tol);
            assert_close(
                "sga.dv",
                &dv.to_device(Device::Cpu)?.to_f32_vec()?,
                &go_q,
                tol,
            );
            assert_close(
                "sga.dve",
                &dve.to_device(Device::Cpu)?.to_f32_vec()?,
                &exp_dve,
                tol,
            );
            assert_close(
                "sga.dgate",
                &dgate.to_device(Device::Cpu)?.to_f32_vec()?,
                &exp_dg,
                tol,
            );
        }

        // Partial requires_grad: v-only (zero bwd kernel), ve-only, gate-only.
        let v_only = Tensor::from_f32(&v_raw, &[3, 4], dev)?.with_requires_grad(true);
        let ve_no = Tensor::from_f32(&ve_raw, &[3, 4], dev)?;
        let g_no = Tensor::from_f32(&g_raw, &[3], dev)?;
        let launches_before = fire_backend::cuda::ops_dispatch::mock_cuda_launch_count();
        let y_vo = v_only.sigmoid_gated_add(&ve_no, &g_no, scale)?;
        let launches_after_fwd = fire_backend::cuda::ops_dispatch::mock_cuda_launch_count();
        assert!(launches_after_fwd > launches_before);
        y_vo.backward_with_grad(Tensor::from_f32(&go_raw, &[3, 4], dev)?)?;
        assert_eq!(
            fire_backend::cuda::ops_dispatch::mock_cuda_launch_count(),
            launches_after_fwd
        );
        assert_close(
            "sga.v_only",
            &v_only
                .grad()
                .expect("v_only")
                .to_device(Device::Cpu)?
                .to_f32_vec()?,
            &go_raw,
            1e-5,
        );
        assert!(ve_no.grad().is_none() && g_no.grad().is_none());

        let v_no = Tensor::from_f32(&v_raw, &[3, 4], dev)?;
        let ve_only = Tensor::from_f32(&ve_raw, &[3, 4], dev)?.with_requires_grad(true);
        v_no.sigmoid_gated_add(&ve_only, &g_no, scale)?
            .backward_with_grad(Tensor::from_f32(&go_raw, &[3, 4], dev)?)?;
        assert!(v_no.grad().is_none() && ve_only.grad().is_some() && g_no.grad().is_none());

        let g_only = Tensor::from_f32(&g_raw, &[3], dev)?.with_requires_grad(true);
        v_no.sigmoid_gated_add(&ve_no, &g_only, scale)?
            .backward_with_grad(Tensor::from_f32(&go_raw, &[3, 4], dev)?)?;
        assert!(v_no.grad().is_none() && ve_no.grad().is_none() && g_only.grad().is_some());

        // Higher-order derivative (create_graph=true): check d^2 L / d(gate)^2 and d^2 L / d(ve) d(gate).
        let vh = Tensor::from_f32(&[0.5, -0.5], &[1, 2], dev)?.with_requires_grad(true);
        let veh = Tensor::from_f32(&[1.5, -2.0], &[1, 2], dev)?.with_requires_grad(true);
        let gh = Tensor::from_f32(&[0.6], &[1], dev)?.with_requires_grad(true);
        let wh = Tensor::from_f32(&[2.0, -3.0], &[1, 2], dev)?;
        let loss_h = vh
            .sigmoid_gated_add(&veh, &gh, scale)?
            .mul(&wh)?
            .sum_dims(&[], false)?;
        let g1 = grad_ext(
            &[loss_h],
            &[vh.clone(), veh.clone(), gh.clone()],
            None,
            false,
            true,
            false,
        )?;
        let dg1 = g1[2].as_ref().expect("dg1");
        assert!(dg1.requires_grad());
        let g2 = grad_ext(
            &[dg1.sum_dims(&[], false)?],
            &[veh, gh],
            None,
            false,
            false,
            false,
        )?;
        let d2_ve_g = g2[0]
            .as_ref()
            .expect("d2_ve_g")
            .to_device(Device::Cpu)?
            .to_f32_vec()?;
        let d2_gg = g2[1]
            .as_ref()
            .expect("d2_gg")
            .to_device(Device::Cpu)?
            .to_f32_vec()?;
        let sig = 1.0f32 / (1.0f32 + (-0.6f32).exp());
        let dsig = scale * sig * (1.0f32 - sig);
        let dot = 2.0f32 * 1.5f32 + (-3.0f32) * (-2.0f32);
        assert_close("sga.d2_ve_g", &d2_ve_g, &[2.0 * dsig, -3.0 * dsig], 1e-4);
        assert_close("sga.d2_gg", &d2_gg, &[dot * dsig * (1.0 - 2.0 * sig)], 1e-4);

        // Non-contiguous grad_output materializes once and propagates a contiguous dv,
        // while contiguous grad_output forwards dv without copying.
        let v_nc_base = Tensor::from_f32(&v_raw, &[12], dev)?.with_requires_grad(true);
        let v_nc = v_nc_base.reshape(&[3, 4])?;
        let ve_nc = Tensor::from_f32(&ve_raw, &[3, 4], dev)?.with_requires_grad(true);
        let g_nc = Tensor::from_f32(&g_raw, &[3], dev)?.with_requires_grad(true);
        let y_nc = v_nc.sigmoid_gated_add(&ve_nc, &g_nc, scale)?;
        let go_nc = Tensor::from_f32(&go_raw, &[4, 3], dev)?.transpose(0, 1)?;
        assert!(!go_nc.is_contiguous());
        let go_nc_contig = go_nc.contiguous()?;
        y_nc.backward_with_grad(go_nc)?;

        let dv_nc = v_nc_base.grad().expect("dv_nc");
        let dve_nc = ve_nc.grad().expect("dve_nc");
        let dg_nc = g_nc.grad().expect("dg_nc");
        assert!(dv_nc.is_contiguous());
        assert_eq!(dv_nc.dims(), &[12]);

        let v_ref = Tensor::from_f32(&v_raw, &[3, 4], dev)?.with_requires_grad(true);
        let ve_ref = Tensor::from_f32(&ve_raw, &[3, 4], dev)?.with_requires_grad(true);
        let g_ref = Tensor::from_f32(&g_raw, &[3], dev)?.with_requires_grad(true);
        let y_ref = v_ref.sigmoid_gated_add(&ve_ref, &g_ref, scale)?;
        let go_contig_sid = go_nc_contig.storage_id();
        y_ref.backward_with_grad(go_nc_contig)?;

        let dv_ref = v_ref.grad().expect("dv_ref");
        let dve_ref = ve_ref.grad().expect("dve_ref");
        let dg_ref = g_ref.grad().expect("dg_ref");
        assert!(dv_ref.is_contiguous());
        assert_eq!(dv_ref.storage_id(), go_contig_sid);
        assert_close(
            "sga.nc.dv",
            &dv_nc.to_device(Device::Cpu)?.to_f32_vec()?,
            &dv_ref.to_device(Device::Cpu)?.to_f32_vec()?,
            1e-5,
        );
        assert_close(
            "sga.nc.dve",
            &dve_nc.to_device(Device::Cpu)?.to_f32_vec()?,
            &dve_ref.to_device(Device::Cpu)?.to_f32_vec()?,
            1e-5,
        );
        assert_close(
            "sga.nc.dgate",
            &dg_nc.to_device(Device::Cpu)?.to_f32_vec()?,
            &dg_ref.to_device(Device::Cpu)?.to_f32_vec()?,
            1e-5,
        );

        // Direct leaf v also receives a contiguous dv when grad_output is non-contiguous.
        let v_leaf_nc = Tensor::from_f32(&v_raw, &[3, 4], dev)?.with_requires_grad(true);
        let ve_leaf_nc = Tensor::from_f32(&ve_raw, &[3, 4], dev)?.with_requires_grad(true);
        let g_leaf_nc = Tensor::from_f32(&g_raw, &[3], dev)?.with_requires_grad(true);
        let go_leaf_nc = Tensor::from_f32(&go_raw, &[4, 3], dev)?.transpose(0, 1)?;
        assert!(!go_leaf_nc.is_contiguous());
        let go_leaf_sid = go_leaf_nc.storage_id();
        v_leaf_nc
            .sigmoid_gated_add(&ve_leaf_nc, &g_leaf_nc, scale)?
            .backward_with_grad(go_leaf_nc)?;
        let dv_leaf_nc = v_leaf_nc.grad().expect("dv_leaf_nc");
        assert!(dv_leaf_nc.is_contiguous());
        assert_ne!(dv_leaf_nc.storage_id(), go_leaf_sid);
        Ok(())
    }
}
