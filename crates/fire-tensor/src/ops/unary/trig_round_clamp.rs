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

impl Tensor {
    /// Elementwise sine `sin(self)`.
    pub fn sin(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Sin, "sin")
    }

    /// Elementwise cosine `cos(self)`.
    pub fn cos(&self) -> FireResult<Self> {
        self.unary_op(UnaryOp::Cos, "cos")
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
