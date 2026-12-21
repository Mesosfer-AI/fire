//! Covariance, correlation, variance/std-mean, and elementary math operations.

use std::f64::consts::{LN_10, LN_2, LOG2_E, PI};
use std::sync::Arc;

use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::order_nan_stats::ZeroGradBackward;
use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::{scalar_const_f64_like, validate_float_dtype, validate_same_device};
use crate::tensor::Tensor;

/// Promotes a pair of floating-point tensors on the same device to their common dtype,
/// preserving autograd through any required cast.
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

/// Promotes any tensor to `DType::Complex128`, preserving autograd for floating-point and complex
/// inputs.
fn promote_to_complex128(t: &Tensor) -> FireResult<Tensor> {
    match t.dtype() {
        DType::Complex128 => Ok(t.clone()),
        DType::Complex64 => {
            let re = t.real()?.to_dtype(DType::F64)?;
            let im = t.imag()?.to_dtype(DType::F64)?;
            crate::ops::complex_fft::complex(&re, &im)
        }
        dt if dt.is_floating_point() => {
            let re = if dt == DType::F64 {
                t.clone()
            } else {
                t.to_dtype(DType::F64)?
            };
            let im = Tensor::zeros(re.dims(), DType::F64, re.device())?;
            crate::ops::complex_fft::complex(&re, &im)
        }
        _ => {
            let re = no_grad(|| t.to_dtype(DType::F64))?;
            let im = Tensor::zeros(re.dims(), DType::F64, re.device())?;
            crate::ops::complex_fft::complex(&re, &im)
        }
    }
}

/// Computes broadcasted `a ** b` in `Complex128` via `exp(b * ln(a))` with exact zero-base
/// handling and Wirtinger autograd matching `torch.float_power`.
fn complex_float_power(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    let a_c = promote_to_complex128(a)?;
    let b_c = promote_to_complex128(b)?;
    let out_shape = Shape::broadcast(a_c.shape(), b_c.shape())?;
    if a_c.device() == Device::Meta || out_shape.numel() == 0 {
        let raw = Tensor::zeros(out_shape.dims(), DType::Complex128, a_c.device())?;
        let mut deps = Vec::new();
        if a_c.requires_grad() {
            deps.push(a_c);
        }
        if b_c.requires_grad() {
            deps.push(b_c);
        }
        if is_grad_enabled() && !deps.is_empty() {
            let node = ZeroGradBackward {
                inputs: SavedSlot::new(deps),
            };
            return Ok(raw.attach_grad_fn(Arc::new(node)));
        }
        return Ok(raw);
    }

    let r = a_c.complex_abs()?;
    let theta = a_c.angle()?;
    let b_re = b_c.real()?;
    let b_im = b_c.imag()?;

    let a_zero = no_grad(|| r.eq_scalar(0.0))?;
    let b_zero = no_grad(|| b_re.eq_scalar(0.0)?.logical_and(&b_im.eq_scalar(0.0)?))?;
    let r_safe = r.masked_fill(&a_zero, 1.0)?;
    let theta_safe = theta.masked_fill(&a_zero, 0.0)?;
    let ln_r = r_safe.log()?;

    let p_re = b_re.mul(&ln_r)?.sub(&b_im.mul(&theta_safe)?)?;
    let p_im = b_re.mul(&theta_safe)?.add(&b_im.mul(&ln_r)?)?;
    let y = crate::ops::complex_fft::polar(&p_re.exp()?, &p_im)?;

    let a_zero_b_nz = no_grad(|| a_zero.logical_and(&b_zero.logical_not()?))?;
    let zero_pos = no_grad(|| a_zero_b_nz.logical_and(&b_re.gt_scalar(0.0)?))?;
    let zero_neg_real = no_grad(|| {
        a_zero_b_nz
            .logical_and(&b_re.lt_scalar(0.0)?)?
            .logical_and(&b_im.eq_scalar(0.0)?)
    })?;
    let zero_nan = no_grad(|| {
        a_zero_b_nz
            .logical_and(&zero_pos.logical_not()?)?
            .logical_and(&zero_neg_real.logical_not()?)
    })?;

    let y_re = y
        .real()?
        .masked_fill(&zero_pos, 0.0)?
        .masked_fill(&zero_neg_real, f64::INFINITY)?
        .masked_fill(&zero_nan, f64::NAN)?;
    let y_im = y
        .imag()?
        .masked_fill(&zero_pos, 0.0)?
        .masked_fill(&zero_neg_real, 0.0)?
        .masked_fill(&zero_nan, f64::NAN)?;
    crate::ops::complex_fft::complex(&y_re, &y_im)
}

/// Analytical reverse-mode backward for `logaddexp` (`sigmoid(a - b)`, `sigmoid(b - a)`) and
/// `logaddexp2` (`sigmoid((a - b) * ln(2))`, `sigmoid((b - a) * ln(2))`), supporting
/// higher-order `create_graph = true` and zero iGPU fallback.
struct LogAddExpBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
    is_base2: bool,
}

impl GradNode for LogAddExpBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, saved_a, saved_b) = self.state.get()?;
        let a_val = saved_a.check_and_get()?;
        let b_val = saved_b.check_and_get()?;

        let ga = if a_orig.requires_grad() {
            let mut diff = a_val.sub(b_val)?;
            if self.is_base2 {
                let ln2 = scalar_const_f64_like(LN_2, &diff)?;
                diff = diff.mul(&ln2)?;
            }
            let raw = grad_output.mul(&diff.sigmoid()?)?;
            Some(reduce_grad_to_shape(&raw, a_orig.shape())?)
        } else {
            None
        };

        let gb = if b_orig.requires_grad() {
            let mut diff = b_val.sub(a_val)?;
            if self.is_base2 {
                let ln2 = scalar_const_f64_like(LN_2, &diff)?;
                diff = diff.mul(&ln2)?;
            }
            let raw = grad_output.mul(&diff.sigmoid()?)?;
            Some(reduce_grad_to_shape(&raw, b_orig.shape())?)
        } else {
            None
        };

        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Analytical reverse-mode backward for `fmax` and `fmin`: routes full gradient to the non-`NaN`
/// winner when one input is `NaN`, splits `0.5 / 0.5` on ties, and yields `0` when both are `NaN`.
struct FmaxFminBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
    is_max: bool,
}

impl GradNode for FmaxFminBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, saved_a, saved_b) = self.state.get()?;
        let a = saved_a.check_and_get()?;
        let b = saved_b.check_and_get()?;

        let (a_nan, b_nan, eq) = no_grad(|| -> FireResult<(Tensor, Tensor, Tensor)> {
            Ok((a.isnan()?, b.isnan()?, a.eq_tensor(b)?))
        })?;
        let zero = Tensor::zeros_like(grad_output)?;
        let half = scalar_const_f64_like(0.5, grad_output)?;
        let half_g = grad_output.mul(&half)?;

        let ga = if a_orig.requires_grad() {
            let a_wins = no_grad(|| -> FireResult<Tensor> {
                let only_b_nan = b_nan.logical_and(&a_nan.logical_not()?)?;
                let strict = if self.is_max {
                    a.gt_tensor(b)?
                } else {
                    a.lt_tensor(b)?
                };
                strict.logical_or(&only_b_nan)
            })?;
            let tie_or_zero = Tensor::where_cond(&eq, &half_g, &zero)?;
            let raw_a = Tensor::where_cond(&a_wins, grad_output, &tie_or_zero)?;
            Some(reduce_grad_to_shape(&raw_a, a_orig.shape())?)
        } else {
            None
        };

        let gb = if b_orig.requires_grad() {
            let b_wins = no_grad(|| -> FireResult<Tensor> {
                let only_a_nan = a_nan.logical_and(&b_nan.logical_not()?)?;
                let strict = if self.is_max {
                    b.gt_tensor(a)?
                } else {
                    b.lt_tensor(a)?
                };
                strict.logical_or(&only_a_nan)
            })?;
            let tie_or_zero = Tensor::where_cond(&eq, &half_g, &zero)?;
            let raw_b = Tensor::where_cond(&b_wins, grad_output, &tie_or_zero)?;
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
    fn logaddexp_impl(&self, other: &Tensor, is_base2: bool) -> FireResult<Self> {
        let op = if is_base2 { "logaddexp2" } else { "logaddexp" };
        let (a, b, _dt) = promote_float_pair(op, self, other)?;

        let raw_out = no_grad(|| -> FireResult<Tensor> {
            let m = a.maximum(&b)?;
            let same_inf = a.eq_tensor(&b)?.logical_and(&a.isinf()?)?;
            let diff_abs = a.sub(&b)?.abs()?;
            let safe_diff_abs = diff_abs.masked_fill(&same_inf, 0.0)?;
            let neg_diff = safe_diff_abs.neg()?;
            let delta = if is_base2 {
                let log2_e = scalar_const_f64_like(LOG2_E, &m)?;
                crate::ops::special_windows::exp2(&neg_diff)?
                    .log1p()?
                    .mul(&log2_e)?
            } else {
                neg_diff.exp()?.log1p()?
            };
            let sum = m.add(&delta)?;
            Tensor::where_cond(&same_inf, &m, &sum)
        })?;

        if !is_grad_enabled() || !(a.requires_grad() || b.requires_grad()) {
            return Ok(raw_out);
        }
        let node = LogAddExpBackward {
            state: SavedSlot::new((
                a.clone(),
                b.clone(),
                SavedTensor::save(&a)?,
                SavedTensor::save(&b)?,
            )),
            is_base2,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    }

    fn fmax_fmin_impl(&self, other: &Tensor, is_max: bool) -> FireResult<Self> {
        let op = if is_max { "fmax" } else { "fmin" };
        validate_same_device(op, self, other)?;
        if self.dtype().is_complex() || other.dtype().is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "{op}(): complex dtypes are not supported ({}, {})",
                self.dtype(),
                other.dtype()
            )));
        }
        let out_dtype = DType::promote(self.dtype(), other.dtype());
        if !out_dtype.is_floating_point() {
            return if is_max {
                self.maximum(other)
            } else {
                self.minimum(other)
            };
        }

        let cast = |t: &Tensor| -> FireResult<Tensor> {
            if t.dtype() == out_dtype {
                Ok(t.clone())
            } else if t.dtype().is_floating_point() {
                t.to_dtype(out_dtype)
            } else {
                no_grad(|| t.to_dtype(out_dtype))
            }
        };
        let a = cast(self)?;
        let b = cast(other)?;

        let raw_out = no_grad(|| -> FireResult<Tensor> {
            let a_nan = a.isnan()?;
            let b_nan = b.isnan()?;
            let base = if is_max {
                a.maximum(&b)?
            } else {
                a.minimum(&b)?
            };
            let prefer_a = Tensor::where_cond(&b_nan, &a, &base)?;
            Tensor::where_cond(&a_nan, &b, &prefer_a)
        })?;

        if !is_grad_enabled() || !(a.requires_grad() || b.requires_grad()) {
            return Ok(raw_out);
        }
        let node = FmaxFminBackward {
            state: SavedSlot::new((
                a.clone(),
                b.clone(),
                SavedTensor::save(&a)?,
                SavedTensor::save(&b)?,
            )),
            is_max,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    }

    /// Estimates the covariance matrix of variables in `self` (0-D `[]` / 1-D `[N]` -> 0-D scalar;
    /// 2-D `[D, N]` -> `[D, D]`) with Bessel `correction` and optional non-negative `fweights` and
    /// `aweights`, matching `torch.cov`.
    pub fn cov(
        &self,
        correction: usize,
        fweights: Option<&Tensor>,
        aweights: Option<&Tensor>,
    ) -> FireResult<Self> {
        let is_1d = match self.rank() {
            0 | 1 => true,
            2 => false,
            r => {
                return Err(FireError::ShapeMismatch(format!(
                    "cov(): expected a 0-D, 1-D, or 2-D tensor, got {r}D shape {}",
                    self.shape()
                )));
            }
        };
        if self.dtype().is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "cov(): complex dtype {} is not supported",
                self.dtype()
            )));
        }

        let d_rows = if is_1d { 1 } else { self.dims()[0] };
        let n_obs = match self.rank() {
            0 => 1,
            1 => self.dims()[0],
            _ => self.dims()[1],
        };

        let mut work_dt = if self.dtype().is_floating_point() {
            self.dtype()
        } else {
            DType::F32
        };

        if let Some(fw) = fweights {
            validate_same_device("cov", self, fw)?;
            if !fw.dtype().is_integer() {
                return Err(FireError::DTypeMismatch(format!(
                    "cov(): fweights must have integer dtype, got {}",
                    fw.dtype()
                )));
            }
            if fw.rank() > 1 || fw.numel() != n_obs {
                return Err(FireError::ShapeMismatch(format!(
                    "cov(): fweights must be 1-D with length {n_obs}, got shape {}",
                    fw.shape()
                )));
            }
            if fw.device() != Device::Meta && fw.numel() > 0 {
                let has_neg = no_grad(|| -> FireResult<bool> {
                    let chk_dt = if fw.device() == Device::Igpu {
                        DType::F32
                    } else {
                        DType::F64
                    };
                    let cnt = fw
                        .to_dtype(chk_dt)?
                        .lt_scalar(0.0)?
                        .to_dtype(DType::F32)?
                        .sum_dims(&[], false)?
                        .item_f32()?;
                    Ok(cnt > 0.0)
                })?;
                if has_neg {
                    return Err(FireError::InvalidArgument(
                        "cov(): fweights cannot contain negative values".into(),
                    ));
                }
            }
        }

        if let Some(aw) = aweights {
            validate_same_device("cov", self, aw)?;
            if !aw.dtype().is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "cov(): aweights must have floating-point dtype, got {}",
                    aw.dtype()
                )));
            }
            if aw.rank() > 1 || aw.numel() != n_obs {
                return Err(FireError::ShapeMismatch(format!(
                    "cov(): aweights must be 1-D with length {n_obs}, got shape {}",
                    aw.shape()
                )));
            }
            if aw.device() != Device::Meta && aw.numel() > 0 {
                let has_neg = no_grad(|| -> FireResult<bool> {
                    let cnt = aw
                        .lt_scalar(0.0)?
                        .to_dtype(DType::F32)?
                        .sum_dims(&[], false)?
                        .item_f32()?;
                    Ok(cnt > 0.0)
                })?;
                if has_neg {
                    return Err(FireError::InvalidArgument(
                        "cov(): aweights cannot contain negative values".into(),
                    ));
                }
            }
            work_dt = DType::promote(work_dt, aw.dtype());
        }

        let x_cast = if self.dtype() == work_dt {
            self.clone()
        } else if self.dtype().is_floating_point() {
            self.to_dtype(work_dt)?
        } else {
            no_grad(|| self.to_dtype(work_dt))?
        };
        if d_rows == 0 || n_obs == 0 {
            let raw = if d_rows == 0 {
                Tensor::zeros(&[0, 0], work_dt, self.device())?
            } else if is_1d {
                Tensor::full_with_dtype(&[], f64::NAN, work_dt, self.device())?
            } else {
                Tensor::full_with_dtype(&[d_rows, d_rows], f64::NAN, work_dt, self.device())?
            };
            let mut deps = Vec::new();
            if x_cast.requires_grad() {
                deps.push(x_cast);
            }
            if let Some(aw) = aweights {
                if aw.requires_grad() {
                    deps.push(aw.clone());
                }
            }
            if is_grad_enabled() && !deps.is_empty() {
                let node = ZeroGradBackward {
                    inputs: SavedSlot::new(deps),
                };
                return Ok(raw.attach_grad_fn(Arc::new(node)));
            }
            return Ok(raw);
        }

        let x2 = if self.rank() == 0 {
            x_cast.reshape(&[1, 1])?
        } else if is_1d {
            x_cast.unsqueeze(0)?
        } else {
            x_cast
        };

        let cov2d = if fweights.is_none() && aweights.is_none() {
            let avg = x2.mean_dim(1, true)?;
            let xm = x2.sub(&avg)?;
            let fact_val = ((n_obs as f64) - (correction as f64)).max(0.0);
            let fact_t = scalar_const_f64_like(fact_val, &xm)?;
            xm.matmul(&xm.transpose(0, 1)?)?.div(&fact_t)?
        } else {
            let fw_1d = match fweights {
                Some(fw) => Some(no_grad(|| fw.reshape(&[n_obs])?.to_dtype(work_dt))?),
                None => None,
            };
            let aw_1d = match aweights {
                Some(aw) => {
                    let aw_cast = if aw.dtype() == work_dt {
                        aw.clone()
                    } else {
                        aw.to_dtype(work_dt)?
                    };
                    Some(aw_cast.reshape(&[n_obs])?)
                }
                None => None,
            };
            let w = match (&fw_1d, &aw_1d) {
                (Some(f), Some(a)) => f.mul(a)?,
                (Some(f), None) => f.clone(),
                (None, Some(a)) => a.clone(),
                (None, None) => {
                    return Err(FireError::InvalidArgument(
                        "cov(): missing weight tensor".into(),
                    ));
                }
            };
            let w_row = w.unsqueeze(0)?;
            let w_sum = w.sum_dims(&[], false)?;
            let avg = x2.mul(&w_row)?.sum_dim(1, true)?.div(&w_sum)?;
            let xm = x2.sub(&avg)?;

            let fact_raw = if correction == 0 {
                w_sum
            } else if let Some(ref a) = aw_1d {
                let corr_t = scalar_const_f64_like(correction as f64, &w_sum)?;
                let wa_sum = w.mul(a)?.sum_dims(&[], false)?;
                w_sum.sub(&corr_t.mul(&wa_sum)?.div(&w_sum)?)?
            } else {
                let corr_t = scalar_const_f64_like(correction as f64, &w_sum)?;
                w_sum.sub(&corr_t)?
            };
            let zero_s = scalar_const_f64_like(0.0, &fact_raw)?;
            let fact = fact_raw.maximum(&zero_s)?;
            xm.mul(&w_row)?.matmul(&xm.transpose(0, 1)?)?.div(&fact)?
        };

        if is_1d {
            cov2d.reshape(&[])
        } else {
            Ok(cov2d)
        }
    }

    /// Estimates the Pearson product-moment correlation coefficient matrix (`torch.corrcoef`).
    ///
    /// Built differentiably on [`Self::cov`] with zero OpenCL iGPU fallback: 1-D input returns a
    /// 0-D scalar (`1.0`, or `NaN` when variance is zero), and 2-D `[D, N]` returns `[D, D]`
    /// clamped to `[-1.0, 1.0]`.
    pub fn corrcoef(&self) -> FireResult<Self> {
        let c = self.cov(1, None, None)?;
        if c.rank() == 0 {
            return c.div(&c);
        }
        if c.dims()[0] == 0 {
            return Ok(c);
        }
        let d = c.diag(0)?;
        let stddev = d.sqrt()?;
        let normed = c.div(&stddev.unsqueeze(1)?)?.div(&stddev.unsqueeze(0)?)?;
        normed.clamp(Some(-1.0), Some(1.0))
    }

    /// Computes `(variance, mean)` over `dims` (`None` or empty reduces all axes) with Bessel
    /// `correction`, matching `torch.var_mean`.
    pub fn var_mean(
        &self,
        dims: Option<&[isize]>,
        correction: usize,
        keepdim: bool,
    ) -> FireResult<(Self, Self)> {
        validate_float_dtype("var_mean", self)?;
        let ds = dims.unwrap_or(&[]);
        let var = self.var_ext(ds, correction, keepdim)?;
        let mean = self.mean_dims(ds, keepdim)?;
        Ok((var, mean))
    }

    /// Computes `(std, mean)` over `dims` (`None` or empty reduces all axes) with Bessel
    /// `correction` and finite zero-variance gradient handling, matching `torch.std_mean`.
    pub fn std_mean(
        &self,
        dims: Option<&[isize]>,
        correction: usize,
        keepdim: bool,
    ) -> FireResult<(Self, Self)> {
        validate_float_dtype("std_mean", self)?;
        let (var, mean) = self.var_mean(dims, correction, keepdim)?;
        // Guard `var == 0` so `d(sqrt(var))/d(var)` never multiplies `+Inf * 0 = NaN` on
        // constant slices (matching PyTorch 2.14.1 `std_mean` backward).
        let is_zero = no_grad(|| var.eq_scalar(0.0))?;
        let one = scalar_const_f64_like(1.0, &var)?;
        let zeros = Tensor::zeros_like(&var)?;
        let safe_var = Tensor::where_cond(&is_zero, &one, &var)?;
        let std = Tensor::where_cond(&is_zero, &zeros, &safe_var.sqrt()?)?;
        Ok((std, mean))
    }

    /// Elementwise base-2 logarithm `log2(self) = ln(self) / ln(2)`, matching `torch.log2`.
    pub fn log2(&self) -> FireResult<Self> {
        validate_float_dtype("log2", self)?;
        let ln2 = scalar_const_f64_like(LN_2, self)?;
        self.log()?.div(&ln2)
    }

    /// Elementwise base-10 logarithm `log10(self) = ln(self) / ln(10)`, matching `torch.log10`.
    pub fn log10(&self) -> FireResult<Self> {
        validate_float_dtype("log10", self)?;
        let ln10 = scalar_const_f64_like(LN_10, self)?;
        self.log()?.div(&ln10)
    }

    /// Numerically stable elementwise `ln(exp(self) + exp(other))` with exact `±Inf` handling
    /// and analytical `sigmoid(a - b)` / `sigmoid(b - a)` autograd, matching `torch.logaddexp`.
    pub fn logaddexp(&self, other: &Tensor) -> FireResult<Self> {
        self.logaddexp_impl(other, false)
    }

    /// Numerically stable elementwise `log2(2^self + 2^other)` with exact `±Inf` handling and
    /// analytical autograd, matching `torch.logaddexp2`.
    pub fn logaddexp2(&self, other: &Tensor) -> FireResult<Self> {
        self.logaddexp_impl(other, true)
    }

    /// Elementwise conversion from degrees to radians `self * (pi / 180)`, matching `torch.deg2rad`.
    pub fn deg2rad(&self) -> FireResult<Self> {
        validate_float_dtype("deg2rad", self)?;
        let factor = scalar_const_f64_like(PI / 180.0, self)?;
        self.mul(&factor)
    }

    /// Elementwise conversion from radians to degrees `self * (180 / pi)`, matching `torch.rad2deg`.
    pub fn rad2deg(&self) -> FireResult<Self> {
        validate_float_dtype("rad2deg", self)?;
        let factor = scalar_const_f64_like(180.0 / PI, self)?;
        self.mul(&factor)
    }

    /// Elementwise fractional part `self - trunc(self)` with identity autograd derivative
    /// (`grad_in = grad_out`), matching `torch.frac`.
    pub fn frac(&self) -> FireResult<Self> {
        validate_float_dtype("frac", self)?;
        let truncated = no_grad(|| self.trunc())?;
        self.sub(&truncated)
    }

    /// Elementwise broadcasted maximum ignoring `NaN`s when the other operand is non-`NaN`,
    /// with exact tie-splitting and non-`NaN` autograd, matching `torch.fmax`.
    pub fn fmax(&self, other: &Tensor) -> FireResult<Self> {
        self.fmax_fmin_impl(other, true)
    }

    /// Elementwise broadcasted minimum ignoring `NaN`s when the other operand is non-`NaN`,
    /// with exact tie-splitting and non-`NaN` autograd, matching `torch.fmin`.
    pub fn fmin(&self, other: &Tensor) -> FireResult<Self> {
        self.fmax_fmin_impl(other, false)
    }

    /// Elementwise broadcasted `self ** exponent` promoted to `DType::F64` (or `DType::Complex128`
    /// when either operand is complex), matching `torch.float_power`.
    pub fn float_power(&self, exponent: &Tensor) -> FireResult<Self> {
        validate_same_device("float_power", self, exponent)?;
        if self.dtype().is_complex() || exponent.dtype().is_complex() {
            return complex_float_power(self, exponent);
        }
        let a = if self.dtype() == DType::F64 {
            self.clone()
        } else {
            self.to_dtype(DType::F64)?
        };
        let b = if exponent.dtype() == DType::F64 {
            exponent.clone()
        } else {
            exponent.to_dtype(DType::F64)?
        };
        a.pow_tensor(&b)
    }

    /// Elementwise `self ** exponent` promoted to `DType::F64` (or `DType::Complex128` for complex
    /// inputs), matching `torch.float_power`.
    pub fn float_power_scalar(&self, exponent: f64) -> FireResult<Self> {
        if self.dtype().is_complex() {
            let exp_t = Tensor::full_with_dtype(&[], exponent, DType::F64, self.device())?;
            return self.float_power(&exp_t);
        }
        let a = if self.dtype() == DType::F64 {
            self.clone()
        } else {
            self.to_dtype(DType::F64)?
        };
        a.pow_scalar(exponent)
    }
}

/// Free-function wrapper for [`Tensor::cov`].
pub fn cov(
    x: &Tensor,
    correction: usize,
    fweights: Option<&Tensor>,
    aweights: Option<&Tensor>,
) -> FireResult<Tensor> {
    x.cov(correction, fweights, aweights)
}

/// Free-function wrapper for [`Tensor::corrcoef`].
pub fn corrcoef(x: &Tensor) -> FireResult<Tensor> {
    x.corrcoef()
}

/// Free-function wrapper for [`Tensor::std_mean`].
pub fn std_mean(
    x: &Tensor,
    dims: Option<&[isize]>,
    correction: usize,
    keepdim: bool,
) -> FireResult<(Tensor, Tensor)> {
    x.std_mean(dims, correction, keepdim)
}

/// Free-function wrapper for [`Tensor::var_mean`].
pub fn var_mean(
    x: &Tensor,
    dims: Option<&[isize]>,
    correction: usize,
    keepdim: bool,
) -> FireResult<(Tensor, Tensor)> {
    x.var_mean(dims, correction, keepdim)
}

/// Free-function wrapper for [`Tensor::log2`].
pub fn log2(x: &Tensor) -> FireResult<Tensor> {
    x.log2()
}

/// Free-function wrapper for [`Tensor::log10`].
pub fn log10(x: &Tensor) -> FireResult<Tensor> {
    x.log10()
}

/// Free-function wrapper for [`Tensor::logaddexp`].
pub fn logaddexp(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    a.logaddexp(b)
}

/// Free-function wrapper for [`Tensor::logaddexp2`].
pub fn logaddexp2(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    a.logaddexp2(b)
}

/// Free-function wrapper for [`Tensor::deg2rad`].
pub fn deg2rad(x: &Tensor) -> FireResult<Tensor> {
    x.deg2rad()
}

/// Free-function wrapper for [`Tensor::rad2deg`].
pub fn rad2deg(x: &Tensor) -> FireResult<Tensor> {
    x.rad2deg()
}

/// Free-function wrapper for [`Tensor::frac`].
pub fn frac(x: &Tensor) -> FireResult<Tensor> {
    x.frac()
}

/// Free-function wrapper for [`Tensor::fmax`].
pub fn fmax(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    a.fmax(b)
}

/// Free-function wrapper for [`Tensor::fmin`].
pub fn fmin(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    a.fmin(b)
}

/// Free-function wrapper for [`Tensor::float_power`].
pub fn float_power(base: &Tensor, exponent: &Tensor) -> FireResult<Tensor> {
    base.float_power(exponent)
}

/// Free-function wrapper for [`Tensor::float_power_scalar`].
pub fn float_power_scalar(base: &Tensor, exponent: f64) -> FireResult<Tensor> {
    base.float_power_scalar(exponent)
}
