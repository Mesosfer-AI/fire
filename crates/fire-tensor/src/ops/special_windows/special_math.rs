//! Differentiable unary and binary special mathematical functions (`fire.special`).

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, LN_2, PI};
use std::sync::Arc;

use fire_backend::dispatch_comp_special::{
    run_special_binary, run_special_logit, run_special_multigammaln, run_special_polygamma,
    run_special_unary, SpecialBinaryOp, SpecialUnaryOp,
};
use fire_types::{FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor};
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

/// `1 / sqrt(2 * pi)` used in normal PDF / `ndtr` / `log_ndtr` derivatives.
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
/// `sqrt(2 / pi)` used in negative-tail `log_ndtr` derivative.
pub(super) const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
/// Exact `log_ndtr(-1.0)` used to mask the inactive positive-tail branch safely.
const LOG_NDTR_NEG_ONE: f64 = -1.841_021_645_009_263_4;
/// Leading Taylor coefficient `-pi^2 / 3` of `d/dx sinc(x)` at `x = 0`.
const SINC_DERIV_C1: f64 = -(PI * PI) / 3.0;
/// Cubic Taylor coefficient `pi^4 / 30` of `d/dx sinc(x)` near `x = 0`.
const SINC_DERIV_C3: f64 = (PI * PI * PI * PI) / 30.0;

#[inline]
fn require_saved<'a>(opt: &'a Option<SavedTensor>, op: &str) -> FireResult<&'a Tensor> {
    opt.as_ref()
        .ok_or_else(|| FireError::BackendError(format!("{op}: missing saved output tensor")))?
        .check_and_get()
}

struct SpecialUnaryBackward {
    op: SpecialUnaryOp,
    state: SavedSlot<(Tensor, SavedTensor, Option<SavedTensor>)>,
}

impl GradNode for SpecialUnaryBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x, saved_y) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let x = saved_x.check_and_get()?;
        let grad_mode = is_grad_enabled();

        let gx = match self.op {
            SpecialUnaryOp::Entr => {
                // d/dx (-x * ln(x)) = -ln(x) - 1 (+inf at x == 0, NaN for x < 0, -inf at +inf).
                let one = scalar_const_f64_like(1.0, x)?;
                let deriv = x.log()?.neg()?.sub(&one)?;
                grad_output.mul(&deriv)?
            }
            SpecialUnaryOp::Expit => {
                let y_saved = require_saved(&saved_y, "expit")?;
                let y = if grad_mode {
                    expit(x)?
                } else {
                    y_saved.clone()
                };
                let one = scalar_const_f64_like(1.0, &y)?;
                grad_output.mul(&y)?.mul(&one.sub(&y)?)?
            }
            SpecialUnaryOp::Exp2 => {
                let y_saved = require_saved(&saved_y, "exp2")?;
                let y = if grad_mode { exp2(x)? } else { y_saved.clone() };
                let ln2 = scalar_const_f64_like(LN_2, &y)?;
                grad_output.mul(&y)?.mul(&ln2)?
            }
            SpecialUnaryOp::Erfcx => {
                let y_saved = require_saved(&saved_y, "erfcx")?;
                let y = if grad_mode {
                    erfcx(x)?
                } else {
                    y_saved.clone()
                };
                let two = scalar_const_f64_like(2.0, x)?;
                let c = scalar_const_f64_like(FRAC_2_SQRT_PI, x)?;
                let deriv = two.mul(x)?.mul(&y)?.sub(&c)?;
                grad_output.mul(&deriv)?
            }
            SpecialUnaryOp::Ndtr => {
                let neg_half = scalar_const_f64_like(-0.5, x)?;
                let inv_sqrt_2pi = scalar_const_f64_like(INV_SQRT_2PI, x)?;
                let deriv = x.square()?.mul(&neg_half)?.exp()?.mul(&inv_sqrt_2pi)?;
                grad_output.mul(&deriv)?
            }
            SpecialUnaryOp::LogNdtr => {
                let y_saved = require_saved(&saved_y, "log_ndtr")?;
                let is_neg = x.lt_scalar(-1.0)?;
                let neg_one = scalar_const_f64_like(-1.0, x)?;
                // Mask inactive regions before evaluating either branch so extreme tails cannot
                // overflow `erfcx` or produce NaN in `create_graph` backward passes.
                let x_neg = Tensor::where_cond(&is_neg, x, &neg_one)?;
                let x_pos = Tensor::where_cond(&is_neg, &neg_one, x)?;

                let neg_inv_sqrt2 = scalar_const_f64_like(-FRAC_1_SQRT_2, x)?;
                let sqrt_2_over_pi = scalar_const_f64_like(SQRT_2_OVER_PI, x)?;
                let neg_deriv = sqrt_2_over_pi.div(&erfcx(&x_neg.mul(&neg_inv_sqrt2)?)?)?;

                let y_pos = if grad_mode {
                    log_ndtr(&x_pos)?
                } else {
                    let y_neg1 = scalar_const_f64_like(LOG_NDTR_NEG_ONE, x)?;
                    Tensor::where_cond(&is_neg, &y_neg1, y_saved)?
                };
                let neg_half = scalar_const_f64_like(-0.5, x)?;
                let inv_sqrt_2pi = scalar_const_f64_like(INV_SQRT_2PI, x)?;
                let pos_deriv = x_pos
                    .square()?
                    .mul(&neg_half)?
                    .sub(&y_pos)?
                    .exp()?
                    .mul(&inv_sqrt_2pi)?;

                let deriv = Tensor::where_cond(&is_neg, &neg_deriv, &pos_deriv)?;
                grad_output.mul(&deriv)?
            }
            SpecialUnaryOp::Sinc => {
                let is_small = x.abs()?.lt_scalar(1.0e-4)?;
                let zero = scalar_const_f64_like(0.0, x)?;
                let one = scalar_const_f64_like(1.0, x)?;
                let x_small = Tensor::where_cond(&is_small, x, &zero)?;
                let x_large = Tensor::where_cond(&is_small, &one, x)?;

                let c1 = scalar_const_f64_like(SINC_DERIV_C1, x)?;
                let c3 = scalar_const_f64_like(SINC_DERIV_C3, x)?;
                let small_deriv = x_small.mul(&c1.add(&c3.mul(&x_small.square()?)?)?)?;

                let pi_t = scalar_const_f64_like(PI, x)?;
                let px = x_large.mul(&pi_t)?;
                let large_deriv = px
                    .mul(&px.cos()?)?
                    .sub(&px.sin()?)?
                    .div(&pi_t.mul(&x_large.square()?)?)?;

                let deriv = Tensor::where_cond(&is_small, &small_deriv, &large_deriv)?;
                grad_output.mul(&deriv)?
            }
            SpecialUnaryOp::I0 => grad_output.mul(&i1(x)?)?,
            SpecialUnaryOp::I0e => {
                let y_saved = require_saved(&saved_y, "i0e")?;
                let y = if grad_mode { i0e(x)? } else { y_saved.clone() };
                let deriv = i1e(x)?.sub(&x.sign()?.mul(&y)?)?;
                grad_output.mul(&deriv)?
            }
            SpecialUnaryOp::I1 => {
                let y_saved = require_saved(&saved_y, "i1")?;
                let is_small = x.abs()?.lt_scalar(1.0e-6)?;
                let zero = scalar_const_f64_like(0.0, x)?;
                let one = scalar_const_f64_like(1.0, x)?;
                let half = scalar_const_f64_like(0.5, x)?;
                let c2 = scalar_const_f64_like(0.1875, x)?;
                let x_small = Tensor::where_cond(&is_small, x, &zero)?;
                let x_large = Tensor::where_cond(&is_small, &one, x)?;

                // Near x = 0: I_1'(x) = 1/2 + (3/16) * x^2 + O(x^4) (exact 0.5 at x == 0).
                let small_deriv = half.add(&c2.mul(&x_small.square()?)?)?;
                let i1_large = if grad_mode {
                    i1(&x_large)?
                } else {
                    y_saved.clone()
                };
                let large_deriv = i0(&x_large)?.sub(&i1_large.div(&x_large)?)?;
                let deriv = Tensor::where_cond(&is_small, &small_deriv, &large_deriv)?;
                grad_output.mul(&deriv)?
            }
            SpecialUnaryOp::I1e => {
                let y_saved = require_saved(&saved_y, "i1e")?;
                let is_small = x.abs()?.lt_scalar(1.0e-6)?;
                let zero = scalar_const_f64_like(0.0, x)?;
                let one = scalar_const_f64_like(1.0, x)?;
                let half = scalar_const_f64_like(0.5, x)?;
                let x_small = Tensor::where_cond(&is_small, x, &zero)?;
                let x_large = Tensor::where_cond(&is_small, &one, x)?;

                // Near x = 0: i1e'(x) = 1/2 - |x| + O(x^2) (exact 0.5 at x == 0).
                let small_deriv = half.sub(&x_small.abs()?)?;
                let i1e_large = if grad_mode {
                    i1e(&x_large)?
                } else {
                    y_saved.clone()
                };
                let large_deriv = i0e(&x_large)?
                    .sub(&i1e_large.div(&x_large)?)?
                    .sub(&x_large.sign()?.mul(&i1e_large)?)?;
                let deriv = Tensor::where_cond(&is_small, &small_deriv, &large_deriv)?;
                grad_output.mul(&deriv)?
            }
            SpecialUnaryOp::BesselJ0 => grad_output.mul(&bessel_j1(x)?.neg()?)?,
            SpecialUnaryOp::BesselJ1 => {
                let y_saved = require_saved(&saved_y, "bessel_j1")?;
                let is_small = x.abs()?.lt_scalar(1.0e-6)?;
                let zero = scalar_const_f64_like(0.0, x)?;
                let one = scalar_const_f64_like(1.0, x)?;
                let half = scalar_const_f64_like(0.5, x)?;
                let c2 = scalar_const_f64_like(-0.1875, x)?;
                let x_small = Tensor::where_cond(&is_small, x, &zero)?;
                let x_large = Tensor::where_cond(&is_small, &one, x)?;

                // Near x = 0: J_1'(x) = 1/2 - (3/16) * x^2 + O(x^4) (exact 0.5 at x == 0).
                let small_deriv = half.add(&c2.mul(&x_small.square()?)?)?;
                let j1_large = if grad_mode {
                    bessel_j1(&x_large)?
                } else {
                    y_saved.clone()
                };
                let large_deriv = bessel_j0(&x_large)?.sub(&j1_large.div(&x_large)?)?;
                let deriv = Tensor::where_cond(&is_small, &small_deriv, &large_deriv)?;
                grad_output.mul(&deriv)?
            }
            SpecialUnaryOp::BesselY0 => grad_output.mul(&bessel_y1(x)?.neg()?)?,
            SpecialUnaryOp::BesselY1 => {
                let y_saved = require_saved(&saved_y, "bessel_y1")?;
                let is_zero = x.eq_scalar(0.0)?;
                let zero = scalar_const_f64_like(0.0, x)?;
                let one = scalar_const_f64_like(1.0, x)?;
                let pos_inf = scalar_const_f64_like(f64::INFINITY, x)?;
                let x_safe = Tensor::where_cond(&is_zero, &one, x)?;
                let y1_safe = if grad_mode {
                    bessel_y1(&x_safe)?
                } else {
                    Tensor::where_cond(&is_zero, &zero, y_saved)?
                };
                let raw = bessel_y0(&x_safe)?.sub(&y1_safe.div(&x_safe)?)?;
                let deriv = Tensor::where_cond(&is_zero, &pos_inf, &raw)?;
                grad_output.mul(&deriv)?
            }
        };
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct LogitBackward {
    eps: Option<f64>,
    state: SavedSlot<(Tensor, SavedTensor)>,
}

impl GradNode for LogitBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let x = saved_x.check_and_get()?;
        let one = scalar_const_f64_like(1.0, x)?;
        let gx = match self.eps {
            Some(e) => {
                let lo = e;
                let hi = 1.0 - e;
                let oob = x.lt_scalar(lo)?.logical_or(&x.gt_scalar(hi)?)?;
                let half = scalar_const_f64_like(0.5, x)?;
                let safe_x = Tensor::where_cond(&oob, &half, x)?;
                let denom = safe_x.mul(&one.sub(&safe_x)?)?;
                let inside = grad_output.div(&denom)?;
                let zero = Tensor::zeros_like(grad_output)?;
                Tensor::where_cond(&oob, &zero, &inside)?
            }
            None => {
                let oob = x.lt_scalar(0.0)?.logical_or(&x.gt_scalar(1.0)?)?;
                let denom = x.mul(&one.sub(x)?)?;
                let inside = grad_output.div(&denom)?;
                let nan_t = scalar_const_f64_like(f64::NAN, x)?;
                Tensor::where_cond(&oob, &nan_t, &inside)?
            }
        };
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct PolygammaBackward {
    n: usize,
    state: SavedSlot<(Tensor, SavedTensor)>,
}

impl GradNode for PolygammaBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let x = saved_x.check_and_get()?;
        let next_n = self.n.checked_add(1).ok_or_else(|| {
            FireError::InvalidArgument("polygamma backward: order n overflow".into())
        })?;
        let deriv = polygamma(next_n, x)?;
        Ok(vec![Some(grad_output.mul(&deriv)?)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct MultigammalnBackward {
    p: usize,
    state: SavedSlot<(Tensor, SavedTensor)>,
}

impl GradNode for MultigammalnBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let x = saved_x.check_and_get()?;
        let mut sum = polygamma(0, x)?;
        for j in 1..self.p {
            let shift = scalar_const_f64_like(0.5 * (j as f64), x)?;
            let term = polygamma(0, &x.sub(&shift)?)?;
            sum = sum.add(&term)?;
        }
        Ok(vec![Some(grad_output.mul(&sum)?)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct XlogyBackward {
    is_log1p: bool,
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for XlogyBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, y, _, _)| vec![x.clone(), y.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, y_orig, saved_x, saved_y) = self.state.get()?;
        let need_x = x_orig.requires_grad();
        let need_y = y_orig.requires_grad();
        if !need_x && !need_y {
            return Ok(vec![None, None]);
        }
        let x = saved_x.check_and_get()?;
        let y = saved_y.check_and_get()?;

        let gx = if need_x {
            // Exact PyTorch 2.14.1 contract:
            // - xlogy:   where(x == 0 && y <= 0, 0.0, xlogy(grad_output, y))
            // - xlog1py: where(x == 0 && y <= -1, 0.0, xlog1py(grad_output, y))
            // Using `xlogy`/`xlog1py` on `grad_output` avoids `0 * (-inf/NaN/+inf) = NaN` when
            // `grad_output == 0`, while masking `safe_y` under `zero_mask` keeps higher-order
            // `create_graph` backward finite at `(x == 0, y <= 0 / -1)`.
            let zero = scalar_const_f64_like(0.0, grad_output)?;
            let (zero_mask, raw_dx) = if self.is_log1p {
                let mask = x.eq_scalar(0.0)?.logical_and(&y.le_scalar(-1.0)?)?;
                let safe_y = Tensor::where_cond(&mask, &zero, y)?;
                let raw = xlog1py(grad_output, &safe_y)?;
                (mask, raw)
            } else {
                let one = scalar_const_f64_like(1.0, grad_output)?;
                let mask = x.eq_scalar(0.0)?.logical_and(&y.le_scalar(0.0)?)?;
                let safe_y = Tensor::where_cond(&mask, &one, y)?;
                let raw = xlogy(grad_output, &safe_y)?;
                (mask, raw)
            };
            let masked = Tensor::where_cond(&zero_mask, &zero, &raw_dx)?;
            Some(reduce_grad_to_shape(&masked, x_orig.shape())?)
        } else {
            None
        };

        let gy = if need_y {
            let denom = if self.is_log1p {
                let one = scalar_const_f64_like(1.0, grad_output)?;
                one.add(y)?
            } else {
                y.clone()
            };
            let raw_dy = x.div(&denom)?.mul(grad_output)?;
            Some(reduce_grad_to_shape(&raw_dy, y_orig.shape())?)
        } else {
            None
        };

        Ok(vec![gx, gy])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct GammaincBackward {
    upper: bool,
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for GammaincBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_a, saved_x) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let a = saved_a.check_and_get()?;
        let x = saved_x.check_and_get()?;

        let one = scalar_const_f64_like(1.0, grad_output)?;
        let zero = scalar_const_f64_like(0.0, grad_output)?;
        // At x == 0 with a > 1, exp((a - 1) * log(0) - 0 - lgamma(a)) = 0.0 cleanly (and avoids
        // log(0) NaN in higher-order `create_graph` passes).
        let is_zero_gt1 = x.eq_scalar(0.0)?.logical_and(&a.gt_scalar(1.0)?)?;
        let safe_x = Tensor::where_cond(&is_zero_gt1, &one, x)?;
        let log_deriv = a
            .sub(&one)?
            .mul(&safe_x.log()?)?
            .sub(&safe_x)?
            .sub(&multigammaln(a, 1)?)?;
        let raw_deriv = log_deriv.exp()?;
        let deriv = Tensor::where_cond(&is_zero_gt1, &zero, &raw_deriv)?;
        let signed_deriv = if self.upper { deriv.neg()? } else { deriv };
        let raw_gx = grad_output.mul(&signed_deriv)?;
        let gx = reduce_grad_to_shape(&raw_gx, x_orig.shape())?;
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ZetaBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for ZetaBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(q, _, _)| vec![q.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (q_orig, saved_x, saved_q) = self.state.get()?;
        if !q_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let x = saved_x.check_and_get()?;
        let q = saved_q.check_and_get()?;
        let one = scalar_const_f64_like(1.0, x)?;
        let raw_dq = grad_output.mul(&x.neg()?)?.mul(&zeta(&x.add(&one)?, q)?)?;
        let dq = reduce_grad_to_shape(&raw_dq, q_orig.shape())?;
        Ok(vec![Some(dq)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

fn apply_special_unary(x: &Tensor, op: SpecialUnaryOp) -> FireResult<Tensor> {
    validate_float_dtype("special_unary", x)?;
    let out_buf = x.with_view(|vx| run_special_unary(op, vx))?;
    let raw_out = Tensor::from_storage_buffer(out_buf, x.shape().clone(), x.dtype());
    if !is_grad_enabled() || !x.requires_grad() {
        return Ok(raw_out);
    }
    let save_out = matches!(
        op,
        SpecialUnaryOp::Expit
            | SpecialUnaryOp::Exp2
            | SpecialUnaryOp::Erfcx
            | SpecialUnaryOp::LogNdtr
            | SpecialUnaryOp::I0e
            | SpecialUnaryOp::I1
            | SpecialUnaryOp::I1e
            | SpecialUnaryOp::BesselJ1
            | SpecialUnaryOp::BesselY1
    );
    let saved_y = if save_out {
        Some(SavedTensor::save(&raw_out)?)
    } else {
        None
    };
    let node = SpecialUnaryBackward {
        op,
        state: SavedSlot::new((x.clone(), SavedTensor::save(x)?, saved_y)),
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
}

fn apply_xlogy(x: &Tensor, y: &Tensor, is_log1p: bool) -> FireResult<Tensor> {
    let op_name = if is_log1p { "xlog1py" } else { "xlogy" };
    validate_same_device(op_name, x, y)?;
    validate_same_dtype(op_name, x, y)?;
    validate_float_dtype(op_name, x)?;
    let op = if is_log1p {
        SpecialBinaryOp::Xlog1py
    } else {
        SpecialBinaryOp::Xlogy
    };
    let (out_shape, out_buf) =
        Tensor::with_two_views(x, y, |vx, vy| run_special_binary(op, vx, vy))?;
    let grad_fn: Option<Arc<dyn GradNode>> =
        if is_grad_enabled() && (x.requires_grad() || y.requires_grad()) {
            Some(Arc::new(XlogyBackward {
                is_log1p,
                state: SavedSlot::new((
                    x.clone(),
                    y.clone(),
                    SavedTensor::save(x)?,
                    SavedTensor::save(y)?,
                )),
            }))
        } else {
            None
        };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        out_shape,
        x.dtype(),
        grad_fn,
    ))
}

fn apply_gammainc(a: &Tensor, x: &Tensor, upper: bool) -> FireResult<Tensor> {
    let op_name = if upper { "gammaincc" } else { "gammainc" };
    validate_same_device(op_name, a, x)?;
    validate_same_dtype(op_name, a, x)?;
    validate_float_dtype(op_name, a)?;
    let _ = Shape::broadcast(a.shape(), x.shape())?;

    if is_grad_enabled() && a.requires_grad() {
        let aten_name = if upper { "igammac" } else { "igamma" };
        return Err(FireError::InvalidArgument(format!(
            "the derivative for '{aten_name}: input' is not implemented"
        )));
    }

    let op = if upper {
        SpecialBinaryOp::Gammaincc
    } else {
        SpecialBinaryOp::Gammainc
    };
    let (out_shape, out_buf) =
        Tensor::with_two_views(a, x, |va, vx| run_special_binary(op, va, vx))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(GammaincBackward {
            upper,
            state: SavedSlot::new((x.clone(), SavedTensor::save(a)?, SavedTensor::save(x)?)),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        out_shape,
        a.dtype(),
        grad_fn,
    ))
}

/// Elementwise entropy `entr(x)` (`x > 0 => -x * ln(x)`, `x == 0 => 0`, `x < 0 => -inf`),
/// matching `torch.special.entr`.
pub fn entr(x: &Tensor) -> FireResult<Tensor> {
    apply_special_unary(x, SpecialUnaryOp::Entr)
}

/// Elementwise logit `ln(p / (1 - p))` with optional clamping `p = clamp(x, eps, 1 - eps)`,
/// matching `torch.special.logit`. Validates `eps` in `[0.0, 0.5]`.
pub fn logit(x: &Tensor, eps: Option<f64>) -> FireResult<Tensor> {
    validate_float_dtype("logit", x)?;
    let out_buf = x.with_view(|vx| run_special_logit(vx, eps))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(LogitBackward {
            eps,
            state: SavedSlot::new((x.clone(), SavedTensor::save(x)?)),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        x.shape().clone(),
        x.dtype(),
        grad_fn,
    ))
}

/// Elementwise logistic sigmoid `expit(x) = 1 / (1 + exp(-x))`, matching `torch.special.expit`.
pub fn expit(x: &Tensor) -> FireResult<Tensor> {
    apply_special_unary(x, SpecialUnaryOp::Expit)
}

/// Elementwise base-2 exponential `2^x`, matching `torch.special.exp2`.
pub fn exp2(x: &Tensor) -> FireResult<Tensor> {
    apply_special_unary(x, SpecialUnaryOp::Exp2)
}

/// Scaled complementary error function `erfcx(x) = exp(x^2) * erfc(x)`, matching `torch.special.erfcx`.
pub fn erfcx(x: &Tensor) -> FireResult<Tensor> {
    apply_special_unary(x, SpecialUnaryOp::Erfcx)
}

/// Standard normal cumulative distribution function `ndtr(x) = 0.5 * erfc(-x / sqrt(2))`,
/// matching `torch.special.ndtr`.
pub fn ndtr(x: &Tensor) -> FireResult<Tensor> {
    apply_special_unary(x, SpecialUnaryOp::Ndtr)
}

/// Log standard normal CDF `ln(ndtr(x))` with stable negative-tail backward,
/// matching `torch.special.log_ndtr`.
pub fn log_ndtr(x: &Tensor) -> FireResult<Tensor> {
    apply_special_unary(x, SpecialUnaryOp::LogNdtr)
}

/// Normalized sinc function `sin(pi * x) / (pi * x)` with smooth Taylor derivative near `0`,
/// matching `torch.special.sinc`.
pub fn sinc(x: &Tensor) -> FireResult<Tensor> {
    apply_special_unary(x, SpecialUnaryOp::Sinc)
}

/// Multivariate log-gamma function `multigammaln(x, p)` for `p >= 1`,
/// matching `torch.special.multigammaln`.
pub fn multigammaln(x: &Tensor, p: usize) -> FireResult<Tensor> {
    validate_float_dtype("multigammaln", x)?;
    let out_buf = x.with_view(|vx| run_special_multigammaln(vx, p))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(MultigammalnBackward {
            p,
            state: SavedSlot::new((x.clone(), SavedTensor::save(x)?)),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        x.shape().clone(),
        x.dtype(),
        grad_fn,
    ))
}

/// Polygamma function `psi^(n)(x)` of integer order `n >= 0`, matching `torch.special.polygamma`.
pub fn polygamma(n: usize, x: &Tensor) -> FireResult<Tensor> {
    validate_float_dtype("polygamma", x)?;
    let out_buf = x.with_view(|vx| run_special_polygamma(n, vx))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(PolygammaBackward {
            n,
            state: SavedSlot::new((x.clone(), SavedTensor::save(x)?)),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        x.shape().clone(),
        x.dtype(),
        grad_fn,
    ))
}

/// Modified Bessel function of the first kind, order 0 (`I_0(x)`), matching `torch.special.i0`.
pub fn i0(x: &Tensor) -> FireResult<Tensor> {
    apply_special_unary(x, SpecialUnaryOp::I0)
}

/// Exponentially scaled modified Bessel function `exp(-|x|) * I_0(x)`, matching `torch.special.i0e`.
pub fn i0e(x: &Tensor) -> FireResult<Tensor> {
    apply_special_unary(x, SpecialUnaryOp::I0e)
}

/// Modified Bessel function of the first kind, order 1 (`I_1(x)`), matching `torch.special.i1`.
pub fn i1(x: &Tensor) -> FireResult<Tensor> {
    apply_special_unary(x, SpecialUnaryOp::I1)
}

/// Exponentially scaled modified Bessel function `exp(-|x|) * I_1(x)`, matching `torch.special.i1e`.
pub fn i1e(x: &Tensor) -> FireResult<Tensor> {
    apply_special_unary(x, SpecialUnaryOp::I1e)
}

/// Bessel function of the first kind, order 0 (`J_0(x)`), matching `torch.special.bessel_j0`.
pub fn bessel_j0(x: &Tensor) -> FireResult<Tensor> {
    apply_special_unary(x, SpecialUnaryOp::BesselJ0)
}

/// Bessel function of the first kind, order 1 (`J_1(x)`), matching `torch.special.bessel_j1`.
pub fn bessel_j1(x: &Tensor) -> FireResult<Tensor> {
    apply_special_unary(x, SpecialUnaryOp::BesselJ1)
}

/// Bessel function of the second kind, order 0 (`Y_0(x)`), matching `torch.special.bessel_y0`.
pub fn bessel_y0(x: &Tensor) -> FireResult<Tensor> {
    apply_special_unary(x, SpecialUnaryOp::BesselY0)
}

/// Bessel function of the second kind, order 1 (`Y_1(x)`), matching `torch.special.bessel_y1`.
pub fn bessel_y1(x: &Tensor) -> FireResult<Tensor> {
    apply_special_unary(x, SpecialUnaryOp::BesselY1)
}

/// Log-gamma function `ln(|Gamma(x)|)` (`multigammaln(x, 1)`), matching `torch.special.gammaln` / `torch.lgamma`.
pub fn lgamma(x: &Tensor) -> FireResult<Tensor> {
    multigammaln(x, 1)
}

/// Digamma function `psi(x) = d/dx ln(Gamma(x))` (`polygamma(0, x)`), matching `torch.special.digamma`.
pub fn digamma(x: &Tensor) -> FireResult<Tensor> {
    polygamma(0, x)
}

/// Gauss error function `erf(x)`, matching `torch.special.erf`.
pub fn erf(x: &Tensor) -> FireResult<Tensor> {
    x.erf()
}

/// Complementary Gauss error function `erfc(x) = 1 - erf(x)`, matching `torch.special.erfc`.
pub fn erfc(x: &Tensor) -> FireResult<Tensor> {
    x.erfc()
}

/// Broadcasted `x * ln(y)` with `0` at `x == 0 && !isnan(y)`, matching `torch.special.xlogy`.
pub fn xlogy(x: &Tensor, y: &Tensor) -> FireResult<Tensor> {
    apply_xlogy(x, y, false)
}

/// Broadcasted `x * ln(1 + y)` with `0` at `x == 0 && !isnan(y)`, matching `torch.special.xlog1py`.
pub fn xlog1py(x: &Tensor, y: &Tensor) -> FireResult<Tensor> {
    apply_xlogy(x, y, true)
}

/// Regularized lower incomplete gamma `P(a, x)`, differentiable wrt `x` (rejects `a.requires_grad()`
/// when grad is enabled, matching `torch.special.gammainc`).
pub fn gammainc(a: &Tensor, x: &Tensor) -> FireResult<Tensor> {
    apply_gammainc(a, x, false)
}

/// Regularized upper incomplete gamma `Q(a, x) = 1 - P(a, x)`, differentiable wrt `x` (rejects
/// `a.requires_grad()` when grad is enabled, matching `torch.special.gammaincc`).
pub fn gammaincc(a: &Tensor, x: &Tensor) -> FireResult<Tensor> {
    apply_gammainc(a, x, true)
}

/// Hurwitz zeta function `zeta(x, q) = sum_{k>=0} (k + q)^(-x)`, differentiable wrt `q`
/// (`d/dq zeta(x, q) = -x * zeta(x + 1, q)`), matching `torch.special.zeta`.
/// Rejects differentiable `x` when grad is enabled (`NotImplemented` in PyTorch 2.14.1).
pub fn zeta(x: &Tensor, q: &Tensor) -> FireResult<Tensor> {
    validate_same_device("zeta", x, q)?;
    validate_same_dtype("zeta", x, q)?;
    validate_float_dtype("zeta", x)?;
    let _ = Shape::broadcast(x.shape(), q.shape())?;

    if is_grad_enabled() && x.requires_grad() {
        return Err(FireError::InvalidArgument(
            "the derivative for 'zeta: input' is not implemented".into(),
        ));
    }

    let (out_shape, out_buf) = Tensor::with_two_views(x, q, |vx, vq| {
        run_special_binary(SpecialBinaryOp::Zeta, vx, vq)
    })?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && q.requires_grad() {
        Some(Arc::new(ZetaBackward {
            state: SavedSlot::new((q.clone(), SavedTensor::save(x)?, SavedTensor::save(q)?)),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        out_shape,
        x.dtype(),
        grad_fn,
    ))
}
