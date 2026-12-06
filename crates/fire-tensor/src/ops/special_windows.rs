//! Differentiable `fire.special` tensor ops & extended `fire.signal.windows` (Group 19).
//!
//! All forward kernels dispatch directly to `fire_backend::dispatch_comp_special` (CPU, native
//! OpenCL iGPU with zero CPU fallback for `F32`/`F16`/`BF16`, and zero-byte Meta), and all
//! reverse-mode backward passes and window generators compose native differentiable `Tensor`
//! operations without host-CPU element loops.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, LN_2, PI};
use std::sync::Arc;

use fire_backend::dispatch_comp_special::{
    run_special_binary, run_special_logit, run_special_multigammaln, run_special_ortho_poly,
    run_special_polygamma, run_special_unary, OrthoPolyKind, SpecialBinaryOp, SpecialUnaryOp,
};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

/// `1 / sqrt(2 * pi)` used in normal PDF / `ndtr` / `log_ndtr` derivatives.
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
/// `sqrt(2 / pi)` used in negative-tail `log_ndtr` derivative.
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
/// Exact `log_ndtr(-1.0)` used to mask the inactive positive-tail branch safely.
const LOG_NDTR_NEG_ONE: f64 = -1.841_021_645_009_263_4;
/// Leading Taylor coefficient `-pi^2 / 3` of `d/dx sinc(x)` at `x = 0`.
const SINC_DERIV_C1: f64 = -(PI * PI) / 3.0;
/// Cubic Taylor coefficient `pi^4 / 30` of `d/dx sinc(x)` near `x = 0`.
const SINC_DERIV_C3: f64 = (PI * PI * PI * PI) / 30.0;

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
fn require_saved<'a>(opt: &'a Option<SavedTensor>, op: &str) -> FireResult<&'a Tensor> {
    opt.as_ref()
        .ok_or_else(|| FireError::BackendError(format!("{op}: missing saved output tensor")))?
        .check_and_get()
}

#[inline]
fn validate_window_dtype(op: &str, dtype: DType) -> FireResult<()> {
    if !dtype.is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}(): expected floating-point dtype, got {dtype}"
        )));
    }
    Ok(())
}

// ============================================================================
// Autograd Backward Nodes (`SavedSlot` + `release_variables()`, `create_graph`-ready)
// ============================================================================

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

struct OrthoPolyBackward {
    kind: OrthoPolyKind,
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for OrthoPolyBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x, saved_n) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let x = saved_x.check_and_get()?;
        let n = saved_n.check_and_get()?;
        let (out_shape, dp_buf) = Tensor::with_two_views(x, n, |vx, vn| {
            run_special_ortho_poly(self.kind, vx, vn, true)
        })?;
        let dp = Tensor::from_storage_buffer(dp_buf, out_shape, x.dtype());
        let raw_gx = grad_output.mul(&dp)?;
        let gx = reduce_grad_to_shape(&raw_gx, x_orig.shape())?;
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

// ============================================================================
// Internal Dispatch Helpers
// ============================================================================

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

fn apply_ortho_poly(kind: OrthoPolyKind, x: &Tensor, n: &Tensor) -> FireResult<Tensor> {
    let (out_shape, out_buf) =
        Tensor::with_two_views(x, n, |vx, vn| run_special_ortho_poly(kind, vx, vn, false))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(OrthoPolyBackward {
            kind,
            state: SavedSlot::new((x.clone(), SavedTensor::save(x)?, SavedTensor::save(n)?)),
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

// ============================================================================
// 1. Differentiable Unary Special Functions (`fire.special`)
// ============================================================================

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

// ============================================================================
// 2. Binary Special Functions & Orthogonal Polynomials (`fire.special`)
// ============================================================================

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

/// Chebyshev polynomial of the first kind `T_n(x)` with integer degree `n >= 0`,
/// matching `torch.special.chebyshev_polynomial_t`.
pub fn chebyshev_polynomial_t(x: &Tensor, n: &Tensor) -> FireResult<Tensor> {
    apply_ortho_poly(OrthoPolyKind::ChebyshevT, x, n)
}

/// Chebyshev polynomial of the second kind `U_n(x)` with integer degree `n >= 0`,
/// matching `torch.special.chebyshev_polynomial_u`.
pub fn chebyshev_polynomial_u(x: &Tensor, n: &Tensor) -> FireResult<Tensor> {
    apply_ortho_poly(OrthoPolyKind::ChebyshevU, x, n)
}

/// Physicists' Hermite polynomial `H_n(x)` with integer degree `n >= 0`,
/// matching `torch.special.hermite_polynomial_h`.
pub fn hermite_polynomial_h(x: &Tensor, n: &Tensor) -> FireResult<Tensor> {
    apply_ortho_poly(OrthoPolyKind::HermiteH, x, n)
}

/// Probabilists' Hermite polynomial `He_n(x)` with integer degree `n >= 0`,
/// matching `torch.special.hermite_polynomial_he`.
pub fn hermite_polynomial_he(x: &Tensor, n: &Tensor) -> FireResult<Tensor> {
    apply_ortho_poly(OrthoPolyKind::HermiteHe, x, n)
}

/// Laguerre polynomial `L_n(x)` with integer degree `n >= 0`,
/// matching `torch.special.laguerre_polynomial_l`.
pub fn laguerre_polynomial_l(x: &Tensor, n: &Tensor) -> FireResult<Tensor> {
    apply_ortho_poly(OrthoPolyKind::LaguerreL, x, n)
}

/// Legendre polynomial `P_n(x)` with integer degree `n >= 0`,
/// matching `torch.special.legendre_polynomial_p`.
pub fn legendre_polynomial_p(x: &Tensor, n: &Tensor) -> FireResult<Tensor> {
    apply_ortho_poly(OrthoPolyKind::LegendreP, x, n)
}

// ============================================================================
// 3. Extended Window Functions (`fire.kaiser_window` & `fire.signal.windows`)
// ============================================================================

/// Kaiser window matching `torch.kaiser_window(window_length, periodic=periodic, beta=beta)`.
pub fn kaiser_window(
    window_length: usize,
    periodic: bool,
    beta: f64,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    signal_window_kaiser(window_length, beta, !periodic, dtype, device)
}

/// Kaiser window `I_0(beta * sqrt(1 - ((n - N/2)/(N/2))^2)) / I_0(beta)` where `N = m - 1`
/// if `sym` else `m`, matching `torch.signal.windows.kaiser`.
///
/// Uses overflow-free `i0e` scaling so large `beta` remains finite across `F16`/`BF16`/`F32`/`F64`
/// and runs natively on `Device::Igpu` with zero CPU fallback.
pub fn signal_window_kaiser(
    m: usize,
    beta: f64,
    sym: bool,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    validate_window_dtype("signal_window_kaiser", dtype)?;
    if !beta.is_finite() || beta < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "signal_window_kaiser(): beta must be finite and >= 0.0, got {beta}"
        )));
    }
    if m == 0 {
        return Tensor::zeros(&[0], dtype, device);
    }
    if m == 1 || beta == 0.0 {
        return Tensor::ones(&[m], dtype, device);
    }
    no_grad(|| {
        let n = Tensor::arange(0.0, m as f64, 1.0, dtype, device)?;
        let denom = if sym { (m - 1) as f64 } else { m as f64 };
        let two_over_denom = Tensor::full_with_dtype(&[1], 2.0 / denom, dtype, device)?;
        let one = Tensor::full_with_dtype(&[1], 1.0, dtype, device)?;
        let beta_t = Tensor::full_with_dtype(&[1], beta, dtype, device)?;
        let r = n.mul(&two_over_denom)?.sub(&one)?;
        let rad = one.sub(&r.square()?)?.clamp(Some(0.0), None)?.sqrt()?;
        let u = rad.mul(&beta_t)?;
        // I_0(u) / I_0(beta) = exp(u - beta) * i0e(u) / i0e(beta), always <= 1 with zero overflow.
        let num = u.sub(&beta_t)?.exp()?.mul(&i0e(&u)?)?;
        let den = i0e(&beta_t)?;
        num.div(&den)
    })
}

/// Gaussian window `exp(-0.5 * ((n - center) / std)^2)` where `center = (m - 1)/2` if `sym`
/// else `m/2`, matching `torch.signal.windows.gaussian`.
pub fn signal_window_gaussian(
    m: usize,
    std: f64,
    sym: bool,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    validate_window_dtype("signal_window_gaussian", dtype)?;
    if std.is_nan() || std <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "signal_window_gaussian(): std must be > 0.0, got {std}"
        )));
    }
    if m == 0 {
        return Tensor::zeros(&[0], dtype, device);
    }
    if m == 1 {
        return Tensor::ones(&[1], dtype, device);
    }
    no_grad(|| {
        let n = Tensor::arange(0.0, m as f64, 1.0, dtype, device)?;
        let center_val = if sym {
            ((m - 1) as f64) * 0.5
        } else {
            (m as f64) * 0.5
        };
        let center = Tensor::full_with_dtype(&[1], center_val, dtype, device)?;
        let scale = Tensor::full_with_dtype(&[1], FRAC_1_SQRT_2 / std, dtype, device)?;
        let k = n.sub(&center)?.mul(&scale)?;
        k.square()?.neg()?.exp()
    })
}

/// Cosine (sine) window `sin(pi * (n + 0.5) / denom)` where `denom = m` if `sym` else `m + 1`,
/// matching `torch.signal.windows.cosine`.
pub fn signal_window_cosine(
    m: usize,
    sym: bool,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    validate_window_dtype("signal_window_cosine", dtype)?;
    if m == 0 {
        return Tensor::zeros(&[0], dtype, device);
    }
    if m == 1 {
        return Tensor::ones(&[1], dtype, device);
    }
    no_grad(|| {
        let n = Tensor::arange(0.0, m as f64, 1.0, dtype, device)?;
        let half = Tensor::full_with_dtype(&[1], 0.5, dtype, device)?;
        let denom = if sym { m as f64 } else { (m + 1) as f64 };
        let factor = Tensor::full_with_dtype(&[1], PI / denom, dtype, device)?;
        n.add(&half)?.mul(&factor)?.sin()
    })
}

/// Exponential window `exp(-|n - center| / tau)`, matching `torch.signal.windows.exponential`.
///
/// Rejects `tau <= 0.0` and rejects `sym && center.is_some()`.
pub fn signal_window_exponential(
    m: usize,
    center: Option<f64>,
    tau: f64,
    sym: bool,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    validate_window_dtype("signal_window_exponential", dtype)?;
    if tau.is_nan() || tau <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "signal_window_exponential(): tau must be > 0.0, got {tau}"
        )));
    }
    if sym && center.is_some() {
        return Err(FireError::InvalidArgument(
            "signal_window_exponential(): center must be None for symmetric windows".into(),
        ));
    }
    if m == 0 {
        return Tensor::zeros(&[0], dtype, device);
    }
    if m == 1 && center.is_none() {
        return Tensor::ones(&[1], dtype, device);
    }
    let resolved_center = match center {
        Some(c) => c,
        None => {
            if !sym && m > 1 {
                (m as f64) * 0.5
            } else {
                ((m - 1) as f64) * 0.5
            }
        }
    };
    no_grad(|| {
        let n = Tensor::arange(0.0, m as f64, 1.0, dtype, device)?;
        let c_t = Tensor::full_with_dtype(&[1], resolved_center, dtype, device)?;
        let neg_inv_tau = Tensor::full_with_dtype(&[1], -1.0 / tau, dtype, device)?;
        n.sub(&c_t)?.abs()?.mul(&neg_inv_tau)?.exp()
    })
}

// ============================================================================
// Unit Tests (`F64` Gradcheck, PyTorch 2.14.1 Edge Cases, Meta & Live iGPU)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::{grad_ext, no_grad};
    use crate::ops::gradcheck::{gradcheck, GradcheckConfig};

    fn assert_close(got: f64, expected: f64, rtol: f64, atol: f64, label: &str) {
        if expected.is_nan() {
            assert!(got.is_nan(), "{label}: expected NaN, got {got}");
            return;
        }
        if expected.is_infinite() {
            assert!(
                got.is_infinite() && got.is_sign_positive() == expected.is_sign_positive(),
                "{label}: expected {expected}, got {got}"
            );
            return;
        }
        let diff = (got - expected).abs();
        let tol = atol + rtol * expected.abs();
        assert!(
            diff <= tol,
            "{label}: got {got:.15e}, expected {expected:.15e} (diff={diff:.3e} > tol={tol:.3e})"
        );
    }

    fn assert_slice_close(got: &[f64], expected: &[f64], rtol: f64, atol: f64, label: &str) {
        assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            assert_close(g, e, rtol, atol, &format!("{label}[{i}]"));
        }
    }

    fn grad_unary_f64(
        vals: &[f64],
        f: impl Fn(&Tensor) -> FireResult<Tensor>,
    ) -> FireResult<Vec<f64>> {
        let x = Tensor::from_f64(vals, &[vals.len()], Device::Cpu)?.with_requires_grad(true);
        let y = f(&x)?;
        y.sum_dims(&[], false)?.backward()?;
        x.grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()
    }

    #[test]
    fn f64_gradcheck_all_unary_special_ops() -> FireResult<()> {
        let cfg = GradcheckConfig::default();

        // entr (positive domain)
        let x_pos = Tensor::from_f64(&[0.1, 0.5, 1.0, 2.5, 4.0], &[5], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(|inp| entr(&inp[0]), &[&x_pos], cfg)?;

        // logit(None) & logit(Some(eps))
        let x_prob = Tensor::from_f64(&[0.05, 0.25, 0.5, 0.75, 0.95], &[5], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(|inp| logit(&inp[0], None), &[&x_prob], cfg)?;

        let x_logit_eps = Tensor::from_f64(&[-0.2, 0.15, 0.5, 0.85, 1.3], &[5], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(|inp| logit(&inp[0], Some(0.05)), &[&x_logit_eps], cfg)?;

        // expit, exp2, erfcx, ndtr
        let x_real = Tensor::from_f64(&[-2.5, -0.7, 0.0, 0.8, 3.2], &[5], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(|inp| expit(&inp[0]), &[&x_real], cfg)?;
        gradcheck(|inp| exp2(&inp[0]), &[&x_real], cfg)?;
        gradcheck(|inp| erfcx(&inp[0]), &[&x_real], cfg)?;
        gradcheck(|inp| ndtr(&inp[0]), &[&x_real], cfg)?;

        // log_ndtr across deep negative tail, boundary, and positive values
        let x_lndtr = Tensor::from_f64(&[-20.0, -5.0, -1.5, -0.5, 0.0, 2.0], &[6], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(|inp| log_ndtr(&inp[0]), &[&x_lndtr], cfg)?;

        // sinc including exact 0 and Taylor region |x| < 1e-4
        let x_sinc = Tensor::from_f64(&[-1.3, -5e-5, 0.0, 5e-5, 0.4, 1.0], &[6], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(|inp| sinc(&inp[0]), &[&x_sinc], cfg)?;

        // multigammaln (p = 1 and p = 3)
        let x_mg =
            Tensor::from_f64(&[1.6, 2.5, 4.0, 7.5], &[4], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|inp| multigammaln(&inp[0], 1), &[&x_mg], cfg)?;
        gradcheck(|inp| multigammaln(&inp[0], 3), &[&x_mg], cfg)?;

        // polygamma orders 0, 1, 2, 3 (including negative non-integers)
        let x_pg =
            Tensor::from_f64(&[-1.3, 0.4, 1.0, 2.7], &[4], Device::Cpu)?.with_requires_grad(true);
        for n in 0..=3usize {
            gradcheck(|inp| polygamma(n, &inp[0]), &[&x_pg], cfg)?;
        }

        // Modified Bessel I0, I0e (away from cusp at 0), I1 (including 0), I1e (away from cusp at 0)
        let x_bessel = Tensor::from_f64(&[-2.2, -0.4, 0.0, 2e-7, 1.3, 3.0], &[6], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(|inp| i0(&inp[0]), &[&x_bessel], cfg)?;
        gradcheck(|inp| i1(&inp[0]), &[&x_bessel], cfg)?;
        gradcheck(|inp| bessel_j0(&inp[0]), &[&x_bessel], cfg)?;
        gradcheck(|inp| bessel_j1(&inp[0]), &[&x_bessel], cfg)?;

        let x_nonzero = Tensor::from_f64(&[-2.2, -0.4, 0.4, 1.8, 5.0], &[5], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(|inp| i0e(&inp[0]), &[&x_nonzero], cfg)?;
        gradcheck(|inp| i1e(&inp[0]), &[&x_nonzero], cfg)?;

        // Bessel Y0, Y1 (strictly positive domain)
        let x_y =
            Tensor::from_f64(&[0.3, 1.0, 2.5, 6.0], &[4], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|inp| bessel_y0(&inp[0]), &[&x_y], cfg)?;
        gradcheck(|inp| bessel_y1(&inp[0]), &[&x_y], cfg)?;

        // Convenience wrappers: lgamma, digamma, erf, erfc
        gradcheck(|inp| lgamma(&inp[0]), &[&x_pg], cfg)?;
        gradcheck(|inp| digamma(&inp[0]), &[&x_pg], cfg)?;
        gradcheck(|inp| erf(&inp[0]), &[&x_real], cfg)?;
        gradcheck(|inp| erfc(&inp[0]), &[&x_real], cfg)?;

        // 0-D scalar tensor preserves scalar rank in forward & backward
        let s = Tensor::from_f64(&[1.25], &[], Device::Cpu)?.with_requires_grad(true);
        let sy = erfcx(&s)?;
        assert_eq!(sy.dims(), &[] as &[usize]);
        gradcheck(|inp| erfcx(&inp[0]), &[&s], cfg)?;

        // Empty [0] tensor works cleanly in forward & backward
        let empty = Tensor::from_f64(&[], &[0], Device::Cpu)?.with_requires_grad(true);
        let ey = log_ndtr(&empty)?;
        assert_eq!(ey.dims(), &[0]);
        ey.sum_dims(&[], false)?.backward()?;
        assert_eq!(empty.grad().expect("empty grad").dims(), &[0]);
        Ok(())
    }

    #[test]
    fn f64_gradcheck_binary_and_ortho_poly_ops() -> FireResult<()> {
        let cfg = GradcheckConfig::default();

        // xlogy & xlog1py (same-shape + broadcasted [2, 1] x [1, 3], including x = 0 with y > 0)
        let a = Tensor::from_f64(&[0.0, 1.5], &[2, 1], Device::Cpu)?.with_requires_grad(true);
        let b = Tensor::from_f64(&[0.4, 1.2, 3.0], &[1, 3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|inp| xlogy(&inp[0], &inp[1]), &[&a, &b], cfg)?;

        let b1p =
            Tensor::from_f64(&[-0.4, 0.0, 2.5], &[1, 3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|inp| xlog1py(&inp[0], &inp[1]), &[&a, &b1p], cfg)?;

        // gammainc & gammaincc wrt x (broadcasted [2, 1] x [1, 3])
        let ga = Tensor::from_f64(&[0.75, 2.5], &[2, 1], Device::Cpu)?;
        let gx = Tensor::from_f64(&[0.3, 1.5, 4.0], &[1, 3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|inp| gammainc(&inp[0], &inp[1]), &[&ga, &gx], cfg)?;
        gradcheck(|inp| gammaincc(&inp[0], &inp[1]), &[&ga, &gx], cfg)?;

        // zeta wrt q (broadcasted [2, 1] x [1, 3], plus higher-order create_graph)
        let zx = Tensor::from_f64(&[2.0, 3.5], &[2, 1], Device::Cpu)?;
        let zq =
            Tensor::from_f64(&[0.75, 1.5, 3.0], &[1, 3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|inp| zeta(&inp[0], &inp[1]), &[&zx, &zq], cfg)?;

        // Orthogonal polynomials across all 6 families + broadcast [2, 1] x [1, 5] + all int dtypes
        let ox = Tensor::from_f64(&[-1.0, 0.0, 0.4, 1.0], &[4, 1], Device::Cpu)?
            .with_requires_grad(true);
        let n_i32 = Tensor::from_i32(&[0, 1, 2, 3, 4], &[1, 5], Device::Cpu)?;
        gradcheck(
            |inp| chebyshev_polynomial_t(&inp[0], &inp[1]),
            &[&ox, &n_i32],
            cfg,
        )?;
        gradcheck(
            |inp| chebyshev_polynomial_u(&inp[0], &inp[1]),
            &[&ox, &n_i32],
            cfg,
        )?;
        gradcheck(
            |inp| hermite_polynomial_h(&inp[0], &inp[1]),
            &[&ox, &n_i32],
            cfg,
        )?;
        gradcheck(
            |inp| hermite_polynomial_he(&inp[0], &inp[1]),
            &[&ox, &n_i32],
            cfg,
        )?;
        gradcheck(
            |inp| laguerre_polynomial_l(&inp[0], &inp[1]),
            &[&ox, &n_i32],
            cfg,
        )?;
        gradcheck(
            |inp| legendre_polynomial_p(&inp[0], &inp[1]),
            &[&ox, &n_i32],
            cfg,
        )?;

        // Verify I64, I8, and U8 degree dtypes
        let n_i64 = Tensor::from_i64(&[0, 2, 3], &[3], Device::Cpu)?;
        let n_i8 = Tensor::from_i8(&[1, 2, 3], &[3], Device::Cpu)?;
        let n_u8 = Tensor::from_bytes(&[0u8, 2u8, 4u8], &[3], DType::U8, Device::Cpu)?;
        let x3 = Tensor::from_f64(&[-0.5, 0.25, 1.0], &[3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |inp| chebyshev_polynomial_t(&inp[0], &inp[1]),
            &[&x3, &n_i64],
            cfg,
        )?;
        gradcheck(
            |inp| laguerre_polynomial_l(&inp[0], &inp[1]),
            &[&x3, &n_i8],
            cfg,
        )?;
        gradcheck(
            |inp| legendre_polynomial_p(&inp[0], &inp[1]),
            &[&x3, &n_u8],
            cfg,
        )?;
        Ok(())
    }

    #[test]
    fn pytorch_edge_cases_and_error_contracts() -> FireResult<()> {
        // 1. xlogy edge cases: (0,0), (0,2), (0,-1), (0,NaN), (2,3)
        let xa = Tensor::from_f64(&[0.0, 0.0, 0.0, 0.0, 2.0], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let xb = Tensor::from_f64(&[0.0, 2.0, -1.0, f64::NAN, 3.0], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let xy = xlogy(&xa, &xb)?;
        assert_slice_close(
            &xy.to_f64_vec()?,
            &[0.0, 0.0, 0.0, f64::NAN, 2.0 * 3.0_f64.ln()],
            1e-14,
            1e-14,
            "xlogy.fwd",
        );
        xy.sum_dims(&[], false)?.backward()?;
        assert_slice_close(
            &xa.grad().expect("xlogy.da").to_f64_vec()?,
            &[0.0, 2.0_f64.ln(), 0.0, f64::NAN, 3.0_f64.ln()],
            1e-14,
            1e-14,
            "xlogy.da",
        );
        assert_slice_close(
            &xb.grad().expect("xlogy.db").to_f64_vec()?,
            &[f64::NAN, 0.0, 0.0, f64::NAN, 2.0 / 3.0],
            1e-14,
            1e-14,
            "xlogy.db",
        );

        // 2. xlog1py edge cases: (0,0) -> dx=0, dy=0; (0,-1) -> dx=0, dy=NaN
        let pa = Tensor::from_f64(&[0.0, 0.0, 0.0, 0.0, 2.0], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let pb = Tensor::from_f64(&[0.0, 2.0, -1.0, f64::NAN, 3.0], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let py = xlog1py(&pa, &pb)?;
        py.sum_dims(&[], false)?.backward()?;
        assert_slice_close(
            &pa.grad().expect("xlog1py.da").to_f64_vec()?,
            &[0.0, 3.0_f64.ln(), 0.0, f64::NAN, 4.0_f64.ln()],
            1e-14,
            1e-14,
            "xlog1py.da",
        );
        assert_slice_close(
            &pb.grad().expect("xlog1py.db").to_f64_vec()?,
            &[0.0, 0.0, f64::NAN, f64::NAN, 0.5],
            1e-14,
            1e-14,
            "xlog1py.db",
        );

        // 3. entr edge cases: x < 0 => NaN, x == 0 => +inf (-log(0) - 1), x > 0 => -log(x) - 1
        let eg = grad_unary_f64(&[-1.0, 0.0, 0.5, 1.0, f64::INFINITY], entr)?;
        assert_slice_close(
            &eg,
            &[
                f64::NAN,
                f64::INFINITY,
                -0.5_f64.ln() - 1.0,
                -1.0,
                f64::NEG_INFINITY,
            ],
            1e-14,
            1e-14,
            "entr.grad",
        );

        // 4. logit edge cases (None, Some(0.01), Some(0.5), invalid eps)
        let lg_none = grad_unary_f64(&[-0.5, 0.0, 0.25, 0.5, 1.0, 1.5], |t| logit(t, None))?;
        assert_slice_close(
            &lg_none,
            &[
                f64::NAN,
                f64::INFINITY,
                1.0 / (0.25 * 0.75),
                4.0,
                f64::INFINITY,
                f64::NAN,
            ],
            1e-14,
            1e-14,
            "logit(None).grad",
        );
        let lg_eps = grad_unary_f64(&[-0.5, 0.0, 0.01, 0.25, 0.99, 1.0, 1.5], |t| {
            logit(t, Some(0.01))
        })?;
        assert_slice_close(
            &lg_eps,
            &[
                0.0,
                0.0,
                1.0 / (0.01 * 0.99),
                1.0 / (0.25 * 0.75),
                1.0 / (0.99 * 0.01),
                0.0,
                0.0,
            ],
            1e-12,
            1e-12,
            "logit(0.01).grad",
        );
        let lg_half = grad_unary_f64(&[0.0, 0.5, 1.0], |t| logit(t, Some(0.5)))?;
        assert_slice_close(&lg_half, &[0.0, 4.0, 0.0], 1e-14, 1e-14, "logit(0.5).grad");
        let dummy = Tensor::from_f64(&[0.5], &[1], Device::Cpu)?;
        assert!(matches!(
            logit(&dummy, Some(-0.01)),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            logit(&dummy, Some(0.51)),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            logit(&dummy, Some(f64::NAN)),
            Err(FireError::InvalidArgument(_))
        ));

        // 5. erfcx & log_ndtr(-20.0) negative tail stability
        let erfcx_g = grad_unary_f64(&[0.0, 2.5, 20.0], erfcx)?;
        assert_close(erfcx_g[0], -FRAC_2_SQRT_PI, 1e-14, 1e-14, "erfcx'(0)");
        assert!(erfcx_g.iter().all(|v| v.is_finite()));

        let lndtr_g = grad_unary_f64(&[-20.0, -1.0, 0.0], log_ndtr)?;
        assert_close(
            lndtr_g[0],
            20.049_753_068_528_464,
            1e-12,
            1e-12,
            "log_ndtr'(-20)",
        );
        assert_close(
            lndtr_g[1],
            1.525_135_276_160_982,
            1e-12,
            1e-12,
            "log_ndtr'(-1)",
        );
        assert_close(lndtr_g[2], SQRT_2_OVER_PI, 1e-14, 1e-14, "log_ndtr'(0)");

        // 6. sinc(0), i0e(0), i1(0), i1e(0), bessel_j1(0)
        assert_close(grad_unary_f64(&[0.0], sinc)?[0], 0.0, 0.0, 0.0, "sinc'(0)");
        assert_close(grad_unary_f64(&[0.0], i0e)?[0], 0.0, 0.0, 0.0, "i0e'(0)");
        assert_close(grad_unary_f64(&[0.0], i1)?[0], 0.5, 1e-15, 1e-15, "i1'(0)");
        assert_close(
            grad_unary_f64(&[0.0], i1e)?[0],
            0.5,
            1e-15,
            1e-15,
            "i1e'(0)",
        );
        assert_close(
            grad_unary_f64(&[0.0], bessel_j1)?[0],
            0.5,
            1e-15,
            1e-15,
            "j1'(0)",
        );

        // 7. multigammaln p < 1 rejection
        assert!(matches!(
            multigammaln(&dummy, 0),
            Err(FireError::InvalidArgument(_))
        ));

        // 8. gammainc / gammaincc `a.requires_grad` error & x == 0 with a > 1
        let a_rg = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let x_rg = Tensor::from_f64(&[1.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let err_inc = gammainc(&a_rg, &x_rg).expect_err("gammainc a.requires_grad must err");
        assert!(
            matches!(&err_inc, FireError::InvalidArgument(msg) if msg.contains("igamma: input") && msg.contains("not implemented")),
            "unexpected gammainc error: {err_inc:?}"
        );
        let err_incc = gammaincc(&a_rg, &x_rg).expect_err("gammaincc a.requires_grad must err");
        assert!(
            matches!(&err_incc, FireError::InvalidArgument(msg) if msg.contains("igammac: input") && msg.contains("not implemented")),
            "unexpected gammaincc error: {err_incc:?}"
        );
        // Inside no_grad(), a.requires_grad() succeeds cleanly.
        let ng_inc = no_grad(|| gammainc(&a_rg, &x_rg))?;
        assert!(!ng_inc.requires_grad());

        // x == 0 with a > 1 yields exact 0.0 derivative wrt x
        let a_gt1 = Tensor::from_f64(&[2.0, 2.0], &[2], Device::Cpu)?;
        let x_z = Tensor::from_f64(&[0.0, 1.5], &[2], Device::Cpu)?.with_requires_grad(true);
        gammainc(&a_gt1, &x_z)?.sum_dims(&[], false)?.backward()?;
        assert_slice_close(
            &x_z.grad().expect("gammainc dx").to_f64_vec()?,
            &[0.0, 1.5 * (-1.5_f64).exp()],
            1e-13,
            1e-13,
            "gammainc.dx",
        );

        // 9. zeta: x.requires_grad() rejected, q.requires_grad() differentiable (1st + 2nd order),
        //    and no_grad() succeeds for both.
        let zx = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let zq = Tensor::from_f64(&[1.0], &[1], Device::Cpu)?;
        let err_z1 = zeta(&zx, &zq).expect_err("zeta x.requires_grad must err");
        assert!(
            matches!(&err_z1, FireError::InvalidArgument(msg) if msg.contains("zeta: input") && msg.contains("not implemented")),
            "unexpected zeta error: {err_z1:?}"
        );
        let zx_ng = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?;
        let zq_rg = Tensor::from_f64(&[1.5], &[1], Device::Cpu)?.with_requires_grad(true);
        let z_g1 = grad_ext(
            &[zeta(&zx_ng, &zq_rg)?.sum_dims(&[], false)?],
            std::slice::from_ref(&zq_rg),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("zeta g1");
        let expected_zg1 = -2.0
            * no_grad(|| zeta(&Tensor::from_f64(&[3.0], &[1], Device::Cpu)?, &zq_rg))?
                .to_f64_vec()?[0];
        assert_close(z_g1.to_f64_vec()?[0], expected_zg1, 1e-12, 1e-12, "zeta dq");
        let z_g2 = grad_ext(
            &[z_g1.sum_dims(&[], false)?],
            std::slice::from_ref(&zq_rg),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("zeta g2")
            .to_f64_vec()?;
        let expected_zg2 = 6.0
            * no_grad(|| zeta(&Tensor::from_f64(&[4.0], &[1], Device::Cpu)?, &zq_rg))?
                .to_f64_vec()?[0];
        assert_close(z_g2[0], expected_zg2, 1e-12, 1e-12, "zeta d2q");
        let z_ok = no_grad(|| zeta(&zx, &zq))?;
        assert_close(
            z_ok.to_f64_vec()?[0],
            PI * PI / 6.0,
            1e-13,
            1e-13,
            "zeta(2,1)",
        );

        // 9b. A10-B M2: bessel_y1'(0.0) == +inf (not NaN)
        let by1_g = grad_unary_f64(&[0.0, 1.0], bessel_y1)?;
        assert_close(by1_g[0], f64::INFINITY, 0.0, 0.0, "bessel_y1'(0.0)");
        assert!(by1_g[1].is_finite(), "bessel_y1'(1.0) must be finite");

        // 9c. A10-B M3: xlogy / xlog1py backward with grad_output == 0 avoids 0 * (-inf/NaN/+inf) = NaN
        let xl_x =
            Tensor::from_f64(&[1.0, 1.0, 1.0, 0.0], &[4], Device::Cpu)?.with_requires_grad(true);
        let xl_y = Tensor::from_f64(&[0.0, -1.0, f64::INFINITY, 2.0], &[4], Device::Cpu)?;
        let g_zero = Tensor::from_f64(&[0.0, 0.0, 0.0, 0.0], &[4], Device::Cpu)?;
        let xl_gx = grad_ext(
            &[xlogy(&xl_x, &xl_y)?],
            std::slice::from_ref(&xl_x),
            Some(std::slice::from_ref(&g_zero)),
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("xlogy zero-grad dx")
            .to_f64_vec()?;
        assert_slice_close(&xl_gx, &[0.0, 0.0, 0.0, 0.0], 0.0, 0.0, "xlogy(g=0).dx");

        let x1p_x =
            Tensor::from_f64(&[1.0, 1.0, 1.0, 0.0], &[4], Device::Cpu)?.with_requires_grad(true);
        let x1p_y = Tensor::from_f64(&[-1.0, -2.0, f64::INFINITY, 2.0], &[4], Device::Cpu)?;
        let x1p_gx = grad_ext(
            &[xlog1py(&x1p_x, &x1p_y)?],
            std::slice::from_ref(&x1p_x),
            Some(std::slice::from_ref(&g_zero)),
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("xlog1py zero-grad dx")
            .to_f64_vec()?;
        assert_slice_close(&x1p_gx, &[0.0, 0.0, 0.0, 0.0], 0.0, 0.0, "xlog1py(g=0).dx");

        // 9d. A10-B Minor #1: logit(x, Some(eps)) 2nd derivative at x == eps and x == 1 - eps
        let eps = 0.1_f64;
        let x_lb = Tensor::from_f64(&[0.05, eps, 0.5, 1.0 - eps, 0.95], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let lb_g1 = grad_ext(
            &[logit(&x_lb, Some(eps))?.sum_dims(&[], false)?],
            std::slice::from_ref(&x_lb),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("logit eps g1");
        let lb_g2 = grad_ext(
            &[lb_g1.sum_dims(&[], false)?],
            std::slice::from_ref(&x_lb),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("logit eps g2")
            .to_f64_vec()?;
        // d^2/dx^2 logit(x) = (2x - 1) / (x * (1 - x))^2 inside [eps, 1 - eps], 0 outside.
        let d2_at = |v: f64| (2.0 * v - 1.0) / (v * (1.0 - v)).powi(2);
        assert_slice_close(
            &lb_g2,
            &[0.0, d2_at(eps), 0.0, d2_at(1.0 - eps), 0.0],
            1e-11,
            1e-11,
            "logit(eps) d2",
        );

        // 9e. A10-A M3: orthogonal polynomials with negative degree n return 0.0 (fwd & bwd)
        let neg_n = Tensor::from_i32(&[-3, -1], &[2], Device::Cpu)?;
        let poly_x = Tensor::from_f64(&[0.5, -0.25], &[2], Device::Cpu)?.with_requires_grad(true);
        let all_polys: &[(&str, BinaryTestFn)] = &[
            ("cheb_t", chebyshev_polynomial_t),
            ("cheb_u", chebyshev_polynomial_u),
            ("herm_h", hermite_polynomial_h),
            ("herm_he", hermite_polynomial_he),
            ("lag_l", laguerre_polynomial_l),
            ("leg_p", legendre_polynomial_p),
        ];
        for &(name, f) in all_polys {
            let px = poly_x.detach().with_requires_grad(true);
            let py = f(&px, &neg_n)?;
            assert_slice_close(
                &py.to_f64_vec()?,
                &[0.0, 0.0],
                0.0,
                0.0,
                &format!("{name}(n<0).fwd"),
            );
            py.sum_dims(&[], false)?.backward()?;
            assert_slice_close(
                &px.grad().expect("ortho neg n grad").to_f64_vec()?,
                &[0.0, 0.0],
                0.0,
                0.0,
                &format!("{name}(n<0).bwd"),
            );
        }

        // 10. Higher-order `create_graph = true` verification
        let x2 = Tensor::from_f64(&[0.0, 0.7], &[2], Device::Cpu)?.with_requires_grad(true);
        let s1 = grad_ext(
            &[sinc(&x2)?.sum_dims(&[], false)?],
            std::slice::from_ref(&x2),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("sinc g1");
        let s2 = grad_ext(
            &[s1.sum_dims(&[], false)?],
            std::slice::from_ref(&x2),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("sinc g2")
            .to_f64_vec()?;
        assert_close(s2[0], -(PI * PI) / 3.0, 1e-12, 1e-12, "sinc''(0)");

        let x_pg2 = Tensor::from_f64(&[1.5], &[1], Device::Cpu)?.with_requires_grad(true);
        let pg_g1 = grad_ext(
            &[polygamma(0, &x_pg2)?.sum_dims(&[], false)?],
            std::slice::from_ref(&x_pg2),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("pg g1");
        let pg_g2 = grad_ext(
            &[pg_g1.sum_dims(&[], false)?],
            std::slice::from_ref(&x_pg2),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("pg g2")
            .to_f64_vec()?;
        let expected_pg2 = no_grad(|| polygamma(2, &x_pg2))?.to_f64_vec()?[0];
        assert_close(pg_g2[0], expected_pg2, 1e-12, 1e-12, "polygamma''(0, 1.5)");

        let x_lndtr2 = Tensor::from_f64(&[-20.0, 0.5], &[2], Device::Cpu)?.with_requires_grad(true);
        let ln_g1 = grad_ext(
            &[log_ndtr(&x_lndtr2)?.sum_dims(&[], false)?],
            std::slice::from_ref(&x_lndtr2),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("log_ndtr g1");
        let ln_g2 = grad_ext(
            &[ln_g1.sum_dims(&[], false)?],
            std::slice::from_ref(&x_lndtr2),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("log_ndtr g2")
            .to_f64_vec()?;
        // d^2/dx^2 log_ndtr(x) = -r(x) * (x + r(x)) where r(x) = d/dx log_ndtr(x)
        let r_vals = ln_g1.to_f64_vec()?;
        assert_close(
            ln_g2[0],
            -r_vals[0] * (-20.0 + r_vals[0]),
            1e-10,
            1e-10,
            "log_ndtr''(-20)",
        );
        assert_close(
            ln_g2[1],
            -r_vals[1] * (0.5 + r_vals[1]),
            1e-12,
            1e-12,
            "log_ndtr''(0.5)",
        );

        // 11. Higher-order mixed partial for xlogy: d^2(x*ln(y))/(dx dy) = 1/y
        let mx = Tensor::from_f64(&[0.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let my = Tensor::from_f64(&[2.0, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let m_g1 = grad_ext(
            &[xlogy(&mx, &my)?.sum_dims(&[], false)?],
            std::slice::from_ref(&mx),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("xlogy g1");
        let m_g2 = grad_ext(
            &[m_g1.sum_dims(&[], false)?],
            std::slice::from_ref(&my),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("xlogy d2/(dx dy)")
            .to_f64_vec()?;
        assert_slice_close(&m_g2, &[0.5, 1.0 / 3.0], 1e-13, 1e-13, "xlogy d2/(dx dy)");

        // 12. Non-contiguous strided view forward + backward parity
        let base = Tensor::from_f64(&[0.5, 1.0, 1.5, 2.0, 2.5, 3.0], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let transposed = base.transpose(0, 1)?;
        assert!(!transposed.is_contiguous());
        let yt = erfcx(&transposed)?;
        yt.sum_dims(&[], false)?.backward()?;
        let grad_t = base.grad().expect("transposed erfcx grad").to_f64_vec()?;
        let expected_t = grad_unary_f64(&[0.5, 1.0, 1.5, 2.0, 2.5, 3.0], erfcx)?;
        assert_slice_close(&grad_t, &expected_t, 1e-13, 1e-13, "strided.erfcx.grad");

        // 13. In-place mutation detection (`VersionMismatch`) on saved input/output
        let x_mut = Tensor::from_f32(&[0.5, 1.5], &[2], Device::Cpu)?.with_requires_grad(true);
        let y_mut = expit(&x_mut)?;
        let loss_mut = y_mut.sum_dims(&[], false)?;
        let delta = Tensor::from_f32(&[0.1, 0.1], &[2], Device::Cpu)?;
        no_grad(|| x_mut.add_scaled_(&delta, 1.0))?;
        let vm_err = loss_mut.backward().expect_err("expected VersionMismatch");
        assert!(
            matches!(vm_err, FireError::VersionMismatch(_)),
            "expected VersionMismatch, got {vm_err:?}"
        );
        Ok(())
    }

    #[test]
    fn extended_signal_windows_pytorch_parity_validation_and_meta() -> FireResult<()> {
        // Exact PyTorch 2.14.1 values verified in f64
        assert_slice_close(
            &kaiser_window(5, false, 12.0, DType::F64, Device::Cpu)?.to_f64_vec()?,
            &[
                5.277_344_132_009_766_5e-5,
                0.215_672_744_758_967_1,
                1.0,
                0.215_672_744_758_967_1,
                5.277_344_132_009_766_5e-5,
            ],
            1e-13,
            1e-13,
            "kaiser_window(5, periodic=false)",
        );
        assert_slice_close(
            &kaiser_window(5, true, 12.0, DType::F64, Device::Cpu)?.to_f64_vec()?,
            &[
                5.277_344_132_009_766_5e-5,
                0.101_719_687_709_563_23,
                0.792_939_834_101_460_5,
                0.792_939_834_101_460_5,
                0.101_719_687_709_563_23,
            ],
            1e-13,
            1e-13,
            "kaiser_window(5, periodic=true)",
        );
        assert_slice_close(
            &signal_window_kaiser(5, 12.0, true, DType::F64, Device::Cpu)?.to_f64_vec()?,
            &kaiser_window(5, false, 12.0, DType::F64, Device::Cpu)?.to_f64_vec()?,
            1e-15,
            1e-15,
            "signal_window_kaiser == kaiser_window",
        );
        // Large beta overflow-free test in F32
        let k_big = signal_window_kaiser(5, 120.0, true, DType::F32, Device::Cpu)?.to_f32_vec()?;
        assert!(
            k_big.iter().all(|v| v.is_finite()),
            "large beta kaiser non-finite: {k_big:?}"
        );
        assert_close(
            f64::from(k_big[2]),
            1.0,
            1e-6,
            1e-6,
            "kaiser(beta=120) center",
        );

        assert_slice_close(
            &signal_window_gaussian(5, 1.5, true, DType::F64, Device::Cpu)?.to_f64_vec()?,
            &[
                0.411_112_290_507_187_56,
                0.800_737_402_916_808_1,
                1.0,
                0.800_737_402_916_808_1,
                0.411_112_290_507_187_56,
            ],
            1e-14,
            1e-14,
            "gaussian(5, sym=true)",
        );
        assert_slice_close(
            &signal_window_gaussian(5, 1.5, false, DType::F64, Device::Cpu)?.to_f64_vec()?,
            &[
                0.249_352_208_777_296_33,
                0.606_530_659_712_633_5,
                0.945_959_468_906_765_5,
                0.945_959_468_906_765_4,
                0.606_530_659_712_633_5,
            ],
            1e-14,
            1e-14,
            "gaussian(5, sym=false)",
        );

        assert_slice_close(
            &signal_window_cosine(5, true, DType::F64, Device::Cpu)?.to_f64_vec()?,
            &[
                0.309_016_994_374_947_4,
                0.809_016_994_374_947_5,
                1.0,
                0.809_016_994_374_947_5,
                0.309_016_994_374_947_4,
            ],
            1e-14,
            1e-14,
            "cosine(5, sym=true)",
        );
        assert_slice_close(
            &signal_window_cosine(5, false, DType::F64, Device::Cpu)?.to_f64_vec()?,
            &[
                0.258_819_045_102_520_74,
                FRAC_1_SQRT_2,
                0.965_925_826_289_068_3,
                0.965_925_826_289_068_3,
                FRAC_1_SQRT_2,
            ],
            1e-14,
            1e-14,
            "cosine(5, sym=false)",
        );

        assert_slice_close(
            &signal_window_exponential(5, None, 1.5, true, DType::F64, Device::Cpu)?
                .to_f64_vec()?,
            &[
                0.263_597_138_115_726_77,
                0.513_417_119_032_592,
                1.0,
                0.513_417_119_032_592,
                0.263_597_138_115_726_77,
            ],
            1e-14,
            1e-14,
            "exponential(5, None, sym=true)",
        );
        assert_slice_close(
            &signal_window_exponential(5, None, 1.5, false, DType::F64, Device::Cpu)?
                .to_f64_vec()?,
            &[
                0.188_875_602_837_561_86,
                0.367_879_441_171_442_4,
                0.716_531_310_573_789_3,
                0.716_531_310_573_789_3,
                0.367_879_441_171_442_33,
            ],
            1e-14,
            1e-14,
            "exponential(5, None, sym=false)",
        );
        assert_slice_close(
            &signal_window_exponential(5, Some(1.0), 1.5, false, DType::F64, Device::Cpu)?
                .to_f64_vec()?,
            &[
                0.513_417_119_032_592,
                1.0,
                0.513_417_119_032_592,
                0.263_597_138_115_726_7,
                0.135_335_283_236_612_7,
            ],
            1e-14,
            1e-14,
            "exponential(5, Some(1.0), sym=false)",
        );

        // Edge cases: m == 0 => shape [0], m == 1 => [1.0]
        for w in [
            kaiser_window(0, false, 12.0, DType::F32, Device::Cpu)?,
            signal_window_kaiser(0, 12.0, true, DType::F32, Device::Cpu)?,
            signal_window_gaussian(0, 1.0, true, DType::F32, Device::Cpu)?,
            signal_window_cosine(0, true, DType::F32, Device::Cpu)?,
            signal_window_exponential(0, None, 1.0, true, DType::F32, Device::Cpu)?,
        ] {
            assert_eq!(w.dims(), &[0]);
        }
        for w in [
            kaiser_window(1, false, 12.0, DType::F64, Device::Cpu)?,
            kaiser_window(1, true, 12.0, DType::F64, Device::Cpu)?,
            signal_window_gaussian(1, 1.5, true, DType::F64, Device::Cpu)?,
            signal_window_gaussian(1, 1.5, false, DType::F64, Device::Cpu)?,
            signal_window_cosine(1, true, DType::F64, Device::Cpu)?,
            signal_window_cosine(1, false, DType::F64, Device::Cpu)?,
            signal_window_exponential(1, None, 1.5, true, DType::F64, Device::Cpu)?,
            signal_window_exponential(1, None, 1.5, false, DType::F64, Device::Cpu)?,
        ] {
            assert_eq!(w.dims(), &[1]);
            assert_slice_close(&w.to_f64_vec()?, &[1.0], 1e-15, 1e-15, "window(m=1)");
        }

        // Validation errors
        assert!(matches!(
            kaiser_window(5, false, -0.1, DType::F32, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            signal_window_gaussian(5, 0.0, true, DType::F32, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            signal_window_gaussian(5, -1.0, true, DType::F32, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            signal_window_exponential(5, None, 0.0, true, DType::F32, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            signal_window_exponential(5, Some(2.0), 1.0, true, DType::F32, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            signal_window_cosine(5, true, DType::I32, Device::Cpu),
            Err(FireError::DTypeMismatch(_))
        ));

        // Meta device support for special ops + backward + all windows
        let xm = Tensor::zeros(&[2, 3], DType::F32, Device::Meta)?.with_requires_grad(true);
        let ym = log_ndtr(&xm)?;
        assert_eq!(ym.device(), Device::Meta);
        assert_eq!(ym.dims(), &[2, 3]);
        ym.sum_dims(&[], false)?.backward()?;
        assert_eq!(xm.grad().expect("meta grad").device(), Device::Meta);
        assert_eq!(
            signal_window_kaiser(8, 12.0, true, DType::F32, Device::Meta)?.dims(),
            &[8]
        );
        assert_eq!(
            signal_window_gaussian(8, 1.0, false, DType::F32, Device::Meta)?.dims(),
            &[8]
        );
        assert_eq!(
            signal_window_cosine(8, true, DType::F32, Device::Meta)?.dims(),
            &[8]
        );
        assert_eq!(
            signal_window_exponential(8, None, 2.0, true, DType::F32, Device::Meta)?.dims(),
            &[8]
        );
        Ok(())
    }

    type UnaryTestFn = fn(&Tensor) -> FireResult<Tensor>;
    type BinaryTestFn = fn(&Tensor, &Tensor) -> FireResult<Tensor>;

    #[test]
    fn igpu_zero_fallback_special_ops_and_windows() -> FireResult<()> {
        if !fire_backend::igpu_is_available() {
            return Ok(());
        }

        let fb_before = fire_backend::execution_stats().cpu_fallback_ops;
        let igpu_before = fire_backend::execution_stats().igpu_ops;

        // 1. All 18 unary special ops + 4 convenience wrappers (forward + backward on iGPU F32)
        let unary_cases: &[(&str, &[f32], UnaryTestFn)] = &[
            ("entr", &[0.2, 0.5, 1.0, 2.5], entr),
            ("logit_none", &[0.1, 0.3, 0.7, 0.9], |t| logit(t, None)),
            ("logit_eps", &[-0.2, 0.2, 0.8, 1.3], |t| {
                logit(t, Some(0.05))
            }),
            ("expit", &[-2.0, -0.5, 0.5, 2.0], expit),
            ("exp2", &[-2.0, 0.0, 1.5, 3.0], exp2),
            ("erfcx", &[-1.5, 0.0, 1.5, 10.0], erfcx),
            ("ndtr", &[-2.0, 0.0, 1.0, 2.5], ndtr),
            ("log_ndtr", &[-20.0, -3.0, -0.5, 1.5], log_ndtr),
            ("sinc", &[-1.2, 0.0, 2e-5, 0.7], sinc),
            ("multigammaln", &[2.0, 3.0, 4.5, 6.0], |t| {
                multigammaln(t, 3)
            }),
            ("polygamma0", &[0.5, 1.0, 2.0, 3.5], |t| polygamma(0, t)),
            ("polygamma2", &[0.5, 1.0, 2.0, 3.5], |t| polygamma(2, t)),
            ("i0", &[-2.0, 0.0, 1.0, 3.0], i0),
            ("i0e", &[-2.0, 0.0, 1.0, 3.0], i0e),
            ("i1", &[-2.0, 0.0, 1.0, 3.0], i1),
            ("i1e", &[-2.0, 0.0, 1.0, 3.0], i1e),
            ("bessel_j0", &[-2.0, 0.0, 1.0, 3.0], bessel_j0),
            ("bessel_j1", &[-2.0, 0.0, 1.0, 3.0], bessel_j1),
            ("bessel_y0", &[0.5, 1.0, 2.0, 4.0], bessel_y0),
            ("bessel_y1", &[0.5, 1.0, 2.0, 4.0], bessel_y1),
            ("lgamma", &[0.5, 1.5, 3.0, 5.0], lgamma),
            ("digamma", &[0.5, 1.5, 3.0, 5.0], digamma),
            ("erf", &[-1.5, 0.0, 0.5, 2.0], erf),
            ("erfc", &[-1.5, 0.0, 0.5, 2.0], erfc),
        ];

        for &(name, vals, f) in unary_cases {
            let xc = Tensor::from_f32(vals, &[vals.len()], Device::Cpu)?.with_requires_grad(true);
            let xg = Tensor::from_f32(vals, &[vals.len()], Device::Igpu)?.with_requires_grad(true);
            let yc = f(&xc)?;
            let yg = f(&xg)?;
            assert_slice_close(
                &yg.to_f64_vec()?,
                &yc.to_f64_vec()?,
                1e-4,
                1e-4,
                &format!("igpu.{name}.fwd"),
            );
            yc.sum_dims(&[], false)?.backward()?;
            yg.sum_dims(&[], false)?.backward()?;
            assert_slice_close(
                &xg.grad().expect("igpu grad").to_f64_vec()?,
                &xc.grad().expect("cpu grad").to_f64_vec()?,
                2e-4,
                2e-4,
                &format!("igpu.{name}.bwd"),
            );
        }

        // 2. Binary special ops (broadcasted forward + backward on iGPU)
        let ac = Tensor::from_f32(&[0.0, 2.0], &[2, 1], Device::Cpu)?.with_requires_grad(true);
        let ag = Tensor::from_f32(&[0.0, 2.0], &[2, 1], Device::Igpu)?.with_requires_grad(true);
        let bc = Tensor::from_f32(&[0.5, 1.5, 3.0], &[1, 3], Device::Cpu)?.with_requires_grad(true);
        let bg =
            Tensor::from_f32(&[0.5, 1.5, 3.0], &[1, 3], Device::Igpu)?.with_requires_grad(true);

        let y_xlogy_c = xlogy(&ac, &bc)?;
        let y_xlogy_g = xlogy(&ag, &bg)?;
        assert_slice_close(
            &y_xlogy_g.to_f64_vec()?,
            &y_xlogy_c.to_f64_vec()?,
            1e-4,
            1e-4,
            "igpu.xlogy.fwd",
        );
        y_xlogy_c.sum_dims(&[], false)?.backward()?;
        y_xlogy_g.sum_dims(&[], false)?.backward()?;
        assert_slice_close(
            &ag.grad().expect("igpu xlogy da").to_f64_vec()?,
            &ac.grad().expect("cpu xlogy da").to_f64_vec()?,
            1e-4,
            1e-4,
            "igpu.xlogy.da",
        );
        assert_slice_close(
            &bg.grad().expect("igpu xlogy db").to_f64_vec()?,
            &bc.grad().expect("cpu xlogy db").to_f64_vec()?,
            1e-4,
            1e-4,
            "igpu.xlogy.db",
        );

        let ac2 = Tensor::from_f32(&[0.0, 2.0], &[2, 1], Device::Cpu)?.with_requires_grad(true);
        let ag2 = Tensor::from_f32(&[0.0, 2.0], &[2, 1], Device::Igpu)?.with_requires_grad(true);
        let bc2 =
            Tensor::from_f32(&[0.0, 1.5, 3.0], &[1, 3], Device::Cpu)?.with_requires_grad(true);
        let bg2 =
            Tensor::from_f32(&[0.0, 1.5, 3.0], &[1, 3], Device::Igpu)?.with_requires_grad(true);
        let y_x1p_c = xlog1py(&ac2, &bc2)?;
        let y_x1p_g = xlog1py(&ag2, &bg2)?;
        y_x1p_c.sum_dims(&[], false)?.backward()?;
        y_x1p_g.sum_dims(&[], false)?.backward()?;
        assert_slice_close(
            &ag2.grad().expect("igpu xlog1py da").to_f64_vec()?,
            &ac2.grad().expect("cpu xlog1py da").to_f64_vec()?,
            1e-4,
            1e-4,
            "igpu.xlog1py.da",
        );
        assert_slice_close(
            &bg2.grad().expect("igpu xlog1py db").to_f64_vec()?,
            &bc2.grad().expect("cpu xlog1py db").to_f64_vec()?,
            1e-4,
            1e-4,
            "igpu.xlog1py.db",
        );

        // gammainc / gammaincc & zeta on iGPU
        let g_ac = Tensor::from_f32(&[1.5, 3.0], &[2, 1], Device::Cpu)?;
        let g_ag = Tensor::from_f32(&[1.5, 3.0], &[2, 1], Device::Igpu)?;
        let g_xc = Tensor::from_f32(&[0.5, 2.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);
        let g_xg = Tensor::from_f32(&[0.5, 2.0], &[1, 2], Device::Igpu)?.with_requires_grad(true);
        let inc_c = gammainc(&g_ac, &g_xc)?;
        let inc_g = gammainc(&g_ag, &g_xg)?;
        assert_slice_close(
            &inc_g.to_f64_vec()?,
            &inc_c.to_f64_vec()?,
            2e-4,
            2e-4,
            "igpu.gammainc.fwd",
        );
        inc_c.sum_dims(&[], false)?.backward()?;
        inc_g.sum_dims(&[], false)?.backward()?;
        assert_slice_close(
            &g_xg.grad().expect("igpu gammainc dx").to_f64_vec()?,
            &g_xc.grad().expect("cpu gammainc dx").to_f64_vec()?,
            2e-4,
            2e-4,
            "igpu.gammainc.dx",
        );

        let g_xc2 = Tensor::from_f32(&[0.5, 2.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);
        let g_xg2 = Tensor::from_f32(&[0.5, 2.0], &[1, 2], Device::Igpu)?.with_requires_grad(true);
        let incc_c = gammaincc(&g_ac, &g_xc2)?;
        let incc_g = gammaincc(&g_ag, &g_xg2)?;
        incc_c.sum_dims(&[], false)?.backward()?;
        incc_g.sum_dims(&[], false)?.backward()?;
        assert_slice_close(
            &g_xg2.grad().expect("igpu gammaincc dx").to_f64_vec()?,
            &g_xc2.grad().expect("cpu gammaincc dx").to_f64_vec()?,
            2e-4,
            2e-4,
            "igpu.gammaincc.dx",
        );

        let z_qc = Tensor::from_f32(&[1.0, 2.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);
        let z_qg = Tensor::from_f32(&[1.0, 2.0], &[1, 2], Device::Igpu)?.with_requires_grad(true);
        let z_c = zeta(&g_ac, &z_qc)?;
        let z_g = zeta(&g_ag, &z_qg)?;
        assert_slice_close(
            &z_g.to_f64_vec()?,
            &z_c.to_f64_vec()?,
            2e-4,
            2e-4,
            "igpu.zeta",
        );
        z_c.sum_dims(&[], false)?.backward()?;
        z_g.sum_dims(&[], false)?.backward()?;
        assert_slice_close(
            &z_qg.grad().expect("igpu zeta dq").to_f64_vec()?,
            &z_qc.grad().expect("cpu zeta dq").to_f64_vec()?,
            2e-4,
            2e-4,
            "igpu.zeta.dq",
        );

        // 3. All 6 orthogonal polynomials (forward + backward on iGPU)
        let poly_fns: &[(&str, BinaryTestFn)] = &[
            ("cheb_t", chebyshev_polynomial_t),
            ("cheb_u", chebyshev_polynomial_u),
            ("herm_h", hermite_polynomial_h),
            ("herm_he", hermite_polynomial_he),
            ("lag_l", laguerre_polynomial_l),
            ("leg_p", legendre_polynomial_p),
        ];
        let nc = Tensor::from_i32(&[0, 1, 2, 3], &[1, 4], Device::Cpu)?;
        let ng = Tensor::from_i32(&[0, 1, 2, 3], &[1, 4], Device::Igpu)?;
        for &(name, f) in poly_fns {
            let xc =
                Tensor::from_f32(&[-0.5, 0.5, 1.0], &[3, 1], Device::Cpu)?.with_requires_grad(true);
            let xg = Tensor::from_f32(&[-0.5, 0.5, 1.0], &[3, 1], Device::Igpu)?
                .with_requires_grad(true);
            let yc = f(&xc, &nc)?;
            let yg = f(&xg, &ng)?;
            assert_slice_close(
                &yg.to_f64_vec()?,
                &yc.to_f64_vec()?,
                2e-4,
                2e-4,
                &format!("igpu.{name}.fwd"),
            );
            yc.sum_dims(&[], false)?.backward()?;
            yg.sum_dims(&[], false)?.backward()?;
            assert_slice_close(
                &xg.grad().expect("igpu ortho dx").to_f64_vec()?,
                &xc.grad().expect("cpu ortho dx").to_f64_vec()?,
                2e-4,
                2e-4,
                &format!("igpu.{name}.bwd"),
            );
        }

        // 4. All 5 extended signal window functions on iGPU (F32, F16, BF16)
        for dt in [DType::F32, DType::F16, DType::BF16] {
            let tol = if dt == DType::F32 { 1e-5 } else { 2e-2 };
            assert_slice_close(
                &kaiser_window(9, false, 12.0, dt, Device::Igpu)?.to_f64_vec()?,
                &kaiser_window(9, false, 12.0, dt, Device::Cpu)?.to_f64_vec()?,
                tol,
                tol,
                &format!("igpu.kaiser({dt})"),
            );
            assert_slice_close(
                &signal_window_kaiser(9, 8.0, false, dt, Device::Igpu)?.to_f64_vec()?,
                &signal_window_kaiser(9, 8.0, false, dt, Device::Cpu)?.to_f64_vec()?,
                tol,
                tol,
                &format!("igpu.sig_kaiser({dt})"),
            );
            assert_slice_close(
                &signal_window_gaussian(9, 1.5, true, dt, Device::Igpu)?.to_f64_vec()?,
                &signal_window_gaussian(9, 1.5, true, dt, Device::Cpu)?.to_f64_vec()?,
                tol,
                tol,
                &format!("igpu.gaussian({dt})"),
            );
            assert_slice_close(
                &signal_window_cosine(9, false, dt, Device::Igpu)?.to_f64_vec()?,
                &signal_window_cosine(9, false, dt, Device::Cpu)?.to_f64_vec()?,
                tol,
                tol,
                &format!("igpu.cosine({dt})"),
            );
            assert_slice_close(
                &signal_window_exponential(9, Some(2.0), 1.5, false, dt, Device::Igpu)?
                    .to_f64_vec()?,
                &signal_window_exponential(9, Some(2.0), 1.5, false, dt, Device::Cpu)?
                    .to_f64_vec()?,
                tol,
                tol,
                &format!("igpu.exponential({dt})"),
            );
        }

        let fb_after = fire_backend::execution_stats().cpu_fallback_ops;
        let igpu_after = fire_backend::execution_stats().igpu_ops;
        println!(
            "special_windows iGPU stats: igpu_ops_delta={}, cpu_fallback_ops_delta={}",
            igpu_after - igpu_before,
            fb_after - fb_before
        );
        assert_eq!(
            fb_after - fb_before,
            0,
            "all iGPU special ops (fwd + bwd) and signal windows must execute with cpu_fallback_ops == 0"
        );
        assert!(igpu_after > igpu_before + 100);
        Ok(())
    }
}
