//! Wave 11 Group 26A special math, FFT, spectral window, and masked tensor tails:
//! - Special unary tails (delegating to `fire_backend::run_dropin_special_unary` for zero-fallback
//!   OpenCL iGPU execution): [`modified_bessel_i0`], [`modified_bessel_i1`], [`modified_bessel_k0`],
//!   [`modified_bessel_k1`], [`scaled_modified_bessel_k0`], [`scaled_modified_bessel_k1`],
//!   [`spherical_bessel_j0`], [`airy_ai`]
//! - Chebyshev polynomial tails (delegating to `fire_backend::run_dropin_chebyshev`):
//!   [`chebyshev_polynomial_v`], [`chebyshev_polynomial_w`], [`shifted_chebyshev_polynomial_t`],
//!   [`shifted_chebyshev_polynomial_u`], [`shifted_chebyshev_polynomial_v`],
//!   [`shifted_chebyshev_polynomial_w`]
//! - Hermitian 2-D and N-D FFT tails: [`hfft2`], [`ihfft2`], [`hfftn`], [`ihfftn`]
//! - Spectral window tails: [`signal_window_general_cosine`], [`signal_window_nuttall`],
//!   [`signal_window_general_hamming`]
//! - Masked tensor tails: [`masked_median`], [`masked_logaddexp`]

use std::f64::consts::PI;
use std::sync::Arc;

use fire_backend::dispatch_comp_special::{run_special_ortho_poly, OrthoPolyKind};
use fire_backend::dispatch_dropin::{DropinChebKind, DropinSpecialUnaryOp};
use fire_backend::{run_dropin_chebyshev, run_dropin_special_unary};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::masked::MaskedTensor;
use crate::ops::complex_fft::{conj, irfft2, irfftn, rfft2, rfftn, FftNorm};
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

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

#[inline]
fn validate_degree_dtype(op: &str, dtype: DType) -> FireResult<()> {
    if dtype.is_floating_point()
        || matches!(
            dtype,
            DType::I8 | DType::U8 | DType::I32 | DType::I64 | DType::Bool
        )
    {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}: expected integer, Bool, or floating-point degree dtype, got {dtype}"
        )))
    }
}

/// Evaluates `d/dx P_n(x)` for `ChebyshevT` or `ChebyshevU` natively across CPU, iGPU, and Meta.
fn ortho_poly_deriv_native(kind: OrthoPolyKind, x: &Tensor, n: &Tensor) -> FireResult<Tensor> {
    let (out_shape, dp_buf) =
        Tensor::with_two_views(x, n, |vx, vn| run_special_ortho_poly(kind, vx, vn, true))?;
    Ok(Tensor::from_storage_buffer(dp_buf, out_shape, x.dtype()))
}

/// Normalizes an integer, `Bool`, or floating-point degree tensor `n` into a signed integer
/// degree tensor accepted by [`run_special_ortho_poly`], returning an optional `Bool` mask of
/// non-finite (`NaN`/`±Inf`) floating-point degrees whose derivative must propagate `NaN`.
fn normalize_degree_for_deriv(n: &Tensor) -> FireResult<(Tensor, Option<Tensor>)> {
    no_grad(|| {
        if n.dtype().is_floating_point() {
            let nonfinite = n.isnan()?.logical_or(&n.isinf()?)?;
            let is_neg = n.lt_scalar(0.0)?;
            let neg_one = Tensor::full_with_dtype(&[], -1.0, n.dtype(), n.device())?;
            let clamped = Tensor::where_cond(&nonfinite, &neg_one, n)?;
            let safe_f = Tensor::where_cond(&is_neg, &neg_one, &clamped)?;
            let target_int = if n.dtype() == DType::F64 {
                DType::I64
            } else {
                DType::I32
            };
            let n_int = safe_f.trunc()?.to_dtype(target_int)?;
            return Ok((n_int, Some(nonfinite)));
        }
        let n_int = if matches!(n.dtype(), DType::I32 | DType::I64) {
            n.clone()
        } else {
            n.to_dtype(DType::I32)?
        };
        Ok((n_int, None))
    })
}

/// Computes `n - 1` in signed integer dtype (`I32` or `I64`), keeping negative inputs
/// (including `i32::MIN` and `i64::MIN`) negative without underflow wraparound to `MAX`,
/// with zero OpenCL iGPU host fallback.
fn decrement_degree_signed(n: &Tensor) -> FireResult<Tensor> {
    no_grad(|| {
        let n_signed = if matches!(n.dtype(), DType::I32 | DType::I64) {
            n.clone()
        } else {
            n.to_dtype(DType::I32)?
        };
        let dt = n_signed.dtype();
        let dev = n_signed.device();
        let is_neg = crate::ops::dropin_factories_pred::signbit(&n_signed)?.to_dtype(dt)?;
        let one = Tensor::full_i64(&[], 1, dt, dev)?;
        let (step_shape, step_buf) =
            Tensor::with_two_views(&one, &is_neg, fire_backend::run_int_sub_wrap)?;
        let step = Tensor::from_storage_buffer(step_buf, step_shape, dt);
        let (out_shape, out_buf) =
            Tensor::with_two_views(&n_signed, &step, fire_backend::run_int_sub_wrap)?;
        Ok(Tensor::from_storage_buffer(out_buf, out_shape, dt))
    })
}

/// Reduces a `Bool` mask with logical OR over `dim` (or all axes when `dim` is `None`),
/// matching `mask.any(dim, keepdim)` with zero OpenCL iGPU CPU fallback.
fn reduce_mask_any(mask: &Tensor, dim: Option<isize>, keepdim: bool) -> FireResult<Tensor> {
    no_grad(|| {
        let dev = mask.device();
        if mask.rank() == 0 {
            if let Some(d) = dim {
                let _ = mask.shape().resolve_dim_or_scalar(d)?;
            }
            return mask.clone_tensor();
        }
        let one = Tensor::full_with_dtype(&[], 1.0, DType::F32, dev)?;
        let zero = Tensor::full_with_dtype(&[], 0.0, DType::F32, dev)?;
        let mf = Tensor::where_cond(mask, &one, &zero)?;
        let cnt = match dim {
            Some(d) => mf.sum_dim(d, keepdim)?,
            None => mf.sum_dims(&[], keepdim)?,
        };
        cnt.gt_scalar(0.0)
    })
}

// ============================================================================
// Autograd Backward Nodes (`SavedSlot` + `release_variables()`, zero iGPU fallback)
// ============================================================================

struct DropinSpecialUnaryBackward {
    op: DropinSpecialUnaryOp,
    state: SavedSlot<(Tensor, SavedTensor, Option<SavedTensor>)>,
}

impl GradNode for DropinSpecialUnaryBackward {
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
        let x_saved = saved_x.check_and_get()?;
        let grad_mode = is_grad_enabled();
        let x = if grad_mode { &x_orig } else { x_saved };

        let gx = match self.op {
            DropinSpecialUnaryOp::ModifiedBesselI0 => grad_output.mul(&modified_bessel_i1(x)?)?,
            DropinSpecialUnaryOp::ModifiedBesselI1 => {
                let y_saved = require_saved(&saved_y, "modified_bessel_i1")?;
                let is_small = x.abs()?.lt_scalar(1.0e-6)?;
                let zero = scalar_const_f64_like(0.0, x)?;
                let one = scalar_const_f64_like(1.0, x)?;
                let half = scalar_const_f64_like(0.5, x)?;
                let c2 = scalar_const_f64_like(0.1875, x)?;
                let x_small = Tensor::where_cond(&is_small, x, &zero)?;
                let x_large = Tensor::where_cond(&is_small, &one, x)?;
                // Near x = 0: I_1'(x) = 1/2 + (3/16) * x^2 + O(x^4)
                let small_deriv = half.add(&c2.mul(&x_small.square()?)?)?;
                let i1_large = if grad_mode {
                    modified_bessel_i1(&x_large)?
                } else {
                    y_saved.clone()
                };
                let large_deriv = modified_bessel_i0(&x_large)?.sub(&i1_large.div(&x_large)?)?;
                let deriv = Tensor::where_cond(&is_small, &small_deriv, &large_deriv)?;
                grad_output.mul(&deriv)?
            }
            DropinSpecialUnaryOp::ModifiedBesselK0 => {
                grad_output.mul(&modified_bessel_k1(x)?.neg()?)?
            }
            DropinSpecialUnaryOp::ModifiedBesselK1 => {
                let y_saved = require_saved(&saved_y, "modified_bessel_k1")?;
                let is_zero = x.eq_scalar(0.0)?;
                let zero = scalar_const_f64_like(0.0, x)?;
                let one = scalar_const_f64_like(1.0, x)?;
                let neg_inf = scalar_const_f64_like(f64::NEG_INFINITY, x)?;
                let x_safe = Tensor::where_cond(&is_zero, &one, x)?;
                let k1_safe = if grad_mode {
                    modified_bessel_k1(&x_safe)?
                } else {
                    Tensor::where_cond(&is_zero, &zero, y_saved)?
                };
                // K_1'(x) = -K_0(x) - K_1(x) / x
                let raw = modified_bessel_k0(&x_safe)?
                    .neg()?
                    .sub(&k1_safe.div(&x_safe)?)?;
                let deriv = Tensor::where_cond(&is_zero, &neg_inf, &raw)?;
                grad_output.mul(&deriv)?
            }
            DropinSpecialUnaryOp::ScaledModifiedBesselK0 => {
                let y_saved = require_saved(&saved_y, "scaled_modified_bessel_k0")?;
                let k0e = if grad_mode {
                    scaled_modified_bessel_k0(x)?
                } else {
                    y_saved.clone()
                };
                // d/dx (e^x K_0(x)) = e^x K_0(x) - e^x K_1(x)
                let deriv = k0e.sub(&scaled_modified_bessel_k1(x)?)?;
                grad_output.mul(&deriv)?
            }
            DropinSpecialUnaryOp::ScaledModifiedBesselK1 => {
                let y_saved = require_saved(&saved_y, "scaled_modified_bessel_k1")?;
                let is_zero = x.eq_scalar(0.0)?;
                let zero = scalar_const_f64_like(0.0, x)?;
                let one = scalar_const_f64_like(1.0, x)?;
                let neg_inf = scalar_const_f64_like(f64::NEG_INFINITY, x)?;
                let x_safe = Tensor::where_cond(&is_zero, &one, x)?;
                let k1e_safe = if grad_mode {
                    scaled_modified_bessel_k1(&x_safe)?
                } else {
                    Tensor::where_cond(&is_zero, &zero, y_saved)?
                };
                // d/dx (e^x K_1(x)) = k1e(x) - k0e(x) - k1e(x) / x
                let raw = k1e_safe
                    .sub(&scaled_modified_bessel_k0(&x_safe)?)?
                    .sub(&k1e_safe.div(&x_safe)?)?;
                let deriv = Tensor::where_cond(&is_zero, &neg_inf, &raw)?;
                grad_output.mul(&deriv)?
            }
            DropinSpecialUnaryOp::SphericalBesselJ0 => {
                // j_0(x) = sin(x) / x; j_0'(x) = (x*cos(x) - sin(x)) / x^2
                // Near x = 0: j_0'(x) = -x/3 + x^3/30 + O(x^5)
                let is_small = x.abs()?.lt_scalar(1.0e-4)?;
                let zero = scalar_const_f64_like(0.0, x)?;
                let one = scalar_const_f64_like(1.0, x)?;
                let x_small = Tensor::where_cond(&is_small, x, &zero)?;
                let x_large = Tensor::where_cond(&is_small, &one, x)?;

                let c1 = scalar_const_f64_like(-1.0 / 3.0, x)?;
                let c3 = scalar_const_f64_like(1.0 / 30.0, x)?;
                let small_deriv = x_small.mul(&c1.add(&c3.mul(&x_small.square()?)?)?)?;

                let large_deriv = x_large
                    .mul(&x_large.cos()?)?
                    .sub(&x_large.sin()?)?
                    .div(&x_large.square()?)?;
                let deriv = Tensor::where_cond(&is_small, &small_deriv, &large_deriv)?;
                grad_output.mul(&deriv)?
            }
            DropinSpecialUnaryOp::AiryAi => grad_output.mul(&airy_ai_prime(x)?)?,
            DropinSpecialUnaryOp::AiryAiPrime => {
                // Exact Airy ODE: Ai''(x) = x * Ai(x) for higher-order autograd.
                grad_output.mul(&x.mul(&airy_ai(x)?)?)?
            }
        };
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct DropinChebBackward {
    kind: DropinChebKind,
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for DropinChebBackward {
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
        let x_saved = saved_x.check_and_get()?;
        let n = saved_n.check_and_get()?;
        let x = if is_grad_enabled() { &x_orig } else { x_saved };

        let is_shifted = matches!(
            self.kind,
            DropinChebKind::ShiftedT
                | DropinChebKind::ShiftedU
                | DropinChebKind::ShiftedV
                | DropinChebKind::ShiftedW
        );
        let two = scalar_const_f64_like(2.0, x)?;
        let x_eval = if is_shifted {
            let one = scalar_const_f64_like(1.0, x)?;
            two.mul(x)?.sub(&one)?
        } else {
            x.clone()
        };

        let (n_int, nonfinite_n) = normalize_degree_for_deriv(n)?;

        // Exact division-free derivative identities:
        // - ShiftedT'(x) = 2 * T_n'(2x - 1)
        // - ShiftedU'(x) = 2 * U_n'(2x - 1)
        // - V_n(x) = U_n(x) - U_{n-1}(x) => V_n'(x) = U_n'(x) - U_{n-1}'(x)
        // - W_n(x) = U_n(x) + U_{n-1}(x) => W_n'(x) = U_n'(x) + U_{n-1}'(x)
        // - ShiftedV'(x) = 2 * (U_n'(2x - 1) - U_{n-1}'(2x - 1))
        // - ShiftedW'(x) = 2 * (U_n'(2x - 1) + U_{n-1}'(2x - 1))
        let dp = match self.kind {
            DropinChebKind::ShiftedT => {
                ortho_poly_deriv_native(OrthoPolyKind::ChebyshevT, &x_eval, &n_int)?.mul(&two)?
            }
            DropinChebKind::ShiftedU => {
                ortho_poly_deriv_native(OrthoPolyKind::ChebyshevU, &x_eval, &n_int)?.mul(&two)?
            }
            DropinChebKind::V => {
                let n_m1 = decrement_degree_signed(&n_int)?;
                let du_n = ortho_poly_deriv_native(OrthoPolyKind::ChebyshevU, &x_eval, &n_int)?;
                let du_m1 = ortho_poly_deriv_native(OrthoPolyKind::ChebyshevU, &x_eval, &n_m1)?;
                du_n.sub(&du_m1)?
            }
            DropinChebKind::W => {
                let n_m1 = decrement_degree_signed(&n_int)?;
                let du_n = ortho_poly_deriv_native(OrthoPolyKind::ChebyshevU, &x_eval, &n_int)?;
                let du_m1 = ortho_poly_deriv_native(OrthoPolyKind::ChebyshevU, &x_eval, &n_m1)?;
                du_n.add(&du_m1)?
            }
            DropinChebKind::ShiftedV => {
                let n_m1 = decrement_degree_signed(&n_int)?;
                let du_n = ortho_poly_deriv_native(OrthoPolyKind::ChebyshevU, &x_eval, &n_int)?;
                let du_m1 = ortho_poly_deriv_native(OrthoPolyKind::ChebyshevU, &x_eval, &n_m1)?;
                du_n.sub(&du_m1)?.mul(&two)?
            }
            DropinChebKind::ShiftedW => {
                let n_m1 = decrement_degree_signed(&n_int)?;
                let du_n = ortho_poly_deriv_native(OrthoPolyKind::ChebyshevU, &x_eval, &n_int)?;
                let du_m1 = ortho_poly_deriv_native(OrthoPolyKind::ChebyshevU, &x_eval, &n_m1)?;
                du_n.add(&du_m1)?.mul(&two)?
            }
        };
        let dp = if let Some(nf_mask) = nonfinite_n {
            let nan_t = scalar_const_f64_like(f64::NAN, &dp)?;
            Tensor::where_cond(&nf_mask, &nan_t, &dp)?
        } else {
            dp
        };

        let raw_gx = grad_output.mul(&dp)?;
        let gx = reduce_grad_to_shape(&raw_gx, x_orig.shape())?;
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Attaches a zero-gradient dependency on `dep` to constant `out` when autograd is active.
fn attach_zero_grad_dep(out: &Tensor, dep: &Tensor) -> FireResult<Tensor> {
    if !is_grad_enabled() || !dep.requires_grad() {
        return Ok(out.clone());
    }
    let zero = Tensor::full_with_dtype(&[], 0.0, dep.dtype(), dep.device())?;
    let dep_zero = if dep.rank() == 0 {
        dep.mul(&zero)?
    } else {
        dep.sum_dims(&[], false)?.mul(&zero)?
    };
    out.add(&dep_zero)
}

// ============================================================================
// Internal Dispatch Helpers
// ============================================================================

fn apply_dropin_special_unary(x: &Tensor, op: DropinSpecialUnaryOp) -> FireResult<Tensor> {
    validate_float_dtype("dropin_special_unary", x)?;
    let out_buf = x.with_view(|vx| run_dropin_special_unary(op, vx))?;
    let raw_out = Tensor::from_storage_buffer(out_buf, x.shape().clone(), x.dtype());
    if !is_grad_enabled() || !x.requires_grad() {
        return Ok(raw_out);
    }
    let save_out = matches!(
        op,
        DropinSpecialUnaryOp::ModifiedBesselI1
            | DropinSpecialUnaryOp::ModifiedBesselK1
            | DropinSpecialUnaryOp::ScaledModifiedBesselK0
            | DropinSpecialUnaryOp::ScaledModifiedBesselK1
    );
    let saved_y = if save_out {
        Some(SavedTensor::save(&raw_out)?)
    } else {
        None
    };
    let node = DropinSpecialUnaryBackward {
        op,
        state: SavedSlot::new((x.clone(), SavedTensor::save(x)?, saved_y)),
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
}

fn apply_dropin_chebyshev(kind: DropinChebKind, x: &Tensor, n: &Tensor) -> FireResult<Tensor> {
    validate_same_device("dropin_chebyshev", x, n)?;
    validate_float_dtype("dropin_chebyshev", x)?;
    validate_degree_dtype("dropin_chebyshev", n.dtype())?;
    let out_shape = Shape::broadcast(x.shape(), n.shape())?;
    let out_buf = Tensor::with_two_views(x, n, |vx, vn| {
        run_dropin_chebyshev(kind, vx, vn, &out_shape)
    })?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(DropinChebBackward {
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
// 1. Special Math Tails (`fire.special`)
// ============================================================================

/// Modified Bessel function of the first kind, order 0 (`I_0(x)`), matching
/// `torch.special.modified_bessel_i0`.
pub fn modified_bessel_i0(x: &Tensor) -> FireResult<Tensor> {
    apply_dropin_special_unary(x, DropinSpecialUnaryOp::ModifiedBesselI0)
}

/// Modified Bessel function of the first kind, order 1 (`I_1(x)`), matching
/// `torch.special.modified_bessel_i1`.
pub fn modified_bessel_i1(x: &Tensor) -> FireResult<Tensor> {
    apply_dropin_special_unary(x, DropinSpecialUnaryOp::ModifiedBesselI1)
}

/// Modified Bessel function of the second kind, order 0 (`K_0(x)`), matching
/// `torch.special.modified_bessel_k0`.
pub fn modified_bessel_k0(x: &Tensor) -> FireResult<Tensor> {
    apply_dropin_special_unary(x, DropinSpecialUnaryOp::ModifiedBesselK0)
}

/// Modified Bessel function of the second kind, order 1 (`K_1(x)`), matching
/// `torch.special.modified_bessel_k1`.
pub fn modified_bessel_k1(x: &Tensor) -> FireResult<Tensor> {
    apply_dropin_special_unary(x, DropinSpecialUnaryOp::ModifiedBesselK1)
}

/// Exponentially scaled modified Bessel function of the second kind, order 0
/// (`exp(x) * K_0(x)`), matching `torch.special.scaled_modified_bessel_k0`.
pub fn scaled_modified_bessel_k0(x: &Tensor) -> FireResult<Tensor> {
    apply_dropin_special_unary(x, DropinSpecialUnaryOp::ScaledModifiedBesselK0)
}

/// Exponentially scaled modified Bessel function of the second kind, order 1
/// (`exp(x) * K_1(x)`), matching `torch.special.scaled_modified_bessel_k1`.
pub fn scaled_modified_bessel_k1(x: &Tensor) -> FireResult<Tensor> {
    apply_dropin_special_unary(x, DropinSpecialUnaryOp::ScaledModifiedBesselK1)
}

/// Spherical Bessel function of the first kind, order 0 (`j_0(x) = sin(x) / x`), matching
/// `torch.special.spherical_bessel_j0`.
pub fn spherical_bessel_j0(x: &Tensor) -> FireResult<Tensor> {
    apply_dropin_special_unary(x, DropinSpecialUnaryOp::SphericalBesselJ0)
}

/// Airy function of the first kind `Ai(x)`, matching `torch.special.airy_ai`.
pub fn airy_ai(x: &Tensor) -> FireResult<Tensor> {
    apply_dropin_special_unary(x, DropinSpecialUnaryOp::AiryAi)
}

/// Derivative of the Airy function of the first kind `Ai'(x)`, with exact Airy ODE backward
/// `Ai''(x) = x * Ai(x)` for higher-order differentiation.
pub fn airy_ai_prime(x: &Tensor) -> FireResult<Tensor> {
    apply_dropin_special_unary(x, DropinSpecialUnaryOp::AiryAiPrime)
}

/// Chebyshev polynomial of the third kind `V_n(x)`, matching
/// `torch.special.chebyshev_polynomial_v`.
pub fn chebyshev_polynomial_v(x: &Tensor, n: &Tensor) -> FireResult<Tensor> {
    apply_dropin_chebyshev(DropinChebKind::V, x, n)
}

/// Chebyshev polynomial of the fourth kind `W_n(x)`, matching
/// `torch.special.chebyshev_polynomial_w`.
pub fn chebyshev_polynomial_w(x: &Tensor, n: &Tensor) -> FireResult<Tensor> {
    apply_dropin_chebyshev(DropinChebKind::W, x, n)
}

/// Shifted Chebyshev polynomial of the first kind `T_n^*(x) = T_n(2x - 1)`, matching
/// `torch.special.shifted_chebyshev_polynomial_t`.
pub fn shifted_chebyshev_polynomial_t(x: &Tensor, n: &Tensor) -> FireResult<Tensor> {
    apply_dropin_chebyshev(DropinChebKind::ShiftedT, x, n)
}

/// Shifted Chebyshev polynomial of the second kind `U_n^*(x) = U_n(2x - 1)`, matching
/// `torch.special.shifted_chebyshev_polynomial_u`.
pub fn shifted_chebyshev_polynomial_u(x: &Tensor, n: &Tensor) -> FireResult<Tensor> {
    apply_dropin_chebyshev(DropinChebKind::ShiftedU, x, n)
}

/// Shifted Chebyshev polynomial of the third kind `V_n^*(x) = V_n(2x - 1)`, matching
/// `torch.special.shifted_chebyshev_polynomial_v`.
pub fn shifted_chebyshev_polynomial_v(x: &Tensor, n: &Tensor) -> FireResult<Tensor> {
    apply_dropin_chebyshev(DropinChebKind::ShiftedV, x, n)
}

/// Shifted Chebyshev polynomial of the fourth kind `W_n^*(x) = W_n(2x - 1)`, matching
/// `torch.special.shifted_chebyshev_polynomial_w`.
pub fn shifted_chebyshev_polynomial_w(x: &Tensor, n: &Tensor) -> FireResult<Tensor> {
    apply_dropin_chebyshev(DropinChebKind::ShiftedW, x, n)
}

// ============================================================================
// 2. Hermitian 2-D and N-D FFT Tails (`fire.fft`)
// ============================================================================

/// 2-D FFT of a Hermitian-symmetric signal producing a real output (defaults to `dim = [-2, -1]`),
/// using the exact duality `hfft2(x, s, dim, norm) = irfft2(conj(x), s, dim, norm.opposite())`,
/// matching `torch.fft.hfft2`.
pub fn hfft2(
    input: &Tensor,
    s: Option<[usize; 2]>,
    dim: Option<[isize; 2]>,
    norm: FftNorm,
) -> FireResult<Tensor> {
    irfft2(&conj(input)?, s, dim, norm.opposite())
}

/// 2-D inverse Hermitian FFT mapping a real signal to its one-sided Hermitian spectrum (defaults
/// to `dim = [-2, -1]`), using `ihfft2(x, s, dim, norm) = conj(rfft2(x, s, dim, norm.opposite()))`,
/// matching `torch.fft.ihfft2`.
pub fn ihfft2(
    input: &Tensor,
    s: Option<[usize; 2]>,
    dim: Option<[isize; 2]>,
    norm: FftNorm,
) -> FireResult<Tensor> {
    conj(&rfft2(input, s, dim, norm.opposite())?)
}

/// N-D FFT of a Hermitian-symmetric signal producing a real output, using the exact duality
/// `hfftn(x, s, dim, norm) = irfftn(conj(x), s, dim, norm.opposite())`, matching
/// `torch.fft.hfftn`.
pub fn hfftn(
    input: &Tensor,
    s: Option<&[usize]>,
    dim: Option<&[isize]>,
    norm: FftNorm,
) -> FireResult<Tensor> {
    irfftn(&conj(input)?, s, dim, norm.opposite())
}

/// N-D inverse Hermitian FFT mapping a real signal to its one-sided Hermitian spectrum, using
/// `ihfftn(x, s, dim, norm) = conj(rfftn(x, s, dim, norm.opposite()))`, matching
/// `torch.fft.ihfftn`.
pub fn ihfftn(
    input: &Tensor,
    s: Option<&[usize]>,
    dim: Option<&[isize]>,
    norm: FftNorm,
) -> FireResult<Tensor> {
    conj(&rfftn(input, s, dim, norm.opposite())?)
}

// ============================================================================
// 3. Signal Window Tails (`fire.signal.windows`)
// ============================================================================

/// Nuttall 4-term continuous-first-derivative Blackman-Harris window coefficients.
const NUTTALL_COEFFS: [f64; 4] = [0.3635819, 0.4891775, 0.1365995, 0.0106411];

/// General cosine window `w[n] = sum_{k=0}^{len(a)-1} (-1)^k * a[k] * cos(2*pi*k*n / denom)` where
/// `denom = m - 1` if `sym` else `m`, matching `torch.signal.windows.general_cosine`.
///
/// Runs natively across CPU, OpenCL iGPU (`cpu_fallback_ops == 0`), and Meta.
pub fn signal_window_general_cosine(
    m: usize,
    a: &[f64],
    sym: bool,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    validate_window_dtype("signal_window_general_cosine", dtype)?;
    if a.is_empty() {
        return Err(FireError::InvalidArgument(
            "signal_window_general_cosine(): coefficient slice `a` must be non-empty".into(),
        ));
    }
    if m == 0 {
        return Tensor::zeros(&[0], dtype, device);
    }
    if m == 1 {
        return Tensor::ones(&[1], dtype, device);
    }
    no_grad(|| {
        let n = Tensor::arange(0.0, m as f64, 1.0, dtype, device)?;
        let denom = if sym { (m - 1) as f64 } else { m as f64 };
        let base_step = 2.0 * PI / denom;
        let mut acc = Tensor::full_with_dtype(&[m], a[0], dtype, device)?;
        for (k, &ak) in a.iter().enumerate().skip(1) {
            let sign = if k % 2 == 1 { -1.0 } else { 1.0 };
            let coeff = Tensor::full_with_dtype(&[1], sign * ak, dtype, device)?;
            let freq = Tensor::full_with_dtype(&[1], base_step * (k as f64), dtype, device)?;
            let term = n.mul(&freq)?.cos()?.mul(&coeff)?;
            acc = acc.add(&term)?;
        }
        Ok(acc)
    })
}

/// Nuttall 4-term minimum-sidelobe window, matching `torch.signal.windows.nuttall`.
pub fn signal_window_nuttall(
    m: usize,
    sym: bool,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    signal_window_general_cosine(m, &NUTTALL_COEFFS, sym, dtype, device)
}

/// General Hamming window `alpha - (1 - alpha) * cos(2*pi*n / denom)`, matching
/// `torch.signal.windows.general_hamming`.
pub fn signal_window_general_hamming(
    m: usize,
    alpha: f64,
    sym: bool,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    signal_window_general_cosine(m, &[alpha, 1.0 - alpha], sym, dtype, device)
}

// ============================================================================
// 4. Masked Tensor Tails (`fire.masked`)
// ============================================================================

/// Computes the masked lower median over `dim` (or all elements when `dim` is `None`), masking out
/// `false` entries with `NaN`, evaluating `nanmedian` / `nanmedian_dim`, setting the output mask
/// to `mask.any(dim, keepdim)`, and replacing masked-out (`!out_mask`) output slots with `0.0`,
/// matching `torch.masked.median`.
pub fn masked_median(
    input: &Tensor,
    mask: &Tensor,
    dim: Option<isize>,
    keepdim: bool,
) -> FireResult<MaskedTensor> {
    validate_float_dtype("masked_median", input)?;
    validate_same_device("masked_median", input, mask)?;
    if mask.dtype() != DType::Bool {
        return Err(FireError::DTypeMismatch(format!(
            "masked_median: mask must have dtype Bool, got {}",
            mask.dtype()
        )));
    }

    let common = Shape::broadcast(input.shape(), mask.shape())?;
    let x_exp = if input.shape() == &common {
        input.clone()
    } else {
        input.expand(common.dims())?
    };
    let m_exp = if mask.shape() == &common {
        mask.clone()
    } else {
        mask.expand(common.dims())?
    };

    let dt = x_exp.dtype();
    let dev = x_exp.device();
    let out_mask = reduce_mask_any(&m_exp, dim, keepdim)?;

    if dev == Device::Meta {
        let out_data = Tensor::zeros(out_mask.dims(), dt, Device::Meta)?;
        let out_data = attach_zero_grad_dep(&out_data, &x_exp)?;
        return MaskedTensor::new(out_data, out_mask);
    }

    let zero_scalar = Tensor::full_with_dtype(&[], 0.0, dt, dev)?;
    let nan_scalar = Tensor::full_with_dtype(&[], f64::NAN, dt, dev)?;
    let masked_x = Tensor::where_cond(&m_exp, &x_exp, &nan_scalar)?;

    if masked_x.rank() == 0 {
        let out_data = Tensor::where_cond(&out_mask, &masked_x, &zero_scalar)?;
        return MaskedTensor::new(out_data, out_mask);
    }

    let med = match dim {
        Some(d) => {
            let ax = masked_x.shape().resolve_dim(d)?;
            if masked_x.dims()[ax] == 0 || masked_x.numel() == 0 {
                let z = Tensor::zeros(out_mask.dims(), dt, dev)?;
                attach_zero_grad_dep(&z, &masked_x)?
            } else {
                masked_x.nanmedian_dim(ax as isize, keepdim)?.0
            }
        }
        None => {
            if masked_x.numel() == 0 {
                let z = Tensor::zeros(out_mask.dims(), dt, dev)?;
                attach_zero_grad_dep(&z, &masked_x)?
            } else {
                let flat = masked_x.reshape(&[masked_x.numel()])?;
                let v = flat.nanmedian_dim(0, true)?.0;
                v.reshape(out_mask.dims())?
            }
        }
    };

    let out_data = Tensor::where_cond(&out_mask, &med, &zero_scalar)?;
    MaskedTensor::new(out_data, out_mask)
}

/// Computes numerically stable elementwise `log(exp(a) + exp(b))` on two [`MaskedTensor`]s with
/// intersected mask `a.mask & b.mask` and masked-out positions filled with `0.0` (`NaN`-isolated
/// backward and zero OpenCL iGPU CPU fallback), matching `torch.masked` `logaddexp`.
pub fn masked_logaddexp(a: &MaskedTensor, b: &MaskedTensor) -> FireResult<MaskedTensor> {
    validate_same_device("masked_logaddexp", a.data(), b.data())?;
    validate_same_dtype("masked_logaddexp", a.data(), b.data())?;
    validate_float_dtype("masked_logaddexp", a.data())?;

    let out_mask = no_grad(|| a.mask().logical_and(b.mask()))?;
    let common = out_mask.shape();
    let a_exp = if a.shape() == common {
        a.data().clone()
    } else {
        a.data().expand(common.dims())?
    };
    let b_exp = if b.shape() == common {
        b.data().clone()
    } else {
        b.data().expand(common.dims())?
    };

    let dt = a.dtype();
    let dev = a.device();
    let zero = Tensor::full_with_dtype(&[], 0.0, dt, dev)?;
    let a_safe = Tensor::where_cond(&out_mask, &a_exp, &zero)?;
    let b_safe = Tensor::where_cond(&out_mask, &b_exp, &zero)?;

    let both_neginf = no_grad(|| a_safe.isneginf()?.logical_and(&b_safe.isneginf()?))?;
    let a_clean = Tensor::where_cond(&both_neginf, &zero, &a_safe)?;
    let b_clean = Tensor::where_cond(&both_neginf, &zero, &b_safe)?;
    let lae_clean = a_clean.logaddexp(&b_clean)?;
    let neginf = Tensor::full_with_dtype(&[], f64::NEG_INFINITY, dt, dev)?;
    let lae = Tensor::where_cond(&both_neginf, &neginf, &lae_clean)?;
    let out_data = Tensor::where_cond(&out_mask, &lae, &zero)?;
    MaskedTensor::new(out_data, out_mask)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::{grad, grad_ext};
    use crate::ops::gradcheck::{gradcheck, GradcheckConfig};

    fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            if e.is_nan() {
                assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
            } else if e.is_infinite() {
                assert_eq!(g, e, "{label}[{i}]: expected {e}, got {g}");
            } else {
                assert!(
                    (g - e).abs() <= tol,
                    "{label}[{i}]: got {g:.12e}, expected {e:.12e}, diff={:.3e}, tol={tol:.3e}",
                    (g - e).abs()
                );
            }
        }
    }

    #[test]
    fn special_tails_and_chebyshev_gradcheck() -> FireResult<()> {
        let cfg = GradcheckConfig::default();
        let x_pos = Tensor::from_f64(&[0.4, 1.0, 2.5], &[3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|xs| modified_bessel_i0(&xs[0]), &[&x_pos], cfg)?;
        gradcheck(|xs| modified_bessel_i1(&xs[0]), &[&x_pos], cfg)?;
        gradcheck(|xs| modified_bessel_k0(&xs[0]), &[&x_pos], cfg)?;
        gradcheck(|xs| modified_bessel_k1(&xs[0]), &[&x_pos], cfg)?;
        gradcheck(|xs| scaled_modified_bessel_k0(&xs[0]), &[&x_pos], cfg)?;
        gradcheck(|xs| scaled_modified_bessel_k1(&xs[0]), &[&x_pos], cfg)?;
        gradcheck(|xs| spherical_bessel_j0(&xs[0]), &[&x_pos], cfg)?;
        gradcheck(|xs| airy_ai(&xs[0]), &[&x_pos], cfg)?;

        let x_ch =
            Tensor::from_f64(&[-0.6, 0.25, 0.9], &[3, 1], Device::Cpu)?.with_requires_grad(true);
        let n_ch = Tensor::from_i32(&[0, 1, 2, 3, 4], &[1, 5], Device::Cpu)?;
        gradcheck(
            |xs| chebyshev_polynomial_v(&xs[0], &xs[1]),
            &[&x_ch, &n_ch],
            cfg,
        )?;
        gradcheck(
            |xs| chebyshev_polynomial_w(&xs[0], &xs[1]),
            &[&x_ch, &n_ch],
            cfg,
        )?;
        gradcheck(
            |xs| shifted_chebyshev_polynomial_t(&xs[0], &xs[1]),
            &[&x_ch, &n_ch],
            cfg,
        )?;
        gradcheck(
            |xs| shifted_chebyshev_polynomial_u(&xs[0], &xs[1]),
            &[&x_ch, &n_ch],
            cfg,
        )?;
        gradcheck(
            |xs| shifted_chebyshev_polynomial_v(&xs[0], &xs[1]),
            &[&x_ch, &n_ch],
            cfg,
        )?;
        gradcheck(
            |xs| shifted_chebyshev_polynomial_w(&xs[0], &xs[1]),
            &[&x_ch, &n_ch],
            cfg,
        )?;
        Ok(())
    }

    #[test]
    fn hfft2_ihfft2_hfftn_ihfftn_roundtrip_and_norms() -> FireResult<()> {
        let vals: Vec<f64> = (0..24).map(|i| ((i as f64) * 0.37).sin()).collect();
        let x2 = Tensor::from_f64(&vals, &[4, 6], Device::Cpu)?;
        for norm in [FftNorm::Backward, FftNorm::Ortho, FftNorm::Forward] {
            let spec = ihfft2(&x2, None, None, norm)?;
            assert_eq!(spec.dims(), &[4, 4]);
            let back = hfft2(&spec, Some([4, 6]), None, norm)?;
            assert_eq!(back.dims(), &[4, 6]);
            assert_close_f64("hfft2.roundtrip", &back.to_f64_vec()?, &vals, 1e-12);
        }

        let x3 = Tensor::from_f64(&vals, &[2, 3, 4], Device::Cpu)?;
        for norm in [FftNorm::Backward, FftNorm::Ortho, FftNorm::Forward] {
            let spec = ihfftn(&x3, None, None, norm)?;
            assert_eq!(spec.dims(), &[2, 3, 3]);
            let back = hfftn(&spec, Some(&[2, 3, 4]), None, norm)?;
            assert_eq!(back.dims(), &[2, 3, 4]);
            assert_close_f64("hfftn.roundtrip", &back.to_f64_vec()?, &vals, 1e-12);
        }
        Ok(())
    }

    #[test]
    fn signal_windows_general_cosine_nuttall_general_hamming() -> FireResult<()> {
        assert_eq!(
            signal_window_general_cosine(0, &[1.0], true, DType::F64, Device::Cpu)?.dims(),
            &[0]
        );
        assert_close_f64(
            "gc.m1",
            &signal_window_general_cosine(1, &[0.5, 0.5], true, DType::F64, Device::Cpu)?
                .to_f64_vec()?,
            &[1.0],
            1e-15,
        );

        let nut = signal_window_nuttall(5, true, DType::F64, Device::Cpu)?.to_f64_vec()?;
        assert_close_f64("nuttall[0]", &[nut[0]], &[0.0003628], 1e-7);
        assert_close_f64("nuttall[2]", &[nut[2]], &[1.0], 1e-12);
        assert_close_f64("nuttall.sym", &[nut[0], nut[1]], &[nut[4], nut[3]], 1e-14);

        let gh =
            signal_window_general_hamming(4, 0.54, true, DType::F64, Device::Cpu)?.to_f64_vec()?;
        assert_close_f64("gh[0]", &[gh[0]], &[0.08], 1e-14);
        assert_close_f64("gh.sym", &[gh[0], gh[1]], &[gh[3], gh[2]], 1e-14);
        Ok(())
    }

    #[test]
    fn masked_median_and_masked_logaddexp_nan_isolation() -> FireResult<()> {
        let data = Tensor::from_f64(
            &[10.0, f64::NAN, 2.0, 6.0, f64::NAN, f64::INFINITY, 1.0, 5.0],
            &[2, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let mask = Tensor::from_bool(
            &[true, false, true, true, false, false, false, false],
            &[2, 4],
            Device::Cpu,
        )?;
        let med = masked_median(&data, &mask, Some(1), false)?;
        assert_eq!(med.mask().to_bool_vec()?, vec![true, false]);
        // Row 0 valid elements: [10.0, 2.0, 6.0] -> sorted [2.0, 6.0, 10.0] -> median 6.0
        // Row 1 all masked -> mask false, data replaced with 0.0
        assert_close_f64(
            "masked_median",
            &med.data().to_f64_vec()?,
            &[6.0, 0.0],
            1e-14,
        );

        // Verify NaN-safe backward through masked_median
        let loss = med.data().sum_dims(&[], false)?;
        let gx = grad(&[&loss], &[&data], None, false, false)?[0]
            .as_ref()
            .ok_or_else(|| FireError::BackendError("missing masked_median grad".into()))?
            .to_f64_vec()?;
        assert_close_f64(
            "masked_median.grad",
            &gx,
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            1e-14,
        );

        // Global masked_median (dim = None)
        let med_all = masked_median(&data, &mask, None, false)?;
        assert_eq!(med_all.dims(), &[] as &[usize]);
        assert_eq!(med_all.mask().to_bool_vec()?, vec![true]);
        assert_close_f64(
            "masked_median.all",
            &med_all.data().to_f64_vec()?,
            &[6.0],
            1e-14,
        );

        // masked_logaddexp with NaN at masked slots & -inf/-inf
        let a_data = Tensor::from_f64(&[1.0, f64::NAN, f64::NEG_INFINITY, 2.0], &[4], Device::Cpu)?
            .with_requires_grad(true);
        let a_mask = Tensor::from_bool(&[true, false, true, true], &[4], Device::Cpu)?;
        let b_data = Tensor::from_f64(&[2.0, 3.0, f64::NEG_INFINITY, f64::NAN], &[4], Device::Cpu)?
            .with_requires_grad(true);
        let b_mask = Tensor::from_bool(&[true, true, true, false], &[4], Device::Cpu)?;

        let mt_a = MaskedTensor::new(a_data.clone(), a_mask)?;
        let mt_b = MaskedTensor::new(b_data.clone(), b_mask)?;
        let res = masked_logaddexp(&mt_a, &mt_b)?;
        assert_eq!(res.mask().to_bool_vec()?, vec![true, false, true, false]);
        let expected0 = (1.0f64.exp() + 2.0f64.exp()).ln();
        assert_close_f64(
            "masked_logaddexp",
            &res.data().to_f64_vec()?,
            &[expected0, 0.0, f64::NEG_INFINITY, 0.0],
            1e-13,
        );
        Ok(())
    }

    #[test]
    fn wave11_remediation_airy_ode_masked_median_all_nan_meta_and_cheb_edge_degrees(
    ) -> FireResult<()> {
        // M8: analytical Airy Ai'(x) backward and exact 2nd-order Airy ODE Ai''(x) = x * Ai(x)
        let x =
            Tensor::from_f64(&[-2.5, 0.0, 1.5, 3.0], &[4], Device::Cpu)?.with_requires_grad(true);
        let y = airy_ai(&x)?;
        let g1 = grad_ext(
            &[y.sum_dims(&[], false)?],
            std::slice::from_ref(&x),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing airy_ai first grad".into()))?;
        assert!(g1.requires_grad());
        let g1_vals = g1.to_f64_vec()?;
        // Exact Ai'(0) = -3^(-1/3) / Gamma(1/3) = -0.2588194037928068
        assert_close_f64(
            "airy_ai_prime(0)",
            &[g1_vals[1]],
            &[-0.258_819_403_792_806_8],
            1e-12,
        );
        let direct_prime = airy_ai_prime(&x)?.to_f64_vec()?;
        assert_close_f64("airy_ai.g1_vs_prime", &g1_vals, &direct_prime, 1e-13);

        let g2 = grad_ext(
            &[g1.sum_dims(&[], false)?],
            std::slice::from_ref(&x),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing airy_ai second grad".into()))?;
        let expected_g2 = x.mul(&y)?.to_f64_vec()?;
        assert_close_f64("airy_ode.ai''=x*ai", &g2.to_f64_vec()?, &expected_g2, 1e-12);

        let cfg = GradcheckConfig::default();
        gradcheck(|xs| airy_ai_prime(&xs[0]), &[&x], cfg)?;

        // M9: masked_median on all-NaN unmasked slice never scatters grad to dummy index 0
        let data = Tensor::from_f64(
            &[10.0, 2.0, 6.0, f64::NAN, f64::NAN, f64::NAN],
            &[2, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let mask = Tensor::from_bool(&[true, true, true, true, true, true], &[2, 3], Device::Cpu)?;
        let med = masked_median(&data, &mask, Some(1), false)?;
        assert_eq!(med.mask().to_bool_vec()?, vec![true, true]);
        let med_vals = med.data().to_f64_vec()?;
        assert_close_f64("masked_median.row0", &[med_vals[0]], &[6.0], 1e-14);
        assert!(med_vals[1].is_nan());
        let gx = grad(
            &[&med.data().sum_dims(&[], false)?],
            &[&data],
            None,
            false,
            false,
        )?[0]
            .as_ref()
            .ok_or_else(|| FireError::BackendError("missing all-NaN masked_median grad".into()))?
            .to_f64_vec()?;
        assert_close_f64(
            "masked_median.all_nan_grad",
            &gx,
            &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            1e-14,
        );

        // M9: masked_median preserves autograd graph on Device::Meta
        let meta_x = Tensor::zeros(&[2, 3], DType::F32, Device::Meta)?.with_requires_grad(true);
        let meta_m = Tensor::zeros(&[2, 3], DType::Bool, Device::Meta)?;
        let meta_med = masked_median(&meta_x, &meta_m, Some(1), false)?;
        assert!(meta_med.data().requires_grad());

        // Minor #5: Chebyshev tails accept floating-point degree n (forward & backward)
        let xc = Tensor::from_f64(&[0.5], &[1], Device::Cpu)?.with_requires_grad(true);
        let nf = Tensor::from_f64(&[2.0, 2.5, -0.5], &[3], Device::Cpu)?;
        let cv = chebyshev_polynomial_v(&xc, &nf)?;
        assert_close_f64(
            "cheb_v.float_n",
            &cv.to_f64_vec()?,
            &[-1.0, -1.0, 0.0],
            1e-13,
        );
        gradcheck(|xs| chebyshev_polynomial_v(&xs[0], &nf), &[&xc], cfg)?;
        let nf_nan = Tensor::from_f64(&[f64::NAN], &[1], Device::Cpu)?;
        let cv_nan = chebyshev_polynomial_v(&xc, &nf_nan)?;
        assert!(cv_nan.to_f64_vec()?[0].is_nan());
        let g_nan = grad(&[&cv_nan.sum_dims(&[], false)?], &[&xc], None, false, false)?[0]
            .as_ref()
            .ok_or_else(|| FireError::BackendError("missing cheb NaN grad".into()))?
            .to_f64_vec()?;
        assert!(g_nan[0].is_nan());

        // Minor #9: decrement_degree_signed does not wrap i32::MIN / i64::MIN to MAX
        let n_i32_min = Tensor::from_i32(&[i32::MIN, -1, 0, 2], &[4], Device::Cpu)?;
        let dec32 = decrement_degree_signed(&n_i32_min)?.to_i32_vec()?;
        assert!(dec32[0] < 0 && dec32[1] < 0 && dec32[2] == -1 && dec32[3] == 1);

        let n_i64_min = Tensor::from_i64(&[i64::MIN, -1, 0, 2], &[4], Device::Cpu)?;
        let dec64 = decrement_degree_signed(&n_i64_min)?.to_i64_vec()?;
        assert!(dec64[0] < 0 && dec64[1] < 0 && dec64[2] == -1 && dec64[3] == 1);

        let x_min = Tensor::from_f64(&[0.5], &[1], Device::Cpu)?.with_requires_grad(true);
        let n_only_min = Tensor::from_i64(&[i64::MIN], &[1], Device::Cpu)?;
        let cv_min = chebyshev_polynomial_v(&x_min, &n_only_min)?;
        assert_close_f64("cheb_v.i64_min", &cv_min.to_f64_vec()?, &[0.0], 0.0);
        let g_min = grad(
            &[&cv_min.sum_dims(&[], false)?],
            &[&x_min],
            None,
            false,
            false,
        )?[0]
            .as_ref()
            .ok_or_else(|| FireError::BackendError("missing cheb i64::MIN grad".into()))?
            .to_f64_vec()?;
        assert_close_f64("cheb_v.i64_min.grad", &g_min, &[0.0], 0.0);
        Ok(())
    }
}
