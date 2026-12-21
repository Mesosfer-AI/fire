//! Orthogonal polynomials (`fire.special`) and extended signal window functions
//! (`fire.kaiser_window`, `fire.signal.windows`).

use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::sync::Arc;

use fire_backend::dispatch_comp_special::{run_special_ortho_poly, OrthoPolyKind};
use fire_types::{DType, Device, FireError, FireResult};

use super::special_math::i0e;
use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::tensor::Tensor;

#[inline]
fn validate_window_dtype(op: &str, dtype: DType) -> FireResult<()> {
    if !dtype.is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}(): expected floating-point dtype, got {dtype}"
        )));
    }
    Ok(())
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
