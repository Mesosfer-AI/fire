//! Bijective transforms, parameter/support [`Constraint`]s, [`biject_to`]/[`transform_to`],
//! and [`TransformedDistribution`] matching PyTorch 2.14.1 (`torch.distributions.transforms`
//! and `torch.distributions.constraints`).

use std::f64::consts::LN_2;
use std::sync::Arc;

use fire_tensor::ops::special_windows::logit;
use fire_tensor::{no_grad, CompareOp, Tensor};
use fire_types::{finfo, DType, Device, FireError, FireResult, Generator, Shape};

use crate::continuous::Distribution;
use crate::discrete_mv::cholesky_lower;
use crate::kl::AnyDistribution;
use crate::special::{
    f64_vec_to_tensor, scalar_like, softplus_tensor, validate_float_tensor,
    validate_same_float_pair,
};

// ---------------------------------------------------------------------------
// Internal helpers shared with extended.rs
// ---------------------------------------------------------------------------

/// Sums the rightmost `dim` dimensions of `value` (returns `value.clone()` when `dim == 0`).
pub(crate) fn sum_rightmost(value: &Tensor, dim: usize) -> FireResult<Tensor> {
    if dim == 0 {
        return Ok(value.clone());
    }
    let rank = value.rank();
    if dim > rank {
        return Err(FireError::ShapeMismatch(format!(
            "sum_rightmost: cannot sum {dim} trailing dims from tensor of rank {rank} ({})",
            value.shape()
        )));
    }
    let axes: Vec<isize> = ((rank - dim)..rank).map(|i| i as isize).collect();
    value.sum_dims(&axes, false)
}

/// Differentiable inverse hyperbolic tangent `atanh(y) = 0.5 * (log1p(y) - log1p(-y))`.
pub(crate) fn atanh_tensor(y: &Tensor) -> FireResult<Tensor> {
    validate_float_tensor("atanh", y)?;
    let half = scalar_like(0.5, y)?;
    let pos = y.log1p()?;
    let neg = y.neg()?.log1p()?;
    half.mul(&pos.sub(&neg)?)
}

/// Aligns a transform parameter tensor `param` to `x`'s dtype and device when `param` is a
/// detached 0-D CPU constant (such as constants produced by [`biject_to`] / [`transform_to`]);
/// otherwise enforces strict device and dtype agreement while preserving autograd.
fn align_param_to_input(op: &str, param: &Tensor, x: &Tensor) -> FireResult<Tensor> {
    validate_float_tensor(op, param)?;
    validate_float_tensor(op, x)?;
    if param.dtype() == x.dtype() && param.device() == x.device() {
        return Ok(param.clone());
    }
    if !param.requires_grad() && param.rank() == 0 && param.device() == Device::Cpu {
        let v = param.to_f64_vec()?.first().copied().unwrap_or(0.0);
        return scalar_like(v, x);
    }
    validate_same_float_pair(op, param, x)?;
    Ok(param.clone())
}

/// Builds a `[n, n]` boolean mask that is `true` off the main diagonal and `false` on it.
fn off_diagonal_mask(n: usize, device: Device) -> FireResult<Tensor> {
    if device == Device::Meta {
        return Tensor::zeros(&[n, n], DType::Bool, Device::Meta);
    }
    let mut mask = vec![true; n * n];
    for i in 0..n {
        mask[i * n + i] = false;
    }
    no_grad(|| Tensor::from_bool(&mask, &[n, n], device))
}

/// Pure-Rust batched SPD check: validates finiteness, symmetry (within `1e-6 + 1e-5 * |a_ji|`),
/// and strictly positive Cholesky pivots for every `n x n` matrix in `vals`.
fn check_spd_batch(vals: &[f64], n: usize) -> Vec<bool> {
    if n == 0 {
        return Vec::new();
    }
    let mat_elems = n * n;
    let batch = vals.len() / mat_elems;
    let mut results = Vec::with_capacity(batch);
    let mut l_mat = vec![0.0f64; mat_elems];

    for b in 0..batch {
        let a_mat = &vals[b * mat_elems..(b + 1) * mat_elems];
        let mut ok = true;

        'sym: for i in 0..n {
            for j in 0..n {
                let aij = a_mat[i * n + j];
                if !aij.is_finite() {
                    ok = false;
                    break 'sym;
                }
                if j > i {
                    let aji = a_mat[j * n + i];
                    if (aij - aji).abs() > 1e-6 + 1e-5 * aji.abs() {
                        ok = false;
                        break 'sym;
                    }
                }
            }
        }

        if ok {
            l_mat.fill(0.0);
            'chol: for i in 0..n {
                for j in 0..=i {
                    let mut sum = 0.5 * (a_mat[i * n + j] + a_mat[j * n + i]);
                    for m in 0..j {
                        sum -= l_mat[i * n + m] * l_mat[j * n + m];
                    }
                    if i == j {
                        if !sum.is_finite() || sum <= 0.0 {
                            ok = false;
                            break 'chol;
                        }
                        l_mat[i * n + j] = sum.sqrt();
                    } else {
                        l_mat[i * n + j] = sum / l_mat[j * n + j];
                    }
                }
            }
        }

        results.push(ok);
    }
    results
}

// ---------------------------------------------------------------------------
// 1. Constraint
// ---------------------------------------------------------------------------

/// Domain and support constraints matching `torch.distributions.constraints`.
#[derive(Debug, Clone, PartialEq)]
pub enum Constraint {
    /// Unconstrained real values (non-`NaN`).
    Real,
    /// Strictly positive values ($x > 0$).
    Positive,
    /// Values strictly greater than a lower bound ($x > \text{lb}$).
    GreaterThan(f64),
    /// Values greater than or equal to a lower bound ($x \ge \text{lb}$).
    GreaterThanEq(f64),
    /// Values strictly less than an upper bound ($x < \text{ub}$).
    LessThan(f64),
    /// Closed unit interval $[0, 1]$.
    UnitInterval,
    /// Closed bounded interval $[a, b]$.
    Interval(f64, f64),
    /// Probability simplex over the trailing dimension ($x_i \ge 0$, $\sum_i x_i = 1$).
    Simplex,
    /// Lower-triangular square matrices with strictly positive diagonals (`[..., N, N]`).
    LowerCholesky,
    /// Symmetric positive-definite square matrices (`[..., N, N]`).
    PositiveDefinite,
    /// Integer values in the closed interval $[a, b]$.
    IntegerInterval(i64, i64),
    /// Non-negative finite integers $\{0, 1, 2, \dots\}$.
    NonNegativeInteger,
    /// Boolean values $\{0, 1\}$.
    Boolean,
}

impl Constraint {
    /// Number of trailing event dimensions consumed by this constraint.
    #[inline]
    pub const fn event_dim(&self) -> usize {
        match self {
            Self::Simplex => 1,
            Self::LowerCholesky | Self::PositiveDefinite => 2,
            Self::Real
            | Self::Positive
            | Self::GreaterThan(_)
            | Self::GreaterThanEq(_)
            | Self::LessThan(_)
            | Self::UnitInterval
            | Self::Interval(_, _)
            | Self::IntegerInterval(_, _)
            | Self::NonNegativeInteger
            | Self::Boolean => 0,
        }
    }

    /// Returns `true` if the constrained domain is discrete.
    #[inline]
    pub const fn is_discrete(&self) -> bool {
        matches!(
            self,
            Self::IntegerInterval(_, _) | Self::NonNegativeInteger | Self::Boolean
        )
    }

    /// Evaluates whether `value` satisfies this constraint, returning a `DType::Bool` tensor
    /// of shape `value.dims()[..value.rank() - self.event_dim()]`.
    pub fn check(&self, value: &Tensor) -> FireResult<Tensor> {
        no_grad(|| self.check_inner(value))
    }

    fn check_inner(&self, value: &Tensor) -> FireResult<Tensor> {
        match self {
            Self::Real => value.eq_tensor(value),
            Self::Positive => value.gt_scalar(0.0),
            Self::GreaterThan(lb) => value.gt_scalar(*lb),
            Self::GreaterThanEq(lb) => value.ge_scalar(*lb),
            Self::LessThan(ub) => value.lt_scalar(*ub),
            Self::UnitInterval => value.ge_scalar(0.0)?.logical_and(&value.le_scalar(1.0)?),
            Self::Interval(lo, hi) => value.ge_scalar(*lo)?.logical_and(&value.le_scalar(*hi)?),
            Self::Simplex => {
                if value.rank() < 1 {
                    return Err(FireError::ShapeMismatch(format!(
                        "Constraint::Simplex::check: expected rank >= 1, got shape {}",
                        value.shape()
                    )));
                }
                let fval = if value.dtype().is_floating_point() {
                    value.clone()
                } else {
                    value.to_dtype(DType::F64)?
                };
                let nonneg = fval.ge_scalar(0.0)?.all_dim(-1, false)?;
                let one = scalar_like(1.0, &fval)?;
                let sum_ok = fval.sum_dim(-1, false)?.sub(&one)?.abs()?.lt_scalar(1e-6)?;
                nonneg.logical_and(&sum_ok)
            }
            Self::LowerCholesky => {
                let rank = value.rank();
                if rank < 2 {
                    return Err(FireError::ShapeMismatch(format!(
                        "Constraint::LowerCholesky::check: expected rank >= 2, got shape {}",
                        value.shape()
                    )));
                }
                let batch_dims = &value.dims()[..rank - 2];
                let rows = value.dims()[rank - 2];
                let cols = value.dims()[rank - 1];
                if rows != cols {
                    return Tensor::zeros(batch_dims, DType::Bool, value.device());
                }
                let lower_ok = value
                    .tril(0)?
                    .eq_tensor(value)?
                    .all_dim(-1, false)?
                    .all_dim(-1, false)?;
                let diag_ok = value
                    .diagonal(0, -2, -1)?
                    .gt_scalar(0.0)?
                    .all_dim(-1, false)?;
                lower_ok.logical_and(&diag_ok)
            }
            Self::PositiveDefinite => {
                let rank = value.rank();
                if rank < 2 {
                    return Err(FireError::ShapeMismatch(format!(
                        "Constraint::PositiveDefinite::check: expected rank >= 2, got shape {}",
                        value.shape()
                    )));
                }
                let batch_dims = &value.dims()[..rank - 2];
                let rows = value.dims()[rank - 2];
                let cols = value.dims()[rank - 1];
                if value.device() == Device::Meta {
                    return Tensor::zeros(batch_dims, DType::Bool, Device::Meta);
                }
                if rows != cols {
                    return Tensor::zeros(batch_dims, DType::Bool, value.device());
                }
                let batch_numel: usize = batch_dims.iter().copied().product();
                if batch_numel == 0 {
                    return Tensor::from_bool(&[], batch_dims, value.device());
                }
                if rows == 0 {
                    let trues = vec![true; batch_numel];
                    return Tensor::from_bool(&trues, batch_dims, value.device());
                }
                let fval = if value.dtype().is_floating_point() {
                    value.clone()
                } else {
                    value.to_dtype(DType::F64)?
                };
                let vals = fval.to_f64_vec()?;
                let ok = check_spd_batch(&vals, rows);
                Tensor::from_bool(&ok, batch_dims, value.device())
            }
            Self::IntegerInterval(lo, hi) => {
                if value.dtype().is_floating_point() {
                    let is_int = value.floor()?.eq_tensor(value)?;
                    let in_lo = value.ge_scalar(*lo as f64)?;
                    let in_hi = value.le_scalar(*hi as f64)?;
                    let not_inf = value.isinf()?.logical_not()?;
                    is_int
                        .logical_and(&in_lo)?
                        .logical_and(&in_hi)?
                        .logical_and(&not_inf)
                } else {
                    let in_lo = value.compare_scalar_i64(CompareOp::Ge, *lo)?;
                    let in_hi = value.compare_scalar_i64(CompareOp::Le, *hi)?;
                    in_lo.logical_and(&in_hi)
                }
            }
            Self::NonNegativeInteger => {
                if value.dtype().is_floating_point() {
                    let is_int = value.floor()?.eq_tensor(value)?;
                    let nonneg = value.ge_scalar(0.0)?;
                    let not_inf = value.isinf()?.logical_not()?;
                    is_int.logical_and(&nonneg)?.logical_and(&not_inf)
                } else {
                    value.compare_scalar_i64(CompareOp::Ge, 0)
                }
            }
            Self::Boolean => {
                if value.dtype() == DType::Bool {
                    value.eq_tensor(value)
                } else if value.dtype().is_floating_point() {
                    value.eq_scalar(0.0)?.logical_or(&value.eq_scalar(1.0)?)
                } else {
                    value
                        .compare_scalar_i64(CompareOp::Eq, 0)?
                        .logical_or(&value.compare_scalar_i64(CompareOp::Eq, 1)?)
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Transform Trait & 12 Concrete Transforms
// ---------------------------------------------------------------------------

/// Differentiable (typically bijective) transformation between constrained/unconstrained domains,
/// matching `torch.distributions.transforms.Transform`.
pub trait Transform {
    /// Forward transformation $y = f(x)$.
    fn call(&self, x: &Tensor) -> FireResult<Tensor>;

    /// Inverse transformation $x = f^{-1}(y)$.
    fn inv(&self, y: &Tensor) -> FireResult<Tensor>;

    /// Log absolute determinant of the Jacobian $\ln \left|\det \frac{\partial y}{\partial x}\right|$.
    fn log_abs_det_jacobian(&self, x: &Tensor, y: &Tensor) -> FireResult<Tensor>;

    /// Number of trailing event dimensions in the input domain.
    fn domain_event_dim(&self) -> usize;

    /// Number of trailing event dimensions in the output codomain.
    fn codomain_event_dim(&self) -> usize;

    /// Sign of the derivative for monotone univariate transforms (`Some(1.0)` / `Some(-1.0)`),
    /// or `None` for multivariate / non-monotone transforms.
    fn sign(&self) -> Option<f64> {
        None
    }

    /// Returns `true` when this transform is a bijection.
    fn bijective(&self) -> bool {
        true
    }
}

/// Identity transform $y = x$ with zero log-Jacobian determinant.
#[derive(Debug, Clone, Copy, Default)]
pub struct IdentityTransform;

impl IdentityTransform {
    /// Creates an [`IdentityTransform`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl Transform for IdentityTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(x.clone())
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        Ok(y.clone())
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("IdentityTransform::log_abs_det_jacobian", x)?;
        Tensor::zeros_like(x)
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        0
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        0
    }

    #[inline]
    fn sign(&self) -> Option<f64> {
        Some(1.0)
    }
}

/// Pointwise affine transform $y = \text{loc} + \text{scale} \cdot x$ with
/// $\ln|\det J| = \sum_{\text{event\_dim}} \ln|\text{scale}|$.
#[derive(Debug, Clone)]
pub struct AffineTransform {
    /// Additive location shift $\text{loc}$.
    pub loc: Tensor,
    /// Multiplicative scale factor $\text{scale}$ (must be non-zero).
    pub scale: Tensor,
    /// Number of trailing event dimensions summed in [`Self::log_abs_det_jacobian`].
    pub event_dim: usize,
}

impl AffineTransform {
    /// Creates an [`AffineTransform`] after validating floating-point dtypes and non-zero `scale`.
    pub fn new(loc: Tensor, scale: Tensor, event_dim: usize) -> FireResult<Self> {
        validate_same_float_pair("AffineTransform::new", &loc, &scale)?;
        let _ = Shape::broadcast(loc.shape(), scale.shape())?;
        if scale.device() != Device::Meta && scale.numel() > 0 {
            let vals = scale.to_f64_vec()?;
            if vals.iter().any(|&v| !v.is_finite() || v == 0.0) {
                return Err(FireError::InvalidArgument(
                    "AffineTransform::new: `scale` must be finite and non-zero".into(),
                ));
            }
        }
        Ok(Self {
            loc,
            scale,
            event_dim,
        })
    }
}

impl Transform for AffineTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        let loc = align_param_to_input("AffineTransform::call", &self.loc, x)?;
        let scale = align_param_to_input("AffineTransform::call", &self.scale, x)?;
        loc.add(&scale.mul(x)?)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        let loc = align_param_to_input("AffineTransform::inv", &self.loc, y)?;
        let scale = align_param_to_input("AffineTransform::inv", &self.scale, y)?;
        y.sub(&loc)?.div(&scale)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> FireResult<Tensor> {
        let loc = align_param_to_input("AffineTransform::log_abs_det_jacobian", &self.loc, x)?;
        let scale = align_param_to_input("AffineTransform::log_abs_det_jacobian", &self.scale, x)?;
        let param_shape = Shape::broadcast(loc.shape(), scale.shape())?;
        let full_shape = Shape::broadcast(x.shape(), &param_shape)?;
        let log_abs_scale = scale.abs()?.log()?.expand(full_shape.dims())?;
        sum_rightmost(&log_abs_scale, self.event_dim)
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        self.event_dim
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        self.event_dim
    }

    fn sign(&self) -> Option<f64> {
        if self.event_dim > 0 || self.scale.device() == Device::Meta || self.scale.numel() == 0 {
            return None;
        }
        let vals = self.scale.to_f64_vec().ok()?;
        if vals.iter().all(|&v| v > 0.0) {
            Some(1.0)
        } else if vals.iter().all(|&v| v < 0.0) {
            Some(-1.0)
        } else {
            None
        }
    }
}

/// Exponential bijection $y = \exp(x)$, $x = \ln(y)$, $\ln|dy/dx| = x$.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExpTransform;

impl ExpTransform {
    /// Creates an [`ExpTransform`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl Transform for ExpTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("ExpTransform::call", x)?;
        x.exp()
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("ExpTransform::inv", y)?;
        y.log()
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("ExpTransform::log_abs_det_jacobian", x)?;
        Ok(x.clone())
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        0
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        0
    }

    #[inline]
    fn sign(&self) -> Option<f64> {
        Some(1.0)
    }
}

/// Power bijection on positive reals $y = x^p$, $x = y^{1/p}$,
/// $\ln|dy/dx| = \ln|p| + (p - 1)\ln|x|$.
#[derive(Debug, Clone)]
pub struct PowerTransform {
    /// Non-zero finite exponent tensor $p$.
    pub exponent: Tensor,
}

impl PowerTransform {
    /// Creates a [`PowerTransform`] after validating that `exponent` is finite and non-zero.
    pub fn new(exponent: Tensor) -> FireResult<Self> {
        validate_float_tensor("PowerTransform::new", &exponent)?;
        if exponent.device() != Device::Meta && exponent.numel() > 0 {
            let vals = exponent.to_f64_vec()?;
            if vals.iter().any(|&v| !v.is_finite() || v == 0.0) {
                return Err(FireError::InvalidArgument(
                    "PowerTransform::new: `exponent` must be finite and non-zero".into(),
                ));
            }
        }
        Ok(Self { exponent })
    }
}

impl Transform for PowerTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        let p = align_param_to_input("PowerTransform::call", &self.exponent, x)?;
        x.pow_tensor(&p)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        let p = align_param_to_input("PowerTransform::inv", &self.exponent, y)?;
        y.pow_tensor(&p.reciprocal()?)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> FireResult<Tensor> {
        let p = align_param_to_input("PowerTransform::log_abs_det_jacobian", &self.exponent, x)?;
        let one = scalar_like(1.0, x)?;
        let p_minus_1 = p.sub(&one)?;
        p.abs()?.log()?.add(&p_minus_1.mul(&x.abs()?.log()?)?)
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        0
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        0
    }

    fn sign(&self) -> Option<f64> {
        if self.exponent.device() == Device::Meta || self.exponent.numel() == 0 {
            return None;
        }
        let vals = self.exponent.to_f64_vec().ok()?;
        if vals.iter().all(|&v| v > 0.0) {
            Some(1.0)
        } else if vals.iter().all(|&v| v < 0.0) {
            Some(-1.0)
        } else {
            None
        }
    }
}

/// Logistic sigmoid bijection $y = \sigma(x)$, $x = \operatorname{logit}(y)$,
/// $\ln|dy/dx| = -\operatorname{softplus}(-x) - \operatorname{softplus}(x)$.
#[derive(Debug, Clone, Copy, Default)]
pub struct SigmoidTransform;

impl SigmoidTransform {
    /// Creates a [`SigmoidTransform`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl Transform for SigmoidTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("SigmoidTransform::call", x)?;
        let info = finfo(x.dtype())?;
        x.sigmoid()?.clamp(Some(info.tiny), Some(1.0 - info.eps))
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("SigmoidTransform::inv", y)?;
        logit(y, None)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("SigmoidTransform::log_abs_det_jacobian", x)?;
        softplus_tensor(&x.neg()?)?.neg()?.sub(&softplus_tensor(x)?)
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        0
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        0
    }

    #[inline]
    fn sign(&self) -> Option<f64> {
        Some(1.0)
    }
}

/// Hyperbolic tangent bijection $y = \tanh(x)$, $x = \operatorname{atanh}(y)$,
/// $\ln|dy/dx| = 2(\ln 2 - x - \operatorname{softplus}(-2x))$.
#[derive(Debug, Clone, Copy, Default)]
pub struct TanhTransform;

impl TanhTransform {
    /// Creates a [`TanhTransform`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl Transform for TanhTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("TanhTransform::call", x)?;
        x.tanh()
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        atanh_tensor(y)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("TanhTransform::log_abs_det_jacobian", x)?;
        let two = scalar_like(2.0, x)?;
        let neg_two = scalar_like(-2.0, x)?;
        let ln2 = scalar_like(LN_2, x)?;
        let sp = softplus_tensor(&neg_two.mul(x)?)?;
        two.mul(&ln2.sub(x)?.sub(&sp)?)
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        0
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        0
    }

    #[inline]
    fn sign(&self) -> Option<f64> {
        Some(1.0)
    }
}

/// Softplus bijection $y = \ln(1 + e^x)$, $x = y + \ln(-\operatorname{expm1}(-y)) = \ln(\operatorname{expm1}(y))$,
/// $\ln|dy/dx| = -\operatorname{softplus}(-x)$.
#[derive(Debug, Clone, Copy, Default)]
pub struct SoftplusTransform;

impl SoftplusTransform {
    /// Creates a [`SoftplusTransform`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl Transform for SoftplusTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        softplus_tensor(x)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("SoftplusTransform::inv", y)?;
        // Equivalent to log(expm1(y)) = y + log(-expm1(-y)), avoiding overflow for large y.
        y.neg()?.expm1()?.neg()?.log()?.add(y)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("SoftplusTransform::log_abs_det_jacobian", x)?;
        softplus_tensor(&x.neg()?)?.neg()
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        0
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        0
    }

    #[inline]
    fn sign(&self) -> Option<f64> {
        Some(1.0)
    }
}

/// Non-bijective absolute value transform $y = |x|$.
#[derive(Debug, Clone, Copy, Default)]
pub struct AbsTransform;

impl AbsTransform {
    /// Creates an [`AbsTransform`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl Transform for AbsTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("AbsTransform::call", x)?;
        x.abs()
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        // Matches PyTorch `AbsTransform._inverse(y)` returning the non-negative branch `y`.
        validate_float_tensor("AbsTransform::inv", y)?;
        Ok(y.clone())
    }

    fn log_abs_det_jacobian(&self, _x: &Tensor, _y: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "AbsTransform is not bijective; log_abs_det_jacobian is undefined".into(),
        ))
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        0
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        0
    }

    #[inline]
    fn sign(&self) -> Option<f64> {
        None
    }

    #[inline]
    fn bijective(&self) -> bool {
        false
    }
}

/// Volume-preserving reshape bijection between trailing event shapes `in_shape` and `out_shape`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReshapeTransform {
    /// Trailing event shape expected by [`Self::call`].
    pub in_shape: Vec<usize>,
    /// Trailing event shape produced by [`Self::call`].
    pub out_shape: Vec<usize>,
}

impl ReshapeTransform {
    /// Creates a [`ReshapeTransform`] after validating equal element counts.
    pub fn new(in_shape: Vec<usize>, out_shape: Vec<usize>) -> FireResult<Self> {
        let in_s = Shape::try_new(&in_shape)?;
        let out_s = Shape::try_new(&out_shape)?;
        if in_s.checked_numel()? != out_s.checked_numel()? {
            return Err(FireError::ShapeMismatch(format!(
                "ReshapeTransform::new: in_shape {in_s} and out_shape {out_s} must have equal numel"
            )));
        }
        Ok(Self {
            in_shape,
            out_shape,
        })
    }

    fn reshape_trailing(
        tensor: &Tensor,
        expected_tail: &[usize],
        new_tail: &[usize],
        op: &str,
    ) -> FireResult<Tensor> {
        let in_numel = Shape::try_new(expected_tail)?.checked_numel()?;
        let out_numel = Shape::try_new(new_tail)?.checked_numel()?;
        if in_numel != out_numel {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: in_shape {expected_tail:?} and out_shape {new_tail:?} have unequal numel"
            )));
        }
        let rank = tensor.rank();
        let tail_len = expected_tail.len();
        if rank < tail_len || &tensor.dims()[rank - tail_len..] != expected_tail {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expected trailing shape {expected_tail:?}, got {}",
                tensor.shape()
            )));
        }
        let mut target = Vec::with_capacity(rank - tail_len + new_tail.len());
        target.extend_from_slice(&tensor.dims()[..rank - tail_len]);
        target.extend_from_slice(new_tail);
        tensor.reshape(&target)
    }
}

impl Transform for ReshapeTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        Self::reshape_trailing(x, &self.in_shape, &self.out_shape, "ReshapeTransform::call")
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        Self::reshape_trailing(y, &self.out_shape, &self.in_shape, "ReshapeTransform::inv")
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("ReshapeTransform::log_abs_det_jacobian", x)?;
        let rank = x.rank();
        let tail_len = self.in_shape.len();
        if rank < tail_len || &x.dims()[rank - tail_len..] != self.in_shape.as_slice() {
            return Err(FireError::ShapeMismatch(format!(
                "ReshapeTransform::log_abs_det_jacobian: expected trailing shape {:?}, got {}",
                self.in_shape,
                x.shape()
            )));
        }
        let batch_dims = &x.dims()[..rank - tail_len];
        Tensor::zeros(batch_dims, x.dtype(), x.device())
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        self.in_shape.len()
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        self.out_shape.len()
    }
}

/// Stick-breaking bijection from unconstrained $\mathbb{R}^{K-1}$ to the $K$-simplex, matching
/// PyTorch `StickBreakingTransform`:
/// $z_k = \sigma(x_k - \ln(K - 1 - k))$, $y_k = z_k \prod_{j < k}(1 - z_j)$,
/// $y_{K-1} = \prod_{j=0}^{K-2}(1 - z_j)$.
#[derive(Debug, Clone, Copy, Default)]
pub struct StickBreakingTransform;

impl StickBreakingTransform {
    /// Creates a [`StickBreakingTransform`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl Transform for StickBreakingTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("StickBreakingTransform::call", x)?;
        let rank = x.rank();
        if rank < 1 {
            return Err(FireError::ShapeMismatch(
                "StickBreakingTransform::call: input must have rank >= 1".into(),
            ));
        }
        let km1 = x.dims()[rank - 1];
        if km1 == 0 {
            return Err(FireError::InvalidArgument(
                "StickBreakingTransform::call: trailing dimension must be >= 1".into(),
            ));
        }
        let offsets_f64: Vec<f64> = (0..km1).map(|j| ((km1 - j) as f64).ln()).collect();
        let offsets = no_grad(|| f64_vec_to_tensor(&offsets_f64, &[km1], x.dtype(), x.device()))?;
        let info = finfo(x.dtype())?;
        let z = x
            .sub(&offsets)?
            .sigmoid()?
            .clamp(Some(info.tiny), Some(1.0 - info.eps))?;
        let one = scalar_like(1.0, x)?;
        let one_minus_z = one.sub(&z)?;

        let mut ones_dims = x.dims()[..rank - 1].to_vec();
        ones_dims.push(1);
        let ones = Tensor::ones(&ones_dims, x.dtype(), x.device())?;

        let pad_z = Tensor::cat(&[&z, &ones], -1)?;
        let pad_1mz = Tensor::cat(&[&ones, &one_minus_z], -1)?;
        let rem = pad_1mz.cumprod(-1)?;
        pad_z.mul(&rem)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("StickBreakingTransform::inv", y)?;
        let rank = y.rank();
        if rank < 1 {
            return Err(FireError::ShapeMismatch(
                "StickBreakingTransform::inv: input must have rank >= 1".into(),
            ));
        }
        let k = y.dims()[rank - 1];
        if k < 2 {
            return Err(FireError::InvalidArgument(format!(
                "StickBreakingTransform::inv: simplex dimension must be >= 2, got {k}"
            )));
        }
        let km1 = k - 1;
        let info = finfo(y.dtype())?;
        let y_crop = y.narrow(-1, 0, km1)?;
        // Reverse cumulative tail sums: rem_after[j] = sum_{m=j+1}^{K-1} y_m = prod_{m<=j}(1 - z_m).
        let rem_after = y.flip(&[-1])?.cumsum(-1)?.flip(&[-1])?.narrow(-1, 1, km1)?;
        let offsets_f64: Vec<f64> = (0..km1).map(|j| ((km1 - j) as f64).ln()).collect();
        let offsets = no_grad(|| f64_vec_to_tensor(&offsets_f64, &[km1], y.dtype(), y.device()))?;
        let z_logit = y_crop
            .clamp(Some(info.tiny), None)?
            .log()?
            .sub(&rem_after.clamp(Some(info.tiny), None)?.log()?)?;
        z_logit.add(&offsets)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("StickBreakingTransform::log_abs_det_jacobian", x)?;
        let rank = x.rank();
        if rank < 1 {
            return Err(FireError::ShapeMismatch(
                "StickBreakingTransform::log_abs_det_jacobian: input must have rank >= 1".into(),
            ));
        }
        let km1 = x.dims()[rank - 1];
        if km1 == 0 {
            return Err(FireError::InvalidArgument(
                "StickBreakingTransform::log_abs_det_jacobian: trailing dimension must be >= 1"
                    .into(),
            ));
        }
        // Let u_j = x_j - ln(K - 1 - j). Since dy_j/dx_j = z_j(1 - z_j) prod_{m<j}(1 - z_m),
        // log |det J| = sum_{j=0}^{K-2} [ -softplus(-u_j) - (K - 1 - j) * softplus(u_j) ].
        let weights_f64: Vec<f64> = (0..km1).map(|j| (km1 - j) as f64).collect();
        let offsets_f64: Vec<f64> = weights_f64.iter().map(|&w| w.ln()).collect();
        let weights = no_grad(|| f64_vec_to_tensor(&weights_f64, &[km1], x.dtype(), x.device()))?;
        let offsets = no_grad(|| f64_vec_to_tensor(&offsets_f64, &[km1], x.dtype(), x.device()))?;
        let u = x.sub(&offsets)?;
        let term = softplus_tensor(&u.neg()?)?
            .neg()?
            .sub(&weights.mul(&softplus_tensor(&u)?)?)?;
        term.sum_dim(-1, false)
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        1
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        1
    }
}

/// Maps unconstrained square matrices `[..., N, N]` to lower-triangular Cholesky factors with
/// positive diagonal $\exp(\operatorname{diag}(x))$ and $\ln|\det J| = \sum_i x_{ii}$.
#[derive(Debug, Clone, Copy, Default)]
pub struct LowerCholeskyTransform;

impl LowerCholeskyTransform {
    /// Creates a [`LowerCholeskyTransform`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }

    fn validate_square(t: &Tensor, op: &str) -> FireResult<usize> {
        validate_float_tensor(op, t)?;
        let rank = t.rank();
        if rank < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expected rank >= 2, got shape {}",
                t.shape()
            )));
        }
        let rows = t.dims()[rank - 2];
        let cols = t.dims()[rank - 1];
        if rows != cols {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expected square trailing matrix [..., N, N], got shape {}",
                t.shape()
            )));
        }
        Ok(rows)
    }
}

impl Transform for LowerCholeskyTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        let n = Self::validate_square(x, "LowerCholeskyTransform::call")?;
        if n == 0 {
            return Ok(x.clone());
        }
        let not_eye = off_diagonal_mask(n, x.device())?;
        let lower = x.tril(-1)?;
        let safe_diag_x = x.masked_fill(&not_eye, 0.0)?;
        let exp_diag = safe_diag_x.exp()?.masked_fill(&not_eye, 0.0)?;
        lower.add(&exp_diag)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        let n = Self::validate_square(y, "LowerCholeskyTransform::inv")?;
        if n == 0 {
            return Ok(y.clone());
        }
        let not_eye = off_diagonal_mask(n, y.device())?;
        let lower = y.tril(-1)?;
        let safe_diag_y = y.masked_fill(&not_eye, 1.0)?;
        let log_diag = safe_diag_y.log()?.masked_fill(&not_eye, 0.0)?;
        lower.add(&log_diag)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> FireResult<Tensor> {
        let n = Self::validate_square(x, "LowerCholeskyTransform::log_abs_det_jacobian")?;
        let batch_dims = &x.dims()[..x.rank() - 2];
        if n == 0 {
            return Tensor::zeros(batch_dims, x.dtype(), x.device());
        }
        x.diagonal(0, -2, -1)?.sum_dim(-1, false)
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        2
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        2
    }
}

/// Maps unconstrained square matrices `[..., N, N]` to symmetric positive-definite matrices
/// $Y = L L^T$ where $L = \operatorname{LowerCholeskyTransform}(X)$, matching
/// `torch.distributions.transforms.PositiveDefiniteTransform`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PositiveDefiniteTransform;

impl PositiveDefiniteTransform {
    /// Creates a [`PositiveDefiniteTransform`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl Transform for PositiveDefiniteTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        let n = LowerCholeskyTransform::validate_square(x, "PositiveDefiniteTransform::call")?;
        if n == 0 {
            return Ok(x.clone());
        }
        let l = LowerCholeskyTransform.call(x)?;
        l.matmul(&l.transpose(-2, -1)?)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        let n = LowerCholeskyTransform::validate_square(y, "PositiveDefiniteTransform::inv")?;
        if n == 0 {
            return Ok(y.clone());
        }
        let l = cholesky_lower(y)?;
        LowerCholeskyTransform.inv(&l)
    }

    fn log_abs_det_jacobian(&self, _x: &Tensor, _y: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "PositiveDefiniteTransform is not bijective; log_abs_det_jacobian is undefined".into(),
        ))
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        2
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        2
    }

    #[inline]
    fn sign(&self) -> Option<f64> {
        None
    }

    #[inline]
    fn bijective(&self) -> bool {
        false
    }
}

/// Composition of an ordered sequence of transforms $f_{m-1} \circ \dots \circ f_0$.
#[derive(Debug, Clone)]
pub struct ComposeTransform {
    /// Ordered sequence of transforms applied left-to-right in [`Self::call`].
    pub parts: Vec<AnyTransform>,
}

impl ComposeTransform {
    /// Creates a [`ComposeTransform`] from a sequence of transforms.
    #[inline]
    pub fn new(parts: Vec<AnyTransform>) -> Self {
        Self { parts }
    }
}

impl Transform for ComposeTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        let mut cur = x.clone();
        for part in &self.parts {
            cur = part.call(&cur)?;
        }
        Ok(cur)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        let mut cur = y.clone();
        for part in self.parts.iter().rev() {
            cur = part.inv(&cur)?;
        }
        Ok(cur)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("ComposeTransform::log_abs_det_jacobian", x)?;
        if self.parts.is_empty() {
            return Tensor::zeros_like(x);
        }
        let m = self.parts.len();
        let mut xs = Vec::with_capacity(m + 1);
        xs.push(x.clone());
        for part in &self.parts[..m - 1] {
            let next = part.call(&xs[xs.len() - 1])?;
            xs.push(next);
        }
        xs.push(y.clone());

        let mut event_dim = self.domain_event_dim();
        let mut total: Option<Tensor> = None;
        for (k, part) in self.parts.iter().enumerate() {
            let term = part.log_abs_det_jacobian(&xs[k], &xs[k + 1])?;
            let extra = event_dim.saturating_sub(part.domain_event_dim());
            let reduced = sum_rightmost(&term, extra)?;
            total = match total {
                Some(acc) => Some(acc.add(&reduced)?),
                None => Some(reduced),
            };
            event_dim =
                (event_dim + part.codomain_event_dim()).saturating_sub(part.domain_event_dim());
        }
        match total {
            Some(res) => Ok(res),
            None => Tensor::zeros_like(x),
        }
    }

    fn domain_event_dim(&self) -> usize {
        let mut event_dim = 0usize;
        for part in self.parts.iter().rev() {
            event_dim =
                part.domain_event_dim() + event_dim.saturating_sub(part.codomain_event_dim());
        }
        event_dim
    }

    fn codomain_event_dim(&self) -> usize {
        let mut event_dim = 0usize;
        for part in &self.parts {
            event_dim =
                part.codomain_event_dim() + event_dim.saturating_sub(part.domain_event_dim());
        }
        event_dim
    }

    fn sign(&self) -> Option<f64> {
        let mut s = 1.0f64;
        for part in &self.parts {
            s *= part.sign()?;
        }
        Some(s)
    }

    fn bijective(&self) -> bool {
        self.parts.iter().all(Transform::bijective)
    }
}

// ---------------------------------------------------------------------------
// 3. AnyTransform
// ---------------------------------------------------------------------------

/// Runtime-dispatched transform enum covering all built-in transforms.
#[derive(Debug, Clone)]
pub enum AnyTransform {
    Identity(IdentityTransform),
    Affine(AffineTransform),
    Exp(ExpTransform),
    Power(PowerTransform),
    Sigmoid(SigmoidTransform),
    Tanh(TanhTransform),
    Softplus(SoftplusTransform),
    Abs(AbsTransform),
    Reshape(ReshapeTransform),
    StickBreaking(StickBreakingTransform),
    LowerCholesky(LowerCholeskyTransform),
    PositiveDefinite(PositiveDefiniteTransform),
    Compose(ComposeTransform),
}

impl From<IdentityTransform> for AnyTransform {
    fn from(t: IdentityTransform) -> Self {
        Self::Identity(t)
    }
}
impl From<AffineTransform> for AnyTransform {
    fn from(t: AffineTransform) -> Self {
        Self::Affine(t)
    }
}
impl From<ExpTransform> for AnyTransform {
    fn from(t: ExpTransform) -> Self {
        Self::Exp(t)
    }
}
impl From<PowerTransform> for AnyTransform {
    fn from(t: PowerTransform) -> Self {
        Self::Power(t)
    }
}
impl From<SigmoidTransform> for AnyTransform {
    fn from(t: SigmoidTransform) -> Self {
        Self::Sigmoid(t)
    }
}
impl From<TanhTransform> for AnyTransform {
    fn from(t: TanhTransform) -> Self {
        Self::Tanh(t)
    }
}
impl From<SoftplusTransform> for AnyTransform {
    fn from(t: SoftplusTransform) -> Self {
        Self::Softplus(t)
    }
}
impl From<AbsTransform> for AnyTransform {
    fn from(t: AbsTransform) -> Self {
        Self::Abs(t)
    }
}
impl From<ReshapeTransform> for AnyTransform {
    fn from(t: ReshapeTransform) -> Self {
        Self::Reshape(t)
    }
}
impl From<StickBreakingTransform> for AnyTransform {
    fn from(t: StickBreakingTransform) -> Self {
        Self::StickBreaking(t)
    }
}
impl From<LowerCholeskyTransform> for AnyTransform {
    fn from(t: LowerCholeskyTransform) -> Self {
        Self::LowerCholesky(t)
    }
}
impl From<PositiveDefiniteTransform> for AnyTransform {
    fn from(t: PositiveDefiniteTransform) -> Self {
        Self::PositiveDefinite(t)
    }
}
impl From<ComposeTransform> for AnyTransform {
    fn from(t: ComposeTransform) -> Self {
        Self::Compose(t)
    }
}

impl AnyTransform {
    /// Propagates a full tensor shape `[...batch, ...event]` forward through this transform,
    /// matching `torch.distributions.transforms.Transform.forward_shape`.
    fn forward_shape(&self, shape: &[usize]) -> FireResult<Vec<usize>> {
        match self {
            Self::Identity(_)
            | Self::Exp(_)
            | Self::Sigmoid(_)
            | Self::Tanh(_)
            | Self::Softplus(_)
            | Self::Abs(_)
            | Self::LowerCholesky(_)
            | Self::PositiveDefinite(_) => Ok(shape.to_vec()),
            Self::Affine(a) => {
                let p = Shape::broadcast(a.loc.shape(), a.scale.shape())?;
                Ok(Shape::broadcast(&Shape::new(shape), &p)?.dims().to_vec())
            }
            Self::Power(p) => Ok(Shape::broadcast(&Shape::new(shape), p.exponent.shape())?
                .dims()
                .to_vec()),
            Self::Reshape(r) => {
                let tail_len = r.in_shape.len();
                if shape.len() < tail_len
                    || &shape[shape.len() - tail_len..] != r.in_shape.as_slice()
                {
                    return Err(FireError::ShapeMismatch(format!(
                        "ReshapeTransform: expected trailing shape {:?}, got {shape:?}",
                        r.in_shape
                    )));
                }
                let mut out = shape[..shape.len() - tail_len].to_vec();
                out.extend_from_slice(&r.out_shape);
                Ok(out)
            }
            Self::StickBreaking(_) => {
                if shape.is_empty() {
                    return Err(FireError::ShapeMismatch(
                        "StickBreakingTransform: expected at least 1 event dim".into(),
                    ));
                }
                let mut out = shape.to_vec();
                let last_idx = out.len() - 1;
                if out[last_idx] == 0 {
                    return Err(FireError::InvalidArgument(
                        "StickBreakingTransform: input event dim must be >= 1".into(),
                    ));
                }
                out[last_idx] += 1;
                Ok(out)
            }
            Self::Compose(c) => {
                let mut cur = shape.to_vec();
                for part in &c.parts {
                    cur = part.forward_shape(&cur)?;
                }
                Ok(cur)
            }
        }
    }

    /// Propagates a full tensor shape `[...batch, ...event]` backward through this transform,
    /// matching `torch.distributions.transforms.Transform.inverse_shape`.
    fn inverse_shape(&self, shape: &[usize]) -> FireResult<Vec<usize>> {
        match self {
            Self::Identity(_)
            | Self::Exp(_)
            | Self::Sigmoid(_)
            | Self::Tanh(_)
            | Self::Softplus(_)
            | Self::Abs(_)
            | Self::LowerCholesky(_)
            | Self::PositiveDefinite(_) => Ok(shape.to_vec()),
            Self::Affine(a) => {
                let p = Shape::broadcast(a.loc.shape(), a.scale.shape())?;
                Ok(Shape::broadcast(&Shape::new(shape), &p)?.dims().to_vec())
            }
            Self::Power(p) => Ok(Shape::broadcast(&Shape::new(shape), p.exponent.shape())?
                .dims()
                .to_vec()),
            Self::Reshape(r) => {
                let tail_len = r.out_shape.len();
                if shape.len() < tail_len
                    || &shape[shape.len() - tail_len..] != r.out_shape.as_slice()
                {
                    return Err(FireError::ShapeMismatch(format!(
                        "ReshapeTransform: expected trailing shape {:?}, got {shape:?}",
                        r.out_shape
                    )));
                }
                let mut out = shape[..shape.len() - tail_len].to_vec();
                out.extend_from_slice(&r.in_shape);
                Ok(out)
            }
            Self::StickBreaking(_) => {
                if shape.is_empty() {
                    return Err(FireError::ShapeMismatch(
                        "StickBreakingTransform: expected at least 1 event dim".into(),
                    ));
                }
                let mut out = shape.to_vec();
                let last_idx = out.len() - 1;
                if out[last_idx] < 2 {
                    return Err(FireError::InvalidArgument(format!(
                        "StickBreakingTransform: simplex event dim must be >= 2, got {}",
                        out[last_idx]
                    )));
                }
                out[last_idx] -= 1;
                Ok(out)
            }
            Self::Compose(c) => {
                let mut cur = shape.to_vec();
                for part in c.parts.iter().rev() {
                    cur = part.inverse_shape(&cur)?;
                }
                Ok(cur)
            }
        }
    }
}

impl Transform for AnyTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        match self {
            Self::Identity(t) => t.call(x),
            Self::Affine(t) => t.call(x),
            Self::Exp(t) => t.call(x),
            Self::Power(t) => t.call(x),
            Self::Sigmoid(t) => t.call(x),
            Self::Tanh(t) => t.call(x),
            Self::Softplus(t) => t.call(x),
            Self::Abs(t) => t.call(x),
            Self::Reshape(t) => t.call(x),
            Self::StickBreaking(t) => t.call(x),
            Self::LowerCholesky(t) => t.call(x),
            Self::PositiveDefinite(t) => t.call(x),
            Self::Compose(t) => t.call(x),
        }
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        match self {
            Self::Identity(t) => t.inv(y),
            Self::Affine(t) => t.inv(y),
            Self::Exp(t) => t.inv(y),
            Self::Power(t) => t.inv(y),
            Self::Sigmoid(t) => t.inv(y),
            Self::Tanh(t) => t.inv(y),
            Self::Softplus(t) => t.inv(y),
            Self::Abs(t) => t.inv(y),
            Self::Reshape(t) => t.inv(y),
            Self::StickBreaking(t) => t.inv(y),
            Self::LowerCholesky(t) => t.inv(y),
            Self::PositiveDefinite(t) => t.inv(y),
            Self::Compose(t) => t.inv(y),
        }
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, y: &Tensor) -> FireResult<Tensor> {
        match self {
            Self::Identity(t) => t.log_abs_det_jacobian(x, y),
            Self::Affine(t) => t.log_abs_det_jacobian(x, y),
            Self::Exp(t) => t.log_abs_det_jacobian(x, y),
            Self::Power(t) => t.log_abs_det_jacobian(x, y),
            Self::Sigmoid(t) => t.log_abs_det_jacobian(x, y),
            Self::Tanh(t) => t.log_abs_det_jacobian(x, y),
            Self::Softplus(t) => t.log_abs_det_jacobian(x, y),
            Self::Abs(t) => t.log_abs_det_jacobian(x, y),
            Self::Reshape(t) => t.log_abs_det_jacobian(x, y),
            Self::StickBreaking(t) => t.log_abs_det_jacobian(x, y),
            Self::LowerCholesky(t) => t.log_abs_det_jacobian(x, y),
            Self::PositiveDefinite(t) => t.log_abs_det_jacobian(x, y),
            Self::Compose(t) => t.log_abs_det_jacobian(x, y),
        }
    }

    fn domain_event_dim(&self) -> usize {
        match self {
            Self::Identity(t) => t.domain_event_dim(),
            Self::Affine(t) => t.domain_event_dim(),
            Self::Exp(t) => t.domain_event_dim(),
            Self::Power(t) => t.domain_event_dim(),
            Self::Sigmoid(t) => t.domain_event_dim(),
            Self::Tanh(t) => t.domain_event_dim(),
            Self::Softplus(t) => t.domain_event_dim(),
            Self::Abs(t) => t.domain_event_dim(),
            Self::Reshape(t) => t.domain_event_dim(),
            Self::StickBreaking(t) => t.domain_event_dim(),
            Self::LowerCholesky(t) => t.domain_event_dim(),
            Self::PositiveDefinite(t) => t.domain_event_dim(),
            Self::Compose(t) => t.domain_event_dim(),
        }
    }

    fn codomain_event_dim(&self) -> usize {
        match self {
            Self::Identity(t) => t.codomain_event_dim(),
            Self::Affine(t) => t.codomain_event_dim(),
            Self::Exp(t) => t.codomain_event_dim(),
            Self::Power(t) => t.codomain_event_dim(),
            Self::Sigmoid(t) => t.codomain_event_dim(),
            Self::Tanh(t) => t.codomain_event_dim(),
            Self::Softplus(t) => t.codomain_event_dim(),
            Self::Abs(t) => t.codomain_event_dim(),
            Self::Reshape(t) => t.codomain_event_dim(),
            Self::StickBreaking(t) => t.codomain_event_dim(),
            Self::LowerCholesky(t) => t.codomain_event_dim(),
            Self::PositiveDefinite(t) => t.codomain_event_dim(),
            Self::Compose(t) => t.codomain_event_dim(),
        }
    }

    fn sign(&self) -> Option<f64> {
        match self {
            Self::Identity(t) => t.sign(),
            Self::Affine(t) => t.sign(),
            Self::Exp(t) => t.sign(),
            Self::Power(t) => t.sign(),
            Self::Sigmoid(t) => t.sign(),
            Self::Tanh(t) => t.sign(),
            Self::Softplus(t) => t.sign(),
            Self::Abs(t) => t.sign(),
            Self::Reshape(t) => t.sign(),
            Self::StickBreaking(t) => t.sign(),
            Self::LowerCholesky(t) => t.sign(),
            Self::PositiveDefinite(t) => t.sign(),
            Self::Compose(t) => t.sign(),
        }
    }

    fn bijective(&self) -> bool {
        match self {
            Self::Identity(t) => t.bijective(),
            Self::Affine(t) => t.bijective(),
            Self::Exp(t) => t.bijective(),
            Self::Power(t) => t.bijective(),
            Self::Sigmoid(t) => t.bijective(),
            Self::Tanh(t) => t.bijective(),
            Self::Softplus(t) => t.bijective(),
            Self::Abs(t) => t.bijective(),
            Self::Reshape(t) => t.bijective(),
            Self::StickBreaking(t) => t.bijective(),
            Self::LowerCholesky(t) => t.bijective(),
            Self::PositiveDefinite(t) => t.bijective(),
            Self::Compose(t) => t.bijective(),
        }
    }
}

// ---------------------------------------------------------------------------
// 4. biject_to / transform_to
// ---------------------------------------------------------------------------

fn scalar_f64_cpu(val: f64) -> FireResult<Tensor> {
    no_grad(|| Tensor::from_f64(&[val], &[], Device::Cpu))
}

/// Returns a bijective [`AnyTransform`] mapping unconstrained real tensors onto `constraint`,
/// matching `torch.distributions.constraint_registry.biject_to`.
pub fn biject_to(constraint: &Constraint) -> FireResult<AnyTransform> {
    match constraint {
        Constraint::Real => Ok(AnyTransform::Identity(IdentityTransform)),
        Constraint::Positive => Ok(AnyTransform::Exp(ExpTransform)),
        Constraint::GreaterThan(lb) | Constraint::GreaterThanEq(lb) => {
            if !lb.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "biject_to: lower bound must be finite, got {lb}"
                )));
            }
            let affine = AffineTransform::new(scalar_f64_cpu(*lb)?, scalar_f64_cpu(1.0)?, 0)?;
            Ok(AnyTransform::Compose(ComposeTransform::new(vec![
                AnyTransform::Exp(ExpTransform),
                AnyTransform::Affine(affine),
            ])))
        }
        Constraint::LessThan(ub) => {
            if !ub.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "biject_to: upper bound must be finite, got {ub}"
                )));
            }
            let affine = AffineTransform::new(scalar_f64_cpu(*ub)?, scalar_f64_cpu(-1.0)?, 0)?;
            Ok(AnyTransform::Compose(ComposeTransform::new(vec![
                AnyTransform::Exp(ExpTransform),
                AnyTransform::Affine(affine),
            ])))
        }
        Constraint::UnitInterval => Ok(AnyTransform::Sigmoid(SigmoidTransform)),
        Constraint::Interval(a, b) => {
            if !a.is_finite() || !b.is_finite() || a >= b {
                return Err(FireError::InvalidArgument(format!(
                    "biject_to: Interval requires finite a < b, got ({a}, {b})"
                )));
            }
            let affine = AffineTransform::new(scalar_f64_cpu(*a)?, scalar_f64_cpu(*b - *a)?, 0)?;
            Ok(AnyTransform::Compose(ComposeTransform::new(vec![
                AnyTransform::Sigmoid(SigmoidTransform),
                AnyTransform::Affine(affine),
            ])))
        }
        Constraint::Simplex => Ok(AnyTransform::StickBreaking(StickBreakingTransform)),
        Constraint::LowerCholesky => Ok(AnyTransform::LowerCholesky(LowerCholeskyTransform)),
        Constraint::PositiveDefinite
        | Constraint::IntegerInterval(_, _)
        | Constraint::NonNegativeInteger
        | Constraint::Boolean => Err(FireError::InvalidArgument(format!(
            "biject_to: no smooth bijection registered for constraint {constraint:?}"
        ))),
    }
}

/// Returns a differentiable [`AnyTransform`] mapping unconstrained real tensors onto `constraint`,
/// matching `torch.distributions.constraint_registry.transform_to`.
pub fn transform_to(constraint: &Constraint) -> FireResult<AnyTransform> {
    match constraint {
        Constraint::PositiveDefinite => {
            Ok(AnyTransform::PositiveDefinite(PositiveDefiniteTransform))
        }
        _ => biject_to(constraint),
    }
}

// ---------------------------------------------------------------------------
// 5. Box<D> / Arc<D> Distribution blanket impls & TransformedDistribution
// ---------------------------------------------------------------------------

impl<D: Distribution + ?Sized> Distribution for Box<D> {
    fn batch_shape(&self) -> &[usize] {
        (**self).batch_shape()
    }
    fn event_shape(&self) -> &[usize] {
        (**self).event_shape()
    }
    fn mean(&self) -> FireResult<Tensor> {
        (**self).mean()
    }
    fn variance(&self) -> FireResult<Tensor> {
        (**self).variance()
    }
    fn stddev(&self) -> FireResult<Tensor> {
        (**self).stddev()
    }
    fn entropy(&self) -> FireResult<Tensor> {
        (**self).entropy()
    }
    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        (**self).log_prob(value)
    }
    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        (**self).sample(sample_shape, rng)
    }
    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        (**self).rsample(sample_shape, rng)
    }
    fn has_rsample(&self) -> bool {
        (**self).has_rsample()
    }
}

impl<D: Distribution + ?Sized> Distribution for Arc<D> {
    fn batch_shape(&self) -> &[usize] {
        (**self).batch_shape()
    }
    fn event_shape(&self) -> &[usize] {
        (**self).event_shape()
    }
    fn mean(&self) -> FireResult<Tensor> {
        (**self).mean()
    }
    fn variance(&self) -> FireResult<Tensor> {
        (**self).variance()
    }
    fn stddev(&self) -> FireResult<Tensor> {
        (**self).stddev()
    }
    fn entropy(&self) -> FireResult<Tensor> {
        (**self).entropy()
    }
    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        (**self).log_prob(value)
    }
    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        (**self).sample(sample_shape, rng)
    }
    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        (**self).rsample(sample_shape, rng)
    }
    fn has_rsample(&self) -> bool {
        (**self).has_rsample()
    }
}

/// Distribution formed by pushing a base distribution through an ordered chain of [`AnyTransform`]s,
/// matching `torch.distributions.TransformedDistribution`.
///
/// Defaults to `B = AnyDistribution`, while also accepting any concrete `B: Distribution`
/// (including `Normal`, `Box<dyn Distribution>`, or nested `TransformedDistribution`).
#[derive(Debug, Clone)]
pub struct TransformedDistribution<B = AnyDistribution> {
    base_dist: B,
    transforms: Vec<AnyTransform>,
    batch_shape: Vec<usize>,
    event_shape: Vec<usize>,
    expanded_base_batch: Vec<usize>,
}

impl<B: Distribution> TransformedDistribution<B> {
    /// Constructs a `TransformedDistribution` over `base_dist` and `transforms`, inferring
    /// `batch_shape`, `event_shape`, and any expanded base batch dimensions introduced by
    /// transform parameters or reinterpreted event dimensions.
    pub fn new(base_dist: B, transforms: Vec<AnyTransform>) -> FireResult<Self> {
        let base_batch = base_dist.batch_shape();
        let base_event = base_dist.event_shape();
        let base_event_dim = base_event.len();

        let mut transform_domain_dim = 0usize;
        for part in transforms.iter().rev() {
            transform_domain_dim = part.domain_event_dim()
                + transform_domain_dim.saturating_sub(part.codomain_event_dim());
        }
        let mut transform_codomain_dim = 0usize;
        for part in &transforms {
            transform_codomain_dim = part.codomain_event_dim()
                + transform_codomain_dim.saturating_sub(part.domain_event_dim());
        }

        let mut base_shape = Vec::with_capacity(base_batch.len() + base_event_dim);
        base_shape.extend_from_slice(base_batch);
        base_shape.extend_from_slice(base_event);

        if base_shape.len() < transform_domain_dim {
            return Err(FireError::ShapeMismatch(format!(
                "TransformedDistribution::new: base_dist shape {base_shape:?} has fewer dims than required transform domain_event_dim {transform_domain_dim}"
            )));
        }

        let mut forward_shape = base_shape;
        for t in &transforms {
            forward_shape = t.forward_shape(&forward_shape)?;
        }
        let mut expanded_base_shape = forward_shape.clone();
        for t in transforms.iter().rev() {
            expanded_base_shape = t.inverse_shape(&expanded_base_shape)?;
        }

        if expanded_base_shape.len() < base_event_dim
            || &expanded_base_shape[expanded_base_shape.len() - base_event_dim..] != base_event
        {
            return Err(FireError::ShapeMismatch(format!(
                "TransformedDistribution::new: transforms cannot broadcast base_dist event_shape {base_event:?} (got expanded base shape {expanded_base_shape:?})"
            )));
        }
        let expanded_base_batch =
            expanded_base_shape[..expanded_base_shape.len() - base_event_dim].to_vec();
        if expanded_base_batch.len() < base_batch.len() {
            return Err(FireError::ShapeMismatch(format!(
                "TransformedDistribution::new: expanded base batch shape {expanded_base_batch:?} has fewer dims than base_dist batch_shape {base_batch:?}"
            )));
        }
        let extra_prefix = expanded_base_batch.len() - base_batch.len();
        for (i, &b_dim) in base_batch.iter().enumerate() {
            let t_dim = expanded_base_batch[extra_prefix + i];
            if b_dim != t_dim && b_dim != 1 {
                return Err(FireError::ShapeMismatch(format!(
                    "TransformedDistribution::new: cannot expand base_dist batch_shape {base_batch:?} to {expanded_base_batch:?}"
                )));
            }
        }

        let coupled_base_ev =
            (base_event_dim + transform_codomain_dim).saturating_sub(transform_domain_dim);
        let event_dim = transform_codomain_dim.max(coupled_base_ev);
        if forward_shape.len() < event_dim {
            return Err(FireError::ShapeMismatch(format!(
                "TransformedDistribution::new: forward_shape {forward_shape:?} has fewer dims than event_dim {event_dim}"
            )));
        }
        let cut = forward_shape.len() - event_dim;
        let batch_shape = forward_shape[..cut].to_vec();
        let event_shape = forward_shape[cut..].to_vec();

        Ok(Self {
            base_dist,
            transforms,
            batch_shape,
            event_shape,
            expanded_base_batch,
        })
    }

    /// Reference to the underlying base distribution.
    #[inline]
    pub fn base_dist(&self) -> &B {
        &self.base_dist
    }

    /// Slice of transforms applied sequentially to samples from [`Self::base_dist`].
    #[inline]
    pub fn transforms(&self) -> &[AnyTransform] {
        &self.transforms
    }

    /// Draws from `base_dist` with independent samples across every batch axis expanded by
    /// transform parameters (both leading prefix dims and size-1 broadcast axes), producing a
    /// tensor of shape `[...sample_shape, ...expanded_base_batch, ...base_event_shape]`.
    fn sample_base(
        &self,
        sample_shape: &[usize],
        rng: &mut Generator,
        reparameterized: bool,
    ) -> FireResult<Tensor> {
        let base_batch = self.base_dist.batch_shape();
        let base_event = self.base_dist.event_shape();
        let s_rank = sample_shape.len();
        let b_rank = base_batch.len();
        let target_b_rank = self.expanded_base_batch.len();
        let extra_prefix = target_b_rank.saturating_sub(b_rank);

        let mut is_expanded = Vec::with_capacity(b_rank);
        let mut expanded_indices = Vec::new();
        let mut expanded_sizes = Vec::new();
        for (i, &b_dim) in base_batch.iter().enumerate() {
            let t_dim = self.expanded_base_batch[extra_prefix + i];
            if b_dim == 1 && t_dim != 1 {
                is_expanded.push(true);
                expanded_indices.push(i);
                expanded_sizes.push(t_dim);
            } else {
                is_expanded.push(false);
            }
        }

        let m = expanded_indices.len();
        let mut draw_shape = Vec::with_capacity(s_rank + extra_prefix + m);
        draw_shape.extend_from_slice(sample_shape);
        if extra_prefix > 0 {
            draw_shape.extend_from_slice(&self.expanded_base_batch[..extra_prefix]);
        }
        draw_shape.extend_from_slice(&expanded_sizes);

        let mut x = if reparameterized {
            self.base_dist.rsample(&draw_shape, rng)?
        } else {
            self.base_dist.sample(&draw_shape, rng)?
        };

        if m == 0 {
            return Ok(x);
        }

        // Drop the `m` singleton axes from `base_batch` (highest index first so earlier indices
        // remain valid), then permute the `m` independent draw axes into their target slots.
        for &i in expanded_indices.iter().rev() {
            let axis = (s_rank + extra_prefix + m + i) as isize;
            x = x.squeeze_dim(axis)?;
        }

        let e_rank = base_event.len();
        let final_rank = s_rank + target_b_rank + e_rank;
        let mut perm = Vec::with_capacity(final_rank);
        perm.extend(0..(s_rank + extra_prefix));
        let mut exp_pos = s_rank + extra_prefix;
        let mut kept_pos = s_rank + extra_prefix + m;
        for &expanded in &is_expanded {
            if expanded {
                perm.push(exp_pos);
                exp_pos += 1;
            } else {
                perm.push(kept_pos);
                kept_pos += 1;
            }
        }
        perm.extend((s_rank + target_b_rank)..final_rank);

        if perm.iter().enumerate().any(|(dst, &src)| dst != src) {
            x = x.permute(&perm)?;
        }
        Ok(x)
    }
}

impl<B: Distribution> Distribution for TransformedDistribution<B> {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &self.event_shape
    }

    fn mean(&self) -> FireResult<Tensor> {
        if self.transforms.is_empty() {
            self.base_dist.mean()
        } else {
            Err(FireError::InvalidArgument(
                "TransformedDistribution::mean is not analytically defined in general".into(),
            ))
        }
    }

    fn variance(&self) -> FireResult<Tensor> {
        if self.transforms.is_empty() {
            self.base_dist.variance()
        } else {
            Err(FireError::InvalidArgument(
                "TransformedDistribution::variance is not analytically defined in general".into(),
            ))
        }
    }

    fn entropy(&self) -> FireResult<Tensor> {
        if self.transforms.is_empty() {
            self.base_dist.entropy()
        } else {
            Err(FireError::InvalidArgument(
                "TransformedDistribution::entropy is not analytically defined in general".into(),
            ))
        }
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        let ev_rank = self.event_shape.len();
        if value.rank() < ev_rank
            || &value.dims()[value.rank() - ev_rank..] != self.event_shape.as_slice()
        {
            return Err(FireError::ShapeMismatch(format!(
                "TransformedDistribution::log_prob: expected trailing event_shape {:?}, got {}",
                self.event_shape,
                value.shape()
            )));
        }

        let mut x = value.clone();
        let mut event_dim = ev_rank;
        let mut ladj_total: Option<Tensor> = None;

        for t in self.transforms.iter().rev() {
            let y_k = x;
            let x_k = t.inv(&y_k)?;
            let ladj = t.log_abs_det_jacobian(&x_k, &y_k)?;
            let extra = event_dim.saturating_sub(t.codomain_event_dim());
            let ladj_summed = sum_rightmost(&ladj, extra)?;
            ladj_total = match ladj_total {
                Some(acc) => Some(acc.add(&ladj_summed)?),
                None => Some(ladj_summed),
            };
            event_dim = (event_dim + t.domain_event_dim()).saturating_sub(t.codomain_event_dim());
            x = x_k;
        }

        let base_lp = self.base_dist.log_prob(&x)?;
        let extra_base = event_dim.saturating_sub(self.base_dist.event_shape().len());
        let base_lp_summed = sum_rightmost(&base_lp, extra_base)?;

        match ladj_total {
            Some(ld) => base_lp_summed.sub(&ld),
            None => Ok(base_lp_summed),
        }
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| {
            let mut x = self.sample_base(sample_shape, rng, false)?;
            for t in &self.transforms {
                x = t.call(&x)?;
            }
            Ok(x)
        })
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let mut x = self.sample_base(sample_shape, rng, true)?;
        for t in &self.transforms {
            x = t.call(&x)?;
        }
        Ok(x)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        self.base_dist.has_rsample()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuous::Normal;
    use crate::discrete_mv::MultivariateNormal;
    use fire_tensor::{gradcheck, GradcheckConfig};

    fn assert_close(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            assert!(
                (g - e).abs() <= tol,
                "{label}[{i}]: got {g:.15}, expected {e:.15}, diff={} (tol={tol})",
                (g - e).abs()
            );
        }
    }

    #[test]
    fn constraints_check_all_variants() -> FireResult<()> {
        let x = Tensor::from_f64(&[-1.0, 0.0, 0.5, 1.0, 2.5, f64::NAN], &[6], Device::Cpu)?;
        assert_eq!(
            Constraint::Real.check(&x)?.to_bool_vec()?,
            vec![true, true, true, true, true, false]
        );
        assert_eq!(
            Constraint::Positive.check(&x)?.to_bool_vec()?,
            vec![false, false, true, true, true, false]
        );
        assert_eq!(
            Constraint::GreaterThan(0.5).check(&x)?.to_bool_vec()?,
            vec![false, false, false, true, true, false]
        );
        assert_eq!(
            Constraint::GreaterThanEq(0.5).check(&x)?.to_bool_vec()?,
            vec![false, false, true, true, true, false]
        );
        assert_eq!(
            Constraint::LessThan(1.0).check(&x)?.to_bool_vec()?,
            vec![true, true, true, false, false, false]
        );
        assert_eq!(
            Constraint::UnitInterval.check(&x)?.to_bool_vec()?,
            vec![false, true, true, true, false, false]
        );
        assert_eq!(
            Constraint::Interval(-1.0, 0.5).check(&x)?.to_bool_vec()?,
            vec![true, true, true, false, false, false]
        );
        assert_eq!(
            Constraint::Boolean.check(&x)?.to_bool_vec()?,
            vec![false, true, false, true, false, false]
        );
        assert_eq!(
            Constraint::NonNegativeInteger.check(&x)?.to_bool_vec()?,
            vec![false, true, false, true, false, false]
        );
        assert_eq!(
            Constraint::IntegerInterval(-1, 1)
                .check(&x)?
                .to_bool_vec()?,
            vec![true, true, false, true, false, false]
        );

        let simp = Tensor::from_f64(&[0.2, 0.3, 0.5, -0.1, 0.6, 0.5], &[2, 3], Device::Cpu)?;
        assert_eq!(
            Constraint::Simplex.check(&simp)?.to_bool_vec()?,
            vec![true, false]
        );

        let chol = Tensor::from_f64(
            &[
                1.0, 0.0, 0.5, 2.0, // valid LowerCholesky
                1.0, 0.1, 0.5, 2.0, // upper non-zero
                1.0, 0.0, 0.5, -2.0, // negative diag
            ],
            &[3, 2, 2],
            Device::Cpu,
        )?;
        assert_eq!(
            Constraint::LowerCholesky.check(&chol)?.to_bool_vec()?,
            vec![true, false, false]
        );

        let spd = Tensor::from_f64(
            &[
                2.0, 0.5, 0.5, 2.0, // SPD
                1.0, 2.0, 2.0, 1.0, // indefinite
                2.0, 0.5, 0.0, 2.0, // asymmetric
            ],
            &[3, 2, 2],
            Device::Cpu,
        )?;
        assert_eq!(
            Constraint::PositiveDefinite.check(&spd)?.to_bool_vec()?,
            vec![true, false, false]
        );
        Ok(())
    }

    #[test]
    fn all_bijective_transforms_roundtrip_ladj_and_gradcheck() -> FireResult<()> {
        let cfg = GradcheckConfig::default();
        let x = Tensor::from_f64(&[-0.7, 0.2, 1.1], &[3], Device::Cpu)?.with_requires_grad(true);

        // Exp, Sigmoid, Tanh, Softplus
        let unary: Vec<AnyTransform> = vec![
            ExpTransform.into(),
            SigmoidTransform.into(),
            TanhTransform.into(),
            SoftplusTransform.into(),
        ];
        for t in &unary {
            let y = t.call(&x)?;
            let x_rec = t.inv(&y)?;
            assert_close("roundtrip", &x_rec.to_f64_vec()?, &x.to_f64_vec()?, 1e-12);
            // Verify log_abs_det_jacobian against finite-difference derivative of call(x).
            let ladj = t.log_abs_det_jacobian(&x, &y)?.to_f64_vec()?;
            let eps = 1e-6;
            let xv = x.to_f64_vec()?;
            let xp = Tensor::from_f64(&[xv[0] + eps, xv[1] + eps, xv[2] + eps], &[3], Device::Cpu)?;
            let xm = Tensor::from_f64(&[xv[0] - eps, xv[1] - eps, xv[2] - eps], &[3], Device::Cpu)?;
            let yp = t.call(&xp)?.to_f64_vec()?;
            let ym = t.call(&xm)?.to_f64_vec()?;
            let fd_ladj: Vec<f64> = yp
                .iter()
                .zip(&ym)
                .map(|(&a, &b)| ((a - b) / (2.0 * eps)).abs().ln())
                .collect();
            assert_close("ladj_fd", &ladj, &fd_ladj, 1e-7);
            gradcheck(|ins| t.call(&ins[0]), &[&x], cfg)?;
            gradcheck(
                |ins| {
                    let yy = t.call(&ins[0])?;
                    t.log_abs_det_jacobian(&ins[0], &yy)
                },
                &[&x],
                cfg,
            )?;
        }

        // PowerTransform
        let xp = Tensor::from_f64(&[0.5, 1.5, 2.5], &[3], Device::Cpu)?.with_requires_grad(true);
        let p = Tensor::from_f64(&[2.5], &[], Device::Cpu)?;
        let pt = PowerTransform::new(p)?;
        let yp = pt.call(&xp)?;
        assert_close(
            "power_rt",
            &pt.inv(&yp)?.to_f64_vec()?,
            &xp.to_f64_vec()?,
            1e-12,
        );
        gradcheck(|ins| pt.call(&ins[0]), &[&xp], cfg)?;

        // StickBreakingTransform roundtrip + exact analytical ladj at origin (-3 ln 3) + gradcheck
        let sb = StickBreakingTransform;
        let x0 = Tensor::from_f64(&[0.0, 0.0], &[2], Device::Cpu)?;
        let y0 = sb.call(&x0)?;
        assert_close("sb_centroid", &y0.to_f64_vec()?, &[1.0 / 3.0; 3], 1e-14);
        assert_close(
            "sb_ladj_origin",
            &sb.log_abs_det_jacobian(&x0, &y0)?.to_f64_vec()?,
            &[-3.0 * 3.0_f64.ln()],
            1e-14,
        );
        let xs = Tensor::from_f64(&[-0.4, 0.9, 0.3], &[3], Device::Cpu)?.with_requires_grad(true);
        let ys = sb.call(&xs)?;
        assert_close(
            "sb_rt",
            &sb.inv(&ys)?.to_f64_vec()?,
            &xs.to_f64_vec()?,
            1e-12,
        );
        gradcheck(|ins| sb.call(&ins[0]), &[&xs], cfg)?;
        gradcheck(
            |ins| {
                let yy = sb.call(&ins[0])?;
                sb.log_abs_det_jacobian(&ins[0], &yy)
            },
            &[&xs],
            cfg,
        )?;

        // LowerCholeskyTransform
        let lc = LowerCholeskyTransform;
        let xm = Tensor::from_f64(&[0.3, 0.0, -0.5, 0.7], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let ym = lc.call(&xm)?;
        assert_close(
            "lc_val",
            &ym.to_f64_vec()?,
            &[0.3_f64.exp(), 0.0, -0.5, 0.7_f64.exp()],
            1e-14,
        );
        assert_close(
            "lc_rt",
            &lc.inv(&ym)?.to_f64_vec()?,
            &xm.to_f64_vec()?,
            1e-12,
        );
        assert_close(
            "lc_ladj",
            &lc.log_abs_det_jacobian(&xm, &ym)?.to_f64_vec()?,
            &[1.0],
            1e-14,
        );
        gradcheck(|ins| lc.call(&ins[0].tril(0)?), &[&xm], cfg)?;

        // biject_to Interval + GreaterThan with F32 inputs
        let bij_int = biject_to(&Constraint::Interval(-2.0, 5.0))?;
        let x32 = Tensor::from_f32(&[-1.0, 0.0, 2.0], &[3], Device::Cpu)?;
        let y32 = bij_int.call(&x32)?;
        assert!(Constraint::Interval(-2.0, 5.0).check(&y32)?.all()?);
        let x32_rec = bij_int.inv(&y32)?;
        for (&a, &b) in x32_rec.to_f32_vec()?.iter().zip(&x32.to_f32_vec()?) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }

        // TransformedDistribution (LogNormal via Normal + ExpTransform) gradcheck on log_prob & rsample
        let loc = Tensor::from_f64(&[0.2, -0.5], &[2], Device::Cpu)?.with_requires_grad(true);
        let scale = Tensor::from_f64(&[0.8, 1.3], &[2], Device::Cpu)?.with_requires_grad(true);
        let y_pos = Tensor::from_f64(&[1.5, 0.7], &[2], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |ins| {
                let td = TransformedDistribution::new(
                    Normal::new(ins[0].clone(), ins[1].clone())?,
                    vec![ExpTransform.into()],
                )?;
                td.log_prob(&ins[2])
            },
            &[&loc, &scale, &y_pos],
            cfg,
        )?;
        let mut rng = Generator::new(42);
        let td_rs = TransformedDistribution::new(
            Normal::new(loc.clone(), scale.clone())?,
            vec![ExpTransform.into()],
        )?;
        let s = td_rs.rsample(&[4], &mut rng)?;
        assert_eq!(s.dims(), &[4, 2]);
        assert!(s.requires_grad());
        Ok(())
    }

    #[test]
    fn transformed_distribution_broadcast_draws_independent_samples() -> FireResult<()> {
        let mut rng = Generator::new(2026);

        // 1. Single-axis broadcast: base_batch=[1], transform param_batch=[3] -> [2, 3]
        let loc1 = Tensor::from_f64(&[0.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let scale1 = Tensor::from_f64(&[1.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let aff3 = AffineTransform::new(
            Tensor::zeros(&[3], DType::F64, Device::Cpu)?,
            Tensor::ones(&[3], DType::F64, Device::Cpu)?,
            0,
        )?;
        let td1 = TransformedDistribution::new(
            Normal::new(loc1.clone(), scale1.clone())?,
            vec![aff3.into()],
        )?;
        assert_eq!(td1.batch_shape(), &[3]);
        assert_eq!(td1.event_shape(), &[] as &[usize]);

        let s1 = td1.sample(&[2], &mut rng)?;
        assert_eq!(s1.dims(), &[2, 3]);
        let v1 = s1.to_f64_vec()?;
        for row in 0..2 {
            let a = v1[row * 3];
            let b = v1[row * 3 + 1];
            let c = v1[row * 3 + 2];
            assert_ne!(a, b, "row {row} col 0 == col 1 (broadcast duplicated draw)");
            assert_ne!(b, c, "row {row} col 1 == col 2 (broadcast duplicated draw)");
            assert_ne!(a, c, "row {row} col 0 == col 2 (broadcast duplicated draw)");
        }
        assert_ne!(v1[0], v1[3]);

        // Verify rsample also draws distinct samples across columns and preserves autograd.
        let rs1 = td1.rsample(&[2], &mut rng)?;
        assert_eq!(rs1.dims(), &[2, 3]);
        assert!(rs1.requires_grad());
        let rv1 = rs1.to_f64_vec()?;
        assert_ne!(rv1[0], rv1[1]);
        assert_ne!(rv1[1], rv1[2]);
        rs1.sum_dims(&[], false)?.backward()?;
        let g_loc = loc1
            .grad()
            .ok_or_else(|| FireError::BackendError("missing loc grad".into()))?
            .to_f64_vec()?;
        assert_close("td1 rsample loc grad", &g_loc, &[6.0], 1e-12);

        // 2. Multi-axis broadcast + reinterpreted_batch_ndims > 0 (StickBreakingTransform):
        // base_batch=[2, 1, 3], transform=[4, 1, 5, 3] (event_dim=1) -> batch=[4, 2, 5], event=[4]
        let base_sb = Normal::new(
            Tensor::zeros(&[2, 1, 3], DType::F64, Device::Cpu)?,
            Tensor::ones(&[2, 1, 3], DType::F64, Device::Cpu)?,
        )?;
        let aff_sb = AffineTransform::new(
            Tensor::zeros(&[4, 1, 5, 3], DType::F64, Device::Cpu)?,
            Tensor::ones(&[4, 1, 5, 3], DType::F64, Device::Cpu)?,
            1,
        )?;
        let td_sb = TransformedDistribution::new(
            base_sb,
            vec![aff_sb.into(), StickBreakingTransform.into()],
        )?;
        assert_eq!(td_sb.batch_shape(), &[4, 2, 5]);
        assert_eq!(td_sb.event_shape(), &[4]);
        let s_sb = td_sb.sample(&[2], &mut rng)?;
        assert_eq!(s_sb.dims(), &[2, 4, 2, 5, 4]);
        let v_sb = s_sb.to_f64_vec()?;
        // Strides for [2, 4, 2, 5, 4]: [160, 40, 20, 4, 1]
        assert_ne!(v_sb[0], v_sb[40], "axis 1 (size 4) must draw independently");
        assert_ne!(v_sb[0], v_sb[4], "axis 3 (size 5) must draw independently");

        // 3. Multi-axis broadcast with base_dist event_dim > 0 (MultivariateNormal):
        // base_batch=[2, 1], base_event=[3], transform=[4, 1, 5, 3] -> batch=[4, 2, 5], event=[3]
        let eye3 = Tensor::from_f64(
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            &[3, 3],
            Device::Cpu,
        )?;
        let mvn = MultivariateNormal::from_scale_tril(
            Tensor::zeros(&[2, 1, 3], DType::F64, Device::Cpu)?,
            eye3,
        )?;
        let aff_mvn = AffineTransform::new(
            Tensor::zeros(&[4, 1, 5, 3], DType::F64, Device::Cpu)?,
            Tensor::ones(&[4, 1, 5, 3], DType::F64, Device::Cpu)?,
            1,
        )?;
        let td_mvn = TransformedDistribution::new(mvn, vec![aff_mvn.into()])?;
        assert_eq!(td_mvn.batch_shape(), &[4, 2, 5]);
        assert_eq!(td_mvn.event_shape(), &[3]);
        let s_mvn = td_mvn.rsample(&[2], &mut rng)?;
        assert_eq!(s_mvn.dims(), &[2, 4, 2, 5, 3]);
        let v_mvn = s_mvn.to_f64_vec()?;
        // Strides for [2, 4, 2, 5, 3]: [120, 30, 15, 3, 1]
        assert_ne!(
            v_mvn[0], v_mvn[30],
            "mvn axis 1 (size 4) must draw independently"
        );
        assert_ne!(
            v_mvn[0], v_mvn[3],
            "mvn axis 3 (size 5) must draw independently"
        );
        Ok(())
    }

    #[test]
    fn positive_definite_transform_and_transform_to_parity() -> FireResult<()> {
        let cfg = GradcheckConfig::default();

        // PyTorch 2.14.1: transform_to(positive_definite) -> PositiveDefiniteTransform,
        // while biject_to(positive_definite) errors (non-bijective).
        let pd = transform_to(&Constraint::PositiveDefinite)?;
        assert!(!pd.bijective());
        assert_eq!(pd.domain_event_dim(), 2);
        assert_eq!(pd.codomain_event_dim(), 2);
        assert!(biject_to(&Constraint::PositiveDefinite).is_err());

        let xm = Tensor::from_f64(&[0.3, 0.2, -0.5, 0.7], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let y = pd.call(&xm)?;
        assert!(Constraint::PositiveDefinite.check(&y)?.all()?);
        let expected_y = [
            0.6_f64.exp(),
            -0.5 * 0.3_f64.exp(),
            -0.5 * 0.3_f64.exp(),
            0.25 + 1.4_f64.exp(),
        ];
        assert_close("pd_call", &y.to_f64_vec()?, &expected_y, 1e-13);

        let x_rec = pd.inv(&y)?;
        assert_close(
            "pd_inv",
            &x_rec.to_f64_vec()?,
            &[0.3, 0.0, -0.5, 0.7],
            1e-12,
        );
        let y_rec = pd.call(&x_rec)?;
        assert_close("pd_roundtrip", &y_rec.to_f64_vec()?, &expected_y, 1e-12);
        assert!(pd.log_abs_det_jacobian(&xm, &y).is_err());

        // Differentiability check on call (unconstrained) and inv (symmetrized SPD batch).
        gradcheck(|ins| pd.call(&ins[0]), &[&xm], cfg)?;
        let spd_batch = Tensor::from_f64(
            &[2.0, 0.4, 0.4, 1.5, 3.0, -0.6, -0.6, 2.5],
            &[2, 2, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(
            |ins| {
                let half = scalar_like(0.5, &ins[0])?;
                let sym = ins[0].add(&ins[0].transpose(-2, -1)?)?.mul(&half)?;
                pd.inv(&sym)
            },
            &[&spd_batch],
            cfg,
        )?;
        Ok(())
    }
}
