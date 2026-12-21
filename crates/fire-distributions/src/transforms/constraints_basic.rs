//! Domain/support [`Constraint`]s, the [`Transform`] trait, and univariate/basic transforms.

use std::f64::consts::LN_2;

use fire_tensor::ops::special_windows::logit;
use fire_tensor::{no_grad, CompareOp, Tensor};
use fire_types::{finfo, DType, Device, FireError, FireResult, Shape};

use crate::special::{
    scalar_like, softplus_tensor, validate_float_tensor, validate_same_float_pair,
};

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
/// detached 0-D CPU constant (such as constants produced by [`super::biject_to`] / [`super::transform_to`]);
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
