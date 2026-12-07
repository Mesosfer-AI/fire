//! Wave 12 extended distribution tails (9 PyTorch 2.14.1 distributions:
//! `LowRankMultivariateNormal`, `LKJCholesky`, `LogisticNormal`, `Kumaraswamy`,
//! `InverseGamma`, `FisherSnedecor`, `GeneralizedPareto`, `ContinuousBernoulli`,
//! `OneHotCategoricalStraightThrough`).

use std::f64::consts::{LN_2, TAU};

use fire_tensor::{no_grad, Tensor};
use fire_types::{finfo, Device, FireError, FireResult, Generator, Shape};

use crate::continuous::{standard_gamma_rsample, Distribution};
use crate::discrete_mv::{bce_with_logits, cholesky_lower, solve_lower_triangular};
use crate::extended::OneHotCategorical;
use crate::special::{
    betaln_tensor, broadcast_float_pair, digamma_tensor, extended_shape, lgamma_tensor,
    rand_tensor, randn_tensor, scalar_like, validate_float_tensor, validate_no_nan,
    validate_positive_finite, validate_same_float_pair, xlogy_tensor, EULER_GAMMA,
};

// Re-export LKJCholesky and LogisticNormal from `crate::extended` so `lib.rs` glob re-exports
// resolve to a single canonical definition without ambiguity.
pub use crate::extended::{LKJCholesky, LogisticNormal};

// ---------------------------------------------------------------------------
// Internal shared helpers
// ---------------------------------------------------------------------------

/// Broadcasts three floating-point tensors on the same device and dtype to their common shape.
fn broadcast_float_triple(
    op: &str,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
) -> FireResult<(Tensor, Tensor, Tensor)> {
    validate_same_float_pair(op, a, b)?;
    validate_same_float_pair(op, a, c)?;
    let ab = Shape::broadcast(a.shape(), b.shape())?;
    let out = Shape::broadcast(&ab, c.shape())?;
    let a_e = if a.shape() == &out {
        a.clone()
    } else {
        a.expand(out.dims())?
    };
    let b_e = if b.shape() == &out {
        b.clone()
    } else {
        b.expand(out.dims())?
    };
    let c_e = if c.shape() == &out {
        c.clone()
    } else {
        c.expand(out.dims())?
    };
    Ok((a_e, b_e, c_e))
}

/// Validates that all elements of `t` are finite (no `NaN` or `±Inf`).
fn validate_finite(op: &str, param: &str, t: &Tensor) -> FireResult<()> {
    if t.device() == Device::Meta || t.numel() == 0 {
        return Ok(());
    }
    let vals = t.to_f64_vec()?;
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: parameter '{param}' must be finite"
        )));
    }
    Ok(())
}

/// Validates that all elements of `t` lie in the closed unit interval `[0, 1]`.
fn validate_unit_probs(op: &str, t: &Tensor) -> FireResult<()> {
    if t.device() == Device::Meta || t.numel() == 0 {
        return Ok(());
    }
    let vals = t.to_f64_vec()?;
    for &v in &vals {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(FireError::InvalidArgument(format!(
                "{op}: probabilities must lie in [0, 1], got {v}"
            )));
        }
    }
    Ok(())
}

/// Clamps probabilities to `[eps, 1 - eps]` matching PyTorch `clamp_probs`.
fn clamp_probs(probs: &Tensor) -> FireResult<Tensor> {
    let eps = finfo(probs.dtype())?.eps;
    probs.clamp(Some(eps), Some(1.0 - eps))
}

/// Converts clamped binary probabilities to log-odds `log(p) - log1p(-p)`.
fn binary_probs_to_logits(probs: &Tensor) -> FireResult<Tensor> {
    let clamped = clamp_probs(probs)?;
    clamped.log()?.sub(&clamped.neg()?.log1p()?)
}

// ---------------------------------------------------------------------------
// 1. LowRankMultivariateNormal
// ---------------------------------------------------------------------------

/// Multivariate normal distribution with low-rank plus diagonal covariance
/// $\boldsymbol{\Sigma} = \mathbf{W}\mathbf{W}^T + \operatorname{diag}(\mathbf{d})$,
/// using the Woodbury matrix identity and matrix determinant lemma via the $R \times R$
/// capacitance matrix $\mathbf{M} = \mathbf{I}_R + \mathbf{W}^T \mathbf{D}^{-1} \mathbf{W}$,
/// matching `torch.distributions.LowRankMultivariateNormal`.
#[derive(Debug, Clone)]
pub struct LowRankMultivariateNormal {
    loc: Tensor,
    cov_factor: Tensor,
    cov_diag: Tensor,
    capacitance_tril: Option<Tensor>,
    batch_shape: Vec<usize>,
    event_shape: Vec<usize>,
    rank: usize,
}

impl LowRankMultivariateNormal {
    /// Creates a `LowRankMultivariateNormal(loc, cov_factor, cov_diag)` distribution where
    /// `loc` has shape `[..., D]`, `cov_factor` has shape `[..., D, R]`, and `cov_diag` has
    /// shape `[..., D]` with strictly positive entries.
    pub fn new(loc: Tensor, cov_factor: Tensor, cov_diag: Tensor) -> FireResult<Self> {
        validate_same_float_pair("LowRankMultivariateNormal::new", &loc, &cov_factor)?;
        validate_same_float_pair("LowRankMultivariateNormal::new", &loc, &cov_diag)?;
        if loc.rank() < 1 {
            return Err(FireError::InvalidArgument(
                "LowRankMultivariateNormal::new: `loc` must be at least 1-dimensional".into(),
            ));
        }
        if cov_factor.rank() < 2 {
            return Err(FireError::InvalidArgument(
                "LowRankMultivariateNormal::new: `cov_factor` must be at least 2-dimensional"
                    .into(),
            ));
        }
        if cov_diag.rank() < 1 {
            return Err(FireError::InvalidArgument(
                "LowRankMultivariateNormal::new: `cov_diag` must be at least 1-dimensional".into(),
            ));
        }
        let d = loc.dims()[loc.rank() - 1];
        if d == 0 {
            return Err(FireError::InvalidArgument(
                "LowRankMultivariateNormal::new: event dimension D must be >= 1".into(),
            ));
        }
        let factor_d = cov_factor.dims()[cov_factor.rank() - 2];
        let rank = cov_factor.dims()[cov_factor.rank() - 1];
        let diag_d = cov_diag.dims()[cov_diag.rank() - 1];
        if factor_d != d {
            return Err(FireError::ShapeMismatch(format!(
                "LowRankMultivariateNormal::new: cov_factor event dim {factor_d} != loc event dim {d}"
            )));
        }
        if diag_d != d {
            return Err(FireError::ShapeMismatch(format!(
                "LowRankMultivariateNormal::new: cov_diag event dim {diag_d} != loc event dim {d}"
            )));
        }

        validate_no_nan("LowRankMultivariateNormal::new", "loc", &loc)?;
        validate_no_nan("LowRankMultivariateNormal::new", "cov_factor", &cov_factor)?;
        validate_positive_finite("LowRankMultivariateNormal::new", "cov_diag", &cov_diag)?;

        let loc_batch = Shape::new(&loc.dims()[..loc.rank() - 1]);
        let factor_batch = Shape::new(&cov_factor.dims()[..cov_factor.rank() - 2]);
        let diag_batch = Shape::new(&cov_diag.dims()[..cov_diag.rank() - 1]);
        let batch = Shape::broadcast(&Shape::broadcast(&loc_batch, &factor_batch)?, &diag_batch)?;

        let mut vec_dims = batch.dims().to_vec();
        vec_dims.push(d);
        let mut factor_dims = batch.dims().to_vec();
        factor_dims.extend_from_slice(&[d, rank]);

        let loc_exp = if loc.dims() == vec_dims.as_slice() {
            loc
        } else {
            loc.expand(&vec_dims)?
        };
        let cov_diag_exp = if cov_diag.dims() == vec_dims.as_slice() {
            cov_diag
        } else {
            cov_diag.expand(&vec_dims)?
        };
        let cov_factor_exp = if cov_factor.dims() == factor_dims.as_slice() {
            cov_factor
        } else {
            cov_factor.expand(&factor_dims)?
        };

        let capacitance_tril = if rank > 0 {
            let wt_dinv = cov_factor_exp
                .transpose(-2, -1)?
                .div(&cov_diag_exp.unsqueeze(-2)?)?;
            let gram = wt_dinv.matmul(&cov_factor_exp)?;
            let eye_r = no_grad(|| {
                Tensor::eye(rank, None, cov_factor_exp.dtype(), cov_factor_exp.device())
            })?;
            let cap = gram.add(&eye_r)?;
            Some(cholesky_lower(&cap)?)
        } else {
            None
        };

        Ok(Self {
            loc: loc_exp,
            cov_factor: cov_factor_exp,
            cov_diag: cov_diag_exp,
            capacitance_tril,
            batch_shape: batch.dims().to_vec(),
            event_shape: vec![d],
            rank,
        })
    }

    /// Mean vector parameter $\boldsymbol{\mu}$.
    #[inline]
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }

    /// Low-rank covariance factor $\mathbf{W}$ of shape `[..., D, R]`.
    #[inline]
    pub fn cov_factor(&self) -> &Tensor {
        &self.cov_factor
    }

    /// Diagonal covariance component $\mathbf{d} > 0$ of shape `[..., D]`.
    #[inline]
    pub fn cov_diag(&self) -> &Tensor {
        &self.cov_diag
    }

    /// Lower-triangular Cholesky factor $\mathbf{L}_M$ of the capacitance matrix
    /// $\mathbf{M} = \mathbf{I}_R + \mathbf{W}^T \mathbf{D}^{-1} \mathbf{W}$ (`None` when $R = 0$).
    #[inline]
    pub fn capacitance_tril(&self) -> Option<&Tensor> {
        self.capacitance_tril.as_ref()
    }

    /// Reconstructs the dense covariance matrix $\mathbf{W}\mathbf{W}^T + \operatorname{diag}(\mathbf{d})$.
    pub fn covariance_matrix(&self) -> FireResult<Tensor> {
        let diag_mat = self.cov_diag.diag_embed(0, -2, -1)?;
        if self.rank > 0 {
            self.cov_factor
                .matmul(&self.cov_factor.transpose(-2, -1)?)?
                .add(&diag_mat)
        } else {
            Ok(diag_mat)
        }
    }

    /// Reconstructs the dense precision matrix $\boldsymbol{\Sigma}^{-1}$ via the Woodbury identity.
    pub fn precision_matrix(&self) -> FireResult<Tensor> {
        let diag_inv = self.cov_diag.reciprocal()?.diag_embed(0, -2, -1)?;
        if let Some(cap_tril) = &self.capacitance_tril {
            let wt_dinv = self
                .cov_factor
                .transpose(-2, -1)?
                .div(&self.cov_diag.unsqueeze(-2)?)?;
            let a = solve_lower_triangular(cap_tril, &wt_dinv)?;
            diag_inv.sub(&a.transpose(-2, -1)?.matmul(&a)?)
        } else {
            Ok(diag_inv)
        }
    }

    fn log_det(&self) -> FireResult<Tensor> {
        let diag_log = self.cov_diag.log()?.sum_dim(-1, false)?;
        if let Some(cap_tril) = &self.capacitance_tril {
            let two = scalar_like(2.0, &diag_log)?;
            let cap_log = two.mul(&cap_tril.diagonal(0, -2, -1)?.log()?.sum_dim(-1, false)?)?;
            cap_log.add(&diag_log)
        } else {
            Ok(diag_log)
        }
    }
}

impl Distribution for LowRankMultivariateNormal {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &self.event_shape
    }

    fn mean(&self) -> FireResult<Tensor> {
        Ok(self.loc.clone())
    }

    fn variance(&self) -> FireResult<Tensor> {
        if self.rank > 0 {
            self.cov_factor
                .square()?
                .sum_dim(-1, false)?
                .add(&self.cov_diag)
        } else {
            Ok(self.cov_diag.clone())
        }
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let d = self.event_shape[0] as f64;
        let ld = self.log_det()?;
        let half = scalar_like(0.5, &ld)?;
        let c = scalar_like(d * (1.0 + TAU.ln()), &ld)?;
        half.mul(&c.add(&ld)?)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("LowRankMultivariateNormal::log_prob", &self.loc, value)?;
        let d = self.event_shape[0];
        if value.rank() < 1 || value.dims()[value.rank() - 1] != d {
            return Err(FireError::ShapeMismatch(format!(
                "LowRankMultivariateNormal::log_prob: expected trailing event dim {d}, got shape {}",
                value.shape()
            )));
        }
        let diff = value.sub(&self.loc)?;
        let term1 = diff.square()?.div(&self.cov_diag)?.sum_dim(-1, false)?;
        let mahalanobis = if let Some(cap_tril) = &self.capacitance_tril {
            let wt_dinv = self
                .cov_factor
                .transpose(-2, -1)?
                .div(&self.cov_diag.unsqueeze(-2)?)?;
            let wt_dinv_diff = wt_dinv.matmul(&diff.unsqueeze(-1)?)?;
            let solved = solve_lower_triangular(cap_tril, &wt_dinv_diff)?.squeeze_dim(-1)?;
            let term2 = solved.square()?.sum_dim(-1, false)?;
            term1.sub(&term2)?
        } else {
            term1
        };

        let ld = self.log_det()?;
        let d_log_2pi = scalar_like((d as f64) * TAU.ln(), &mahalanobis)?;
        let neg_half = scalar_like(-0.5, &mahalanobis)?;
        neg_half.mul(&d_log_2pi.add(&ld)?.add(&mahalanobis)?)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, &self.batch_shape, &self.event_shape)?;
        let dtype = self.loc.dtype();
        let device = self.loc.device();
        let eps_d = randn_tensor(shape.dims(), dtype, device, rng)?;
        let diag_part = self.cov_diag.sqrt()?.mul(&eps_d)?;
        if self.rank > 0 {
            let w_shape = extended_shape(sample_shape, &self.batch_shape, &[self.rank])?;
            let eps_w = randn_tensor(w_shape.dims(), dtype, device, rng)?;
            let factor_part = self
                .cov_factor
                .matmul(&eps_w.unsqueeze(-1)?)?
                .squeeze_dim(-1)?;
            self.loc.add(&factor_part)?.add(&diag_part)
        } else {
            self.loc.add(&diag_part)
        }
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 2 & 3. LKJCholesky & LogisticNormal (re-exported from crate::extended above)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 4. Kumaraswamy
// ---------------------------------------------------------------------------

/// Kumaraswamy distribution on $(0, 1)$ parameterized by `concentration1` ($a > 0$) and
/// `concentration0` ($b > 0$), matching `torch.distributions.Kumaraswamy`.
#[derive(Debug, Clone)]
pub struct Kumaraswamy {
    concentration1: Tensor,
    concentration0: Tensor,
}

impl Kumaraswamy {
    /// Creates a `Kumaraswamy(concentration1, concentration0)` distribution after broadcasting
    /// and validating both concentration parameters $> 0$.
    pub fn new(concentration1: Tensor, concentration0: Tensor) -> FireResult<Self> {
        let (concentration1, concentration0) =
            broadcast_float_pair("Kumaraswamy::new", &concentration1, &concentration0)?;
        validate_positive_finite("Kumaraswamy::new", "concentration1", &concentration1)?;
        validate_positive_finite("Kumaraswamy::new", "concentration0", &concentration0)?;
        Ok(Self {
            concentration1,
            concentration0,
        })
    }

    /// First concentration parameter $a$.
    #[inline]
    pub fn concentration1(&self) -> &Tensor {
        &self.concentration1
    }

    /// Second concentration parameter $b$.
    #[inline]
    pub fn concentration0(&self) -> &Tensor {
        &self.concentration0
    }

    /// Analytical $n$-th raw moment $b \cdot B(1 + n/a, b)$.
    fn moment(&self, n: f64) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.concentration1)?;
        let n_t = scalar_like(n, &self.concentration1)?;
        let arg1 = one.add(&n_t.div(&self.concentration1)?)?;
        let log_beta = betaln_tensor(&arg1, &self.concentration0)?;
        self.concentration0.mul(&log_beta.exp()?)
    }

    /// Cumulative distribution function $1 - (1 - x^a)^b$ on $[0, 1]$.
    pub fn cdf(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Kumaraswamy::cdf", &self.concentration1, value)?;
        let le_zero = value.le_scalar(0.0)?;
        let ge_one = value.ge_scalar(1.0)?;
        let outside = le_zero.logical_or(&ge_one)?;
        let safe_x = value.masked_fill(&outside, 0.5)?;
        let one = scalar_like(1.0, value)?;
        let inside = one.sub(
            &one.sub(&safe_x.pow_tensor(&self.concentration1)?)?
                .pow_tensor(&self.concentration0)?,
        )?;
        inside.masked_fill(&le_zero, 0.0)?.masked_fill(&ge_one, 1.0)
    }

    /// Inverse cumulative distribution function $(1 - (1 - u)^{1/b})^{1/a}$.
    pub fn icdf(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Kumaraswamy::icdf", &self.concentration1, value)?;
        let oob = value.lt_scalar(0.0)?.logical_or(&value.gt_scalar(1.0)?)?;
        let eq_zero = value.eq_scalar(0.0)?;
        let eq_one = value.eq_scalar(1.0)?;
        let masked = oob.logical_or(&eq_zero)?.logical_or(&eq_one)?;
        let safe_u = value.masked_fill(&masked, 0.5)?;
        let inv_b = self.concentration0.reciprocal()?;
        let inv_a = self.concentration1.reciprocal()?;
        let base = inv_b.mul(&safe_u.neg()?.log1p()?)?.expm1()?.neg()?;
        let out = base.pow_tensor(&inv_a)?;
        out.masked_fill(&eq_zero, 0.0)?
            .masked_fill(&eq_one, 1.0)?
            .masked_fill(&oob, f64::NAN)
    }
}

impl Distribution for Kumaraswamy {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.concentration1.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        self.moment(1.0)
    }

    fn variance(&self) -> FireResult<Tensor> {
        self.moment(2.0)?.sub(&self.mean()?.square()?)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.concentration1)?;
        let gamma_c = scalar_like(EULER_GAMMA, &self.concentration0)?;
        let t1 = one.sub(&self.concentration1.reciprocal()?)?;
        let t0 = one.sub(&self.concentration0.reciprocal()?)?;
        let h0 = digamma_tensor(&self.concentration0.add(&one)?)?.add(&gamma_c)?;
        t0.add(&t1.mul(&h0)?)?
            .sub(&self.concentration1.log()?)?
            .sub(&self.concentration0.log()?)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Kumaraswamy::log_prob", &self.concentration1, value)?;
        let outside = value.lt_scalar(0.0)?.logical_or(&value.gt_scalar(1.0)?)?;
        let safe_x = value.masked_fill(&outside, 0.5)?;
        let one = scalar_like(1.0, value)?;
        let a_m1 = self.concentration1.sub(&one)?;
        let b_m1 = self.concentration0.sub(&one)?;
        let x_pow_a = safe_x.pow_tensor(&self.concentration1)?;
        let one_minus_xa = one.sub(&x_pow_a)?;
        let lp = self
            .concentration1
            .log()?
            .add(&self.concentration0.log()?)?
            .add(&xlogy_tensor(&a_m1, &safe_x)?)?
            .add(&xlogy_tensor(&b_m1, &one_minus_xa)?)?;
        lp.masked_fill(&outside, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let u = rand_tensor(
            shape.dims(),
            self.concentration1.dtype(),
            self.concentration1.device(),
            rng,
            true,
        )?;
        self.icdf(&u)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 5. InverseGamma
// ---------------------------------------------------------------------------

/// Inverse-gamma distribution $Y = 1 / X$ where $X \sim \operatorname{Gamma}(\alpha, \beta)$,
/// parameterized by `concentration` ($\alpha > 0$) and `rate` ($\beta > 0$), matching
/// `torch.distributions.InverseGamma`.
#[derive(Debug, Clone)]
pub struct InverseGamma {
    concentration: Tensor,
    rate: Tensor,
}

impl InverseGamma {
    /// Creates an `InverseGamma(concentration, rate)` distribution after broadcasting and
    /// validating both `concentration > 0` and `rate > 0`.
    pub fn new(concentration: Tensor, rate: Tensor) -> FireResult<Self> {
        let (concentration, rate) =
            broadcast_float_pair("InverseGamma::new", &concentration, &rate)?;
        validate_positive_finite("InverseGamma::new", "concentration", &concentration)?;
        validate_positive_finite("InverseGamma::new", "rate", &rate)?;
        Ok(Self {
            concentration,
            rate,
        })
    }

    /// Shape (concentration) parameter $\alpha$.
    #[inline]
    pub fn concentration(&self) -> &Tensor {
        &self.concentration
    }

    /// Scale/rate parameter $\beta$.
    #[inline]
    pub fn rate(&self) -> &Tensor {
        &self.rate
    }

    /// Distribution mode $\beta / (\alpha + 1)$.
    pub fn mode(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.concentration)?;
        self.rate.div(&self.concentration.add(&one)?)
    }
}

impl Distribution for InverseGamma {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.concentration.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        let gt1 = self.concentration.gt_scalar(1.0)?;
        let safe_a = self.concentration.masked_fill(&gt1.logical_not()?, 2.0)?;
        let one = scalar_like(1.0, &self.concentration)?;
        let finite = self.rate.div(&safe_a.sub(&one)?)?;
        let inf = scalar_like(f64::INFINITY, &self.concentration)?;
        Tensor::where_cond(&gt1, &finite, &inf)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let gt2 = self.concentration.gt_scalar(2.0)?;
        let safe_a = self.concentration.masked_fill(&gt2.logical_not()?, 3.0)?;
        let one = scalar_like(1.0, &self.concentration)?;
        let two = scalar_like(2.0, &self.concentration)?;
        let denom = safe_a.sub(&one)?.square()?.mul(&safe_a.sub(&two)?)?;
        let finite = self.rate.square()?.div(&denom)?;
        let inf = scalar_like(f64::INFINITY, &self.concentration)?;
        Tensor::where_cond(&gt2, &finite, &inf)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.concentration)?;
        self.concentration
            .add(&self.rate.log()?)?
            .add(&lgamma_tensor(&self.concentration)?)?
            .sub(
                &one.add(&self.concentration)?
                    .mul(&digamma_tensor(&self.concentration)?)?,
            )
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("InverseGamma::log_prob", &self.concentration, value)?;
        let nonpos = value.le_scalar(0.0)?;
        let safe_x = value.masked_fill(&nonpos, 1.0)?;
        let one = scalar_like(1.0, value)?;
        let lp = self
            .concentration
            .mul(&self.rate.log()?)?
            .sub(&lgamma_tensor(&self.concentration)?)?
            .sub(&self.concentration.add(&one)?.mul(&safe_x.log()?)?)?
            .sub(&self.rate.div(&safe_x)?)?;
        lp.masked_fill(&nonpos, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let std_gamma = standard_gamma_rsample(&self.concentration, sample_shape, rng)?;
        let tiny = finfo(self.rate.dtype())?.tiny;
        self.rate.div(&std_gamma.clamp(Some(tiny), None)?)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 6. FisherSnedecor
// ---------------------------------------------------------------------------

/// Fisher-Snedecor $F$-distribution $F(d_1, d_2)$ parameterized by strictly positive degrees of
/// freedom `df1` ($d_1 > 0$) and `df2` ($d_2 > 0$), matching `torch.distributions.FisherSnedecor`.
#[derive(Debug, Clone)]
pub struct FisherSnedecor {
    df1: Tensor,
    df2: Tensor,
}

impl FisherSnedecor {
    /// Creates a `FisherSnedecor(df1, df2)` distribution after broadcasting and validating both $> 0$.
    pub fn new(df1: Tensor, df2: Tensor) -> FireResult<Self> {
        let (df1, df2) = broadcast_float_pair("FisherSnedecor::new", &df1, &df2)?;
        validate_positive_finite("FisherSnedecor::new", "df1", &df1)?;
        validate_positive_finite("FisherSnedecor::new", "df2", &df2)?;
        Ok(Self { df1, df2 })
    }

    /// Numerator degrees of freedom $d_1$.
    #[inline]
    pub fn df1(&self) -> &Tensor {
        &self.df1
    }

    /// Denominator degrees of freedom $d_2$.
    #[inline]
    pub fn df2(&self) -> &Tensor {
        &self.df2
    }

    /// Mode $\frac{d_1 - 2}{d_1}\frac{d_2}{d_2 + 2}$ for $d_1 > 2$, else `NaN`.
    pub fn mode(&self) -> FireResult<Tensor> {
        let gt2 = self.df1.gt_scalar(2.0)?;
        let two = scalar_like(2.0, &self.df1)?;
        let m = self
            .df1
            .sub(&two)?
            .div(&self.df1)?
            .mul(&self.df2.div(&self.df2.add(&two)?)?)?;
        let nan = scalar_like(f64::NAN, &self.df1)?;
        Tensor::where_cond(&gt2, &m, &nan)
    }
}

impl Distribution for FisherSnedecor {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.df1.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        let gt2 = self.df2.gt_scalar(2.0)?;
        let safe_d2 = self.df2.masked_fill(&gt2.logical_not()?, 3.0)?;
        let two = scalar_like(2.0, &self.df2)?;
        let finite = safe_d2.div(&safe_d2.sub(&two)?)?;
        let nan = scalar_like(f64::NAN, &self.df2)?;
        Tensor::where_cond(&gt2, &finite, &nan)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let gt4 = self.df2.gt_scalar(4.0)?;
        let safe_d2 = self.df2.masked_fill(&gt4.logical_not()?, 5.0)?;
        let two = scalar_like(2.0, &self.df2)?;
        let four = scalar_like(4.0, &self.df2)?;
        let numer = two
            .mul(&safe_d2.square()?)?
            .mul(&self.df1.add(&safe_d2)?.sub(&two)?)?;
        let denom = self
            .df1
            .mul(&safe_d2.sub(&two)?.square()?)?
            .mul(&safe_d2.sub(&four)?)?;
        let finite = numer.div(&denom)?;
        let nan = scalar_like(f64::NAN, &self.df2)?;
        Tensor::where_cond(&gt4, &finite, &nan)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "FisherSnedecor::entropy is not analytically defined".into(),
        ))
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("FisherSnedecor::log_prob", &self.df1, value)?;
        let nonpos = value.le_scalar(0.0)?;
        let safe_x = value.masked_fill(&nonpos, 1.0)?;
        let half = scalar_like(0.5, value)?;
        let one = scalar_like(1.0, value)?;
        let ct1 = self.df1.mul(&half)?;
        let ct2 = self.df2.mul(&half)?;
        let ct3 = self.df1.div(&self.df2)?;
        let ct12 = ct1.add(&ct2)?;
        let t1 = lgamma_tensor(&ct12)?
            .sub(&lgamma_tensor(&ct1)?)?
            .sub(&lgamma_tensor(&ct2)?)?;
        let t2 = ct1
            .mul(&ct3.log()?)?
            .add(&ct1.sub(&one)?.mul(&safe_x.log()?)?)?;
        let t3 = ct12.mul(&ct3.mul(&safe_x)?.log1p()?)?;
        t1.add(&t2)?
            .sub(&t3)?
            .masked_fill(&nonpos, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let half = scalar_like(0.5, &self.df1)?;
        let g1 = standard_gamma_rsample(&self.df1.mul(&half)?, sample_shape, rng)?;
        let g2 = standard_gamma_rsample(&self.df2.mul(&half)?, sample_shape, rng)?;
        let tiny = finfo(self.df1.dtype())?.tiny;
        let ratio = g1.div(&g2.clamp(Some(tiny), None)?)?;
        ratio
            .mul(&self.df2.div(&self.df1)?)?
            .clamp(Some(tiny), None)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 7. GeneralizedPareto
// ---------------------------------------------------------------------------

/// Generalized Pareto distribution parameterized by `loc` ($\mu \in \mathbb{R}$),
/// `scale` ($\sigma > 0$), and `concentration` ($\xi \in \mathbb{R}$), handling both
/// $\xi \neq 0$ and the exponential limit $\xi \to 0$, matching
/// `torch.distributions.GeneralizedPareto`.
#[derive(Debug, Clone)]
pub struct GeneralizedPareto {
    loc: Tensor,
    scale: Tensor,
    concentration: Tensor,
}

impl GeneralizedPareto {
    /// Creates a `GeneralizedPareto(loc, scale, concentration)` distribution after broadcasting
    /// and validating finite `loc`, `scale > 0`, and finite `concentration`.
    pub fn new(loc: Tensor, scale: Tensor, concentration: Tensor) -> FireResult<Self> {
        let (loc, scale, concentration) =
            broadcast_float_triple("GeneralizedPareto::new", &loc, &scale, &concentration)?;
        validate_no_nan("GeneralizedPareto::new", "loc", &loc)?;
        validate_positive_finite("GeneralizedPareto::new", "scale", &scale)?;
        validate_finite("GeneralizedPareto::new", "concentration", &concentration)?;
        Ok(Self {
            loc,
            scale,
            concentration,
        })
    }

    /// Location parameter $\mu$.
    #[inline]
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }

    /// Scale parameter $\sigma > 0$.
    #[inline]
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }

    /// Shape / concentration parameter $\xi$.
    #[inline]
    pub fn concentration(&self) -> &Tensor {
        &self.concentration
    }

    /// Distribution mode $\mu$.
    #[inline]
    pub fn mode(&self) -> &Tensor {
        &self.loc
    }

    /// Log survival function $\ln(1 - F(x))$.
    pub fn log_survival_function(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("GeneralizedPareto::log_survival_function", &self.loc, value)?;
        let z = value.sub(&self.loc)?.div(&self.scale)?;
        let eq_zero = self.concentration.abs()?.le_scalar(1e-8)?;
        let one = scalar_like(1.0, value)?;
        let safe_conc = Tensor::where_cond(&eq_zero, &one, &self.concentration)?;
        let below = z.le_scalar(0.0)?;
        let above = self
            .concentration
            .lt_scalar(0.0)?
            .logical_and(&eq_zero.logical_not()?)?
            .logical_and(&safe_conc.mul(&z)?.le_scalar(-1.0)?)?;
        let outside = below.logical_or(&above)?;
        let safe_z = z.masked_fill(&outside, 0.0)?;
        let where_nonzero = safe_conc.mul(&safe_z)?.log1p()?.neg()?.div(&safe_conc)?;
        let log_sf = Tensor::where_cond(&eq_zero, &safe_z.neg()?, &where_nonzero)?
            .masked_fill(&below, 0.0)?
            .masked_fill(&above, f64::NEG_INFINITY)?;
        Tensor::where_cond(&value.isnan()?, value, &log_sf)
    }

    /// Cumulative distribution function $F(x)$.
    pub fn cdf(&self, value: &Tensor) -> FireResult<Tensor> {
        let log_sf = self.log_survival_function(value)?;
        log_sf.expm1()?.neg()
    }

    /// Inverse cumulative distribution function (quantile) $F^{-1}(u)$.
    pub fn icdf(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("GeneralizedPareto::icdf", &self.loc, value)?;
        let eq_zero = self.concentration.abs()?.le_scalar(1e-8)?;
        let one = scalar_like(1.0, value)?;
        let safe_conc = Tensor::where_cond(&eq_zero, &one, &self.concentration)?;
        let logu = value.neg()?.log1p()?;
        let where_nonzero = self.loc.add(
            &self
                .scale
                .div(&safe_conc)?
                .mul(&safe_conc.neg()?.mul(&logu)?.expm1()?)?,
        )?;
        let where_zero = self.loc.sub(&self.scale.mul(&logu)?)?;
        Tensor::where_cond(&eq_zero, &where_zero, &where_nonzero)
    }
}

impl Distribution for GeneralizedPareto {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.loc.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        let valid = self.concentration.lt_scalar(1.0)?;
        let safe_c = self.concentration.masked_fill(&valid.logical_not()?, 0.5)?;
        let one = scalar_like(1.0, &self.concentration)?;
        let finite = self.loc.add(&self.scale.div(&one.sub(&safe_c)?)?)?;
        let nan = scalar_like(f64::NAN, &self.concentration)?;
        Tensor::where_cond(&valid, &finite, &nan)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let valid = self.concentration.lt_scalar(0.5)?;
        let safe_c = self
            .concentration
            .masked_fill(&valid.logical_not()?, 0.25)?;
        let one = scalar_like(1.0, &self.concentration)?;
        let two = scalar_like(2.0, &self.concentration)?;
        let denom = one
            .sub(&safe_c)?
            .square()?
            .mul(&one.sub(&two.mul(&safe_c)?)?)?;
        let finite = self.scale.square()?.div(&denom)?;
        let nan = scalar_like(f64::NAN, &self.concentration)?;
        Tensor::where_cond(&valid, &finite, &nan)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.scale)?;
        self.scale.log()?.add(&self.concentration)?.add(&one)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("GeneralizedPareto::log_prob", &self.loc, value)?;
        let z = value.sub(&self.loc)?.div(&self.scale)?;
        let eq_zero = self.concentration.abs()?.le_scalar(1e-8)?;
        let one = scalar_like(1.0, value)?;
        let safe_conc = Tensor::where_cond(&eq_zero, &one, &self.concentration)?;

        let below = z.lt_scalar(0.0)?;
        let raw_arg = safe_conc.mul(&z)?;
        let above = self
            .concentration
            .lt_scalar(0.0)?
            .logical_and(&raw_arg.lt_scalar(-1.0)?)?;
        let outside = below.logical_or(&above)?;
        let safe_z = z.masked_fill(&outside, 0.0)?;
        let safe_arg = safe_conc.mul(&safe_z)?;

        let y = safe_conc.reciprocal()?.add(&one)?;
        let y_zero = y.eq_scalar(0.0)?;
        let safe_log1p = safe_arg.masked_fill(&y_zero, 0.0)?.log1p()?;
        let where_nonzero = y.mul(&safe_log1p)?.masked_fill(&y_zero, 0.0)?;

        let term = Tensor::where_cond(&eq_zero, &safe_z, &where_nonzero)?;
        let lp = self
            .scale
            .log()?
            .neg()?
            .sub(&term)?
            .masked_fill(&outside, f64::NEG_INFINITY)?;
        let is_nan = value.isnan()?;
        Tensor::where_cond(&is_nan, value, &lp)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let u = rand_tensor(shape.dims(), self.loc.dtype(), self.loc.device(), rng, true)?;
        self.icdf(&u)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 8. ContinuousBernoulli
// ---------------------------------------------------------------------------

/// Continuous Bernoulli distribution on $[0, 1]$ parameterized by `probs` ($p \in [0, 1]$) or
/// `logits`, using PyTorch's exact Taylor series approximation in the unstable region around
/// $p = 0.5$ (`lims = (0.499, 0.501)`), matching `torch.distributions.ContinuousBernoulli`.
#[derive(Debug, Clone)]
pub struct ContinuousBernoulli {
    probs: Tensor,
    logits: Tensor,
    lims: (f64, f64),
}

impl ContinuousBernoulli {
    /// Default unstable-region boundaries around `0.5` matching PyTorch (`(0.499, 0.501)`).
    pub const DEFAULT_LIMS: (f64, f64) = (0.499, 0.501);

    /// Creates a `ContinuousBernoulli` from probabilities in `[0, 1]` using default `lims`.
    pub fn from_probs(probs: Tensor) -> FireResult<Self> {
        Self::from_probs_with_lims(probs, Self::DEFAULT_LIMS)
    }

    /// Creates a `ContinuousBernoulli` from log-odds `logits` using default `lims`.
    pub fn from_logits(logits: Tensor) -> FireResult<Self> {
        Self::from_logits_with_lims(logits, Self::DEFAULT_LIMS)
    }

    /// Creates a `ContinuousBernoulli` from `probs` with custom Taylor-approximation bounds `lims`.
    pub fn from_probs_with_lims(probs: Tensor, lims: (f64, f64)) -> FireResult<Self> {
        Self::validate_lims(lims, "ContinuousBernoulli::from_probs_with_lims")?;
        validate_float_tensor("ContinuousBernoulli::from_probs_with_lims", &probs)?;
        validate_unit_probs("ContinuousBernoulli::from_probs_with_lims", &probs)?;
        let clamped = clamp_probs(&probs)?;
        let logits = binary_probs_to_logits(&clamped)?;
        Ok(Self {
            probs: clamped,
            logits,
            lims,
        })
    }

    /// Creates a `ContinuousBernoulli` from `logits` with custom Taylor-approximation bounds `lims`.
    pub fn from_logits_with_lims(logits: Tensor, lims: (f64, f64)) -> FireResult<Self> {
        Self::validate_lims(lims, "ContinuousBernoulli::from_logits_with_lims")?;
        validate_float_tensor("ContinuousBernoulli::from_logits_with_lims", &logits)?;
        validate_no_nan(
            "ContinuousBernoulli::from_logits_with_lims",
            "logits",
            &logits,
        )?;
        let probs = clamp_probs(&logits.sigmoid()?)?;
        Ok(Self {
            probs,
            logits,
            lims,
        })
    }

    fn validate_lims(lims: (f64, f64), op: &str) -> FireResult<()> {
        if !lims.0.is_finite()
            || !lims.1.is_finite()
            || !(0.0 < lims.0 && lims.0 < 0.5 && 0.5 < lims.1 && lims.1 < 1.0)
        {
            return Err(FireError::InvalidArgument(format!(
                "{op}: `lims` must satisfy 0 < lims.0 < 0.5 < lims.1 < 1, got {lims:?}"
            )));
        }
        Ok(())
    }

    /// Clamped distribution parameter $\lambda \in (0, 1)$.
    #[inline]
    pub fn probs(&self) -> &Tensor {
        &self.probs
    }

    /// Log-odds parameter $\operatorname{logit}(\lambda)$.
    #[inline]
    pub fn logits(&self) -> &Tensor {
        &self.logits
    }

    /// Unstable-region threshold `(lo, hi)` around `0.5`.
    #[inline]
    pub const fn lims(&self) -> (f64, f64) {
        self.lims
    }

    fn outside_unstable_region(&self) -> FireResult<Tensor> {
        self.probs
            .le_scalar(self.lims.0)?
            .logical_or(&self.probs.gt_scalar(self.lims.1)?)
    }

    fn cut_probs(&self, outside: &Tensor) -> FireResult<Tensor> {
        let lim_lo = scalar_like(self.lims.0, &self.probs)?;
        Tensor::where_cond(outside, &self.probs, &lim_lo)
    }

    /// Log normalizing constant $\ln C(\lambda)$ with PyTorch's Taylor branch near $\lambda = 0.5$.
    pub fn log_normalizing_constant(&self) -> FireResult<Tensor> {
        let outside = self.outside_unstable_region()?;
        let cut = self.cut_probs(&outside)?;
        let le_half = cut.le_scalar(0.5)?;
        let ge_half = cut.ge_scalar(0.5)?;
        let zero = scalar_like(0.0, &cut)?;
        let one = scalar_like(1.0, &cut)?;
        let two = scalar_like(2.0, &cut)?;
        let neg_two = scalar_like(-2.0, &cut)?;

        let below = Tensor::where_cond(&le_half, &cut, &zero)?;
        let above = Tensor::where_cond(&ge_half, &cut, &one)?;
        let denom_log = Tensor::where_cond(
            &le_half,
            &neg_two.mul(&below)?.log1p()?,
            &two.mul(&above)?.sub(&one)?.log()?,
        )?;
        let numer_log = cut.neg()?.log1p()?.sub(&cut.log()?)?.abs()?.log()?;
        let log_norm = numer_log.sub(&denom_log)?;

        let half = scalar_like(0.5, &self.probs)?;
        let x = self.probs.sub(&half)?.square()?;
        let ln2 = scalar_like(LN_2, &self.probs)?;
        let c1 = scalar_like(4.0 / 3.0, &self.probs)?;
        let c2 = scalar_like(104.0 / 45.0, &self.probs)?;
        let taylor = ln2.add(&c1.add(&c2.mul(&x)?)?.mul(&x)?)?;
        Tensor::where_cond(&outside, &log_norm, &taylor)
    }

    /// Cumulative distribution function on $[0, 1]$.
    pub fn cdf(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("ContinuousBernoulli::cdf", &self.probs, value)?;
        let le_zero = value.le_scalar(0.0)?;
        let ge_one = value.ge_scalar(1.0)?;
        let safe_v = value.masked_fill(&le_zero.logical_or(&ge_one)?, 0.5)?;
        let outside = self.outside_unstable_region()?;
        let cut = self.cut_probs(&outside)?;
        let one = scalar_like(1.0, value)?;
        let two = scalar_like(2.0, value)?;
        let cdfs = cut
            .pow_tensor(&safe_v)?
            .mul(&one.sub(&cut)?.pow_tensor(&one.sub(&safe_v)?)?)?
            .add(&cut)?
            .sub(&one)?
            .div(&two.mul(&cut)?.sub(&one)?)?;
        let unbounded = Tensor::where_cond(&outside, &cdfs, &safe_v)?;
        unbounded
            .masked_fill(&le_zero, 0.0)?
            .masked_fill(&ge_one, 1.0)
    }

    /// Inverse cumulative distribution function (quantile) on $[0, 1]$.
    pub fn icdf(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("ContinuousBernoulli::icdf", &self.probs, value)?;
        let outside = self.outside_unstable_region()?;
        let cut = self.cut_probs(&outside)?;
        let one = scalar_like(1.0, value)?;
        let two = scalar_like(2.0, value)?;
        let log1m_cut = cut.neg()?.log1p()?;
        let numer = cut
            .neg()?
            .add(&value.mul(&two.mul(&cut)?.sub(&one)?)?)?
            .log1p()?
            .sub(&log1m_cut)?;
        let denom = cut.log()?.sub(&log1m_cut)?;
        Tensor::where_cond(&outside, &numer.div(&denom)?, value)
    }
}

impl Distribution for ContinuousBernoulli {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.probs.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        let outside = self.outside_unstable_region()?;
        let cut = self.cut_probs(&outside)?;
        let one = scalar_like(1.0, &cut)?;
        let two = scalar_like(2.0, &cut)?;
        let log_diff = cut.neg()?.log1p()?.sub(&cut.log()?)?;
        let mus = cut
            .div(&two.mul(&cut)?.sub(&one)?)?
            .add(&log_diff.reciprocal()?)?;

        let half = scalar_like(0.5, &self.probs)?;
        let d = self.probs.sub(&half)?;
        let c1 = scalar_like(1.0 / 3.0, &self.probs)?;
        let c2 = scalar_like(16.0 / 45.0, &self.probs)?;
        let taylor = half.add(&c1.add(&c2.mul(&d.square()?)?)?.mul(&d)?)?;
        Tensor::where_cond(&outside, &mus, &taylor)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let outside = self.outside_unstable_region()?;
        let cut = self.cut_probs(&outside)?;
        let one = scalar_like(1.0, &cut)?;
        let two = scalar_like(2.0, &cut)?;
        let log_diff = cut.neg()?.log1p()?.sub(&cut.log()?)?;
        let vars = cut
            .mul(&cut.sub(&one)?)?
            .div(&one.sub(&two.mul(&cut)?)?.square()?)?
            .add(&log_diff.square()?.reciprocal()?)?;

        let half = scalar_like(0.5, &self.probs)?;
        let x = self.probs.sub(&half)?.square()?;
        let c0 = scalar_like(1.0 / 12.0, &self.probs)?;
        let c1 = scalar_like(1.0 / 15.0, &self.probs)?;
        let c2 = scalar_like(128.0 / 945.0, &self.probs)?;
        let taylor = c0.sub(&c1.sub(&c2.mul(&x)?)?.mul(&x)?)?;
        Tensor::where_cond(&outside, &vars, &taylor)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let log_p0 = self.probs.neg()?.log1p()?;
        let log_p1 = self.probs.log()?;
        self.mean()?
            .mul(&log_p0.sub(&log_p1)?)?
            .sub(&self.log_normalizing_constant()?)?
            .sub(&log_p0)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("ContinuousBernoulli::log_prob", &self.logits, value)?;
        let outside = value.lt_scalar(0.0)?.logical_or(&value.gt_scalar(1.0)?)?;
        let safe_v = value.masked_fill(&outside, 0.5)?;
        bce_with_logits(&self.logits, &safe_v)?
            .neg()?
            .add(&self.log_normalizing_constant()?)?
            .masked_fill(&outside, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let u = rand_tensor(
            shape.dims(),
            self.probs.dtype(),
            self.probs.device(),
            rng,
            true,
        )?;
        self.icdf(&u)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 9. OneHotCategoricalStraightThrough
// ---------------------------------------------------------------------------

/// Reparameterizable [`OneHotCategorical`] distribution using the Straight-Through gradient
/// estimator `samples + (probs - probs.detach())`, matching
/// `torch.distributions.OneHotCategoricalStraightThrough`.
#[derive(Debug, Clone)]
pub struct OneHotCategoricalStraightThrough {
    inner: OneHotCategorical,
}

impl OneHotCategoricalStraightThrough {
    /// Creates a `OneHotCategoricalStraightThrough` from non-negative `probs`.
    pub fn from_probs(probs: Tensor) -> FireResult<Self> {
        Ok(Self {
            inner: OneHotCategorical::from_probs(probs)?,
        })
    }

    /// Creates a `OneHotCategoricalStraightThrough` from unnormalized `logits`.
    pub fn from_logits(logits: Tensor) -> FireResult<Self> {
        Ok(Self {
            inner: OneHotCategorical::from_logits(logits)?,
        })
    }

    /// Normalized category probabilities.
    #[inline]
    pub fn probs(&self) -> &Tensor {
        self.inner.probs()
    }

    /// Normalized category log-probabilities (`log_softmax`).
    #[inline]
    pub fn logits(&self) -> &Tensor {
        self.inner.logits()
    }

    /// Number of discrete categories $K$.
    #[inline]
    pub fn num_events(&self) -> usize {
        self.inner.num_events()
    }
}

impl Distribution for OneHotCategoricalStraightThrough {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.inner.batch_shape()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        self.inner.event_shape()
    }

    fn mean(&self) -> FireResult<Tensor> {
        self.inner.mean()
    }

    fn variance(&self) -> FireResult<Tensor> {
        self.inner.variance()
    }

    fn entropy(&self) -> FireResult<Tensor> {
        self.inner.entropy()
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        self.inner.log_prob(value)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        self.inner.sample(sample_shape, rng)
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let samples = self.inner.sample(sample_shape, rng)?;
        let probs = self.inner.probs();
        samples.add(&probs.sub(&probs.detach())?)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fire_tensor::{gradcheck, GradcheckConfig};

    fn assert_close(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            if e.is_nan() {
                assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
            } else if e.is_infinite() {
                assert_eq!(g, e, "{label}[{i}]: expected {e}, got {g}");
            } else {
                assert!(
                    (g - e).abs() <= tol,
                    "{label}[{i}]: got {g:.15}, expected {e:.15}, diff={} (tol={tol})",
                    (g - e).abs()
                );
            }
        }
    }

    #[test]
    fn low_rank_mvn_lkj_and_logistic_normal_parity() -> FireResult<()> {
        let mut rng = Generator::new(42);

        // 1. LowRankMultivariateNormal
        let loc = Tensor::from_f64(&[0.5, -0.2, 0.1], &[3], Device::Cpu)?;
        let cov_factor = Tensor::from_f64(&[0.6, -0.4, 0.3], &[3, 1], Device::Cpu)?;
        let cov_diag = Tensor::from_f64(&[0.5, 0.8, 0.6], &[3], Device::Cpu)?;
        let val = Tensor::from_f64(&[0.2, 0.1, -0.3], &[3], Device::Cpu)?;
        let lrmvn = LowRankMultivariateNormal::new(loc, cov_factor, cov_diag)?;
        assert_close(
            "lrmvn_lp",
            &lrmvn.log_prob(&val)?.to_f64_vec()?,
            &[-2.564_851_773_741_763],
            1e-12,
        );
        assert_close(
            "lrmvn_mean",
            &lrmvn.mean()?.to_f64_vec()?,
            &[0.5, -0.2, 0.1],
            1e-12,
        );
        assert_close(
            "lrmvn_var",
            &lrmvn.variance()?.to_f64_vec()?,
            &[0.86, 0.96, 0.69],
            1e-12,
        );
        assert_close(
            "lrmvn_ent",
            &lrmvn.entropy()?.to_f64_vec()?,
            &[3.907_031_725_432_584_6],
            1e-12,
        );
        let s = lrmvn.rsample(&[4], &mut rng)?;
        assert_eq!(s.dims(), &[4, 3]);

        // 2. LKJCholesky (re-exported)
        let lkj = LKJCholesky::new(3, Tensor::from_f64(&[2.0], &[], Device::Cpu)?)?;
        let l_val = Tensor::from_f64(
            &[1.0, 0.0, 0.0, 0.6, 0.8, 0.0, -0.36, 0.48, 0.8],
            &[3, 3],
            Device::Cpu,
        )?;
        assert_close(
            "lkj_lp",
            &lkj.log_prob(&l_val)?.to_f64_vec()?,
            &[-1.731_201_094_698_177_5],
            1e-12,
        );
        assert!(LKJCholesky::new(3, Tensor::from_f64(&[0.0], &[], Device::Cpu)?).is_err());

        // 3. LogisticNormal (re-exported)
        let lgn = LogisticNormal::new(
            Tensor::from_f64(&[0.2, -0.3], &[2], Device::Cpu)?,
            Tensor::from_f64(&[0.8, 1.1], &[2], Device::Cpu)?,
        )?;
        let y = Tensor::from_f64(&[0.25, 0.35, 0.4], &[3], Device::Cpu)?;
        assert_close(
            "lgn_lp",
            &lgn.log_prob(&y)?.to_f64_vec()?,
            &[1.344_515_493_945_496],
            1e-12,
        );
        Ok(())
    }

    #[test]
    fn kumaraswamy_inverse_gamma_fisher_snedecor_parity() -> FireResult<()> {
        let mut rng = Generator::new(77);

        // 4. Kumaraswamy
        let kum = Kumaraswamy::new(
            Tensor::from_f64(&[2.0, 1.5], &[2], Device::Cpu)?,
            Tensor::from_f64(&[3.0, 2.5], &[2], Device::Cpu)?,
        )?;
        let x_k = Tensor::from_f64(&[0.4, 0.7], &[2], Device::Cpu)?;
        assert_close(
            "kum_lp",
            &kum.log_prob(&x_k)?.to_f64_vec()?,
            &[0.526_761_963_064_344_5, -0.178_191_518_923_348_95],
            1e-12,
        );
        assert_close(
            "kum_mean",
            &kum.mean()?.to_f64_vec()?,
            &[0.457_142_857_142_857, 0.404_002_071_134_785_3],
            1e-12,
        );
        assert_close(
            "kum_var",
            &kum.variance()?.to_f64_vec()?,
            &[0.041_020_408_163_265_41, 0.048_038_779_495_063_91],
            1e-12,
        );
        assert_close(
            "kum_ent",
            &kum.entropy()?.to_f64_vec()?,
            &[-0.208_426_135_894_721_8, -0.161_631_738_133_394_04],
            1e-12,
        );
        assert_eq!(kum.rsample(&[3], &mut rng)?.dims(), &[3, 2]);

        // 5. InverseGamma
        let ig = InverseGamma::new(
            Tensor::from_f64(&[3.5, 4.0], &[2], Device::Cpu)?,
            Tensor::from_f64(&[2.0, 1.5], &[2], Device::Cpu)?,
        )?;
        let x_ig = Tensor::from_f64(&[1.2, 0.8], &[2], Device::Cpu)?;
        assert_close(
            "ig_lp",
            &ig.log_prob(&x_ig)?.to_f64_vec()?,
            &[-1.262_072_142_626_728, -0.929_181_280_224_348_9],
            1e-12,
        );
        assert_close("ig_mean", &ig.mean()?.to_f64_vec()?, &[0.8, 0.5], 1e-12);
        assert_close(
            "ig_var",
            &ig.variance()?.to_f64_vec()?,
            &[0.426_666_666_666_666_7, 0.125],
            1e-12,
        );
        assert_close(
            "ig_ent",
            &ig.entropy()?.to_f64_vec()?,
            &[0.429_915_900_003_425_83, -0.083_363_764_822_781_4],
            1e-12,
        );
        // Mean/variance infinite boundaries for concentration <= 1 and <= 2
        let ig_inf = InverseGamma::new(
            Tensor::from_f64(&[0.8, 1.5], &[2], Device::Cpu)?,
            Tensor::from_f64(&[1.0, 1.0], &[2], Device::Cpu)?,
        )?;
        assert_close(
            "ig_inf_mean",
            &ig_inf.mean()?.to_f64_vec()?,
            &[f64::INFINITY, 2.0],
            1e-12,
        );
        assert_close(
            "ig_inf_var",
            &ig_inf.variance()?.to_f64_vec()?,
            &[f64::INFINITY, f64::INFINITY],
            0.0,
        );
        assert!(InverseGamma::new(
            Tensor::from_f64(&[3.0, 4.0], &[2], Device::Cpu)?,
            Tensor::from_f64(&[-1.0, 2.0], &[2], Device::Cpu)?,
        )
        .is_err());

        // 6. FisherSnedecor
        let fs = FisherSnedecor::new(
            Tensor::from_f64(&[5.0, 6.0], &[2], Device::Cpu)?,
            Tensor::from_f64(&[8.0, 10.0], &[2], Device::Cpu)?,
        )?;
        let x_fs = Tensor::from_f64(&[1.5, 0.85], &[2], Device::Cpu)?;
        assert_close(
            "fs_lp",
            &fs.log_prob(&x_fs)?.to_f64_vec()?,
            &[-1.279_781_825_390_797_8, -0.500_431_586_750_661_7],
            1e-12,
        );
        assert_close(
            "fs_mean",
            &fs.mean()?.to_f64_vec()?,
            &[1.333_333_333_333_333_3, 1.25],
            1e-12,
        );
        assert_close(
            "fs_var",
            &fs.variance()?.to_f64_vec()?,
            &[1.955_555_555_555_555_5, 1.215_277_777_777_777_7],
            1e-12,
        );
        assert!(fs.entropy().is_err());
        assert_eq!(fs.rsample(&[3], &mut rng)?.dims(), &[3, 2]);
        Ok(())
    }

    #[test]
    fn generalized_pareto_cont_bernoulli_and_one_hot_st_parity() -> FireResult<()> {
        let mut rng = Generator::new(99);
        let cfg = GradcheckConfig::default();

        // 7. GeneralizedPareto
        let gp = GeneralizedPareto::new(
            Tensor::from_f64(&[0.0, 1.0], &[2], Device::Cpu)?,
            Tensor::from_f64(&[1.5, 2.0], &[2], Device::Cpu)?,
            Tensor::from_f64(&[0.2, -0.1], &[2], Device::Cpu)?,
        )?;
        let x_gp = Tensor::from_f64(&[1.2, 2.5], &[2], Device::Cpu)?;
        assert_close(
            "gp_lp",
            &gp.log_prob(&x_gp)?.to_f64_vec()?,
            &[-1.295_985_221_862_793, -1.394_801_139_831_543],
            1e-6,
        );
        assert_close(
            "gp_mean",
            &gp.mean()?.to_f64_vec()?,
            &[1.875, 2.818_181_818_181_818_3],
            1e-12,
        );
        assert_close(
            "gp_var",
            &gp.variance()?.to_f64_vec()?,
            &[5.859_375, 2.754_820_936_639_118_5],
            1e-12,
        );
        assert_close(
            "gp_ent",
            &gp.entropy()?.to_f64_vec()?,
            &[1.605_465_108_108_164_4, 1.593_147_180_559_945_4],
            1e-12,
        );

        // Exponential limit (concentration == 0)
        let gp0 = GeneralizedPareto::new(
            Tensor::from_f64(&[0.0], &[1], Device::Cpu)?,
            Tensor::from_f64(&[2.0], &[1], Device::Cpu)?,
            Tensor::from_f64(&[0.0], &[1], Device::Cpu)?,
        )?;
        assert_close(
            "gp0_lp",
            &gp0.log_prob(&Tensor::from_f64(&[1.0], &[1], Device::Cpu)?)?
                .to_f64_vec()?,
            &[-2.0_f64.ln() - 0.5],
            1e-12,
        );

        // 8. ContinuousBernoulli (both standard and Taylor unstable region near 0.5)
        let cb =
            ContinuousBernoulli::from_probs(Tensor::from_f64(&[0.3, 0.7], &[2], Device::Cpu)?)?;
        let x_cb = Tensor::from_f64(&[0.25, 0.8], &[2], Device::Cpu)?;
        assert_close(
            "cb_lp",
            &cb.log_prob(&x_cb)?.to_f64_vec()?,
            &[0.182_088_341_844_925_5, 0.224_453_234_864_285_7],
            1e-12,
        );
        assert_close(
            "cb_mean",
            &cb.mean()?.to_f64_vec()?,
            &[0.430_222_501_143_828_65, 0.569_777_498_856_171_2],
            1e-12,
        );
        assert_close(
            "cb_var",
            &cb.variance()?.to_f64_vec()?,
            &[0.080_425_152_206_194_28, 0.080_425_152_206_194_5],
            1e-12,
        );
        assert_close(
            "cb_ent",
            &cb.entropy()?.to_f64_vec()?,
            &[-0.029_386_202_232_129_12, -0.029_386_202_232_128_955],
            1e-12,
        );

        let cb_half =
            ContinuousBernoulli::from_probs(Tensor::from_f64(&[0.5], &[1], Device::Cpu)?)?;
        assert_close(
            "cb_half_mean",
            &cb_half.mean()?.to_f64_vec()?,
            &[0.5],
            1e-12,
        );
        assert_close(
            "cb_half_var",
            &cb_half.variance()?.to_f64_vec()?,
            &[1.0 / 12.0],
            1e-12,
        );
        assert_close(
            "cb_half_ent",
            &cb_half.entropy()?.to_f64_vec()?,
            &[0.0],
            1e-12,
        );

        // Gradcheck on Kumaraswamy log_prob
        let a_g = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let b_g = Tensor::from_f64(&[3.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let x_g = Tensor::from_f64(&[0.4], &[1], Device::Cpu)?;
        gradcheck(
            |ins| Kumaraswamy::new(ins[0].clone(), ins[1].clone())?.log_prob(&x_g),
            &[&a_g, &b_g],
            cfg,
        )?;

        // 9. OneHotCategoricalStraightThrough (parity + ST backward gradient)
        let probs = Tensor::from_f64(&[0.2, 0.5, 0.3], &[3], Device::Cpu)?.with_requires_grad(true);
        let ohst = OneHotCategoricalStraightThrough::from_probs(probs.clone())?;
        let v_oh = Tensor::from_f64(&[0.0, 1.0, 0.0], &[3], Device::Cpu)?;
        assert_close(
            "ohst_lp",
            &ohst.log_prob(&v_oh)?.to_f64_vec()?,
            &[0.5_f64.ln()],
            1e-12,
        );
        assert_close(
            "ohst_mean",
            &ohst.mean()?.to_f64_vec()?,
            &[0.2, 0.5, 0.3],
            1e-12,
        );
        assert_close(
            "ohst_var",
            &ohst.variance()?.to_f64_vec()?,
            &[0.16, 0.25, 0.21],
            1e-12,
        );
        assert_close(
            "ohst_ent",
            &ohst.entropy()?.to_f64_vec()?,
            &[1.029_653_014_064_573_7],
            1e-12,
        );

        let st_sample = ohst.rsample(&[2], &mut rng)?;
        assert_eq!(st_sample.dims(), &[2, 3]);
        assert!(st_sample.requires_grad());
        let w = Tensor::from_f64(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
        st_sample.mul(&w)?.sum_dims(&[], false)?.backward()?;
        let g = probs
            .grad()
            .ok_or_else(|| FireError::BackendError("missing straight-through grad".into()))?;
        // Forward normalized probs = p / sum(p), where sum(p) = 1.0, so d(w . (p/sum(p)))/dp_i = w_i - (w . p)
        // summed over 2 samples: 2 * ([1, 2, 3] - (0.2 + 1.0 + 0.9)) = 2 * [-1.1, -0.1, 0.9] = [-2.2, -0.2, 1.8].
        assert_close("ohst_st_grad", &g.to_f64_vec()?, &[-2.2, -0.2, 1.8], 1e-12);
        Ok(())
    }

    fn gammainc_p_f64(a: f64, x: f64) -> f64 {
        let log_prefix = -x + a * x.ln() - crate::special::lgamma_f64(a);
        if x < a + 1.0 {
            let mut term = 1.0 / a;
            let mut sum = term;
            for k in 1..12_000 {
                term *= x / (a + k as f64);
                sum += term;
                if term.abs() <= 1e-16 * sum.abs() {
                    break;
                }
            }
            log_prefix.exp() * sum
        } else {
            const FPMIN: f64 = 1e-30;
            let mut b = x + 1.0 - a;
            let mut c = 1.0 / FPMIN;
            let mut d = 1.0 / b;
            let mut h = d;
            for i in 1..2_000 {
                let fi = i as f64;
                let an = -fi * (fi - a);
                b += 2.0;
                d = an * d + b;
                if d.abs() < FPMIN {
                    d = FPMIN;
                }
                c = b + an / c;
                if c.abs() < FPMIN {
                    c = FPMIN;
                }
                d = 1.0 / d;
                let del = d * c;
                h *= del;
                if (del - 1.0).abs() < 1e-15 {
                    break;
                }
            }
            1.0 - log_prefix.exp() * h
        }
    }

    #[test]
    fn standard_gamma_grad_matches_finite_difference_gammainc() {
        use crate::continuous::standard_gamma_grad_f64;
        use crate::special::lgamma_f64;

        let cases = [
            // Small a = 0.3 (both x < a + 1 and x >= a + 1)
            (0.3, 0.05),
            (0.3, 0.5),
            (0.3, 2.0),
            // Boundary & medium a = 1.0, 2.0, 2.5 (both regimes)
            (1.0, 1.0),
            (1.0, 2.5),
            (2.0, 3.5),
            (2.5, 1.0),
            (2.5, 3.49),
            (2.5, 3.51),
            (2.5, 8.0),
            // Large a = 20.0 (both regimes)
            (20.0, 15.0),
            (20.0, 25.0),
        ];
        for (a, x) in cases {
            let got = standard_gamma_grad_f64(a, x);
            let h = 1e-6 * a.max(1.0);
            let dp_da = (gammainc_p_f64(a + h, x) - gammainc_p_f64(a - h, x)) / (2.0 * h);
            let pdf = (-x + (a - 1.0) * x.ln() - lgamma_f64(a)).exp();
            let fd = -dp_da / pdf;
            assert!(
                got > 0.0 && (got - fd).abs() < 1e-7,
                "standard_gamma_grad({a}, {x}): got {got:.12}, fd {fd:.12}, diff={}",
                (got - fd).abs()
            );
        }

        // Edge guards
        assert_eq!(standard_gamma_grad_f64(2.0, 0.0), 0.0);
        assert_eq!(standard_gamma_grad_f64(2.0, -1.0), 0.0);
        assert_eq!(standard_gamma_grad_f64(f64::NAN, 1.0), 0.0);
        assert_eq!(standard_gamma_grad_f64(2.0, f64::INFINITY), 0.0);
    }

    #[test]
    fn inverse_gamma_and_fisher_snedecor_rsample_unbiased_gradients() -> FireResult<()> {
        let mut rng = Generator::new(2026);

        // InverseGamma(3.5, 2.0): E[Y] = b / (a - 1) => dE/da = -0.32, dE/db = +0.40
        let ig_a = Tensor::from_f64(&[3.5], &[1], Device::Cpu)?.with_requires_grad(true);
        let ig_b = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let ig = InverseGamma::new(ig_a.clone(), ig_b.clone())?;
        let ig_samples = ig.rsample(&[20_000], &mut rng)?;
        ig_samples.mean_dims(&[], false)?.backward()?;
        let grad_a = ig_a
            .grad()
            .ok_or_else(|| FireError::BackendError("missing InverseGamma grad_a".into()))?
            .to_f64_vec()?[0];
        let grad_b = ig_b
            .grad()
            .ok_or_else(|| FireError::BackendError("missing InverseGamma grad_b".into()))?
            .to_f64_vec()?[0];
        assert!(
            (grad_a - (-0.32)).abs() < 0.025,
            "InverseGamma grad_a={grad_a} expected ~-0.32"
        );
        assert!(
            (grad_b - 0.40).abs() < 0.02,
            "InverseGamma grad_b={grad_b} expected ~0.40"
        );

        // FisherSnedecor(5.0, 10.0): E[F] = d2 / (d2 - 2) => dE/dd1 = 0.0, dE/dd2 = -2/64 = -0.03125
        let fs_d1 = Tensor::from_f64(&[5.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let fs_d2 = Tensor::from_f64(&[10.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let fs = FisherSnedecor::new(fs_d1.clone(), fs_d2.clone())?;
        let fs_samples = fs.rsample(&[20_000], &mut rng)?;
        fs_samples.mean_dims(&[], false)?.backward()?;
        let grad_d1 = fs_d1
            .grad()
            .ok_or_else(|| FireError::BackendError("missing FisherSnedecor grad_df1".into()))?
            .to_f64_vec()?[0];
        let grad_d2 = fs_d2
            .grad()
            .ok_or_else(|| FireError::BackendError("missing FisherSnedecor grad_df2".into()))?
            .to_f64_vec()?[0];
        assert!(
            grad_d1.abs() < 0.015,
            "FisherSnedecor grad_df1={grad_d1} expected ~0.0"
        );
        assert!(
            grad_d2 < 0.0 && (grad_d2 - (-0.03125)).abs() < 0.01,
            "FisherSnedecor grad_df2={grad_d2} expected ~-0.03125"
        );
        Ok(())
    }

    #[test]
    fn tails_boundary_and_backward_safety() -> FireResult<()> {
        // Kumaraswamy::cdf backward when x >= 1 and concentration0 < 1
        let ka = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let kb = Tensor::from_f64(&[0.5], &[1], Device::Cpu)?.with_requires_grad(true);
        let kum = Kumaraswamy::new(ka.clone(), kb.clone())?;
        let x_k = Tensor::from_f64(&[-0.5, 0.0, 1.0, 1.5], &[4], Device::Cpu)?;
        let cdf_k = kum.cdf(&x_k)?;
        assert_close(
            "kum_cdf_edges",
            &cdf_k.to_f64_vec()?,
            &[0.0, 0.0, 1.0, 1.0],
            1e-14,
        );
        cdf_k.sum_dims(&[], false)?.backward()?;
        assert_close(
            "kum_cdf_edge_grad_a",
            &ka.grad()
                .ok_or_else(|| FireError::BackendError("missing kum grad_a".into()))?
                .to_f64_vec()?,
            &[0.0],
            1e-14,
        );
        assert_close(
            "kum_cdf_edge_grad_b",
            &kb.grad()
                .ok_or_else(|| FireError::BackendError("missing kum grad_b".into()))?
                .to_f64_vec()?,
            &[0.0],
            1e-14,
        );

        // Kumaraswamy::icdf out-of-domain -> NaN, exact 0/1 edges, cancellation-free small u
        let ia = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let ib = Tensor::from_f64(&[3.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let kum_i = Kumaraswamy::new(ia.clone(), ib.clone())?;
        let u_k = Tensor::from_f64(&[-0.1, 0.0, 1e-12, 1.0, 1.1], &[5], Device::Cpu)?;
        let q_k = kum_i.icdf(&u_k)?;
        let exp_small = (-((1.0 / 3.0) * (-1e-12_f64).ln_1p()).exp_m1()).powf(0.5);
        assert_close(
            "kum_icdf_edges",
            &q_k.to_f64_vec()?,
            &[f64::NAN, 0.0, exp_small, 1.0, f64::NAN],
            1e-14,
        );
        let u_edges = Tensor::from_f64(&[0.0, 0.5, 1.0], &[3], Device::Cpu)?;
        kum_i.icdf(&u_edges)?.sum_dims(&[], false)?.backward()?;
        let g_ia = ia
            .grad()
            .ok_or_else(|| FireError::BackendError("missing kum icdf grad_a".into()))?
            .to_f64_vec()?[0];
        let g_ib = ib
            .grad()
            .ok_or_else(|| FireError::BackendError("missing kum icdf grad_b".into()))?
            .to_f64_vec()?[0];
        assert!(g_ia.is_finite() && g_ib.is_finite());

        // GeneralizedPareto::log_survival_function & cdf out-of-support + NaN
        let gp_loc = Tensor::from_f64(&[1.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let gp_scale = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let gp_conc = Tensor::from_f64(&[-0.5], &[1], Device::Cpu)?.with_requires_grad(true);
        // Support is [1.0, 1.0 - 2.0 / (-0.5)] = [1.0, 5.0]
        let gp = GeneralizedPareto::new(gp_loc.clone(), gp_scale.clone(), gp_conc.clone())?;
        let x_gp = Tensor::from_f64(&[0.0, 1.0, 5.0, 6.0, f64::NAN], &[5], Device::Cpu)?;
        assert_close(
            "gp_log_sf_edges",
            &gp.log_survival_function(&x_gp)?.to_f64_vec()?,
            &[0.0, 0.0, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NAN],
            1e-14,
        );
        assert_close(
            "gp_cdf_edges",
            &gp.cdf(&x_gp)?.to_f64_vec()?,
            &[0.0, 0.0, 1.0, 1.0, f64::NAN],
            1e-14,
        );
        let x_out = Tensor::from_f64(&[0.0, 6.0], &[2], Device::Cpu)?;
        gp.cdf(&x_out)?.sum_dims(&[], false)?.backward()?;
        assert_close(
            "gp_cdf_out_grad_loc",
            &gp_loc
                .grad()
                .ok_or_else(|| FireError::BackendError("missing gp grad_loc".into()))?
                .to_f64_vec()?,
            &[0.0],
            1e-14,
        );
        assert_close(
            "gp_cdf_out_grad_conc",
            &gp_conc
                .grad()
                .ok_or_else(|| FireError::BackendError("missing gp grad_conc".into()))?
                .to_f64_vec()?,
            &[0.0],
            1e-14,
        );

        // GeneralizedPareto::log_prob preserves NaN when concentration == -1.0
        let gp_m1 = GeneralizedPareto::new(
            Tensor::from_f64(&[0.0], &[1], Device::Cpu)?,
            Tensor::from_f64(&[1.0], &[1], Device::Cpu)?,
            Tensor::from_f64(&[-1.0], &[1], Device::Cpu)?,
        )?;
        assert!(gp_m1
            .log_prob(&Tensor::from_f64(&[f64::NAN], &[1], Device::Cpu)?)?
            .to_f64_vec()?[0]
            .is_nan());

        // ContinuousBernoulli::cdf extreme out-of-range values -> exact 0/1 & finite grads
        let cb_p = Tensor::from_f64(&[0.3], &[1], Device::Cpu)?.with_requires_grad(true);
        let cb = ContinuousBernoulli::from_probs(cb_p.clone())?;
        let x_cb = Tensor::from_f64(&[-1e4, 0.0, 1.0, 1e4], &[4], Device::Cpu)?;
        let cdf_cb = cb.cdf(&x_cb)?;
        assert_close(
            "cb_cdf_extreme",
            &cdf_cb.to_f64_vec()?,
            &[0.0, 0.0, 1.0, 1.0],
            1e-14,
        );
        cdf_cb.sum_dims(&[], false)?.backward()?;
        assert_close(
            "cb_cdf_extreme_grad",
            &cb_p
                .grad()
                .ok_or_else(|| FireError::BackendError("missing cb grad_p".into()))?
                .to_f64_vec()?,
            &[0.0],
            1e-14,
        );
        Ok(())
    }
}
