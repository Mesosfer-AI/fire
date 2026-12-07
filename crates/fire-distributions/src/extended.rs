//! Extended probability distributions (22 PyTorch 2.14.1 distributions) built on
//! [`Distribution`], [`TransformedDistribution`], and differentiable special functions.

use std::f64::consts::{LN_2, PI, TAU};

use fire_tensor::ops::special_windows::{i0e, i1e, logit, multigammaln};
use fire_tensor::{no_grad, Tensor};
use fire_types::{finfo, DType, Device, FireError, FireResult, Generator, Shape};

use crate::continuous::{Distribution, Gamma, Normal};
use crate::discrete_mv::{bce_with_logits, cholesky_lower, solve_lower_triangular, Categorical};
use crate::kl::AnyDistribution;
use crate::special::{
    digamma_tensor, extended_shape, f64_vec_to_tensor, lgamma_f64, lgamma_tensor, normal_01_f64,
    rand_tensor, randn_tensor, sample_standard_gamma_f64, scalar_like, softplus_tensor,
    uniform_01_f64, uniform_open_01_f64, validate_float_tensor, validate_no_nan,
    validate_positive_finite, validate_same_float_pair, xlogy_tensor, EULER_GAMMA,
};
use crate::transforms::{
    sum_rightmost, ExpTransform, StickBreakingTransform, TransformedDistribution,
};

// ---------------------------------------------------------------------------
// Internal shared helpers & exact pure-Rust samplers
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

/// Validates that all elements of `t` are finite and non-negative (`>= 0`).
fn validate_nonneg_finite(op: &str, param: &str, t: &Tensor) -> FireResult<()> {
    if t.device() == Device::Meta || t.numel() == 0 {
        return Ok(());
    }
    let vals = t.to_f64_vec()?;
    if vals.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: parameter '{param}' must be finite and non-negative (>= 0)"
        )));
    }
    Ok(())
}

/// Validates that all elements of `t` are finite non-negative integers.
fn validate_nonneg_int_float(op: &str, param: &str, t: &Tensor) -> FireResult<()> {
    if t.device() == Device::Meta || t.numel() == 0 {
        return Ok(());
    }
    let vals = t.to_f64_vec()?;
    if vals
        .iter()
        .any(|&v| !v.is_finite() || v < 0.0 || v.fract() != 0.0)
    {
        return Err(FireError::InvalidArgument(format!(
            "{op}: parameter '{param}' must contain finite non-negative integers"
        )));
    }
    Ok(())
}

/// Validates that all elements of `t` lie in `[0, 1]` (or `[0, 1)` when `open_right` is `true`).
fn validate_unit_probs(op: &str, t: &Tensor, open_right: bool) -> FireResult<()> {
    if t.device() == Device::Meta || t.numel() == 0 {
        return Ok(());
    }
    let vals = t.to_f64_vec()?;
    for &v in &vals {
        let ok = if open_right {
            v.is_finite() && (0.0..1.0).contains(&v)
        } else {
            v.is_finite() && (0.0..=1.0).contains(&v)
        };
        if !ok {
            let bound = if open_right { "[0, 1)" } else { "[0, 1]" };
            return Err(FireError::InvalidArgument(format!(
                "{op}: probabilities must lie in {bound}, got {v}"
            )));
        }
    }
    Ok(())
}

/// Coerces an integer/bool/matching-float value tensor to `target_dtype` on `target_device`.
fn coerce_value_to_float(
    op: &str,
    value: &Tensor,
    target_dtype: DType,
    target_device: Device,
) -> FireResult<Tensor> {
    if value.device() != target_device {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: device mismatch ({target_device} vs {})",
            value.device()
        )));
    }
    if value.dtype() == target_dtype {
        Ok(value.clone())
    } else if value.dtype().is_integer() || value.dtype() == DType::Bool {
        no_grad(|| value.to_dtype(target_dtype))
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}: expected {target_dtype} or integer/bool tensor, got {}",
            value.dtype()
        )))
    }
}

/// Differentiable numerically stable `logsumexp` along `dim`.
fn logsumexp_dim(x: &Tensor, dim: isize, keepdim: bool) -> FireResult<Tensor> {
    let m = x.max_dim(dim, true)?;
    let zero = scalar_like(0.0, x)?;
    let m_safe = Tensor::where_cond(&m.isinf()?, &zero, &m)?;
    let shifted = x.sub(&m_safe)?;
    let out = m_safe.add(&shifted.exp()?.sum_dim(dim, true)?.log()?)?;
    if keepdim {
        Ok(out)
    } else {
        out.squeeze_dim(dim)
    }
}

/// Converts binary probabilities to clamped logits matching PyTorch `probs_to_logits(..., is_binary=True)`.
fn binary_probs_to_logits(probs: &Tensor) -> FireResult<Tensor> {
    let eps = finfo(probs.dtype())?.eps;
    let clamped = probs.clamp(Some(eps), Some(1.0 - eps))?;
    clamped.log()?.sub(&clamped.neg()?.log1p()?)
}

/// Validates lower-triangular Cholesky matrix `[..., p, p]` with strictly positive diagonal.
fn validate_lower_cholesky_matrix(op: &str, scale_tril: &Tensor) -> FireResult<usize> {
    validate_float_tensor(op, scale_tril)?;
    let rank = scale_tril.rank();
    if rank < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: `scale_tril` must have rank >= 2, got shape {}",
            scale_tril.shape()
        )));
    }
    let rows = scale_tril.dims()[rank - 2];
    let cols = scale_tril.dims()[rank - 1];
    if rows != cols || rows == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: `scale_tril` must be non-empty square [..., p, p], got shape {}",
            scale_tril.shape()
        )));
    }
    if scale_tril.device() != Device::Meta && scale_tril.numel() > 0 {
        let vals = scale_tril.to_f64_vec()?;
        for mat in vals.chunks_exact(rows * rows) {
            for i in 0..rows {
                for j in 0..rows {
                    let v = mat[i * rows + j];
                    if !v.is_finite() {
                        return Err(FireError::InvalidArgument(format!(
                            "{op}: `scale_tril` must contain only finite entries"
                        )));
                    }
                    if j > i && v != 0.0 {
                        return Err(FireError::InvalidArgument(format!(
                            "{op}: `scale_tril` must be lower-triangular (got {v} at ({i}, {j}))"
                        )));
                    }
                    if i == j && v <= 0.0 {
                        return Err(FireError::InvalidArgument(format!(
                            "{op}: `scale_tril` diagonal must be strictly positive (got {v} at ({i}, {i}))"
                        )));
                    }
                }
            }
        }
    }
    Ok(rows)
}

/// Exact Poisson sampler using Knuth (< 10) and Hörmann PTRS (>= 10).
fn sample_poisson_f64(rate: f64, rng: &mut Generator) -> f64 {
    if !rate.is_finite() || rate <= 0.0 {
        return 0.0;
    }
    if rate < 10.0 {
        let limit = (-rate).exp();
        let mut k = 0u64;
        let mut prod = 1.0f64;
        loop {
            k += 1;
            prod *= uniform_open_01_f64(rng);
            if prod <= limit {
                return (k - 1) as f64;
            }
        }
    }
    // Hörmann (1993) PTRS transformed rejection algorithm.
    let slam = rate.sqrt();
    let loglam = rate.ln();
    let b = 0.931 + 2.53 * slam;
    let a = -0.059 + 0.02483 * b;
    let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    let vr = 0.9277 - 3.6224 / (b - 2.0);
    loop {
        let u = uniform_open_01_f64(rng) - 0.5;
        let v = uniform_open_01_f64(rng);
        let us = 0.5 - u.abs();
        let k_f = ((2.0 * a / us + b) * u + rate + 0.43).floor();
        if k_f < 0.0 {
            continue;
        }
        if us >= 0.07 && v <= vr {
            return k_f;
        }
        if us < 0.013 && v > us {
            continue;
        }
        if (v * inv_alpha / (a / (us * us) + b)).ln()
            <= -rate + k_f * loglam - lgamma_f64(k_f + 1.0)
        {
            return k_f;
        }
    }
}

/// Exact `Beta(a, b)` draw via two independent standard Gamma draws.
#[inline]
fn sample_beta_f64(a: f64, b: f64, rng: &mut Generator) -> f64 {
    let g1 = sample_standard_gamma_f64(a, rng);
    let g2 = sample_standard_gamma_f64(b, rng);
    g1 / (g1 + g2)
}

/// Exact `Binomial(n, p)` sampler: direct Bernoulli sum for small `n` and exact O(log n)
/// Beta order-statistic splitting (Ahrens-Dieter / Relles) for large `n`.
fn sample_binomial_f64(mut n: u64, mut p: f64, rng: &mut Generator) -> f64 {
    if n == 0 || p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return n as f64;
    }
    let mut successes = 0u64;
    while n > 32 {
        let i = n.div_ceil(2);
        let x = sample_beta_f64(i as f64, (n - i + 1) as f64, rng);
        if x <= p {
            successes += i;
            n -= i;
            p = ((p - x) / (1.0 - x)).clamp(0.0, 1.0);
        } else {
            n = i - 1;
            p = (p / x).clamp(0.0, 1.0);
        }
        if p <= 0.0 {
            return successes as f64;
        }
        if p >= 1.0 {
            return (successes + n) as f64;
        }
    }
    for _ in 0..n {
        if uniform_01_f64(rng) < p {
            successes += 1;
        }
    }
    successes as f64
}

/// Exact Best & Fisher (1979) Von Mises sampler returning angles wrapped in $[-\pi, \pi)$.
fn sample_von_mises_f64(loc: f64, kappa: f64, rng: &mut Generator) -> f64 {
    if kappa < 1e-8 {
        let raw = loc + (2.0 * uniform_01_f64(rng) - 1.0) * PI;
        return (raw + PI).rem_euclid(TAU) - PI;
    }
    let tau = 1.0 + (1.0 + 4.0 * kappa * kappa).sqrt();
    let rho = (tau - (2.0 * tau).sqrt()) / (2.0 * kappa);
    let r = (1.0 + rho * rho) / (2.0 * rho);
    loop {
        let u1 = uniform_open_01_f64(rng);
        let z = (PI * u1).cos();
        let f = (1.0 + r * z) / (r + z);
        let c = kappa * (r - f);
        let u2 = uniform_open_01_f64(rng);
        if c * (2.0 - c) - u2 > 0.0 || (c / u2).ln() + 1.0 - c >= 0.0 {
            let theta = f.clamp(-1.0, 1.0).acos();
            let signed = if uniform_01_f64(rng) > 0.5 {
                theta
            } else {
                -theta
            };
            let raw = loc + signed;
            return (raw + PI).rem_euclid(TAU) - PI;
        }
    }
}

// ---------------------------------------------------------------------------
// 1. LogNormal
// ---------------------------------------------------------------------------

/// Log-normal distribution constructed as `TransformedDistribution(Normal(loc, scale), [ExpTransform])`.
#[derive(Debug, Clone)]
pub struct LogNormal {
    inner: TransformedDistribution<Normal>,
}

impl LogNormal {
    /// Creates a `LogNormal(loc, scale)` distribution (`X = exp(Z)`, `Z ~ Normal(loc, scale)`).
    pub fn new(loc: Tensor, scale: Tensor) -> FireResult<Self> {
        let base = Normal::new(loc, scale)?;
        let inner = TransformedDistribution::new(base, vec![ExpTransform.into()])?;
        Ok(Self { inner })
    }

    /// Underlying normal mean parameter $\mu$.
    #[inline]
    pub fn loc(&self) -> &Tensor {
        self.inner.base_dist().loc()
    }

    /// Underlying normal standard deviation parameter $\sigma$.
    #[inline]
    pub fn scale(&self) -> &Tensor {
        self.inner.base_dist().scale()
    }
}

impl Distribution for LogNormal {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.inner.batch_shape()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        self.inner.event_shape()
    }

    fn mean(&self) -> FireResult<Tensor> {
        let half = scalar_like(0.5, self.loc())?;
        self.loc().add(&self.scale().square()?.mul(&half)?)?.exp()
    }

    fn variance(&self) -> FireResult<Tensor> {
        let two = scalar_like(2.0, self.loc())?;
        let s2 = self.scale().square()?;
        s2.expm1()?.mul(&two.mul(self.loc())?.add(&s2)?.exp()?)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        self.inner.base_dist().entropy()?.add(self.loc())
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("LogNormal::log_prob", self.loc(), value)?;
        let nonpos = value.le_scalar(0.0)?;
        let safe_x = value.masked_fill(&nonpos, 1.0)?;
        let lp = self.inner.log_prob(&safe_x)?;
        lp.masked_fill(&nonpos, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        self.inner.sample(sample_shape, rng)
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        self.inner.rsample(sample_shape, rng)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 2. LogisticNormal
// ---------------------------------------------------------------------------

/// Logistic-normal distribution on the $K$-simplex constructed as
/// `TransformedDistribution(Normal(loc, scale), [StickBreakingTransform])`.
#[derive(Debug, Clone)]
pub struct LogisticNormal {
    inner: TransformedDistribution<Normal>,
}

impl LogisticNormal {
    /// Creates a `LogisticNormal(loc, scale)` distribution. Scalar 0-D `loc`/`scale` inputs are
    /// expanded to `[1]` (producing 2-simplex events of shape `[2]`), matching PyTorch 2.14.1;
    /// higher-rank inputs with trailing dimension $K - 1 \ge 1$ produce events of shape `[K]`.
    pub fn new(loc: Tensor, scale: Tensor) -> FireResult<Self> {
        let base = Normal::new(loc, scale)?;
        let base = if base.batch_shape().is_empty() {
            Normal::new(base.loc().expand(&[1])?, base.scale().expand(&[1])?)?
        } else {
            base
        };
        let inner = TransformedDistribution::new(base, vec![StickBreakingTransform.into()])?;
        Ok(Self { inner })
    }

    /// Underlying normal mean parameter $\mu$.
    #[inline]
    pub fn loc(&self) -> &Tensor {
        self.inner.base_dist().loc()
    }

    /// Underlying normal standard deviation parameter $\sigma$.
    #[inline]
    pub fn scale(&self) -> &Tensor {
        self.inner.base_dist().scale()
    }
}

impl Distribution for LogisticNormal {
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
        self.inner.rsample(sample_shape, rng)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 3. StudentT
// ---------------------------------------------------------------------------

/// Student's $t$-distribution parameterized by degrees of freedom `df` ($\nu > 0$),
/// `loc` ($\mu$), and `scale` ($\sigma > 0$).
#[derive(Debug, Clone)]
pub struct StudentT {
    df: Tensor,
    loc: Tensor,
    scale: Tensor,
}

impl StudentT {
    /// Creates a `StudentT(df, loc, scale)` distribution after broadcasting and validating
    /// `df > 0`, finite non-NaN `loc`, and `scale > 0`.
    pub fn new(df: Tensor, loc: Tensor, scale: Tensor) -> FireResult<Self> {
        let (df, loc, scale) = broadcast_float_triple("StudentT::new", &df, &loc, &scale)?;
        validate_positive_finite("StudentT::new", "df", &df)?;
        validate_no_nan("StudentT::new", "loc", &loc)?;
        validate_positive_finite("StudentT::new", "scale", &scale)?;
        Ok(Self { df, loc, scale })
    }

    /// Creates a standard `StudentT(df, loc=0, scale=1)` distribution.
    pub fn from_df(df: Tensor) -> FireResult<Self> {
        validate_float_tensor("StudentT::from_df", &df)?;
        let loc = Tensor::zeros_like(&df)?;
        let scale = Tensor::ones_like(&df)?;
        Self::new(df, loc, scale)
    }

    /// Degrees of freedom parameter $\nu$.
    #[inline]
    pub fn df(&self) -> &Tensor {
        &self.df
    }

    /// Location parameter $\mu$.
    #[inline]
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }

    /// Scale parameter $\sigma$.
    #[inline]
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }
}

impl Distribution for StudentT {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.df.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        let nan = scalar_like(f64::NAN, &self.loc)?;
        Tensor::where_cond(&self.df.gt_scalar(1.0)?, &self.loc, &nan)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let two = scalar_like(2.0, &self.df)?;
        let gt2 = self.df.gt_scalar(2.0)?;
        let gt1 = self.df.gt_scalar(1.0)?;
        let safe_df = self.df.masked_fill(&gt2.logical_not()?, 3.0)?;
        let finite_var = self
            .scale
            .square()?
            .mul(&safe_df)?
            .div(&safe_df.sub(&two)?)?;
        let inf = scalar_like(f64::INFINITY, &self.df)?;
        let nan = scalar_like(f64::NAN, &self.df)?;
        let mid = Tensor::where_cond(&gt1, &inf, &nan)?;
        Tensor::where_cond(&gt2, &finite_var, &mid)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let half = scalar_like(0.5, &self.df)?;
        let one = scalar_like(1.0, &self.df)?;
        let half_df = self.df.mul(&half)?;
        let half_df_p1 = self.df.add(&one)?.mul(&half)?;
        let lgamma_half = scalar_like(0.5 * PI.ln(), &self.df)?;
        let lbeta = lgamma_tensor(&half_df)?
            .add(&lgamma_half)?
            .sub(&lgamma_tensor(&half_df_p1)?)?;
        let digamma_diff = digamma_tensor(&half_df_p1)?.sub(&digamma_tensor(&half_df)?)?;
        self.scale
            .log()?
            .add(&half_df_p1.mul(&digamma_diff)?)?
            .add(&half.mul(&self.df.log()?)?)?
            .add(&lbeta)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("StudentT::log_prob", &self.df, value)?;
        let half = scalar_like(0.5, value)?;
        let one = scalar_like(1.0, value)?;
        let half_df = self.df.mul(&half)?;
        let half_df_p1 = self.df.add(&one)?.mul(&half)?;
        let half_log_pi = scalar_like(0.5 * PI.ln(), value)?;
        let y = value.sub(&self.loc)?.div(&self.scale)?;
        let quad = y.square()?.div(&self.df)?.log1p()?;
        lgamma_tensor(&half_df_p1)?
            .sub(&lgamma_tensor(&half_df)?)?
            .sub(&half.mul(&self.df.log()?)?)?
            .sub(&half_log_pi)?
            .sub(&self.scale.log()?)?
            .sub(&half_df_p1.mul(&quad)?)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let eps = randn_tensor(shape.dims(), self.df.dtype(), self.df.device(), rng)?;
        // Y ~ Gamma(df/2, df/2) has the same law as Chi2(df) / df.
        let chi2_over_df = no_grad(|| -> FireResult<Tensor> {
            let half = scalar_like(0.5, &self.df)?;
            let half_df = self.df.mul(&half)?;
            let gamma = Gamma::new(half_df.clone(), half_df)?;
            gamma.sample(sample_shape, rng)
        })?;
        let t = eps.mul(&chi2_over_df.rsqrt()?)?;
        self.loc.add(&self.scale.mul(&t)?)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 4. Chi2
// ---------------------------------------------------------------------------

/// Chi-squared distribution $\chi^2(\nu) = \operatorname{Gamma}(\nu / 2, 1 / 2)$.
#[derive(Debug, Clone)]
pub struct Chi2 {
    df: Tensor,
    gamma: Gamma,
}

impl Chi2 {
    /// Creates a `Chi2(df)` distribution after validating `df > 0`.
    pub fn new(df: Tensor) -> FireResult<Self> {
        validate_float_tensor("Chi2::new", &df)?;
        validate_positive_finite("Chi2::new", "df", &df)?;
        let half = scalar_like(0.5, &df)?;
        let rate = Tensor::full_like(&df, 0.5)?;
        let gamma = Gamma::new(df.mul(&half)?, rate)?;
        Ok(Self { df, gamma })
    }

    /// Degrees of freedom parameter $\nu$.
    #[inline]
    pub fn df(&self) -> &Tensor {
        &self.df
    }
}

impl Distribution for Chi2 {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.gamma.batch_shape()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        self.gamma.event_shape()
    }

    fn mean(&self) -> FireResult<Tensor> {
        self.gamma.mean()
    }

    fn variance(&self) -> FireResult<Tensor> {
        self.gamma.variance()
    }

    fn entropy(&self) -> FireResult<Tensor> {
        self.gamma.entropy()
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        self.gamma.log_prob(value)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        self.gamma.sample(sample_shape, rng)
    }
}

// ---------------------------------------------------------------------------
// 5. Cauchy
// ---------------------------------------------------------------------------

/// Cauchy distribution parameterized by `loc` ($x_0$) and `scale` ($\gamma > 0$).
#[derive(Debug, Clone)]
pub struct Cauchy {
    loc: Tensor,
    scale: Tensor,
}

impl Cauchy {
    /// Creates a `Cauchy(loc, scale)` distribution after broadcasting and validating `scale > 0`.
    pub fn new(loc: Tensor, scale: Tensor) -> FireResult<Self> {
        let (loc, scale) = crate::special::broadcast_float_pair("Cauchy::new", &loc, &scale)?;
        validate_no_nan("Cauchy::new", "loc", &loc)?;
        validate_positive_finite("Cauchy::new", "scale", &scale)?;
        Ok(Self { loc, scale })
    }

    /// Location parameter $x_0$.
    #[inline]
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }

    /// Scale parameter $\gamma$.
    #[inline]
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }
}

impl Distribution for Cauchy {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.loc.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        Tensor::full_like(&self.loc, f64::NAN)
    }

    fn variance(&self) -> FireResult<Tensor> {
        Tensor::full_like(&self.loc, f64::INFINITY)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let c = scalar_like((4.0 * PI).ln(), &self.scale)?;
        c.add(&self.scale.log()?)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Cauchy::log_prob", &self.loc, value)?;
        let log_pi = scalar_like(PI.ln(), value)?;
        let z = value.sub(&self.loc)?.div(&self.scale)?;
        log_pi
            .neg()?
            .sub(&self.scale.log()?)?
            .sub(&z.square()?.log1p()?)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let u = rand_tensor(shape.dims(), self.loc.dtype(), self.loc.device(), rng, true)?;
        let tan_val = no_grad(|| -> FireResult<Tensor> {
            let half = scalar_like(0.5, &u)?;
            let pi_t = scalar_like(PI, &u)?;
            let angle = u.sub(&half)?.mul(&pi_t)?;
            angle.sin()?.div(&angle.cos()?)
        })?;
        self.loc.add(&self.scale.mul(&tan_val)?)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 6. HalfNormal
// ---------------------------------------------------------------------------

/// Half-normal distribution $|X|$ where $X \sim \mathcal{N}(0, \sigma^2)$.
#[derive(Debug, Clone)]
pub struct HalfNormal {
    scale: Tensor,
    base: Normal,
}

impl HalfNormal {
    /// Creates a `HalfNormal(scale)` distribution after validating `scale > 0`.
    pub fn new(scale: Tensor) -> FireResult<Self> {
        validate_float_tensor("HalfNormal::new", &scale)?;
        validate_positive_finite("HalfNormal::new", "scale", &scale)?;
        let zeros = Tensor::zeros_like(&scale)?;
        let base = Normal::new(zeros, scale.clone())?;
        Ok(Self { scale, base })
    }

    /// Scale parameter $\sigma$.
    #[inline]
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }
}

impl Distribution for HalfNormal {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.scale.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        let c = scalar_like((2.0 / PI).sqrt(), &self.scale)?;
        self.scale.mul(&c)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let c = scalar_like(1.0 - 2.0 / PI, &self.scale)?;
        self.scale.square()?.mul(&c)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let ln2 = scalar_like(LN_2, &self.scale)?;
        self.base.entropy()?.sub(&ln2)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("HalfNormal::log_prob", &self.scale, value)?;
        let is_neg = value.lt_scalar(0.0)?;
        let safe_x = value.masked_fill(&is_neg, 0.0)?;
        let ln2 = scalar_like(LN_2, value)?;
        let lp = ln2.add(&self.base.log_prob(&safe_x)?)?;
        lp.masked_fill(&is_neg, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        self.base.rsample(sample_shape, rng)?.abs()
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 7. HalfCauchy
// ---------------------------------------------------------------------------

/// Half-Cauchy distribution $|X|$ where $X \sim \operatorname{Cauchy}(0, \gamma)$.
#[derive(Debug, Clone)]
pub struct HalfCauchy {
    scale: Tensor,
    base: Cauchy,
}

impl HalfCauchy {
    /// Creates a `HalfCauchy(scale)` distribution after validating `scale > 0`.
    pub fn new(scale: Tensor) -> FireResult<Self> {
        validate_float_tensor("HalfCauchy::new", &scale)?;
        validate_positive_finite("HalfCauchy::new", "scale", &scale)?;
        let zeros = Tensor::zeros_like(&scale)?;
        let base = Cauchy::new(zeros, scale.clone())?;
        Ok(Self { scale, base })
    }

    /// Scale parameter $\gamma$.
    #[inline]
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }
}

impl Distribution for HalfCauchy {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.scale.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        Tensor::full_like(&self.scale, f64::INFINITY)
    }

    fn variance(&self) -> FireResult<Tensor> {
        Tensor::full_like(&self.scale, f64::INFINITY)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let ln2 = scalar_like(LN_2, &self.scale)?;
        self.base.entropy()?.sub(&ln2)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("HalfCauchy::log_prob", &self.scale, value)?;
        let is_neg = value.lt_scalar(0.0)?;
        let safe_x = value.masked_fill(&is_neg, 0.0)?;
        let log_2_over_pi = scalar_like((2.0 / PI).ln(), value)?;
        let z = safe_x.div(&self.scale)?;
        let lp = log_2_over_pi
            .sub(&self.scale.log()?)?
            .sub(&z.square()?.log1p()?)?;
        lp.masked_fill(&is_neg, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        self.base.rsample(sample_shape, rng)?.abs()
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 8. Pareto
// ---------------------------------------------------------------------------

/// Type-I Pareto distribution parameterized by `scale` ($x_m > 0$) and `alpha` ($\alpha > 0$).
#[derive(Debug, Clone)]
pub struct Pareto {
    scale: Tensor,
    alpha: Tensor,
}

impl Pareto {
    /// Creates a `Pareto(scale, alpha)` distribution after broadcasting and validating both $> 0$.
    pub fn new(scale: Tensor, alpha: Tensor) -> FireResult<Self> {
        let (scale, alpha) = crate::special::broadcast_float_pair("Pareto::new", &scale, &alpha)?;
        validate_positive_finite("Pareto::new", "scale", &scale)?;
        validate_positive_finite("Pareto::new", "alpha", &alpha)?;
        Ok(Self { scale, alpha })
    }

    /// Scale (minimum value) parameter $x_m$.
    #[inline]
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }

    /// Shape parameter $\alpha$.
    #[inline]
    pub fn alpha(&self) -> &Tensor {
        &self.alpha
    }
}

impl Distribution for Pareto {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.scale.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.alpha)?;
        let gt1 = self.alpha.gt_scalar(1.0)?;
        let safe_a = self.alpha.masked_fill(&gt1.logical_not()?, 2.0)?;
        let finite = safe_a.mul(&self.scale)?.div(&safe_a.sub(&one)?)?;
        let inf = scalar_like(f64::INFINITY, &self.alpha)?;
        Tensor::where_cond(&gt1, &finite, &inf)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.alpha)?;
        let two = scalar_like(2.0, &self.alpha)?;
        let gt2 = self.alpha.gt_scalar(2.0)?;
        let safe_a = self.alpha.masked_fill(&gt2.logical_not()?, 3.0)?;
        let denom = safe_a.sub(&one)?.square()?.mul(&safe_a.sub(&two)?)?;
        let finite = self.scale.square()?.mul(&safe_a)?.div(&denom)?;
        let inf = scalar_like(f64::INFINITY, &self.alpha)?;
        Tensor::where_cond(&gt2, &finite, &inf)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.alpha)?;
        self.scale
            .div(&self.alpha)?
            .log()?
            .add(&one)?
            .add(&self.alpha.reciprocal()?)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Pareto::log_prob", &self.scale, value)?;
        let outside = value.lt_tensor(&self.scale)?;
        let safe_x = Tensor::where_cond(&outside, &self.scale, value)?;
        let one = scalar_like(1.0, value)?;
        let lp = self
            .alpha
            .log()?
            .add(&self.alpha.mul(&self.scale.log()?)?)?
            .sub(&self.alpha.add(&one)?.mul(&safe_x.log()?)?)?;
        lp.masked_fill(&outside, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let u = rand_tensor(
            shape.dims(),
            self.scale.dtype(),
            self.scale.device(),
            rng,
            true,
        )?;
        let e = no_grad(|| u.neg()?.log1p()?.neg())?;
        self.scale.mul(&e.div(&self.alpha)?.exp()?)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 9. Weibull
// ---------------------------------------------------------------------------

/// Weibull distribution parameterized by `scale` ($\lambda > 0$) and `concentration` ($k > 0$).
#[derive(Debug, Clone)]
pub struct Weibull {
    scale: Tensor,
    concentration: Tensor,
}

impl Weibull {
    /// Creates a `Weibull(scale, concentration)` distribution after broadcasting and validating both $> 0$.
    pub fn new(scale: Tensor, concentration: Tensor) -> FireResult<Self> {
        let (scale, concentration) =
            crate::special::broadcast_float_pair("Weibull::new", &scale, &concentration)?;
        validate_positive_finite("Weibull::new", "scale", &scale)?;
        validate_positive_finite("Weibull::new", "concentration", &concentration)?;
        Ok(Self {
            scale,
            concentration,
        })
    }

    /// Scale parameter $\lambda$.
    #[inline]
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }

    /// Concentration (shape) parameter $k$.
    #[inline]
    pub fn concentration(&self) -> &Tensor {
        &self.concentration
    }
}

impl Distribution for Weibull {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.scale.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.concentration)?;
        let inv_k = self.concentration.reciprocal()?;
        self.scale.mul(&lgamma_tensor(&one.add(&inv_k)?)?.exp()?)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.concentration)?;
        let two = scalar_like(2.0, &self.concentration)?;
        let inv_k = self.concentration.reciprocal()?;
        let g1 = lgamma_tensor(&one.add(&inv_k)?)?;
        let g2 = lgamma_tensor(&one.add(&two.mul(&inv_k)?)?)?;
        self.scale
            .square()?
            .mul(&g2.exp()?.sub(&two.mul(&g1)?.exp()?)?)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.concentration)?;
        let gamma = scalar_like(EULER_GAMMA, &self.concentration)?;
        gamma
            .mul(&one.sub(&self.concentration.reciprocal()?)?)?
            .add(&self.scale.div(&self.concentration)?.log()?)?
            .add(&one)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Weibull::log_prob", &self.scale, value)?;
        let is_neg = value.lt_scalar(0.0)?;
        let safe_x = value.masked_fill(&is_neg, 1.0)?;
        let one = scalar_like(1.0, value)?;
        let ratio = safe_x.div(&self.scale)?;
        let k_m1 = self.concentration.sub(&one)?;
        let lp = self
            .concentration
            .div(&self.scale)?
            .log()?
            .add(&xlogy_tensor(&k_m1, &ratio)?)?
            .sub(&ratio.pow_tensor(&self.concentration)?)?;
        lp.masked_fill(&is_neg, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let u = rand_tensor(
            shape.dims(),
            self.scale.dtype(),
            self.scale.device(),
            rng,
            true,
        )?;
        let e = no_grad(|| u.neg()?.log1p()?.neg())?;
        self.scale
            .mul(&e.pow_tensor(&self.concentration.reciprocal()?)?)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 10. VonMises
// ---------------------------------------------------------------------------

/// Circular Von Mises distribution parameterized by `loc` ($\mu$) and `concentration` ($\kappa > 0$).
#[derive(Debug, Clone)]
pub struct VonMises {
    loc: Tensor,
    concentration: Tensor,
}

impl VonMises {
    /// Creates a `VonMises(loc, concentration)` distribution after broadcasting and validating
    /// `concentration > 0`.
    pub fn new(loc: Tensor, concentration: Tensor) -> FireResult<Self> {
        let (loc, concentration) =
            crate::special::broadcast_float_pair("VonMises::new", &loc, &concentration)?;
        validate_no_nan("VonMises::new", "loc", &loc)?;
        validate_positive_finite("VonMises::new", "concentration", &concentration)?;
        Ok(Self { loc, concentration })
    }

    /// Circular location parameter $\mu$.
    #[inline]
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }

    /// Concentration parameter $\kappa$.
    #[inline]
    pub fn concentration(&self) -> &Tensor {
        &self.concentration
    }
}

impl Distribution for VonMises {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.loc.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        Ok(self.loc.clone())
    }

    fn variance(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.concentration)?;
        let ratio = i1e(&self.concentration)?.div(&i0e(&self.concentration)?)?;
        one.sub(&ratio)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let log_2pi = scalar_like(TAU.ln(), &self.concentration)?;
        let i0e_k = i0e(&self.concentration)?;
        let i1e_k = i1e(&self.concentration)?;
        log_2pi
            .add(&self.concentration)?
            .add(&i0e_k.log()?)?
            .sub(&self.concentration.mul(&i1e_k.div(&i0e_k)?)?)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("VonMises::log_prob", &self.loc, value)?;
        let log_2pi = scalar_like(TAU.ln(), value)?;
        let log_i0e = i0e(&self.concentration)?.log()?;
        self.concentration
            .mul(&value.sub(&self.loc)?.cos()?)?
            .sub(&log_2pi)?
            .sub(&self.concentration)?
            .sub(&log_i0e)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let dtype = self.loc.dtype();
        let device = self.loc.device();
        if device == Device::Meta || shape.numel() == 0 {
            return Tensor::zeros(shape.dims(), dtype, device);
        }
        let (locs, kappas) = no_grad(|| -> FireResult<(Vec<f64>, Vec<f64>)> {
            Ok((
                self.loc.expand(shape.dims())?.to_f64_vec()?,
                self.concentration.expand(shape.dims())?.to_f64_vec()?,
            ))
        })?;
        let mut out = Vec::with_capacity(locs.len());
        for (&mu, &k) in locs.iter().zip(&kappas) {
            out.push(sample_von_mises_f64(mu, k, rng));
        }
        no_grad(|| f64_vec_to_tensor(&out, shape.dims(), dtype, device))
    }
}

// ---------------------------------------------------------------------------
// 11. Poisson
// ---------------------------------------------------------------------------

/// Poisson distribution parameterized by `rate` ($\lambda \ge 0$).
#[derive(Debug, Clone)]
pub struct Poisson {
    rate: Tensor,
}

impl Poisson {
    /// Creates a `Poisson(rate)` distribution after validating `rate >= 0`.
    pub fn new(rate: Tensor) -> FireResult<Self> {
        validate_float_tensor("Poisson::new", &rate)?;
        validate_nonneg_finite("Poisson::new", "rate", &rate)?;
        Ok(Self { rate })
    }

    /// Rate parameter $\lambda$.
    #[inline]
    pub fn rate(&self) -> &Tensor {
        &self.rate
    }
}

impl Distribution for Poisson {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.rate.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        Ok(self.rate.clone())
    }

    fn variance(&self) -> FireResult<Tensor> {
        Ok(self.rate.clone())
    }

    fn entropy(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "Poisson::entropy is not analytically defined".into(),
        ))
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        let k = coerce_value_to_float(
            "Poisson::log_prob",
            value,
            self.rate.dtype(),
            self.rate.device(),
        )?;
        let is_neg = k.lt_scalar(0.0)?;
        let safe_k = k.masked_fill(&is_neg, 0.0)?;
        let one = scalar_like(1.0, &safe_k)?;
        let lp = xlogy_tensor(&safe_k, &self.rate)?
            .sub(&self.rate)?
            .sub(&lgamma_tensor(&safe_k.add(&one)?)?)?;
        lp.masked_fill(&is_neg, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let dtype = self.rate.dtype();
        let device = self.rate.device();
        if device == Device::Meta || shape.numel() == 0 {
            return Tensor::zeros(shape.dims(), dtype, device);
        }
        let rates = no_grad(|| self.rate.expand(shape.dims())?.to_f64_vec())?;
        let mut out = Vec::with_capacity(rates.len());
        for r in rates {
            out.push(sample_poisson_f64(r, rng));
        }
        no_grad(|| f64_vec_to_tensor(&out, shape.dims(), dtype, device))
    }
}

// ---------------------------------------------------------------------------
// 12. Geometric
// ---------------------------------------------------------------------------

/// Geometric distribution over $\{0, 1, 2, \dots\}$ (number of failures before first success)
/// parameterized by success probability `probs` ($p \in [0, 1]$) or `logits`.
#[derive(Debug, Clone)]
pub struct Geometric {
    probs: Tensor,
    logits: Tensor,
    use_logits: bool,
}

impl Geometric {
    /// Creates a `Geometric` distribution from success probabilities $p \in [0, 1]$.
    pub fn new(probs: Tensor) -> FireResult<Self> {
        Self::from_probs(probs)
    }

    /// Creates a `Geometric` distribution from success probabilities $p \in [0, 1]$.
    pub fn from_probs(probs: Tensor) -> FireResult<Self> {
        validate_float_tensor("Geometric::from_probs", &probs)?;
        validate_unit_probs("Geometric::from_probs", &probs, false)?;
        let logits = binary_probs_to_logits(&probs)?;
        Ok(Self {
            probs,
            logits,
            use_logits: false,
        })
    }

    /// Creates a `Geometric` distribution from log-odds `logits`.
    pub fn from_logits(logits: Tensor) -> FireResult<Self> {
        validate_float_tensor("Geometric::from_logits", &logits)?;
        validate_no_nan("Geometric::from_logits", "logits", &logits)?;
        let probs = logits.sigmoid()?;
        Ok(Self {
            probs,
            logits,
            use_logits: true,
        })
    }

    /// Success probabilities $p$.
    #[inline]
    pub fn probs(&self) -> &Tensor {
        &self.probs
    }

    /// Log-odds $\ln\frac{p}{1 - p}$.
    #[inline]
    pub fn logits(&self) -> &Tensor {
        &self.logits
    }
}

impl Distribution for Geometric {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.probs.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.probs)?;
        one.sub(&self.probs)?.div(&self.probs)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.probs)?;
        one.sub(&self.probs)?.div(&self.probs.square()?)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        bce_with_logits(&self.logits, &self.probs)?.div(&self.probs)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        let k = coerce_value_to_float(
            "Geometric::log_prob",
            value,
            self.probs.dtype(),
            self.probs.device(),
        )?;
        let is_neg = k.lt_scalar(0.0)?;
        let safe_k = k.masked_fill(&is_neg, 0.0)?;
        let lp = if self.use_logits {
            let k_zero = safe_k.eq_scalar(0.0)?;
            let sp_pos = softplus_tensor(&self.logits)?.masked_fill(&k_zero, 0.0)?;
            let sp_neg = softplus_tensor(&self.logits.neg()?)?;
            safe_k.mul(&sp_pos)?.add(&sp_neg)?.neg()?
        } else {
            let one = scalar_like(1.0, &safe_k)?;
            let one_minus_p = one.sub(&self.probs)?;
            xlogy_tensor(&safe_k, &one_minus_p)?.add(&self.probs.log()?)?
        };
        lp.masked_fill(&is_neg, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let dtype = self.probs.dtype();
        let device = self.probs.device();
        if device == Device::Meta || shape.numel() == 0 {
            return Tensor::zeros(shape.dims(), dtype, device);
        }
        let ps = no_grad(|| self.probs.expand(shape.dims())?.to_f64_vec())?;
        let mut out = Vec::with_capacity(ps.len());
        for p in ps {
            if p >= 1.0 {
                out.push(0.0);
            } else if p <= 0.0 {
                out.push(f64::INFINITY);
            } else {
                let u = uniform_open_01_f64(rng);
                out.push((u.ln() / (-p).ln_1p()).floor());
            }
        }
        no_grad(|| f64_vec_to_tensor(&out, shape.dims(), dtype, device))
    }
}

// ---------------------------------------------------------------------------
// 13. Binomial
// ---------------------------------------------------------------------------

/// Binomial distribution parameterized by non-negative integer `total_count` ($n$) and
/// success probability `probs` ($p \in [0, 1]$) or `logits`.
#[derive(Debug, Clone)]
pub struct Binomial {
    total_count: Tensor,
    probs: Tensor,
    logits: Tensor,
    use_logits: bool,
}

impl Binomial {
    /// Creates a `Binomial(total_count, probs)` distribution.
    pub fn new(total_count: Tensor, probs: Tensor) -> FireResult<Self> {
        Self::from_probs(total_count, probs)
    }

    /// Creates a `Binomial` distribution from `total_count` and success probabilities `probs`.
    pub fn from_probs(total_count: Tensor, probs: Tensor) -> FireResult<Self> {
        let (total_count, probs) =
            crate::special::broadcast_float_pair("Binomial::from_probs", &total_count, &probs)?;
        validate_nonneg_int_float("Binomial::from_probs", "total_count", &total_count)?;
        validate_unit_probs("Binomial::from_probs", &probs, false)?;
        let logits = binary_probs_to_logits(&probs)?;
        Ok(Self {
            total_count,
            probs,
            logits,
            use_logits: false,
        })
    }

    /// Creates a `Binomial` distribution from `total_count` and log-odds `logits`.
    pub fn from_logits(total_count: Tensor, logits: Tensor) -> FireResult<Self> {
        let (total_count, logits) =
            crate::special::broadcast_float_pair("Binomial::from_logits", &total_count, &logits)?;
        validate_nonneg_int_float("Binomial::from_logits", "total_count", &total_count)?;
        validate_no_nan("Binomial::from_logits", "logits", &logits)?;
        let probs = logits.sigmoid()?;
        Ok(Self {
            total_count,
            probs,
            logits,
            use_logits: true,
        })
    }

    /// Number of Bernoulli trials $n$.
    #[inline]
    pub fn total_count(&self) -> &Tensor {
        &self.total_count
    }

    /// Event success probability $p$.
    #[inline]
    pub fn probs(&self) -> &Tensor {
        &self.probs
    }

    /// Event log-odds $\ln\frac{p}{1 - p}$.
    #[inline]
    pub fn logits(&self) -> &Tensor {
        &self.logits
    }
}

impl Distribution for Binomial {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.total_count.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        self.total_count.mul(&self.probs)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.probs)?;
        self.total_count
            .mul(&self.probs)?
            .mul(&one.sub(&self.probs)?)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "Binomial::entropy is not analytically defined".into(),
        ))
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        let k = coerce_value_to_float(
            "Binomial::log_prob",
            value,
            self.probs.dtype(),
            self.probs.device(),
        )?;
        let outside = k
            .lt_scalar(0.0)?
            .logical_or(&k.gt_tensor(&self.total_count)?)?;
        let safe_k = k.masked_fill(&outside, 0.0)?;
        let n_minus_k = self.total_count.sub(&safe_k)?;
        let one = scalar_like(1.0, &safe_k)?;
        let log_comb = lgamma_tensor(&self.total_count.add(&one)?)?
            .sub(&lgamma_tensor(&safe_k.add(&one)?)?)?
            .sub(&lgamma_tensor(&n_minus_k.add(&one)?)?)?;

        let log_p_terms = if self.use_logits {
            let k_zero = safe_k.eq_scalar(0.0)?;
            let nmk_zero = n_minus_k.eq_scalar(0.0)?;
            let sp_neg = softplus_tensor(&self.logits.neg()?)?.masked_fill(&k_zero, 0.0)?;
            let sp_pos = softplus_tensor(&self.logits)?.masked_fill(&nmk_zero, 0.0)?;
            safe_k.mul(&sp_neg)?.add(&n_minus_k.mul(&sp_pos)?)?.neg()?
        } else {
            xlogy_tensor(&safe_k, &self.probs)?
                .add(&xlogy_tensor(&n_minus_k, &one.sub(&self.probs)?)?)?
        };
        log_comb
            .add(&log_p_terms)?
            .masked_fill(&outside, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let dtype = self.probs.dtype();
        let device = self.probs.device();
        if device == Device::Meta || shape.numel() == 0 {
            return Tensor::zeros(shape.dims(), dtype, device);
        }
        let (ns, ps) = no_grad(|| -> FireResult<(Vec<f64>, Vec<f64>)> {
            Ok((
                self.total_count.expand(shape.dims())?.to_f64_vec()?,
                self.probs.expand(shape.dims())?.to_f64_vec()?,
            ))
        })?;
        let mut out = Vec::with_capacity(ns.len());
        for (&n, &p) in ns.iter().zip(&ps) {
            out.push(sample_binomial_f64(n.round().max(0.0) as u64, p, rng));
        }
        no_grad(|| f64_vec_to_tensor(&out, shape.dims(), dtype, device))
    }
}

// ---------------------------------------------------------------------------
// 14. NegativeBinomial
// ---------------------------------------------------------------------------

/// Negative binomial distribution matching PyTorch 2.14.1 `NegativeBinomial(total_count=r, probs=p)`
/// where `probs` ($p \in [0, 1)$) is the probability of the counted event:
/// $\ln P(X = k) = \ln\Gamma(k + r) - \ln\Gamma(k + 1) - \ln\Gamma(r) + r\ln(1 - p) + k\ln p$,
/// $\mathbb{E}[X] = \frac{r p}{1 - p}$, $\operatorname{Var}(X) = \frac{r p}{(1 - p)^2}$.
#[derive(Debug, Clone)]
pub struct NegativeBinomial {
    total_count: Tensor,
    probs: Tensor,
    logits: Tensor,
    use_logits: bool,
}

impl NegativeBinomial {
    /// Creates a `NegativeBinomial(total_count, probs)` distribution.
    pub fn new(total_count: Tensor, probs: Tensor) -> FireResult<Self> {
        Self::from_probs(total_count, probs)
    }

    /// Creates a `NegativeBinomial` distribution from `total_count > 0` and `probs` in `[0, 1)`.
    pub fn from_probs(total_count: Tensor, probs: Tensor) -> FireResult<Self> {
        let (total_count, probs) = crate::special::broadcast_float_pair(
            "NegativeBinomial::from_probs",
            &total_count,
            &probs,
        )?;
        validate_positive_finite("NegativeBinomial::from_probs", "total_count", &total_count)?;
        validate_unit_probs("NegativeBinomial::from_probs", &probs, true)?;
        let logits = binary_probs_to_logits(&probs)?;
        Ok(Self {
            total_count,
            probs,
            logits,
            use_logits: false,
        })
    }

    /// Creates a `NegativeBinomial` distribution from `total_count > 0` and log-odds `logits`.
    pub fn from_logits(total_count: Tensor, logits: Tensor) -> FireResult<Self> {
        let (total_count, logits) = crate::special::broadcast_float_pair(
            "NegativeBinomial::from_logits",
            &total_count,
            &logits,
        )?;
        validate_positive_finite("NegativeBinomial::from_logits", "total_count", &total_count)?;
        validate_no_nan("NegativeBinomial::from_logits", "logits", &logits)?;
        let probs = logits.sigmoid()?;
        Ok(Self {
            total_count,
            probs,
            logits,
            use_logits: true,
        })
    }

    /// Positive stopping count parameter $r$.
    #[inline]
    pub fn total_count(&self) -> &Tensor {
        &self.total_count
    }

    /// Counted-event probability parameter $p$.
    #[inline]
    pub fn probs(&self) -> &Tensor {
        &self.probs
    }

    /// Log-odds parameter $\ln\frac{p}{1 - p}$.
    #[inline]
    pub fn logits(&self) -> &Tensor {
        &self.logits
    }
}

impl Distribution for NegativeBinomial {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.total_count.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        if self.use_logits {
            self.total_count.mul(&self.logits.exp()?)
        } else {
            let one = scalar_like(1.0, &self.probs)?;
            self.total_count
                .mul(&self.probs)?
                .div(&one.sub(&self.probs)?)
        }
    }

    fn variance(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.probs)?;
        self.mean()?.div(&one.sub(&self.probs)?)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "NegativeBinomial::entropy is not analytically defined".into(),
        ))
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        let k = coerce_value_to_float(
            "NegativeBinomial::log_prob",
            value,
            self.probs.dtype(),
            self.probs.device(),
        )?;
        let is_neg = k.lt_scalar(0.0)?;
        let safe_k = k.masked_fill(&is_neg, 0.0)?;
        let one = scalar_like(1.0, &safe_k)?;
        let log_comb = lgamma_tensor(&safe_k.add(&self.total_count)?)?
            .sub(&lgamma_tensor(&safe_k.add(&one)?)?)?
            .sub(&lgamma_tensor(&self.total_count)?)?;

        let log_p_terms = if self.use_logits {
            let k_zero = safe_k.eq_scalar(0.0)?;
            let sp_pos = softplus_tensor(&self.logits)?;
            let sp_neg = softplus_tensor(&self.logits.neg()?)?.masked_fill(&k_zero, 0.0)?;
            self.total_count
                .mul(&sp_pos)?
                .add(&safe_k.mul(&sp_neg)?)?
                .neg()?
        } else {
            xlogy_tensor(&self.total_count, &one.sub(&self.probs)?)?
                .add(&xlogy_tensor(&safe_k, &self.probs)?)?
        };
        log_comb
            .add(&log_p_terms)?
            .masked_fill(&is_neg, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let dtype = self.probs.dtype();
        let device = self.probs.device();
        if device == Device::Meta || shape.numel() == 0 {
            return Tensor::zeros(shape.dims(), dtype, device);
        }
        let (rs, ps) = no_grad(|| -> FireResult<(Vec<f64>, Vec<f64>)> {
            Ok((
                self.total_count.expand(shape.dims())?.to_f64_vec()?,
                self.probs.expand(shape.dims())?.to_f64_vec()?,
            ))
        })?;
        let mut out = Vec::with_capacity(rs.len());
        for (&r, &p) in rs.iter().zip(&ps) {
            if p <= 0.0 {
                out.push(0.0);
            } else {
                let scale = p / (1.0 - p);
                let rate = sample_standard_gamma_f64(r, rng) * scale;
                out.push(sample_poisson_f64(rate, rng));
            }
        }
        no_grad(|| f64_vec_to_tensor(&out, shape.dims(), dtype, device))
    }
}

// ---------------------------------------------------------------------------
// 15. Multinomial
// ---------------------------------------------------------------------------

/// Multinomial distribution over $K$-category count vectors summing to `total_count`.
#[derive(Debug, Clone)]
pub struct Multinomial {
    total_count: usize,
    categorical: Categorical,
    event_shape: Vec<usize>,
}

impl Multinomial {
    /// Creates a `Multinomial(total_count, probs)` distribution.
    pub fn new(total_count: usize, probs: Tensor) -> FireResult<Self> {
        Self::from_probs(total_count, probs)
    }

    /// Creates a `Multinomial` distribution from unnormalized non-negative `probs`.
    pub fn from_probs(total_count: usize, probs: Tensor) -> FireResult<Self> {
        let categorical = Categorical::from_probs(probs)?;
        let event_shape = vec![categorical.num_events()];
        Ok(Self {
            total_count,
            categorical,
            event_shape,
        })
    }

    /// Creates a `Multinomial` distribution from unnormalized `logits`.
    pub fn from_logits(total_count: usize, logits: Tensor) -> FireResult<Self> {
        let categorical = Categorical::from_logits(logits)?;
        let event_shape = vec![categorical.num_events()];
        Ok(Self {
            total_count,
            categorical,
            event_shape,
        })
    }

    /// Number of trials $n$.
    #[inline]
    pub const fn total_count(&self) -> usize {
        self.total_count
    }

    /// Normalized category probabilities along the last dimension.
    #[inline]
    pub fn probs(&self) -> &Tensor {
        self.categorical.probs()
    }

    /// Normalized category log-probabilities (`log_softmax`) along the last dimension.
    #[inline]
    pub fn logits(&self) -> &Tensor {
        self.categorical.logits()
    }
}

impl Distribution for Multinomial {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.categorical.batch_shape()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &self.event_shape
    }

    fn mean(&self) -> FireResult<Tensor> {
        let n = scalar_like(self.total_count as f64, self.probs())?;
        self.probs().mul(&n)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let n = scalar_like(self.total_count as f64, self.probs())?;
        let one = scalar_like(1.0, self.probs())?;
        n.mul(self.probs())?.mul(&one.sub(self.probs())?)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "Multinomial::entropy is not analytically defined".into(),
        ))
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        let k_vals = coerce_value_to_float(
            "Multinomial::log_prob",
            value,
            self.probs().dtype(),
            self.probs().device(),
        )?;
        let k_dim = self.event_shape[0];
        if k_vals.rank() < 1 || k_vals.dims()[k_vals.rank() - 1] != k_dim {
            return Err(FireError::ShapeMismatch(format!(
                "Multinomial::log_prob: expected trailing event dim {k_dim}, got shape {}",
                k_vals.shape()
            )));
        }
        let any_neg = k_vals.lt_scalar(0.0)?.any_dim(-1, false)?;
        let safe_k = k_vals.masked_fill(&k_vals.lt_scalar(0.0)?, 0.0)?;
        let n_sum = safe_k.sum_dim(-1, false)?;
        let n_expected = scalar_like(self.total_count as f64, &n_sum)?;
        let bad_sum = n_sum.sub(&n_expected)?.abs()?.gt_scalar(1e-5)?;
        let invalid = any_neg.logical_or(&bad_sum)?;

        let one = scalar_like(1.0, &safe_k)?;
        let log_fact_n = lgamma_tensor(&n_sum.add(&one)?)?;
        let sum_log_fact_k = lgamma_tensor(&safe_k.add(&one)?)?.sum_dim(-1, false)?;
        // Safe 0 * (-inf) = 0 masking when k_i == 0 and log_p_i == -inf.
        let k_zero = safe_k.eq_scalar(0.0)?;
        let safe_logits = self.logits().masked_fill(&k_zero, 0.0)?;
        let log_p_sum = safe_k.mul(&safe_logits)?.sum_dim(-1, false)?;

        log_fact_n
            .sub(&sum_log_fact_k)?
            .add(&log_p_sum)?
            .masked_fill(&invalid, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &self.event_shape)?;
        let dtype = self.probs().dtype();
        let device = self.probs().device();
        if device == Device::Meta || shape.numel() == 0 {
            return Tensor::zeros(shape.dims(), dtype, device);
        }
        let k = self.event_shape[0];
        let probs_vec = no_grad(|| self.probs().expand(shape.dims())?.to_f64_vec())?;
        let mut out = Vec::with_capacity(probs_vec.len());
        let total = self.total_count as u64;
        for row in probs_vec.chunks_exact(k) {
            let mut rem_n = total;
            let mut rem_p = 1.0f64;
            for (j, &pj) in row.iter().enumerate() {
                if j + 1 == k {
                    out.push(rem_n as f64);
                } else if rem_n == 0 || rem_p <= 0.0 {
                    out.push(0.0);
                } else {
                    let cond_p = (pj / rem_p).clamp(0.0, 1.0);
                    let drawn = sample_binomial_f64(rem_n, cond_p, rng) as u64;
                    out.push(drawn as f64);
                    rem_n = rem_n.saturating_sub(drawn);
                    rem_p = (rem_p - pj).max(0.0);
                }
            }
        }
        no_grad(|| f64_vec_to_tensor(&out, shape.dims(), dtype, device))
    }
}

// ---------------------------------------------------------------------------
// 16. Wishart
// ---------------------------------------------------------------------------

/// Wishart distribution $W_p(\nu, \mathbf{V})$ over $p \times p$ SPD matrices parameterized by
/// degrees of freedom `df` ($\nu > p - 1$) and lower Cholesky factor `scale_tril` ($\mathbf{L}$
/// with $\mathbf{V} = \mathbf{L}\mathbf{L}^T$).
#[derive(Debug, Clone)]
pub struct Wishart {
    df: Tensor,
    scale_tril: Tensor,
    batch_shape: Vec<usize>,
    event_shape: Vec<usize>,
}

impl Wishart {
    /// Creates a `Wishart(df, scale_tril)` distribution.
    pub fn new(df: Tensor, scale_tril: Tensor) -> FireResult<Self> {
        Self::from_scale_tril(df, scale_tril)
    }

    /// Creates a `Wishart` distribution from `df` and lower Cholesky factor `scale_tril [..., p, p]`.
    pub fn from_scale_tril(df: Tensor, scale_tril: Tensor) -> FireResult<Self> {
        validate_same_float_pair("Wishart::from_scale_tril", &df, &scale_tril)?;
        let p = validate_lower_cholesky_matrix("Wishart::from_scale_tril", &scale_tril)?;
        Self::build_broadcasted(df, scale_tril, p, "Wishart::from_scale_tril")
    }

    /// Creates a `Wishart` distribution from `df` and SPD `covariance_matrix [..., p, p]`.
    pub fn from_covariance_matrix(df: Tensor, covariance_matrix: Tensor) -> FireResult<Self> {
        validate_same_float_pair("Wishart::from_covariance_matrix", &df, &covariance_matrix)?;
        let scale_tril = cholesky_lower(&covariance_matrix)?;
        let p = scale_tril.dims()[scale_tril.rank() - 1];
        Self::build_broadcasted(df, scale_tril, p, "Wishart::from_covariance_matrix")
    }

    fn build_broadcasted(df: Tensor, scale_tril: Tensor, p: usize, op: &str) -> FireResult<Self> {
        let min_df = (p - 1) as f64;
        if df.device() != Device::Meta && df.numel() > 0 {
            let vals = df.to_f64_vec()?;
            if vals.iter().any(|&v| !v.is_finite() || v <= min_df) {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: `df` must be finite and strictly greater than p - 1 ({min_df})"
                )));
            }
        }
        let tril_batch = Shape::new(&scale_tril.dims()[..scale_tril.rank() - 2]);
        let batch = Shape::broadcast(df.shape(), &tril_batch)?;
        let df_exp = if df.shape() == &batch {
            df
        } else {
            df.expand(batch.dims())?
        };
        let mut tril_dims = batch.dims().to_vec();
        tril_dims.extend_from_slice(&[p, p]);
        let tril_exp = if scale_tril.dims() == tril_dims.as_slice() {
            scale_tril
        } else {
            scale_tril.expand(&tril_dims)?
        };
        Ok(Self {
            df: df_exp,
            scale_tril: tril_exp,
            batch_shape: batch.dims().to_vec(),
            event_shape: vec![p, p],
        })
    }

    /// Degrees of freedom $\nu$.
    #[inline]
    pub fn df(&self) -> &Tensor {
        &self.df
    }

    /// Lower Cholesky factor $\mathbf{L}$ of the scale matrix $\mathbf{V} = \mathbf{L}\mathbf{L}^T$.
    #[inline]
    pub fn scale_tril(&self) -> &Tensor {
        &self.scale_tril
    }

    /// Reconstructs the scale matrix $\mathbf{V} = \mathbf{L}\mathbf{L}^T$.
    pub fn covariance_matrix(&self) -> FireResult<Tensor> {
        self.scale_tril.matmul(&self.scale_tril.transpose(-2, -1)?)
    }
}

impl Distribution for Wishart {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &self.event_shape
    }

    fn mean(&self) -> FireResult<Tensor> {
        let v = self.covariance_matrix()?;
        self.df.unsqueeze(-1)?.unsqueeze(-1)?.mul(&v)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let v = self.covariance_matrix()?;
        let diag_v = v.diagonal(0, -2, -1)?;
        let diag_outer = diag_v.unsqueeze(-1)?.mul(&diag_v.unsqueeze(-2)?)?;
        self.df
            .unsqueeze(-1)?
            .unsqueeze(-1)?
            .mul(&v.square()?.add(&diag_outer)?)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let p = self.event_shape[0];
        let pf = p as f64;
        let half = scalar_like(0.5, &self.df)?;
        let two = scalar_like(2.0, &self.df)?;
        let log_det_v = two.mul(
            &self
                .scale_tril
                .diagonal(0, -2, -1)?
                .log()?
                .sum_dim(-1, false)?,
        )?;
        let half_df = self.df.mul(&half)?;
        let mg = multigammaln(&half_df, p)?;
        let mut sum_psi = Tensor::zeros(self.df.dims(), self.df.dtype(), self.df.device())?;
        for i in 0..p {
            let shift = scalar_like(0.5 * (i as f64), &self.df)?;
            sum_psi = sum_psi.add(&digamma_tensor(&half_df.sub(&shift)?)?)?;
        }
        let c_logdet = scalar_like(0.5 * (pf + 1.0), &self.df)?;
        let c_ln2 = scalar_like(0.5 * pf * (pf + 1.0) * LN_2, &self.df)?;
        let p_plus_1 = scalar_like(pf + 1.0, &self.df)?;
        let half_p = scalar_like(0.5 * pf, &self.df)?;

        c_logdet
            .mul(&log_det_v)?
            .add(&c_ln2)?
            .add(&mg)?
            .sub(&half.mul(&self.df.sub(&p_plus_1)?)?.mul(&sum_psi)?)?
            .add(&half_p.mul(&self.df)?)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Wishart::log_prob", &self.scale_tril, value)?;
        let p = self.event_shape[0];
        if value.rank() < 2
            || value.dims()[value.rank() - 2] != p
            || value.dims()[value.rank() - 1] != p
        {
            return Err(FireError::ShapeMismatch(format!(
                "Wishart::log_prob: expected trailing [{p}, {p}] event shape, got {}",
                value.shape()
            )));
        }
        let chol_x = cholesky_lower(value)?;
        let two = scalar_like(2.0, value)?;
        let half = scalar_like(0.5, value)?;
        let log_det_x = two.mul(&chol_x.diagonal(0, -2, -1)?.log()?.sum_dim(-1, false)?)?;
        let log_det_v = two.mul(
            &self
                .scale_tril
                .diagonal(0, -2, -1)?
                .log()?
                .sum_dim(-1, false)?,
        )?;
        // tr(V^{-1} X) = || L^{-1} C ||_F^2 where V = L L^T and X = C C^T.
        let solved = solve_lower_triangular(&self.scale_tril, &chol_x)?;
        let trace_term = solved.square()?.sum_dims(&[-2, -1], false)?;

        let p_plus_1 = scalar_like((p + 1) as f64, value)?;
        let half_p_ln2 = scalar_like(0.5 * (p as f64) * LN_2, value)?;
        let mg = multigammaln(&self.df.mul(&half)?, p)?;

        half.mul(&self.df.sub(&p_plus_1)?)?
            .mul(&log_det_x)?
            .sub(&half.mul(&trace_term)?)?
            .sub(&half_p_ln2.mul(&self.df)?)?
            .sub(&half.mul(&self.df)?.mul(&log_det_v)?)?
            .sub(&mg)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, &self.batch_shape, &self.event_shape)?;
        let dtype = self.scale_tril.dtype();
        let device = self.scale_tril.device();
        if device == Device::Meta || shape.numel() == 0 {
            return Tensor::zeros(shape.dims(), dtype, device);
        }
        let p = self.event_shape[0];
        let batch_ext = extended_shape(sample_shape, &self.batch_shape, &[])?;
        let dfs = no_grad(|| self.df.expand(batch_ext.dims())?.to_f64_vec())?;
        let mat_elems = p * p;
        let mut a_vals = vec![0.0f64; dfs.len() * mat_elems];
        // Bartlett decomposition: A_{ii} ~ sqrt(Chi2(df - i)), A_{ij} ~ N(0, 1) for i > j.
        for (b, &nu) in dfs.iter().enumerate() {
            let mat = &mut a_vals[b * mat_elems..(b + 1) * mat_elems];
            for i in 0..p {
                let chi2 = 2.0 * sample_standard_gamma_f64(0.5 * (nu - i as f64), rng);
                mat[i * p + i] = chi2.sqrt();
                for j in 0..i {
                    mat[i * p + j] = normal_01_f64(rng);
                }
            }
        }
        let a = no_grad(|| f64_vec_to_tensor(&a_vals, shape.dims(), dtype, device))?;
        let t = self.scale_tril.matmul(&a)?;
        t.matmul(&t.transpose(-2, -1)?)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 17. LKJCholesky
// ---------------------------------------------------------------------------

/// LKJ distribution over lower-triangular Cholesky factors of $d \times d$ correlation matrices,
/// matching `torch.distributions.LKJCholesky(dim, concentration)`.
#[derive(Debug, Clone)]
pub struct LKJCholesky {
    dim: usize,
    concentration: Tensor,
    event_shape: Vec<usize>,
}

impl LKJCholesky {
    /// Creates an `LKJCholesky(dim, concentration)` distribution (`dim >= 2`, `concentration > 0`).
    pub fn new(dim: usize, concentration: Tensor) -> FireResult<Self> {
        if dim < 2 {
            return Err(FireError::InvalidArgument(format!(
                "LKJCholesky::new: `dim` must be >= 2, got {dim}"
            )));
        }
        validate_float_tensor("LKJCholesky::new", &concentration)?;
        validate_positive_finite("LKJCholesky::new", "concentration", &concentration)?;
        Ok(Self {
            dim,
            concentration,
            event_shape: vec![dim, dim],
        })
    }

    /// Correlation matrix dimension $d$.
    #[inline]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Shape concentration parameter $\eta > 0$.
    #[inline]
    pub fn concentration(&self) -> &Tensor {
        &self.concentration
    }
}

impl Distribution for LKJCholesky {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.concentration.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &self.event_shape
    }

    fn mean(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "LKJCholesky::mean is not analytically defined".into(),
        ))
    }

    fn variance(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "LKJCholesky::variance is not analytically defined".into(),
        ))
    }

    fn entropy(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "LKJCholesky::entropy is not analytically defined".into(),
        ))
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("LKJCholesky::log_prob", &self.concentration, value)?;
        let d = self.dim;
        if value.rank() < 2
            || value.dims()[value.rank() - 2] != d
            || value.dims()[value.rank() - 1] != d
        {
            return Err(FireError::ShapeMismatch(format!(
                "LKJCholesky::log_prob: expected trailing [{d}, {d}] event shape, got {}",
                value.shape()
            )));
        }
        // Diagonal entries L_{1,1} .. L_{d-1, d-1}:
        let diag_tail = value.diagonal(0, -2, -1)?.narrow(-1, 1, d - 1)?;
        let log_diag = diag_tail.log()?;

        // Exponents for i = 1..d-1: (d - 1 - i) + 2 * (eta - 1).
        let order_f64: Vec<f64> = (1..d).map(|i| (d - 1 - i) as f64).collect();
        let order =
            no_grad(|| f64_vec_to_tensor(&order_f64, &[d - 1], value.dtype(), value.device()))?;
        let one = scalar_like(1.0, value)?;
        let two = scalar_like(2.0, value)?;
        let two_eta_m1 = two.mul(&self.concentration.sub(&one)?)?.unsqueeze(-1)?;
        let exps = order.add(&two_eta_m1)?;
        let unnorm = exps.mul(&log_diag)?.sum_dim(-1, false)?;

        // Exact normalizing constant:
        // log Z = (d*(d-1)/4)*ln(pi) - (d-1)*lgamma(eta + (d-1)/2) + sum_{m=0}^{d-2} lgamma(eta + m/2).
        let pi_term = scalar_like(0.25 * (d * (d - 1)) as f64 * PI.ln(), value)?;
        let dm1 = scalar_like((d - 1) as f64, value)?;
        let dm1_half = scalar_like(0.5 * ((d - 1) as f64), value)?;
        let top_lg = dm1.mul(&lgamma_tensor(&self.concentration.add(&dm1_half)?)?)?;
        let mut sum_lg = Tensor::zeros(
            self.concentration.dims(),
            self.concentration.dtype(),
            self.concentration.device(),
        )?;
        for m in 0..(d - 1) {
            let shift = scalar_like(0.5 * (m as f64), value)?;
            sum_lg = sum_lg.add(&lgamma_tensor(&self.concentration.add(&shift)?)?)?;
        }
        let log_z = pi_term.add(&sum_lg)?.sub(&top_lg)?;
        unnorm.sub(&log_z)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &self.event_shape)?;
        let dtype = self.concentration.dtype();
        let device = self.concentration.device();
        if device == Device::Meta || shape.numel() == 0 {
            return Tensor::zeros(shape.dims(), dtype, device);
        }
        let d = self.dim;
        let batch_ext = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let etas = no_grad(|| self.concentration.expand(batch_ext.dims())?.to_f64_vec())?;
        let mat_elems = d * d;
        let mut out = vec![0.0f64; etas.len() * mat_elems];
        let mut z_buf = vec![0.0f64; d];

        // Onion / Beta-sphere exact sampling algorithm for LKJ Cholesky factors.
        for (b, &eta) in etas.iter().enumerate() {
            let mat = &mut out[b * mat_elems..(b + 1) * mat_elems];
            mat[0] = 1.0;
            for k in 1..d {
                let a = 0.5 * (k as f64);
                let beta_b = eta + 0.5 * ((d - 1 - k) as f64);
                let y = sample_beta_f64(a, beta_b, rng);
                let radius = y.sqrt();
                let mut norm_sq = 0.0f64;
                for z in z_buf.iter_mut().take(k) {
                    let g = normal_01_f64(rng);
                    *z = g;
                    norm_sq += g * g;
                }
                let inv_norm = if norm_sq > 0.0 {
                    radius / norm_sq.sqrt()
                } else {
                    0.0
                };
                for (j, &zj) in z_buf.iter().take(k).enumerate() {
                    mat[k * d + j] = zj * inv_norm;
                }
                mat[k * d + k] = (1.0 - y).max(0.0).sqrt();
            }
        }
        no_grad(|| f64_vec_to_tensor(&out, shape.dims(), dtype, device))
    }
}

// ---------------------------------------------------------------------------
// 18. Independent
// ---------------------------------------------------------------------------

/// Reinterprets the rightmost `reinterpreted_batch_ndims` batch dimensions of a base distribution
/// as event dimensions, summing `log_prob` and `entropy` across them.
#[derive(Debug, Clone)]
pub struct Independent<B = AnyDistribution> {
    base_dist: B,
    reinterpreted_batch_ndims: usize,
    batch_shape: Vec<usize>,
    event_shape: Vec<usize>,
}

impl<B: Distribution> Independent<B> {
    /// Creates an `Independent(base_dist, reinterpreted_batch_ndims)` wrapper.
    pub fn new(base_dist: B, reinterpreted_batch_ndims: usize) -> FireResult<Self> {
        let base_batch = base_dist.batch_shape();
        if reinterpreted_batch_ndims > base_batch.len() {
            return Err(FireError::InvalidArgument(format!(
                "Independent::new: reinterpreted_batch_ndims ({reinterpreted_batch_ndims}) exceeds base batch rank ({})",
                base_batch.len()
            )));
        }
        let split = base_batch.len() - reinterpreted_batch_ndims;
        let batch_shape = base_batch[..split].to_vec();
        let mut event_shape =
            Vec::with_capacity(reinterpreted_batch_ndims + base_dist.event_shape().len());
        event_shape.extend_from_slice(&base_batch[split..]);
        event_shape.extend_from_slice(base_dist.event_shape());
        Ok(Self {
            base_dist,
            reinterpreted_batch_ndims,
            batch_shape,
            event_shape,
        })
    }

    /// Reference to the wrapped base distribution.
    #[inline]
    pub fn base_dist(&self) -> &B {
        &self.base_dist
    }

    /// Number of batch dimensions reinterpreted as event dimensions.
    #[inline]
    pub const fn reinterpreted_batch_ndims(&self) -> usize {
        self.reinterpreted_batch_ndims
    }
}

impl<B: Distribution> Distribution for Independent<B> {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &self.event_shape
    }

    fn mean(&self) -> FireResult<Tensor> {
        self.base_dist.mean()
    }

    fn variance(&self) -> FireResult<Tensor> {
        self.base_dist.variance()
    }

    fn entropy(&self) -> FireResult<Tensor> {
        sum_rightmost(&self.base_dist.entropy()?, self.reinterpreted_batch_ndims)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        sum_rightmost(
            &self.base_dist.log_prob(value)?,
            self.reinterpreted_batch_ndims,
        )
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        self.base_dist.sample(sample_shape, rng)
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        self.base_dist.rsample(sample_shape, rng)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        self.base_dist.has_rsample()
    }
}

// ---------------------------------------------------------------------------
// 19. MixtureSameFamily
// ---------------------------------------------------------------------------

/// Finite mixture of distributions from the same family, matching
/// `torch.distributions.MixtureSameFamily`.
#[derive(Debug, Clone)]
pub struct MixtureSameFamily<C = AnyDistribution> {
    mixture_distribution: Categorical,
    component_distribution: C,
    batch_shape: Vec<usize>,
    event_shape: Vec<usize>,
}

impl<C: Distribution> MixtureSameFamily<C> {
    /// Creates a `MixtureSameFamily` from a [`Categorical`] mixture distribution (with
    /// `batch_shape = B`, `num_events = M`) and a component distribution (with
    /// `batch_shape = B + [M]`, `event_shape = E`).
    pub fn new(mixture_distribution: Categorical, component_distribution: C) -> FireResult<Self> {
        let comp_batch = component_distribution.batch_shape();
        if comp_batch.is_empty() {
            return Err(FireError::ShapeMismatch(
                "MixtureSameFamily::new: component_distribution must have at least 1 batch dim for mixture components".into(),
            ));
        }
        let mix_batch = mixture_distribution.batch_shape();
        let comp_prefix = &comp_batch[..comp_batch.len() - 1];
        let comp_m = comp_batch[comp_batch.len() - 1];
        if comp_prefix != mix_batch {
            return Err(FireError::ShapeMismatch(format!(
                "MixtureSameFamily::new: batch_shape mismatch between mixture {mix_batch:?} and component prefix {comp_prefix:?}"
            )));
        }
        if comp_m != mixture_distribution.num_events() {
            return Err(FireError::ShapeMismatch(format!(
                "MixtureSameFamily::new: mixture num_events ({}) != component trailing batch dim ({comp_m})",
                mixture_distribution.num_events()
            )));
        }
        Ok(Self {
            batch_shape: mix_batch.to_vec(),
            event_shape: component_distribution.event_shape().to_vec(),
            mixture_distribution,
            component_distribution,
        })
    }

    /// Creates a `MixtureSameFamily` directly from mixture probabilities `probs` and `component_dist`.
    pub fn from_probs(mixture_probs: Tensor, component_dist: C) -> FireResult<Self> {
        let mix = Categorical::from_probs(mixture_probs)?;
        Self::new(mix, component_dist)
    }

    /// Creates a `MixtureSameFamily` directly from mixture log-weights `logits` and `component_dist`.
    pub fn from_logits(mixture_logits: Tensor, component_dist: C) -> FireResult<Self> {
        let mix = Categorical::from_logits(mixture_logits)?;
        Self::new(mix, component_dist)
    }

    /// Categorical mixture weight distribution.
    #[inline]
    pub fn mixture_distribution(&self) -> &Categorical {
        &self.mixture_distribution
    }

    /// Component distribution batched along the trailing mixture axis.
    #[inline]
    pub fn component_distribution(&self) -> &C {
        &self.component_distribution
    }

    fn pad_probs_to_event(&self) -> FireResult<Tensor> {
        let mut p = self.mixture_distribution.probs().clone();
        for _ in 0..self.event_shape.len() {
            p = p.unsqueeze(-1)?;
        }
        Ok(p)
    }
}

impl<C: Distribution> Distribution for MixtureSameFamily<C> {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &self.event_shape
    }

    fn mean(&self) -> FireResult<Tensor> {
        let probs = self.pad_probs_to_event()?;
        let comp_mean = self.component_distribution.mean()?;
        let mix_dim = -(self.event_shape.len() as isize) - 1;
        probs.mul(&comp_mean)?.sum_dim(mix_dim, false)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let probs = self.pad_probs_to_event()?;
        let comp_mean = self.component_distribution.mean()?;
        let comp_var = self.component_distribution.variance()?;
        let mix_dim = -(self.event_shape.len() as isize) - 1;
        let mix_mean = probs.mul(&comp_mean)?.sum_dim(mix_dim, true)?;
        let sq_diff = comp_mean.sub(&mix_mean)?.square()?;
        probs.mul(&comp_var.add(&sq_diff)?)?.sum_dim(mix_dim, false)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "MixtureSameFamily::entropy is not analytically defined".into(),
        ))
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        let ev_rank = self.event_shape.len();
        if value.rank() < ev_rank
            || &value.dims()[value.rank() - ev_rank..] != self.event_shape.as_slice()
        {
            return Err(FireError::ShapeMismatch(format!(
                "MixtureSameFamily::log_prob: expected trailing event_shape {:?}, got {}",
                self.event_shape,
                value.shape()
            )));
        }
        let x_padded = value.unsqueeze(-(ev_rank as isize) - 1)?;
        let comp_lp = self.component_distribution.log_prob(&x_padded)?;
        let log_mix = self.mixture_distribution.logits();
        logsumexp_dim(&comp_lp.add(log_mix)?, -1, false)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| {
            let mix_sample = self.mixture_distribution.sample(sample_shape, rng)?;
            let comp_samples = self.component_distribution.sample(sample_shape, rng)?;
            let mix_dim = (sample_shape.len() + self.batch_shape.len()) as isize;
            let mut idx = mix_sample.to_dtype(DType::I64)?.unsqueeze(-1)?;
            for _ in 0..self.event_shape.len() {
                idx = idx.unsqueeze(-1)?;
            }
            let mut gather_dims = Vec::with_capacity(
                sample_shape.len() + self.batch_shape.len() + 1 + self.event_shape.len(),
            );
            gather_dims.extend_from_slice(sample_shape);
            gather_dims.extend_from_slice(&self.batch_shape);
            gather_dims.push(1);
            gather_dims.extend_from_slice(&self.event_shape);
            let idx_exp = idx.expand(&gather_dims)?;
            comp_samples.gather(mix_dim, &idx_exp)?.squeeze_dim(mix_dim)
        })
    }
}

// ---------------------------------------------------------------------------
// 20. OneHotCategorical
// ---------------------------------------------------------------------------

/// One-hot categorical distribution over standard basis vectors in $\{0, 1\}^K$.
#[derive(Debug, Clone)]
pub struct OneHotCategorical {
    categorical: Categorical,
    event_shape: Vec<usize>,
}

impl OneHotCategorical {
    /// Creates a `OneHotCategorical` distribution from non-negative `probs`.
    pub fn from_probs(probs: Tensor) -> FireResult<Self> {
        let categorical = Categorical::from_probs(probs)?;
        let event_shape = vec![categorical.num_events()];
        Ok(Self {
            categorical,
            event_shape,
        })
    }

    /// Creates a `OneHotCategorical` distribution from unnormalized `logits`.
    pub fn from_logits(logits: Tensor) -> FireResult<Self> {
        let categorical = Categorical::from_logits(logits)?;
        let event_shape = vec![categorical.num_events()];
        Ok(Self {
            categorical,
            event_shape,
        })
    }

    /// Normalized category probabilities.
    #[inline]
    pub fn probs(&self) -> &Tensor {
        self.categorical.probs()
    }

    /// Normalized category log-probabilities (`log_softmax`).
    #[inline]
    pub fn logits(&self) -> &Tensor {
        self.categorical.logits()
    }

    /// Number of categories $K$.
    #[inline]
    pub fn num_events(&self) -> usize {
        self.categorical.num_events()
    }
}

impl Distribution for OneHotCategorical {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.categorical.batch_shape()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &self.event_shape
    }

    fn mean(&self) -> FireResult<Tensor> {
        Ok(self.probs().clone())
    }

    fn variance(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, self.probs())?;
        self.probs().mul(&one.sub(self.probs())?)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        self.categorical.entropy()
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        let v = coerce_value_to_float(
            "OneHotCategorical::log_prob",
            value,
            self.logits().dtype(),
            self.logits().device(),
        )?;
        let k = self.event_shape[0];
        if v.rank() < 1 || v.dims()[v.rank() - 1] != k {
            return Err(FireError::ShapeMismatch(format!(
                "OneHotCategorical::log_prob: expected trailing event dim {k}, got shape {}",
                v.shape()
            )));
        }
        let is_zero = v.eq_scalar(0.0)?;
        let safe_logits = self.logits().masked_fill(&is_zero, 0.0)?;
        v.mul(&safe_logits)?.sum_dim(-1, false)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| {
            let idx = self.categorical.sample(sample_shape, rng)?;
            idx.one_hot(self.num_events() as isize)?
                .to_dtype(self.probs().dtype())
        })
    }
}

// ---------------------------------------------------------------------------
// 21. RelaxedBernoulli
// ---------------------------------------------------------------------------

/// Binary Concrete / Relaxed Bernoulli distribution on $(0, 1)$ parameterized by
/// `temperature` ($\tau > 0$) and `probs` or `logits`.
#[derive(Debug, Clone)]
pub struct RelaxedBernoulli {
    temperature: Tensor,
    probs: Tensor,
    logits: Tensor,
}

impl RelaxedBernoulli {
    /// Creates a `RelaxedBernoulli` from `temperature > 0` and probabilities `probs` in `[0, 1]`.
    pub fn from_probs(temperature: Tensor, probs: Tensor) -> FireResult<Self> {
        let (temperature, probs) = crate::special::broadcast_float_pair(
            "RelaxedBernoulli::from_probs",
            &temperature,
            &probs,
        )?;
        validate_positive_finite("RelaxedBernoulli::from_probs", "temperature", &temperature)?;
        validate_unit_probs("RelaxedBernoulli::from_probs", &probs, false)?;
        let logits = binary_probs_to_logits(&probs)?;
        Ok(Self {
            temperature,
            probs,
            logits,
        })
    }

    /// Creates a `RelaxedBernoulli` from `temperature > 0` and log-odds `logits`.
    pub fn from_logits(temperature: Tensor, logits: Tensor) -> FireResult<Self> {
        let (temperature, logits) = crate::special::broadcast_float_pair(
            "RelaxedBernoulli::from_logits",
            &temperature,
            &logits,
        )?;
        validate_positive_finite("RelaxedBernoulli::from_logits", "temperature", &temperature)?;
        validate_no_nan("RelaxedBernoulli::from_logits", "logits", &logits)?;
        let probs = logits.sigmoid()?;
        Ok(Self {
            temperature,
            probs,
            logits,
        })
    }

    /// Relaxation temperature $\tau > 0$.
    #[inline]
    pub fn temperature(&self) -> &Tensor {
        &self.temperature
    }

    /// Underlying Bernoulli probabilities $p$.
    #[inline]
    pub fn probs(&self) -> &Tensor {
        &self.probs
    }

    /// Underlying Bernoulli log-odds.
    #[inline]
    pub fn logits(&self) -> &Tensor {
        &self.logits
    }
}

impl Distribution for RelaxedBernoulli {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.logits.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "RelaxedBernoulli::mean is not analytically defined".into(),
        ))
    }

    fn variance(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "RelaxedBernoulli::variance is not analytically defined".into(),
        ))
    }

    fn entropy(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "RelaxedBernoulli::entropy is not analytically defined".into(),
        ))
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("RelaxedBernoulli::log_prob", &self.logits, value)?;
        let outside = value.le_scalar(0.0)?.logical_or(&value.ge_scalar(1.0)?)?;
        let safe_y = value.masked_fill(&outside, 0.5)?;
        let x = logit(&safe_y, None)?;
        let diff = self.logits.sub(&x.mul(&self.temperature)?)?;
        let two = scalar_like(2.0, value)?;
        let one = scalar_like(1.0, value)?;
        // LogitRelaxedBernoulli log_prob - SigmoidTransform log_abs_det_jacobian:
        let base_lp = self
            .temperature
            .log()?
            .sub(&diff)?
            .sub(&two.mul(&softplus_tensor(&diff.neg()?)?)?)?;
        let ladj = safe_y.log()?.add(&one.sub(&safe_y)?.log()?)?;
        base_lp.sub(&ladj)?.masked_fill(&outside, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let u = rand_tensor(
            shape.dims(),
            self.logits.dtype(),
            self.logits.device(),
            rng,
            true,
        )?;
        let logistic_noise = no_grad(|| logit(&u, None))?;
        let info = finfo(self.logits.dtype())?;
        self.logits
            .add(&logistic_noise)?
            .div(&self.temperature)?
            .sigmoid()?
            .clamp(Some(info.tiny), Some(1.0 - info.eps))
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 22. RelaxedOneHotCategorical
// ---------------------------------------------------------------------------

/// Concrete / Gumbel-Softmax distribution over the $(K - 1)$-simplex parameterized by
/// `temperature` ($\tau > 0$) and `probs` or `logits`.
#[derive(Debug, Clone)]
pub struct RelaxedOneHotCategorical {
    temperature: Tensor,
    probs: Tensor,
    logits: Tensor,
    batch_shape: Vec<usize>,
    event_shape: Vec<usize>,
}

impl RelaxedOneHotCategorical {
    /// Creates a `RelaxedOneHotCategorical` from `temperature > 0` and unnormalized `probs`.
    pub fn from_probs(temperature: Tensor, probs: Tensor) -> FireResult<Self> {
        let cat = Categorical::from_probs(probs)?;
        Self::from_categorical(temperature, cat, "RelaxedOneHotCategorical::from_probs")
    }

    /// Creates a `RelaxedOneHotCategorical` from `temperature > 0` and unnormalized `logits`.
    pub fn from_logits(temperature: Tensor, logits: Tensor) -> FireResult<Self> {
        let cat = Categorical::from_logits(logits)?;
        Self::from_categorical(temperature, cat, "RelaxedOneHotCategorical::from_logits")
    }

    fn from_categorical(temperature: Tensor, cat: Categorical, op: &str) -> FireResult<Self> {
        validate_same_float_pair(op, &temperature, cat.probs())?;
        validate_positive_finite(op, "temperature", &temperature)?;
        let k = cat.num_events();
        let cat_batch = Shape::new(cat.batch_shape());
        let batch = Shape::broadcast(temperature.shape(), &cat_batch)?;
        let temp_exp = if temperature.shape() == &batch {
            temperature
        } else {
            temperature.expand(batch.dims())?
        };
        let mut full_dims = batch.dims().to_vec();
        full_dims.push(k);
        let probs_exp = if cat.probs().dims() == full_dims.as_slice() {
            cat.probs().clone()
        } else {
            cat.probs().expand(&full_dims)?
        };
        let logits_exp = if cat.logits().dims() == full_dims.as_slice() {
            cat.logits().clone()
        } else {
            cat.logits().expand(&full_dims)?
        };
        Ok(Self {
            temperature: temp_exp,
            probs: probs_exp,
            logits: logits_exp,
            batch_shape: batch.dims().to_vec(),
            event_shape: vec![k],
        })
    }

    /// Relaxation temperature $\tau > 0$.
    #[inline]
    pub fn temperature(&self) -> &Tensor {
        &self.temperature
    }

    /// Normalized category probabilities.
    #[inline]
    pub fn probs(&self) -> &Tensor {
        &self.probs
    }

    /// Normalized category log-probabilities (`log_softmax`).
    #[inline]
    pub fn logits(&self) -> &Tensor {
        &self.logits
    }

    /// Number of categories $K$.
    #[inline]
    pub fn num_events(&self) -> usize {
        self.event_shape[0]
    }
}

impl Distribution for RelaxedOneHotCategorical {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &self.event_shape
    }

    fn mean(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "RelaxedOneHotCategorical::mean is not analytically defined".into(),
        ))
    }

    fn variance(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "RelaxedOneHotCategorical::variance is not analytically defined".into(),
        ))
    }

    fn entropy(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "RelaxedOneHotCategorical::entropy is not analytically defined".into(),
        ))
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("RelaxedOneHotCategorical::log_prob", &self.logits, value)?;
        let k = self.event_shape[0];
        if value.rank() < 1 || value.dims()[value.rank() - 1] != k {
            return Err(FireError::ShapeMismatch(format!(
                "RelaxedOneHotCategorical::log_prob: expected trailing event dim {k}, got shape {}",
                value.shape()
            )));
        }
        let nonpos = value.le_scalar(0.0)?;
        let any_nonpos = nonpos.any_dim(-1, false)?;
        let safe_y = value.masked_fill(&nonpos, 1.0 / (k as f64))?;
        let log_y = safe_y.log()?;

        let temp_unsq = self.temperature.unsqueeze(-1)?;
        let score = self.logits.sub(&log_y.mul(&temp_unsq)?)?;
        let log_scale = scalar_like(lgamma_f64(k as f64), value)?
            .add(&scalar_like((k - 1) as f64, value)?.mul(&self.temperature.log()?)?)?;

        // ExpRelaxedCategorical log_prob(log(y)) - sum(log(y)):
        let base_lp = score.log_softmax(-1)?.sum_dim(-1, false)?.add(&log_scale)?;
        let ladj = log_y.sum_dim(-1, false)?;
        base_lp
            .sub(&ladj)?
            .masked_fill(&any_nonpos, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, &self.batch_shape, &self.event_shape)?;
        let u = rand_tensor(
            shape.dims(),
            self.logits.dtype(),
            self.logits.device(),
            rng,
            true,
        )?;
        let gumbels = no_grad(|| u.log()?.neg()?.log()?.neg())?;
        let info = finfo(self.logits.dtype())?;
        let scores = self
            .logits
            .add(&gumbels)?
            .div(&self.temperature.unsqueeze(-1)?)?;
        scores.softmax(-1)?.clamp(Some(info.tiny), None)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuous::Exponential;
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
    fn continuous_extended_distributions_parity_and_gradcheck() -> FireResult<()> {
        let cfg = GradcheckConfig::default();

        // 1. LogNormal
        let loc = Tensor::from_f64(&[0.5], &[1], Device::Cpu)?.with_requires_grad(true);
        let scale = Tensor::from_f64(&[0.8], &[1], Device::Cpu)?.with_requires_grad(true);
        let ln_d = LogNormal::new(loc.clone(), scale.clone())?;
        assert_close(
            "ln_mean",
            &ln_d.mean()?.to_f64_vec()?,
            &[(0.5 + 0.32_f64).exp()],
            1e-14,
        );
        let x = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?;
        let exp_ln_lp = -((2.0_f64.ln() - 0.5).powi(2) / (2.0 * 0.64))
            - 0.8_f64.ln()
            - 0.5 * TAU.ln()
            - 2.0_f64.ln();
        assert_close(
            "ln_lp",
            &ln_d.log_prob(&x)?.to_f64_vec()?,
            &[exp_ln_lp],
            1e-13,
        );
        gradcheck(
            |ins| LogNormal::new(ins[0].clone(), ins[1].clone())?.log_prob(&x),
            &[&loc, &scale],
            cfg,
        )?;

        // 2. LogisticNormal
        let ln_loc = Tensor::from_f64(&[0.0, 0.0], &[2], Device::Cpu)?;
        let ln_scale = Tensor::from_f64(&[1.0, 1.0], &[2], Device::Cpu)?;
        let lgn = LogisticNormal::new(ln_loc, ln_scale)?;
        assert_eq!(lgn.batch_shape(), &[] as &[usize]);
        assert_eq!(lgn.event_shape(), &[3]);
        let y_simp = Tensor::from_f64(&[1.0 / 3.0; 3], &[3], Device::Cpu)?;
        // At centroid: x = [0, 0], base_lp = 2*(-0.5*ln(2pi)), ladj = -3*ln(3) -> lp = -ln(2pi) + 3*ln(3)
        assert_close(
            "lgn_lp",
            &lgn.log_prob(&y_simp)?.to_f64_vec()?,
            &[-TAU.ln() + 3.0 * 3.0_f64.ln()],
            1e-13,
        );
        // 0-D scalar loc/scale expand to [1] -> event_shape [2] (matching PyTorch 2.14.1)
        let s_loc = Tensor::from_f64(&[0.0], &[], Device::Cpu)?.with_requires_grad(true);
        let s_scale = Tensor::from_f64(&[1.0], &[], Device::Cpu)?.with_requires_grad(true);
        let lgn_scalar = LogisticNormal::new(s_loc.clone(), s_scale.clone())?;
        assert_eq!(lgn_scalar.batch_shape(), &[] as &[usize]);
        assert_eq!(lgn_scalar.event_shape(), &[2]);
        let y_2 = Tensor::from_f64(&[0.5, 0.5], &[2], Device::Cpu)?;
        assert_close(
            "lgn_scalar_lp",
            &lgn_scalar.log_prob(&y_2)?.to_f64_vec()?,
            &[-0.5 * TAU.ln() + 2.0 * LN_2],
            1e-13,
        );
        let s_draw = lgn_scalar.rsample(&[3], &mut Generator::new(19))?;
        assert_eq!(s_draw.dims(), &[3, 2]);
        s_draw.sum_dims(&[], false)?.backward()?;
        assert!(s_loc.grad().is_some());
        assert!(s_scale.grad().is_some());

        // 3. StudentT(df=1) == Cauchy
        let st1 = StudentT::new(
            Tensor::from_f64(&[1.0], &[1], Device::Cpu)?,
            Tensor::from_f64(&[0.3], &[1], Device::Cpu)?,
            Tensor::from_f64(&[1.5], &[1], Device::Cpu)?,
        )?;
        let cauchy = Cauchy::new(
            Tensor::from_f64(&[0.3], &[1], Device::Cpu)?,
            Tensor::from_f64(&[1.5], &[1], Device::Cpu)?,
        )?;
        assert_close(
            "st1_vs_cauchy_lp",
            &st1.log_prob(&x)?.to_f64_vec()?,
            &cauchy.log_prob(&x)?.to_f64_vec()?,
            1e-13,
        );
        assert_close(
            "st1_vs_cauchy_ent",
            &st1.entropy()?.to_f64_vec()?,
            &cauchy.entropy()?.to_f64_vec()?,
            1e-13,
        );
        // Cauchy mean is NaN and variance is +Inf (matching PyTorch 2.14.1) for F64 and F32.
        assert_close(
            "cauchy_mean",
            &cauchy.mean()?.to_f64_vec()?,
            &[f64::NAN],
            0.0,
        );
        assert_close(
            "cauchy_var",
            &cauchy.variance()?.to_f64_vec()?,
            &[f64::INFINITY],
            0.0,
        );
        let cauchy_f32 = Cauchy::new(
            Tensor::from_f32(&[0.3], &[1], Device::Cpu)?,
            Tensor::from_f32(&[1.5], &[1], Device::Cpu)?,
        )?;
        assert_eq!(cauchy_f32.variance()?.to_f32_vec()?, vec![f32::INFINITY]);

        // 4. Chi2(df=4)
        let chi2 = Chi2::new(Tensor::from_f64(&[4.0], &[1], Device::Cpu)?)?;
        assert_close("chi2_mean", &chi2.mean()?.to_f64_vec()?, &[4.0], 1e-14);
        assert_close("chi2_var", &chi2.variance()?.to_f64_vec()?, &[8.0], 1e-14);

        // 6 & 7. HalfNormal & HalfCauchy
        let hn = HalfNormal::new(Tensor::from_f64(&[2.0], &[1], Device::Cpu)?)?;
        let neg_x = Tensor::from_f64(&[-0.5], &[1], Device::Cpu)?;
        assert_eq!(hn.log_prob(&neg_x)?.to_f64_vec()?[0], f64::NEG_INFINITY);
        let hc = HalfCauchy::new(Tensor::from_f64(&[1.5], &[1], Device::Cpu)?)?;
        assert_close(
            "hc_lp",
            &hc.log_prob(&x)?.to_f64_vec()?,
            &[(2.0 / (PI * 1.5)).ln() - (1.0 + (2.0 / 1.5_f64).powi(2)).ln()],
            1e-14,
        );

        // 8. Pareto
        let par = Pareto::new(
            Tensor::from_f64(&[1.5], &[1], Device::Cpu)?,
            Tensor::from_f64(&[3.0], &[1], Device::Cpu)?,
        )?;
        assert_close("par_mean", &par.mean()?.to_f64_vec()?, &[2.25], 1e-14);
        let exp_par_lp = 3.0_f64.ln() + 3.0 * 1.5_f64.ln() - 4.0 * 2.0_f64.ln();
        assert_close(
            "par_lp",
            &par.log_prob(&x)?.to_f64_vec()?,
            &[exp_par_lp],
            1e-14,
        );

        // 9. Weibull(scale, k=1) == Exponential(1/scale)
        let wb = Weibull::new(
            Tensor::from_f64(&[2.0], &[1], Device::Cpu)?,
            Tensor::from_f64(&[1.0], &[1], Device::Cpu)?,
        )?;
        let exp_d = Exponential::new(Tensor::from_f64(&[0.5], &[1], Device::Cpu)?)?;
        assert_close(
            "wb_vs_exp_lp",
            &wb.log_prob(&x)?.to_f64_vec()?,
            &exp_d.log_prob(&x)?.to_f64_vec()?,
            1e-13,
        );
        assert_close(
            "wb_vs_exp_ent",
            &wb.entropy()?.to_f64_vec()?,
            &exp_d.entropy()?.to_f64_vec()?,
            1e-13,
        );

        // 10. VonMises
        let vm_loc = Tensor::from_f64(&[0.4], &[1], Device::Cpu)?.with_requires_grad(true);
        let vm_k = Tensor::from_f64(&[2.5], &[1], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |ins| VonMises::new(ins[0].clone(), ins[1].clone())?.log_prob(&x),
            &[&vm_loc, &vm_k],
            cfg,
        )?;
        Ok(())
    }

    #[test]
    fn discrete_matrix_composite_and_relaxed_distributions() -> FireResult<()> {
        let mut rng = Generator::new(123);

        // 11. Poisson
        let pois = Poisson::new(Tensor::from_f64(&[3.0], &[1], Device::Cpu)?)?;
        let k2 = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?;
        assert_close(
            "pois_lp",
            &pois.log_prob(&k2)?.to_f64_vec()?,
            &[2.0 * 3.0_f64.ln() - 3.0 - 2.0_f64.ln()],
            1e-14,
        );

        // 12. Geometric
        let geom = Geometric::new(Tensor::from_f64(&[0.25], &[1], Device::Cpu)?)?;
        assert_close("geom_mean", &geom.mean()?.to_f64_vec()?, &[3.0], 1e-14);
        assert_close(
            "geom_lp",
            &geom.log_prob(&k2)?.to_f64_vec()?,
            &[2.0 * 0.75_f64.ln() + 0.25_f64.ln()],
            1e-14,
        );

        // 13. Binomial
        let binom = Binomial::new(
            Tensor::from_f64(&[5.0], &[1], Device::Cpu)?,
            Tensor::from_f64(&[0.4], &[1], Device::Cpu)?,
        )?;
        assert_close("binom_mean", &binom.mean()?.to_f64_vec()?, &[2.0], 1e-14);
        let exp_bin_lp = 10.0_f64.ln() + 2.0 * 0.4_f64.ln() + 3.0 * 0.6_f64.ln();
        assert_close(
            "binom_lp",
            &binom.log_prob(&k2)?.to_f64_vec()?,
            &[exp_bin_lp],
            1e-13,
        );

        // 14. NegativeBinomial (PyTorch convention: mean = r * p / (1 - p))
        let nb = NegativeBinomial::new(
            Tensor::from_f64(&[4.0], &[1], Device::Cpu)?,
            Tensor::from_f64(&[0.2], &[1], Device::Cpu)?,
        )?;
        assert_close("nb_mean", &nb.mean()?.to_f64_vec()?, &[1.0], 1e-14);
        let exp_nb_lp = lgamma_f64(6.0) - lgamma_f64(3.0) - lgamma_f64(4.0)
            + 4.0 * 0.8_f64.ln()
            + 2.0 * 0.2_f64.ln();
        assert_close(
            "nb_lp",
            &nb.log_prob(&k2)?.to_f64_vec()?,
            &[exp_nb_lp],
            1e-13,
        );

        // 15. Multinomial
        let mult = Multinomial::new(5, Tensor::from_f64(&[0.2, 0.3, 0.5], &[3], Device::Cpu)?)?;
        let counts = Tensor::from_f64(&[1.0, 2.0, 2.0], &[3], Device::Cpu)?;
        // 5! / (1! 2! 2!) = 30
        let exp_mult_lp = 30.0_f64.ln() + 0.2_f64.ln() + 2.0 * 0.3_f64.ln() + 2.0 * 0.5_f64.ln();
        assert_close(
            "mult_lp",
            &mult.log_prob(&counts)?.to_f64_vec()?,
            &[exp_mult_lp],
            1e-13,
        );

        // 16. Wishart(p=1) == Gamma(df/2, 1/(2v))
        let w1 = Wishart::from_scale_tril(
            Tensor::from_f64(&[5.0], &[], Device::Cpu)?,
            Tensor::from_f64(&[2.0], &[1, 1], Device::Cpu)?, // V = 4.0
        )?;
        let g1 = Gamma::new(
            Tensor::from_f64(&[2.5], &[], Device::Cpu)?,
            Tensor::from_f64(&[0.125], &[], Device::Cpu)?,
        )?;
        let x_mat = Tensor::from_f64(&[3.5], &[1, 1], Device::Cpu)?;
        assert_close(
            "wishart_vs_gamma_lp",
            &w1.log_prob(&x_mat)?.to_f64_vec()?,
            &g1.log_prob(&Tensor::from_f64(&[3.5], &[], Device::Cpu)?)?
                .to_f64_vec()?,
            1e-13,
        );
        assert_close(
            "wishart_vs_gamma_ent",
            &w1.entropy()?.to_f64_vec()?,
            &g1.entropy()?.to_f64_vec()?,
            1e-13,
        );

        // 17. LKJCholesky(d=3, eta=1): uniform correlation density = 2 / pi^2 on R, L_{11} Jacobian!
        let lkj = LKJCholesky::new(3, Tensor::from_f64(&[1.0], &[], Device::Cpu)?)?;
        let l_id = Tensor::from_f64(
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            &[3, 3],
            Device::Cpu,
        )?;
        assert_close(
            "lkj_d3_eta1_id",
            &lkj.log_prob(&l_id)?.to_f64_vec()?,
            &[-(PI * PI / 2.0).ln()],
            1e-13,
        );
        let lkj_s = lkj.sample(&[5], &mut rng)?;
        assert_eq!(lkj_s.dims(), &[5, 3, 3]);

        // 18. Independent
        let ind = Independent::new(
            Normal::new(
                Tensor::from_f64(&[0.0, 1.0, 2.0], &[3], Device::Cpu)?,
                Tensor::from_f64(&[1.0, 1.0, 1.0], &[3], Device::Cpu)?,
            )?,
            1,
        )?;
        assert_eq!(ind.batch_shape(), &[] as &[usize]);
        assert_eq!(ind.event_shape(), &[3]);

        // 19. MixtureSameFamily
        let mix = MixtureSameFamily::from_probs(
            Tensor::from_f64(&[0.4, 0.6], &[2], Device::Cpu)?,
            Normal::new(
                Tensor::from_f64(&[-1.0, 2.0], &[2], Device::Cpu)?,
                Tensor::from_f64(&[1.0, 1.0], &[2], Device::Cpu)?,
            )?,
        )?;
        assert_close("mix_mean", &mix.mean()?.to_f64_vec()?, &[0.8], 1e-14);
        let mix_s = mix.sample(&[10], &mut rng)?;
        assert_eq!(mix_s.dims(), &[10]);

        // 20. OneHotCategorical
        let ohc = OneHotCategorical::from_probs(Tensor::from_f64(&[0.2, 0.8], &[2], Device::Cpu)?)?;
        assert_close(
            "ohc_lp",
            &ohc.log_prob(&Tensor::from_f64(&[0.0, 1.0], &[2], Device::Cpu)?)?
                .to_f64_vec()?,
            &[0.8_f64.ln()],
            1e-14,
        );

        // 21 & 22. RelaxedBernoulli(temp=1, logits=0) == Uniform(0,1), matches RelaxedOneHotCategorical(K=2)
        let rb = RelaxedBernoulli::from_logits(
            Tensor::from_f64(&[0.7], &[], Device::Cpu)?,
            Tensor::from_f64(&[0.3], &[], Device::Cpu)?,
        )?;
        let rohc = RelaxedOneHotCategorical::from_logits(
            Tensor::from_f64(&[0.7], &[], Device::Cpu)?,
            Tensor::from_f64(&[0.3, 0.0], &[2], Device::Cpu)?,
        )?;
        let y_rb = Tensor::from_f64(&[0.35], &[], Device::Cpu)?;
        let y_rohc = Tensor::from_f64(&[0.35, 0.65], &[2], Device::Cpu)?;
        assert_close(
            "rb_vs_rohc_k2",
            &rb.log_prob(&y_rb)?.to_f64_vec()?,
            &rohc.log_prob(&y_rohc)?.to_f64_vec()?,
            1e-13,
        );
        Ok(())
    }
}
