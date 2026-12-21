//! Heavy-tailed, positive, transformed, and circular extended continuous distributions.

use std::f64::consts::{LN_2, PI, TAU};

use fire_tensor::ops::special_windows::{i0e, i1e};
use fire_tensor::{no_grad, Tensor};
use fire_types::{Device, FireResult, Generator, Shape};

use crate::continuous::{Distribution, Gamma, Normal};
use crate::special::{
    digamma_tensor, extended_shape, f64_vec_to_tensor, lgamma_tensor, rand_tensor, randn_tensor,
    scalar_like, uniform_01_f64, uniform_open_01_f64, validate_float_tensor, validate_no_nan,
    validate_positive_finite, validate_same_float_pair, xlogy_tensor, EULER_GAMMA,
};
use crate::transforms::{ExpTransform, StickBreakingTransform, TransformedDistribution};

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
