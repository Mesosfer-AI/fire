//! Core [`Distribution`] trait and 7 continuous probability distributions
//! (`Normal`, `Uniform`, `Exponential`, `Laplace`, `Gumbel`, `Gamma`, `Beta`)
//! matching PyTorch 2.14.1 (`torch.distributions`) semantics.

use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

use fire_tensor::autograd::reduce_grad_to_shape;
use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::{no_grad, Tensor};
use fire_types::{finfo, Device, FireError, FireResult, Generator};

use crate::special::{
    betaln_tensor, broadcast_float_pair, digamma_f64, digamma_tensor, extended_shape,
    f64_vec_to_tensor, lgamma_tensor, ndtri_tensor, rand_tensor, randn_tensor,
    sample_standard_gamma_f64, scalar_like, validate_float_tensor, validate_no_nan,
    validate_positive_finite, validate_same_float_pair, xlogy_tensor, EULER_GAMMA,
};

/// Common interface implemented by all probability distributions in `fire-distributions`.
pub trait Distribution {
    /// Leading batch dimensions over which distribution parameters are broadcast.
    fn batch_shape(&self) -> &[usize];

    /// Trailing event dimensions of a single draw from the distribution.
    fn event_shape(&self) -> &[usize];

    /// Analytical mean of the distribution (`batch_shape + event_shape`).
    fn mean(&self) -> FireResult<Tensor>;

    /// Analytical variance of the distribution (`batch_shape + event_shape`).
    fn variance(&self) -> FireResult<Tensor>;

    /// Analytical standard deviation (`sqrt(variance)`).
    fn stddev(&self) -> FireResult<Tensor> {
        self.variance()?.sqrt()
    }

    /// Differential or Shannon entropy (`batch_shape`).
    fn entropy(&self) -> FireResult<Tensor>;

    /// Log probability density or log probability mass evaluated at `value`.
    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor>;

    /// Draws non-differentiable samples of shape `sample_shape + batch_shape + event_shape`.
    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor>;

    /// Draws reparameterized differentiable samples of shape `sample_shape + batch_shape + event_shape`
    /// where supported.
    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let _ = (sample_shape, rng);
        Err(FireError::InvalidArgument(
            "This distribution does not support reparameterized sampling (rsample)".into(),
        ))
    }

    /// Returns `true` if [`Self::rsample`] is supported.
    fn has_rsample(&self) -> bool {
        false
    }
}

// ---------------------------------------------------------------------------
// 1. Normal
// ---------------------------------------------------------------------------

/// Normal (Gaussian) distribution $\mathcal{N}(\mu, \sigma^2)$ parameterized by `loc` ($\mu$)
/// and `scale` ($\sigma > 0$).
#[derive(Debug, Clone)]
pub struct Normal {
    loc: Tensor,
    scale: Tensor,
}

impl Normal {
    /// Creates a `Normal(loc, scale)` distribution after broadcasting and validating `scale > 0`.
    pub fn new(loc: Tensor, scale: Tensor) -> FireResult<Self> {
        let (loc, scale) = broadcast_float_pair("Normal::new", &loc, &scale)?;
        validate_no_nan("Normal::new", "loc", &loc)?;
        validate_positive_finite("Normal::new", "scale", &scale)?;
        Ok(Self { loc, scale })
    }

    /// Mean parameter $\mu$.
    #[inline]
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }

    /// Standard deviation parameter $\sigma$.
    #[inline]
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }

    /// Cumulative distribution function $\Phi\left(\frac{x - \mu}{\sigma}\right)$.
    pub fn cdf(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Normal::cdf", &self.loc, value)?;
        let half = scalar_like(0.5, value)?;
        let one = scalar_like(1.0, value)?;
        let inv_sqrt2 = scalar_like(FRAC_1_SQRT_2, value)?;
        let z = value.sub(&self.loc)?.div(&self.scale)?.mul(&inv_sqrt2)?;
        half.mul(&one.add(&z.erf()?)?)
    }

    /// Inverse cumulative distribution function (quantile) $\mu + \sigma \sqrt{2}\,\operatorname{erfinv}(2p - 1)$.
    pub fn icdf(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Normal::icdf", &self.loc, value)?;
        let z = ndtri_tensor(value)?;
        self.loc.add(&self.scale.mul(&z)?)
    }
}

impl Distribution for Normal {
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
        self.scale.square()
    }

    fn stddev(&self) -> FireResult<Tensor> {
        Ok(self.scale.clone())
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let c = scalar_like(0.5 + 0.5 * (2.0 * PI).ln(), &self.scale)?;
        c.add(&self.scale.log()?)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Normal::log_prob", &self.loc, value)?;
        let var = self.scale.square()?;
        let two = scalar_like(2.0, value)?;
        let log_norm = scalar_like(0.5 * (2.0 * PI).ln(), value)?;
        let quad = value.sub(&self.loc)?.square()?.div(&two.mul(&var)?)?;
        quad.neg()?.sub(&self.scale.log()?)?.sub(&log_norm)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let eps = randn_tensor(shape.dims(), self.loc.dtype(), self.loc.device(), rng)?;
        self.loc.add(&self.scale.mul(&eps)?)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 2. Uniform
// ---------------------------------------------------------------------------

/// Continuous uniform distribution $\mathcal{U}(\text{low}, \text{high})$ with `low < high`.
#[derive(Debug, Clone)]
pub struct Uniform {
    low: Tensor,
    high: Tensor,
}

impl Uniform {
    /// Creates a `Uniform(low, high)` distribution after broadcasting and validating `low < high`.
    pub fn new(low: Tensor, high: Tensor) -> FireResult<Self> {
        let (low, high) = broadcast_float_pair("Uniform::new", &low, &high)?;
        if low.device() != Device::Meta && low.numel() > 0 {
            let lows = low.to_f64_vec()?;
            let highs = high.to_f64_vec()?;
            for (&lo, &hi) in lows.iter().zip(&highs) {
                if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                    return Err(FireError::InvalidArgument(format!(
                        "Uniform::new: requires finite low < high, got low={lo}, high={hi}"
                    )));
                }
            }
        }
        Ok(Self { low, high })
    }

    /// Lower bound parameter.
    #[inline]
    pub fn low(&self) -> &Tensor {
        &self.low
    }

    /// Upper bound parameter.
    #[inline]
    pub fn high(&self) -> &Tensor {
        &self.high
    }

    /// Cumulative distribution function $\operatorname{clamp}\left(\frac{x - a}{b - a}, 0, 1\right)$.
    pub fn cdf(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Uniform::cdf", &self.low, value)?;
        let span = self.high.sub(&self.low)?;
        let raw = value.sub(&self.low)?.div(&span)?;
        let clamped = raw.clamp(Some(0.0), Some(1.0))?;
        Tensor::where_cond(&value.isnan()?, value, &clamped)
    }

    /// Inverse cumulative distribution function $a + p(b - a)$.
    pub fn icdf(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Uniform::icdf", &self.low, value)?;
        let span = self.high.sub(&self.low)?;
        self.low.add(&value.mul(&span)?)
    }
}

impl Distribution for Uniform {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.low.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        let half = scalar_like(0.5, &self.low)?;
        self.high.add(&self.low)?.mul(&half)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let twelve = scalar_like(12.0, &self.low)?;
        self.high.sub(&self.low)?.square()?.div(&twelve)
    }

    fn stddev(&self) -> FireResult<Tensor> {
        let sqrt12 = scalar_like(12.0_f64.sqrt(), &self.low)?;
        self.high.sub(&self.low)?.div(&sqrt12)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        self.high.sub(&self.low)?.log()
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Uniform::log_prob", &self.low, value)?;
        let inside = value
            .ge_tensor(&self.low)?
            .logical_and(&value.le_tensor(&self.high)?)?;
        let inside_lp = self.high.sub(&self.low)?.log()?.neg()?;
        let neg_inf = scalar_like(f64::NEG_INFINITY, value)?;
        let res = Tensor::where_cond(&inside, &inside_lp, &neg_inf)?;
        Tensor::where_cond(&value.isnan()?, value, &res)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let u = rand_tensor(
            shape.dims(),
            self.low.dtype(),
            self.low.device(),
            rng,
            false,
        )?;
        let span = self.high.sub(&self.low)?;
        self.low.add(&u.mul(&span)?)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 3. Exponential
// ---------------------------------------------------------------------------

/// Exponential distribution $\operatorname{Exp}(\lambda)$ parameterized by `rate` ($\lambda > 0$).
#[derive(Debug, Clone)]
pub struct Exponential {
    rate: Tensor,
}

impl Exponential {
    /// Creates an `Exponential(rate)` distribution after validating `rate > 0`.
    pub fn new(rate: Tensor) -> FireResult<Self> {
        validate_float_tensor("Exponential::new", &rate)?;
        validate_positive_finite("Exponential::new", "rate", &rate)?;
        Ok(Self { rate })
    }

    /// Rate parameter $\lambda$.
    #[inline]
    pub fn rate(&self) -> &Tensor {
        &self.rate
    }

    /// Cumulative distribution function $1 - e^{-\lambda x}$ for $x \ge 0$ (and $0$ for $x < 0$).
    pub fn cdf(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Exponential::cdf", &self.rate, value)?;
        let is_neg = value.lt_scalar(0.0)?;
        let safe_x = value.masked_fill(&is_neg, 0.0)?;
        let cdf_pos = self.rate.mul(&safe_x)?.neg()?.expm1()?.neg()?;
        cdf_pos.masked_fill(&is_neg, 0.0)
    }

    /// Inverse cumulative distribution function $-\frac{\ln(1 - p)}{\lambda}$.
    pub fn icdf(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Exponential::icdf", &self.rate, value)?;
        value.neg()?.log1p()?.neg()?.div(&self.rate)
    }
}

impl Distribution for Exponential {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.rate.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        self.rate.reciprocal()
    }

    fn variance(&self) -> FireResult<Tensor> {
        self.rate.square()?.reciprocal()
    }

    fn stddev(&self) -> FireResult<Tensor> {
        self.rate.reciprocal()
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.rate)?;
        one.sub(&self.rate.log()?)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Exponential::log_prob", &self.rate, value)?;
        let is_neg = value.lt_scalar(0.0)?;
        let safe_x = value.masked_fill(&is_neg, 0.0)?;
        let valid_lp = self.rate.log()?.sub(&self.rate.mul(&safe_x)?)?;
        valid_lp.masked_fill(&is_neg, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let u = rand_tensor(
            shape.dims(),
            self.rate.dtype(),
            self.rate.device(),
            rng,
            true,
        )?;
        u.neg()?.log1p()?.neg()?.div(&self.rate)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 4. Laplace
// ---------------------------------------------------------------------------

/// Laplace distribution $\operatorname{Laplace}(\mu, b)$ parameterized by `loc` ($\mu$)
/// and `scale` ($b > 0$).
#[derive(Debug, Clone)]
pub struct Laplace {
    loc: Tensor,
    scale: Tensor,
}

impl Laplace {
    /// Creates a `Laplace(loc, scale)` distribution after broadcasting and validating `scale > 0`.
    pub fn new(loc: Tensor, scale: Tensor) -> FireResult<Self> {
        let (loc, scale) = broadcast_float_pair("Laplace::new", &loc, &scale)?;
        validate_no_nan("Laplace::new", "loc", &loc)?;
        validate_positive_finite("Laplace::new", "scale", &scale)?;
        Ok(Self { loc, scale })
    }

    /// Location parameter $\mu$.
    #[inline]
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }

    /// Scale parameter $b$.
    #[inline]
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }

    /// Cumulative distribution function $0.5 - 0.5\,\operatorname{sign}(x - \mu)\operatorname{expm1}(-|x - \mu| / b)$.
    pub fn cdf(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Laplace::cdf", &self.loc, value)?;
        let half = scalar_like(0.5, value)?;
        let diff = value.sub(&self.loc)?;
        let term = diff
            .sign()?
            .mul(&diff.abs()?.div(&self.scale)?.neg()?.expm1()?)?;
        half.sub(&half.mul(&term)?)
    }

    /// Inverse cumulative distribution function $\mu - b\,\operatorname{sign}(p - 0.5)\ln(1 - 2|p - 0.5|)$.
    pub fn icdf(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Laplace::icdf", &self.loc, value)?;
        let half = scalar_like(0.5, value)?;
        let neg_two = scalar_like(-2.0, value)?;
        let term = value.sub(&half)?;
        let factor = term.sign()?.mul(&neg_two.mul(&term.abs()?)?.log1p()?)?;
        self.loc.sub(&self.scale.mul(&factor)?)
    }
}

impl Distribution for Laplace {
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
        let two = scalar_like(2.0, &self.scale)?;
        two.mul(&self.scale.square()?)
    }

    fn stddev(&self) -> FireResult<Tensor> {
        let s2 = scalar_like(SQRT_2, &self.scale)?;
        s2.mul(&self.scale)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.scale)?;
        let two = scalar_like(2.0, &self.scale)?;
        one.add(&two.mul(&self.scale)?.log()?)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Laplace::log_prob", &self.loc, value)?;
        let two = scalar_like(2.0, value)?;
        let log_2b = two.mul(&self.scale)?.log()?;
        let scaled = value.sub(&self.loc)?.abs()?.div(&self.scale)?;
        log_2b.neg()?.sub(&scaled)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let u_open = rand_tensor(shape.dims(), self.loc.dtype(), self.loc.device(), rng, true)?;
        let eps = no_grad(|| -> FireResult<Tensor> {
            let two = scalar_like(2.0, &u_open)?;
            let one = scalar_like(1.0, &u_open)?;
            let u = two.mul(&u_open)?.sub(&one)?;
            u.sign()?.mul(&u.abs()?.neg()?.log1p()?)
        })?;
        self.loc.sub(&self.scale.mul(&eps)?)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 5. Gumbel
// ---------------------------------------------------------------------------

/// Gumbel distribution $\operatorname{Gumbel}(\mu, \beta)$ parameterized by `loc` ($\mu$)
/// and `scale` ($\beta > 0$).
#[derive(Debug, Clone)]
pub struct Gumbel {
    loc: Tensor,
    scale: Tensor,
}

impl Gumbel {
    /// Creates a `Gumbel(loc, scale)` distribution after broadcasting and validating `scale > 0`.
    pub fn new(loc: Tensor, scale: Tensor) -> FireResult<Self> {
        let (loc, scale) = broadcast_float_pair("Gumbel::new", &loc, &scale)?;
        validate_no_nan("Gumbel::new", "loc", &loc)?;
        validate_positive_finite("Gumbel::new", "scale", &scale)?;
        Ok(Self { loc, scale })
    }

    /// Location parameter $\mu$.
    #[inline]
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }

    /// Scale parameter $\beta$.
    #[inline]
    pub fn scale(&self) -> &Tensor {
        &self.scale
    }

    /// Cumulative distribution function $\exp(-\exp(-(x - \mu)/\beta))$.
    pub fn cdf(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Gumbel::cdf", &self.loc, value)?;
        let y = self.loc.sub(value)?.div(&self.scale)?;
        y.exp()?.neg()?.exp()
    }

    /// Inverse cumulative distribution function $\mu - \beta \ln(-\ln(p))$.
    pub fn icdf(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Gumbel::icdf", &self.loc, value)?;
        let neg_log_p = value.log()?.neg()?;
        self.loc.sub(&self.scale.mul(&neg_log_p.log()?)?)
    }
}

impl Distribution for Gumbel {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.loc.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        let gamma = scalar_like(EULER_GAMMA, &self.scale)?;
        self.loc.add(&self.scale.mul(&gamma)?)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let c = scalar_like((PI * PI) / 6.0, &self.scale)?;
        c.mul(&self.scale.square()?)
    }

    fn stddev(&self) -> FireResult<Tensor> {
        let c = scalar_like(PI / 6.0_f64.sqrt(), &self.scale)?;
        c.mul(&self.scale)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let c = scalar_like(1.0 + EULER_GAMMA, &self.scale)?;
        self.scale.log()?.add(&c)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Gumbel::log_prob", &self.loc, value)?;
        let y = self.loc.sub(value)?.div(&self.scale)?;
        y.sub(&y.exp()?)?.sub(&self.scale.log()?)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let u = rand_tensor(shape.dims(), self.loc.dtype(), self.loc.device(), rng, true)?;
        let g = no_grad(|| u.log()?.neg()?.log()?.neg())?;
        self.loc.add(&self.scale.mul(&g)?)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 6. Gamma
// ---------------------------------------------------------------------------

/// First-order dual number `(value, derivative)` for exact forward-mode differentiation
/// of Legendre's continued fraction in [`standard_gamma_grad_f64`].
#[derive(Clone, Copy)]
struct Dual {
    v: f64,
    d: f64,
}

impl Dual {
    #[inline]
    const fn new(v: f64, d: f64) -> Self {
        Self { v, d }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            d: self.d + rhs.d,
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            v: self.v * rhs.v,
            d: self.v * rhs.d + self.d * rhs.v,
        }
    }

    #[inline]
    fn inv(self) -> Self {
        let iv = 1.0 / self.v;
        Self {
            v: iv,
            d: -self.d * iv * iv,
        }
    }

    #[inline]
    fn div(self, rhs: Self) -> Self {
        self.mul(rhs.inv())
    }
}

/// Exact implicit reparameterization derivative $\frac{\partial x}{\partial \alpha}
/// = -\frac{\partial P(\alpha, x) / \partial \alpha}{p(x; \alpha)}$ for a standard Gamma draw
/// $x \sim \operatorname{Gamma}(\alpha, 1)$ (Figurnov et al., 2018).
pub(crate) fn standard_gamma_grad_f64(a: f64, x: f64) -> f64 {
    if a <= 0.0 || x <= 0.0 || !a.is_finite() || !x.is_finite() {
        return 0.0;
    }
    if a >= 1e6 {
        return 1.0 + (x - a) / (2.0 * a);
    }
    let ln_x = x.ln();
    if x < a + 1.0 {
        // Cancellation-free power series for P(alpha, x) where e^{-x} x^{a-1} / Gamma(a) cancels.
        let mut term = 1.0 / a;
        let mut psi = digamma_f64(a) + 1.0 / a;
        let mut sum = term * (ln_x - psi);
        for k in 1..12_000 {
            let ak = a + k as f64;
            term *= x / ak;
            psi += 1.0 / ak;
            let delta = term * (ln_x - psi);
            sum += delta;
            if delta.abs() <= 1e-15 * sum.abs() && k > 4 {
                break;
            }
        }
        -x * sum
    } else {
        // Dual-number Modified Lentz evaluation of Legendre's continued fraction for Q(alpha, x):
        // Q(a, x) = x * p(x; a) * CF(a, x) => dx/da = x * ((ln x - psi(a)) * CF + dCF/da).
        const FPMIN: f64 = 1e-30;
        let mut b = Dual::new(x + 1.0 - a, -1.0);
        let mut c = Dual::new(1.0 / FPMIN, 0.0);
        let mut d = b.inv();
        let mut h = d;
        for i in 1..2_000 {
            let fi = i as f64;
            let an = Dual::new(-fi * (fi - a), fi);
            b = Dual::new(x + (2 * i + 1) as f64 - a, -1.0);
            d = an.mul(d).add(b);
            if d.v.abs() < FPMIN {
                d.v = FPMIN;
            }
            c = b.add(an.div(c));
            if c.v.abs() < FPMIN {
                c.v = FPMIN;
            }
            d = d.inv();
            let del = c.mul(d);
            h = h.mul(del);
            if (del.v - 1.0).abs() < 1e-14 && del.d.abs() < 1e-14 {
                break;
            }
        }
        x * ((ln_x - digamma_f64(a)) * h.v + h.d)
    }
}

/// Draws differentiable standard Gamma samples $X \sim \operatorname{Gamma}(\alpha, 1)$
/// of shape `sample_shape + alpha.dims()` using implicit reparameterization gradients
/// (Figurnov et al., 2018).
pub(crate) fn standard_gamma_rsample(
    alpha: &Tensor,
    sample_shape: &[usize],
    rng: &mut Generator,
) -> FireResult<Tensor> {
    let x = no_grad(|| -> FireResult<Tensor> {
        let alpha_det = alpha.detach();
        let ones = Tensor::ones_like(&alpha_det)?;
        Gamma::new(alpha_det, ones)?.sample(sample_shape, rng)
    })?;
    let saved_x = x.clone();
    apply_custom_function(
        std::slice::from_ref(alpha),
        x,
        &[alpha.clone(), saved_x],
        |saved, grad_out| {
            let alpha_saved = &saved[0];
            let x_saved = &saved[1];
            if alpha_saved.device() == Device::Meta || grad_out.numel() == 0 {
                return Ok(vec![Some(Tensor::zeros(
                    alpha_saved.dims(),
                    alpha_saved.dtype(),
                    alpha_saved.device(),
                )?)]);
            }
            let dx_da = no_grad(|| -> FireResult<Tensor> {
                let alpha_exp = if alpha_saved.dims() == x_saved.dims() {
                    alpha_saved.clone()
                } else {
                    alpha_saved.expand(x_saved.dims())?
                };
                let a_vals = alpha_exp.to_f64_vec()?;
                let x_vals = x_saved.to_f64_vec()?;
                let grads: Vec<f64> = a_vals
                    .iter()
                    .zip(&x_vals)
                    .map(|(&a, &xv)| standard_gamma_grad_f64(a, xv))
                    .collect();
                f64_vec_to_tensor(&grads, x_saved.dims(), grad_out.dtype(), grad_out.device())
            })?;
            let weighted = grad_out.mul(&dx_da)?;
            let mut g_alpha = reduce_grad_to_shape(&weighted, alpha_saved.shape())?;
            if g_alpha.dtype() != alpha_saved.dtype() {
                g_alpha = g_alpha.to_dtype(alpha_saved.dtype())?;
            }
            Ok(vec![Some(g_alpha)])
        },
    )
}

/// Gamma distribution $\operatorname{Gamma}(\alpha, \beta)$ parameterized by `concentration`
/// ($\alpha > 0$) and `rate` ($\beta > 0$).
#[derive(Debug, Clone)]
pub struct Gamma {
    concentration: Tensor,
    rate: Tensor,
}

impl Gamma {
    /// Creates a `Gamma(concentration, rate)` distribution after broadcasting and validating both $> 0$.
    pub fn new(concentration: Tensor, rate: Tensor) -> FireResult<Self> {
        let (concentration, rate) = broadcast_float_pair("Gamma::new", &concentration, &rate)?;
        validate_positive_finite("Gamma::new", "concentration", &concentration)?;
        validate_positive_finite("Gamma::new", "rate", &rate)?;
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

    /// Rate parameter $\beta = 1 / \text{scale}$.
    #[inline]
    pub fn rate(&self) -> &Tensor {
        &self.rate
    }
}

impl Distribution for Gamma {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.concentration.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        self.concentration.div(&self.rate)
    }

    fn variance(&self) -> FireResult<Tensor> {
        self.concentration.div(&self.rate.square()?)
    }

    fn stddev(&self) -> FireResult<Tensor> {
        self.concentration.sqrt()?.div(&self.rate)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.concentration)?;
        self.concentration
            .sub(&self.rate.log()?)?
            .add(&lgamma_tensor(&self.concentration)?)?
            .add(
                &one.sub(&self.concentration)?
                    .mul(&digamma_tensor(&self.concentration)?)?,
            )
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Gamma::log_prob", &self.concentration, value)?;
        let is_neg = value.lt_scalar(0.0)?;
        let safe_x = value.masked_fill(&is_neg, 1.0)?;
        let one = scalar_like(1.0, value)?;
        let t1 = self.concentration.mul(&self.rate.log()?)?;
        let t2 = lgamma_tensor(&self.concentration)?;
        let t3 = xlogy_tensor(&self.concentration.sub(&one)?, &safe_x)?;
        let t4 = self.rate.mul(&safe_x)?;
        let valid_lp = t1.sub(&t2)?.add(&t3)?.sub(&t4)?;
        valid_lp.masked_fill(&is_neg, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let dtype = self.concentration.dtype();
        let device = self.concentration.device();
        if device == Device::Meta || shape.numel() == 0 {
            return Tensor::zeros(shape.dims(), dtype, device);
        }
        let (alphas, betas) = no_grad(|| -> FireResult<(Vec<f64>, Vec<f64>)> {
            let c_exp = self.concentration.expand(shape.dims())?;
            let r_exp = self.rate.expand(shape.dims())?;
            Ok((c_exp.to_f64_vec()?, r_exp.to_f64_vec()?))
        })?;
        let min_pos = finfo(dtype)?.tiny;
        let mut out = Vec::with_capacity(alphas.len());
        for (&a, &b) in alphas.iter().zip(&betas) {
            let g = sample_standard_gamma_f64(a, rng) / b;
            out.push(g.max(min_pos));
        }
        no_grad(|| f64_vec_to_tensor(&out, shape.dims(), dtype, device))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        standard_gamma_rsample(&self.concentration, sample_shape, rng)?.div(&self.rate)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 7. Beta
// ---------------------------------------------------------------------------

/// Beta distribution $\operatorname{Beta}(\alpha, \beta)$ parameterized by `concentration1`
/// ($\alpha > 0$) and `concentration0` ($\beta > 0$).
#[derive(Debug, Clone)]
pub struct Beta {
    concentration1: Tensor,
    concentration0: Tensor,
}

impl Beta {
    /// Creates a `Beta(concentration1, concentration0)` distribution after broadcasting and
    /// validating both concentration parameters $> 0$.
    pub fn new(concentration1: Tensor, concentration0: Tensor) -> FireResult<Self> {
        let (concentration1, concentration0) =
            broadcast_float_pair("Beta::new", &concentration1, &concentration0)?;
        validate_positive_finite("Beta::new", "concentration1", &concentration1)?;
        validate_positive_finite("Beta::new", "concentration0", &concentration0)?;
        Ok(Self {
            concentration1,
            concentration0,
        })
    }

    /// First concentration parameter $\alpha$.
    #[inline]
    pub fn concentration1(&self) -> &Tensor {
        &self.concentration1
    }

    /// Second concentration parameter $\beta$.
    #[inline]
    pub fn concentration0(&self) -> &Tensor {
        &self.concentration0
    }
}

impl Distribution for Beta {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.concentration1.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        let total = self.concentration1.add(&self.concentration0)?;
        self.concentration1.div(&total)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let total = self.concentration1.add(&self.concentration0)?;
        let one = scalar_like(1.0, &total)?;
        let denom = total.square()?.mul(&total.add(&one)?)?;
        self.concentration1.mul(&self.concentration0)?.div(&denom)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let a = &self.concentration1;
        let b = &self.concentration0;
        let ab = a.add(b)?;
        let one = scalar_like(1.0, a)?;
        let two = scalar_like(2.0, a)?;
        betaln_tensor(a, b)?
            .sub(&a.sub(&one)?.mul(&digamma_tensor(a)?)?)?
            .sub(&b.sub(&one)?.mul(&digamma_tensor(b)?)?)?
            .add(&ab.sub(&two)?.mul(&digamma_tensor(&ab)?)?)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Beta::log_prob", &self.concentration1, value)?;
        let outside = value.lt_scalar(0.0)?.logical_or(&value.gt_scalar(1.0)?)?;
        let safe_x = value.masked_fill(&outside, 0.5)?;
        let one = scalar_like(1.0, value)?;
        let a_m1 = self.concentration1.sub(&one)?;
        let b_m1 = self.concentration0.sub(&one)?;
        let one_minus_x = one.sub(&safe_x)?;
        let valid_lp = xlogy_tensor(&a_m1, &safe_x)?
            .add(&xlogy_tensor(&b_m1, &one_minus_x)?)?
            .sub(&betaln_tensor(&self.concentration1, &self.concentration0)?)?;
        valid_lp.masked_fill(&outside, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let dtype = self.concentration1.dtype();
        let device = self.concentration1.device();
        if device == Device::Meta || shape.numel() == 0 {
            return Tensor::zeros(shape.dims(), dtype, device);
        }
        let (c1s, c0s) = no_grad(|| -> FireResult<(Vec<f64>, Vec<f64>)> {
            let c1_exp = self.concentration1.expand(shape.dims())?;
            let c0_exp = self.concentration0.expand(shape.dims())?;
            Ok((c1_exp.to_f64_vec()?, c0_exp.to_f64_vec()?))
        })?;
        let mut out = Vec::with_capacity(c1s.len());
        for (&a, &b) in c1s.iter().zip(&c0s) {
            let g1 = sample_standard_gamma_f64(a, rng);
            let g0 = sample_standard_gamma_f64(b, rng);
            out.push(g1 / (g1 + g0));
        }
        no_grad(|| f64_vec_to_tensor(&out, shape.dims(), dtype, device))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::special::{betaln_f64, lgamma_f64};
    use fire_tensor::{gradcheck, GradcheckConfig};
    use fire_types::Device;

    fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            if e.is_infinite() {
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
    fn normal_parity_f64_f32_and_rsample_grad() -> FireResult<()> {
        let loc = Tensor::from_f64(&[1.5, -2.0], &[2], Device::Cpu)?;
        let scale = Tensor::from_f64(&[0.5, 2.5], &[2], Device::Cpu)?;
        let dist = Normal::new(loc, scale)?;
        assert_eq!(dist.batch_shape(), &[2]);
        assert_eq!(dist.event_shape(), &[] as &[usize]);
        assert!(dist.has_rsample());

        assert_close_f64("mean", &dist.mean()?.to_f64_vec()?, &[1.5, -2.0], 1e-14);
        assert_close_f64("var", &dist.variance()?.to_f64_vec()?, &[0.25, 6.25], 1e-14);
        assert_close_f64("std", &dist.stddev()?.to_f64_vec()?, &[0.5, 2.5], 1e-14);

        let exp_ent = [
            0.5 + 0.5 * (2.0 * PI).ln() + 0.5_f64.ln(),
            0.5 + 0.5 * (2.0 * PI).ln() + 2.5_f64.ln(),
        ];
        assert_close_f64("entropy", &dist.entropy()?.to_f64_vec()?, &exp_ent, 1e-14);

        let x = Tensor::from_f64(&[2.0, 0.5], &[2], Device::Cpu)?;
        let exp_lp = [
            -0.5 * ((2.0 - 1.5) / 0.5_f64).powi(2) - 0.5_f64.ln() - 0.5 * (2.0 * PI).ln(),
            -0.5 * ((0.5 + 2.0) / 2.5_f64).powi(2) - 2.5_f64.ln() - 0.5 * (2.0 * PI).ln(),
        ];
        assert_close_f64(
            "log_prob",
            &dist.log_prob(&x)?.to_f64_vec()?,
            &exp_lp,
            1e-14,
        );

        // CDF / ICDF roundtrip
        let probs = dist.cdf(&x)?;
        let x_rt = dist.icdf(&probs)?;
        assert_close_f64("cdf_icdf_rt", &x_rt.to_f64_vec()?, &[2.0, 0.5], 1e-13);

        // F32 parity
        let dist32 = Normal::new(
            Tensor::from_f32(&[1.5, -2.0], &[2], Device::Cpu)?,
            Tensor::from_f32(&[0.5, 2.5], &[2], Device::Cpu)?,
        )?;
        let lp32 = dist32
            .log_prob(&Tensor::from_f32(&[2.0, 0.5], &[2], Device::Cpu)?)?
            .to_f64_vec()?;
        assert_close_f64("normal_f32_lp", &lp32, &exp_lp, 1e-5);

        // Reparameterized rsample gradients wrt loc and scale
        let loc_g = Tensor::from_f64(&[1.0, -0.5], &[2], Device::Cpu)?.with_requires_grad(true);
        let scale_g = Tensor::from_f64(&[2.0, 0.75], &[2], Device::Cpu)?.with_requires_grad(true);
        let d_g = Normal::new(loc_g.clone(), scale_g.clone())?;
        let mut rng = Generator::new(42);
        let sample = d_g.rsample(&[4], &mut rng)?;
        assert_eq!(sample.dims(), &[4, 2]);
        assert!(sample.requires_grad());
        sample.sum_dims(&[], false)?.backward()?;
        let g_loc = loc_g
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
        let g_scale = scale_g
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
        // d/d(loc) sum_{i=1..4} (loc + scale * eps_i) = 4.0
        assert_close_f64("rsample_grad_loc", &g_loc.to_f64_vec()?, &[4.0, 4.0], 1e-12);
        // Verify d/d(scale) = sum_i eps_i = sum_i (sample_i - loc) / scale
        let s_vals = sample.to_f64_vec()?;
        let mut exp_gs = [0.0f64; 2];
        for row in 0..4 {
            exp_gs[0] += (s_vals[row * 2] - 1.0) / 2.0;
            exp_gs[1] += (s_vals[row * 2 + 1] + 0.5) / 0.75;
        }
        assert_close_f64("rsample_grad_scale", &g_scale.to_f64_vec()?, &exp_gs, 1e-12);
        Ok(())
    }

    #[test]
    fn uniform_parity_and_support_edges() -> FireResult<()> {
        let low = Tensor::from_f64(&[1.0, -3.0], &[2], Device::Cpu)?;
        let high = Tensor::from_f64(&[5.0, 1.0], &[2], Device::Cpu)?;
        let dist = Uniform::new(low, high)?;

        assert_close_f64("mean", &dist.mean()?.to_f64_vec()?, &[3.0, -1.0], 1e-14);
        assert_close_f64(
            "var",
            &dist.variance()?.to_f64_vec()?,
            &[16.0 / 12.0, 16.0 / 12.0],
            1e-14,
        );
        assert_close_f64(
            "entropy",
            &dist.entropy()?.to_f64_vec()?,
            &[4.0_f64.ln(), 4.0_f64.ln()],
            1e-14,
        );

        // Inside [low, high] including endpoints, -inf outside
        let x = Tensor::from_f64(&[1.0, 1.0, 3.0, -5.0, 6.0, -1.0], &[3, 2], Device::Cpu)?;
        let lp = dist.log_prob(&x)?.to_f64_vec()?;
        let neg_ln4 = -4.0_f64.ln();
        assert_close_f64(
            "uniform_lp",
            &lp,
            &[
                neg_ln4,
                neg_ln4,
                neg_ln4,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
                neg_ln4,
            ],
            1e-14,
        );

        let cdf_x = Tensor::from_f64(&[0.0, -1.0, 3.0, 2.0], &[2, 2], Device::Cpu)?;
        assert_close_f64(
            "uniform_cdf",
            &dist.cdf(&cdf_x)?.to_f64_vec()?,
            &[0.0, 0.5, 0.5, 1.0],
            1e-14,
        );
        let p = Tensor::from_f64(&[0.25, 0.75], &[2], Device::Cpu)?;
        assert_close_f64(
            "uniform_icdf",
            &dist.icdf(&p)?.to_f64_vec()?,
            &[2.0, 0.0],
            1e-14,
        );

        // Reparameterized rsample gradient wrt low & high
        let lo_g = Tensor::from_f64(&[1.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let hi_g = Tensor::from_f64(&[4.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let d_g = Uniform::new(lo_g.clone(), hi_g.clone())?;
        let mut rng = Generator::new(7);
        let s = d_g.rsample(&[3], &mut rng)?;
        s.sum_dims(&[], false)?.backward()?;
        let g_lo = lo_g
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?;
        let g_hi = hi_g
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?;
        // d/d(low) + d/d(high) = (1 - u) + u = 1 per sample -> sum = 3.0
        assert!(((g_lo[0] + g_hi[0]) - 3.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn exponential_laplace_gumbel_parity_and_grads() -> FireResult<()> {
        // Exponential
        let rate = Tensor::from_f64(&[2.0, 0.5], &[2], Device::Cpu)?;
        let exp_d = Exponential::new(rate)?;
        assert_close_f64("exp_mean", &exp_d.mean()?.to_f64_vec()?, &[0.5, 2.0], 1e-14);
        assert_close_f64(
            "exp_var",
            &exp_d.variance()?.to_f64_vec()?,
            &[0.25, 4.0],
            1e-14,
        );
        assert_close_f64(
            "exp_ent",
            &exp_d.entropy()?.to_f64_vec()?,
            &[1.0 - 2.0_f64.ln(), 1.0 - 0.5_f64.ln()],
            1e-14,
        );
        let ex = Tensor::from_f64(&[1.5, -0.2], &[2], Device::Cpu)?;
        assert_close_f64(
            "exp_lp",
            &exp_d.log_prob(&ex)?.to_f64_vec()?,
            &[2.0_f64.ln() - 3.0, f64::NEG_INFINITY],
            1e-14,
        );
        let ep = Tensor::from_f64(&[0.3, 0.8], &[2], Device::Cpu)?;
        assert_close_f64(
            "exp_rt",
            &exp_d.cdf(&exp_d.icdf(&ep)?)?.to_f64_vec()?,
            &[0.3, 0.8],
            1e-14,
        );

        let r_g = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let d_eg = Exponential::new(r_g.clone())?;
        let mut rng = Generator::new(11);
        let s_e = d_eg.rsample(&[5], &mut rng)?;
        let s_e_vals = s_e.to_f64_vec()?;
        s_e.sum_dims(&[], false)?.backward()?;
        let gr = r_g
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?;
        // d/d(rate) (e / rate) = -e / rate^2 = -sample / rate
        let exp_gr: f64 = s_e_vals.iter().map(|&v| -v / 2.0).sum();
        assert!((gr[0] - exp_gr).abs() < 1e-12);

        // Laplace
        let lap = Laplace::new(
            Tensor::from_f64(&[1.0, -1.0], &[2], Device::Cpu)?,
            Tensor::from_f64(&[0.5, 2.0], &[2], Device::Cpu)?,
        )?;
        assert_close_f64("lap_mean", &lap.mean()?.to_f64_vec()?, &[1.0, -1.0], 1e-14);
        assert_close_f64(
            "lap_var",
            &lap.variance()?.to_f64_vec()?,
            &[0.5, 8.0],
            1e-14,
        );
        assert_close_f64(
            "lap_ent",
            &lap.entropy()?.to_f64_vec()?,
            &[1.0 + 1.0_f64.ln(), 1.0 + 4.0_f64.ln()],
            1e-14,
        );
        let lx = Tensor::from_f64(&[2.0, 1.0], &[2], Device::Cpu)?;
        assert_close_f64(
            "lap_lp",
            &lap.log_prob(&lx)?.to_f64_vec()?,
            &[-1.0_f64.ln() - 2.0, -4.0_f64.ln() - 1.0],
            1e-14,
        );
        let lp_q = Tensor::from_f64(&[0.2, 0.85], &[2], Device::Cpu)?;
        assert_close_f64(
            "lap_rt",
            &lap.cdf(&lap.icdf(&lp_q)?)?.to_f64_vec()?,
            &[0.2, 0.85],
            1e-14,
        );

        // Gumbel
        let gum = Gumbel::new(
            Tensor::from_f64(&[0.5, -2.0], &[2], Device::Cpu)?,
            Tensor::from_f64(&[1.5, 0.7], &[2], Device::Cpu)?,
        )?;
        assert_close_f64(
            "gum_mean",
            &gum.mean()?.to_f64_vec()?,
            &[0.5 + 1.5 * EULER_GAMMA, -2.0 + 0.7 * EULER_GAMMA],
            1e-14,
        );
        assert_close_f64(
            "gum_var",
            &gum.variance()?.to_f64_vec()?,
            &[(PI * PI / 6.0) * 2.25, (PI * PI / 6.0) * 0.49],
            1e-14,
        );
        assert_close_f64(
            "gum_ent",
            &gum.entropy()?.to_f64_vec()?,
            &[
                1.0 + 1.5_f64.ln() + EULER_GAMMA,
                1.0 + 0.7_f64.ln() + EULER_GAMMA,
            ],
            1e-14,
        );
        let gx = Tensor::from_f64(&[1.2, -1.0], &[2], Device::Cpu)?;
        let y0: f64 = (0.5 - 1.2) / 1.5;
        let y1: f64 = (-2.0 - (-1.0)) / 0.7;
        assert_close_f64(
            "gum_lp",
            &gum.log_prob(&gx)?.to_f64_vec()?,
            &[y0 - y0.exp() - 1.5_f64.ln(), y1 - y1.exp() - 0.7_f64.ln()],
            1e-14,
        );
        assert_close_f64(
            "gum_rt",
            &gum.cdf(&gum.icdf(&lp_q)?)?.to_f64_vec()?,
            &[0.2, 0.85],
            1e-14,
        );
        Ok(())
    }

    #[test]
    fn gamma_and_beta_parity_gradcheck_and_sampling() -> FireResult<()> {
        // Gamma numerical parity & gradcheck
        let a = Tensor::from_f64(&[0.5, 2.5], &[2], Device::Cpu)?.with_requires_grad(true);
        let b = Tensor::from_f64(&[1.5, 0.8], &[2], Device::Cpu)?.with_requires_grad(true);
        let x = Tensor::from_f64(&[0.7, 3.2], &[2], Device::Cpu)?;
        let gam = Gamma::new(a.clone(), b.clone())?;
        assert!(gam.has_rsample());
        let a_rs = Tensor::from_f64(&[0.5, 2.5], &[2], Device::Cpu)?.with_requires_grad(true);
        let b_rs = Tensor::from_f64(&[1.5, 0.8], &[2], Device::Cpu)?.with_requires_grad(true);
        let gam_rs = Gamma::new(a_rs.clone(), b_rs.clone())?;
        let rs = gam_rs.rsample(&[4], &mut Generator::new(1))?;
        assert_eq!(rs.dims(), &[4, 2]);
        assert!(rs.requires_grad());
        rs.sum_dims(&[], false)?.backward()?;
        let ga_rs = a_rs
            .grad()
            .ok_or_else(|| FireError::BackendError("missing gamma rsample grad_a".into()))?
            .to_f64_vec()?;
        let gb_rs = b_rs
            .grad()
            .ok_or_else(|| FireError::BackendError("missing gamma rsample grad_b".into()))?
            .to_f64_vec()?;
        assert!(ga_rs.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(gb_rs.iter().all(|v| v.is_finite() && *v < 0.0));

        let exp_lp = [
            0.5 * 1.5_f64.ln() - lgamma_f64(0.5) - 0.5 * 0.7_f64.ln() - 1.5 * 0.7,
            2.5 * 0.8_f64.ln() - lgamma_f64(2.5) + 1.5 * 3.2_f64.ln() - 0.8 * 3.2,
        ];
        assert_close_f64("gamma_lp", &gam.log_prob(&x)?.to_f64_vec()?, &exp_lp, 1e-13);

        let exp_ent = [
            0.5 - 1.5_f64.ln() + lgamma_f64(0.5) + 0.5 * digamma_f64(0.5),
            2.5 - 0.8_f64.ln() + lgamma_f64(2.5) - 1.5 * digamma_f64(2.5),
        ];
        assert_close_f64("gamma_ent", &gam.entropy()?.to_f64_vec()?, &exp_ent, 1e-13);

        // Negative x -> -inf
        let neg_x = Tensor::from_f64(&[-0.1, 1.0], &[2], Device::Cpu)?;
        assert_eq!(gam.log_prob(&neg_x)?.to_f64_vec()?[0], f64::NEG_INFINITY);

        let cfg = GradcheckConfig::default();
        gradcheck(
            |ins| Gamma::new(ins[0].clone(), ins[1].clone())?.log_prob(&x),
            &[&a, &b],
            cfg,
        )?;
        gradcheck(
            |ins| Gamma::new(ins[0].clone(), ins[1].clone())?.entropy(),
            &[&a, &b],
            cfg,
        )?;

        // Marsaglia-Tsang sampling moments for both alpha < 1 and alpha >= 1
        let mut rng = Generator::new(1234);
        let samples = gam.sample(&[10_000], &mut rng)?.to_f64_vec()?;
        let (mut s0, mut s1) = (0.0, 0.0);
        for row in 0..10_000 {
            s0 += samples[row * 2];
            s1 += samples[row * 2 + 1];
        }
        assert!((s0 / 10_000.0 - 0.5 / 1.5).abs() < 0.03);
        assert!((s1 / 10_000.0 - 2.5 / 0.8).abs() < 0.08);

        // Beta numerical parity & gradcheck
        let c1 = Tensor::from_f64(&[0.6, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let c0 = Tensor::from_f64(&[1.8, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let bx = Tensor::from_f64(&[0.25, 0.7], &[2], Device::Cpu)?;
        let beta = Beta::new(c1.clone(), c0.clone())?;
        assert_close_f64(
            "beta_mean",
            &beta.mean()?.to_f64_vec()?,
            &[0.6 / 2.4, 3.0 / 5.0],
            1e-14,
        );
        assert_close_f64(
            "beta_var",
            &beta.variance()?.to_f64_vec()?,
            &[(0.6 * 1.8) / (2.4 * 2.4 * 3.4), (3.0 * 2.0) / (25.0 * 6.0)],
            1e-14,
        );
        let exp_blp = [
            -0.4 * 0.25_f64.ln() + 0.8 * 0.75_f64.ln() - betaln_f64(0.6, 1.8),
            2.0 * 0.7_f64.ln() + 1.0 * 0.3_f64.ln() - betaln_f64(3.0, 2.0),
        ];
        assert_close_f64(
            "beta_lp",
            &beta.log_prob(&bx)?.to_f64_vec()?,
            &exp_blp,
            1e-13,
        );

        let exp_bent = [
            betaln_f64(0.6, 1.8) + 0.4 * digamma_f64(0.6) - 0.8 * digamma_f64(1.8)
                + 0.4 * digamma_f64(2.4),
            betaln_f64(3.0, 2.0) - 2.0 * digamma_f64(3.0) - 1.0 * digamma_f64(2.0)
                + 3.0 * digamma_f64(5.0),
        ];
        assert_close_f64("beta_ent", &beta.entropy()?.to_f64_vec()?, &exp_bent, 1e-13);

        gradcheck(
            |ins| Beta::new(ins[0].clone(), ins[1].clone())?.log_prob(&bx),
            &[&c1, &c0],
            cfg,
        )?;
        gradcheck(
            |ins| Beta::new(ins[0].clone(), ins[1].clone())?.entropy(),
            &[&c1, &c0],
            cfg,
        )?;

        let b_samples = beta.sample(&[5_000], &mut rng)?.to_f64_vec()?;
        assert!(b_samples.iter().all(|&v| (0.0..=1.0).contains(&v)));
        let b_m0: f64 = (0..5_000).map(|i| b_samples[i * 2]).sum::<f64>() / 5_000.0;
        let b_m1: f64 = (0..5_000).map(|i| b_samples[i * 2 + 1]).sum::<f64>() / 5_000.0;
        assert!((b_m0 - 0.25).abs() < 0.025);
        assert!((b_m1 - 0.60).abs() < 0.025);
        Ok(())
    }

    #[test]
    fn continuous_invalid_domain_rejections() -> FireResult<()> {
        let zero = Tensor::from_f32(&[0.0], &[1], Device::Cpu)?;
        let neg = Tensor::from_f32(&[-1.0], &[1], Device::Cpu)?;
        let pos = Tensor::from_f32(&[1.0], &[1], Device::Cpu)?;
        let nan = Tensor::from_f32(&[f32::NAN], &[1], Device::Cpu)?;

        assert!(matches!(
            Normal::new(zero.clone(), zero.clone()),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Normal::new(zero.clone(), neg.clone()),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Normal::new(nan.clone(), pos.clone()),
            Err(FireError::InvalidArgument(_))
        ));

        assert!(matches!(
            Uniform::new(pos.clone(), pos.clone()),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Uniform::new(pos.clone(), zero.clone()),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Uniform::new(nan.clone(), pos.clone()),
            Err(FireError::InvalidArgument(_))
        ));

        assert!(matches!(
            Exponential::new(zero.clone()),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Exponential::new(neg.clone()),
            Err(FireError::InvalidArgument(_))
        ));

        assert!(matches!(
            Laplace::new(zero.clone(), zero.clone()),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Gumbel::new(zero.clone(), neg.clone()),
            Err(FireError::InvalidArgument(_))
        ));

        assert!(matches!(
            Gamma::new(zero.clone(), pos.clone()),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Gamma::new(pos.clone(), neg.clone()),
            Err(FireError::InvalidArgument(_))
        ));

        assert!(matches!(
            Beta::new(neg.clone(), pos.clone()),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Beta::new(pos.clone(), zero),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn continuous_broadcasting_and_f32_parity() -> FireResult<()> {
        // Broadcast [2, 1] with [1, 3] -> batch_shape [2, 3]
        let loc = Tensor::from_f32(&[0.0, 2.0], &[2, 1], Device::Cpu)?;
        let scale = Tensor::from_f32(&[0.5, 1.0, 2.0], &[1, 3], Device::Cpu)?;
        let n = Normal::new(loc, scale)?;
        assert_eq!(n.batch_shape(), &[2, 3]);
        assert_eq!(n.mean()?.dims(), &[2, 3]);
        assert_eq!(n.entropy()?.dims(), &[2, 3]);

        // F32 parity for Laplace, Gumbel, Gamma, Beta
        let lap32 = Laplace::new(
            Tensor::from_f32(&[1.0], &[1], Device::Cpu)?,
            Tensor::from_f32(&[2.0], &[1], Device::Cpu)?,
        )?;
        assert_close_f64(
            "lap32_lp",
            &lap32
                .log_prob(&Tensor::from_f32(&[3.0], &[1], Device::Cpu)?)?
                .to_f64_vec()?,
            &[-4.0_f64.ln() - 1.0],
            1e-5,
        );

        let gum32 = Gumbel::new(
            Tensor::from_f32(&[0.5], &[1], Device::Cpu)?,
            Tensor::from_f32(&[1.5], &[1], Device::Cpu)?,
        )?;
        assert_close_f64(
            "gum32_ent",
            &gum32.entropy()?.to_f64_vec()?,
            &[1.0 + 1.5_f64.ln() + EULER_GAMMA],
            1e-5,
        );

        let gam32 = Gamma::new(
            Tensor::from_f32(&[2.0], &[1], Device::Cpu)?,
            Tensor::from_f32(&[0.5], &[1], Device::Cpu)?,
        )?;
        assert_close_f64(
            "gam32_lp",
            &gam32
                .log_prob(&Tensor::from_f32(&[3.0], &[1], Device::Cpu)?)?
                .to_f64_vec()?,
            &[2.0 * 0.5_f64.ln() - lgamma_f64(2.0) + 3.0_f64.ln() - 1.5],
            1e-5,
        );

        let beta32 = Beta::new(
            Tensor::from_f32(&[2.0], &[1], Device::Cpu)?,
            Tensor::from_f32(&[3.0], &[1], Device::Cpu)?,
        )?;
        assert_close_f64(
            "beta32_lp",
            &beta32
                .log_prob(&Tensor::from_f32(&[0.4], &[1], Device::Cpu)?)?
                .to_f64_vec()?,
            &[0.4_f64.ln() + 2.0 * 0.6_f64.ln() - betaln_f64(2.0, 3.0)],
            1e-5,
        );

        // Meta dry-run check
        let meta_n = Normal::new(
            Tensor::zeros(&[2, 3], fire_types::DType::F32, Device::Meta)?,
            Tensor::zeros(&[2, 3], fire_types::DType::F32, Device::Meta)?,
        )?;
        assert_eq!(
            meta_n.rsample(&[4], &mut Generator::new(1))?.dims(),
            &[4, 2, 3]
        );
        Ok(())
    }
}
