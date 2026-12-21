//! Core [`Distribution`] trait and location-scale / exponential continuous distributions
//! (`Normal`, `Uniform`, `Exponential`, `Laplace`, `Gumbel`).

use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

use fire_tensor::{no_grad, Tensor};
use fire_types::{Device, FireError, FireResult, Generator};

use crate::special::{
    broadcast_float_pair, extended_shape, ndtri_tensor, rand_tensor, randn_tensor, scalar_like,
    validate_float_tensor, validate_no_nan, validate_positive_finite, validate_same_float_pair,
    EULER_GAMMA,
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
