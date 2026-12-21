//! Discrete count extended distributions (`Poisson`, `Geometric`, `Binomial`,
//! `NegativeBinomial`, `Multinomial`) and shared sampling/validation helpers.

use fire_tensor::{no_grad, Tensor};
use fire_types::{finfo, DType, Device, FireError, FireResult, Generator};

use crate::continuous::Distribution;
use crate::discrete_mv::{bce_with_logits, Categorical};
use crate::special::{
    extended_shape, f64_vec_to_tensor, lgamma_f64, lgamma_tensor, sample_standard_gamma_f64,
    scalar_like, softplus_tensor, uniform_01_f64, uniform_open_01_f64, validate_float_tensor,
    validate_no_nan, validate_positive_finite, xlogy_tensor,
};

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
pub(super) fn validate_unit_probs(op: &str, t: &Tensor, open_right: bool) -> FireResult<()> {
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
pub(super) fn coerce_value_to_float(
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

/// Converts binary probabilities to clamped logits matching PyTorch `probs_to_logits(..., is_binary=True)`.
pub(super) fn binary_probs_to_logits(probs: &Tensor) -> FireResult<Tensor> {
    let eps = finfo(probs.dtype())?.eps;
    let clamped = probs.clamp(Some(eps), Some(1.0 - eps))?;
    clamped.log()?.sub(&clamped.neg()?.log1p()?)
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
pub(super) fn sample_beta_f64(a: f64, b: f64, rng: &mut Generator) -> f64 {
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
