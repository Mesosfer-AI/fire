//! Extended scalar and straight-through discrete tail distributions (`Kumaraswamy`,
//! `InverseGamma`, `FisherSnedecor`, `GeneralizedPareto`, `ContinuousBernoulli`,
//! `OneHotCategoricalStraightThrough`).

use std::f64::consts::LN_2;

use fire_tensor::{no_grad, Tensor};
use fire_types::{finfo, Device, FireError, FireResult, Generator, Shape};

use crate::continuous::{standard_gamma_rsample, Distribution};
use crate::discrete_mv::bce_with_logits;
use crate::extended::OneHotCategorical;
use crate::special::{
    betaln_tensor, broadcast_float_pair, digamma_tensor, extended_shape, lgamma_tensor,
    rand_tensor, scalar_like, validate_float_tensor, validate_no_nan, validate_positive_finite,
    validate_same_float_pair, xlogy_tensor, EULER_GAMMA,
};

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
