//! `Gamma` and `Beta` distributions with implicit reparameterization gradients.

use fire_tensor::autograd::reduce_grad_to_shape;
use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::{no_grad, Tensor};
use fire_types::{finfo, Device, FireResult, Generator};

use super::loc_scale_exp::Distribution;
use crate::special::{
    betaln_tensor, broadcast_float_pair, digamma_f64, digamma_tensor, extended_shape,
    f64_vec_to_tensor, lgamma_tensor, sample_standard_gamma_f64, scalar_like,
    validate_positive_finite, validate_same_float_pair, xlogy_tensor,
};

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
