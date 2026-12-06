//! Analytical Kullback-Leibler divergence registry matching `torch.distributions.kl`.

use fire_tensor::Tensor;
use fire_types::{FireError, FireResult, Generator};

use crate::continuous::{Beta, Distribution, Exponential, Gamma, Gumbel, Laplace, Normal, Uniform};
use crate::discrete_mv::{
    solve_lower_triangular, Bernoulli, Categorical, Dirichlet, MultivariateNormal,
};
use crate::special::{
    digamma_tensor, lgamma_tensor, scalar_like, softplus_tensor, validate_same_float_pair,
    EULER_GAMMA,
};

/// Unified distribution wrapper enabling runtime dispatch in [`kl_divergence`].
#[derive(Debug, Clone)]
pub enum AnyDistribution {
    Normal(Normal),
    Uniform(Uniform),
    Exponential(Exponential),
    Laplace(Laplace),
    Gumbel(Gumbel),
    Gamma(Gamma),
    Beta(Beta),
    Categorical(Categorical),
    Bernoulli(Bernoulli),
    Dirichlet(Dirichlet),
    MultivariateNormal(MultivariateNormal),
}

impl AnyDistribution {
    /// Human-readable variant name for diagnostics.
    #[inline]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Normal(_) => "Normal",
            Self::Uniform(_) => "Uniform",
            Self::Exponential(_) => "Exponential",
            Self::Laplace(_) => "Laplace",
            Self::Gumbel(_) => "Gumbel",
            Self::Gamma(_) => "Gamma",
            Self::Beta(_) => "Beta",
            Self::Categorical(_) => "Categorical",
            Self::Bernoulli(_) => "Bernoulli",
            Self::Dirichlet(_) => "Dirichlet",
            Self::MultivariateNormal(_) => "MultivariateNormal",
        }
    }
}

impl From<Normal> for AnyDistribution {
    fn from(d: Normal) -> Self {
        Self::Normal(d)
    }
}
impl From<Uniform> for AnyDistribution {
    fn from(d: Uniform) -> Self {
        Self::Uniform(d)
    }
}
impl From<Exponential> for AnyDistribution {
    fn from(d: Exponential) -> Self {
        Self::Exponential(d)
    }
}
impl From<Laplace> for AnyDistribution {
    fn from(d: Laplace) -> Self {
        Self::Laplace(d)
    }
}
impl From<Gumbel> for AnyDistribution {
    fn from(d: Gumbel) -> Self {
        Self::Gumbel(d)
    }
}
impl From<Gamma> for AnyDistribution {
    fn from(d: Gamma) -> Self {
        Self::Gamma(d)
    }
}
impl From<Beta> for AnyDistribution {
    fn from(d: Beta) -> Self {
        Self::Beta(d)
    }
}
impl From<Categorical> for AnyDistribution {
    fn from(d: Categorical) -> Self {
        Self::Categorical(d)
    }
}
impl From<Bernoulli> for AnyDistribution {
    fn from(d: Bernoulli) -> Self {
        Self::Bernoulli(d)
    }
}
impl From<Dirichlet> for AnyDistribution {
    fn from(d: Dirichlet) -> Self {
        Self::Dirichlet(d)
    }
}
impl From<MultivariateNormal> for AnyDistribution {
    fn from(d: MultivariateNormal) -> Self {
        Self::MultivariateNormal(d)
    }
}

impl Distribution for AnyDistribution {
    fn batch_shape(&self) -> &[usize] {
        match self {
            Self::Normal(d) => d.batch_shape(),
            Self::Uniform(d) => d.batch_shape(),
            Self::Exponential(d) => d.batch_shape(),
            Self::Laplace(d) => d.batch_shape(),
            Self::Gumbel(d) => d.batch_shape(),
            Self::Gamma(d) => d.batch_shape(),
            Self::Beta(d) => d.batch_shape(),
            Self::Categorical(d) => d.batch_shape(),
            Self::Bernoulli(d) => d.batch_shape(),
            Self::Dirichlet(d) => d.batch_shape(),
            Self::MultivariateNormal(d) => d.batch_shape(),
        }
    }

    fn event_shape(&self) -> &[usize] {
        match self {
            Self::Normal(d) => d.event_shape(),
            Self::Uniform(d) => d.event_shape(),
            Self::Exponential(d) => d.event_shape(),
            Self::Laplace(d) => d.event_shape(),
            Self::Gumbel(d) => d.event_shape(),
            Self::Gamma(d) => d.event_shape(),
            Self::Beta(d) => d.event_shape(),
            Self::Categorical(d) => d.event_shape(),
            Self::Bernoulli(d) => d.event_shape(),
            Self::Dirichlet(d) => d.event_shape(),
            Self::MultivariateNormal(d) => d.event_shape(),
        }
    }

    fn mean(&self) -> FireResult<Tensor> {
        match self {
            Self::Normal(d) => d.mean(),
            Self::Uniform(d) => d.mean(),
            Self::Exponential(d) => d.mean(),
            Self::Laplace(d) => d.mean(),
            Self::Gumbel(d) => d.mean(),
            Self::Gamma(d) => d.mean(),
            Self::Beta(d) => d.mean(),
            Self::Categorical(d) => d.mean(),
            Self::Bernoulli(d) => d.mean(),
            Self::Dirichlet(d) => d.mean(),
            Self::MultivariateNormal(d) => d.mean(),
        }
    }

    fn variance(&self) -> FireResult<Tensor> {
        match self {
            Self::Normal(d) => d.variance(),
            Self::Uniform(d) => d.variance(),
            Self::Exponential(d) => d.variance(),
            Self::Laplace(d) => d.variance(),
            Self::Gumbel(d) => d.variance(),
            Self::Gamma(d) => d.variance(),
            Self::Beta(d) => d.variance(),
            Self::Categorical(d) => d.variance(),
            Self::Bernoulli(d) => d.variance(),
            Self::Dirichlet(d) => d.variance(),
            Self::MultivariateNormal(d) => d.variance(),
        }
    }

    fn entropy(&self) -> FireResult<Tensor> {
        match self {
            Self::Normal(d) => d.entropy(),
            Self::Uniform(d) => d.entropy(),
            Self::Exponential(d) => d.entropy(),
            Self::Laplace(d) => d.entropy(),
            Self::Gumbel(d) => d.entropy(),
            Self::Gamma(d) => d.entropy(),
            Self::Beta(d) => d.entropy(),
            Self::Categorical(d) => d.entropy(),
            Self::Bernoulli(d) => d.entropy(),
            Self::Dirichlet(d) => d.entropy(),
            Self::MultivariateNormal(d) => d.entropy(),
        }
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        match self {
            Self::Normal(d) => d.log_prob(value),
            Self::Uniform(d) => d.log_prob(value),
            Self::Exponential(d) => d.log_prob(value),
            Self::Laplace(d) => d.log_prob(value),
            Self::Gumbel(d) => d.log_prob(value),
            Self::Gamma(d) => d.log_prob(value),
            Self::Beta(d) => d.log_prob(value),
            Self::Categorical(d) => d.log_prob(value),
            Self::Bernoulli(d) => d.log_prob(value),
            Self::Dirichlet(d) => d.log_prob(value),
            Self::MultivariateNormal(d) => d.log_prob(value),
        }
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        match self {
            Self::Normal(d) => d.sample(sample_shape, rng),
            Self::Uniform(d) => d.sample(sample_shape, rng),
            Self::Exponential(d) => d.sample(sample_shape, rng),
            Self::Laplace(d) => d.sample(sample_shape, rng),
            Self::Gumbel(d) => d.sample(sample_shape, rng),
            Self::Gamma(d) => d.sample(sample_shape, rng),
            Self::Beta(d) => d.sample(sample_shape, rng),
            Self::Categorical(d) => d.sample(sample_shape, rng),
            Self::Bernoulli(d) => d.sample(sample_shape, rng),
            Self::Dirichlet(d) => d.sample(sample_shape, rng),
            Self::MultivariateNormal(d) => d.sample(sample_shape, rng),
        }
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        match self {
            Self::Normal(d) => d.rsample(sample_shape, rng),
            Self::Uniform(d) => d.rsample(sample_shape, rng),
            Self::Exponential(d) => d.rsample(sample_shape, rng),
            Self::Laplace(d) => d.rsample(sample_shape, rng),
            Self::Gumbel(d) => d.rsample(sample_shape, rng),
            Self::Gamma(d) => d.rsample(sample_shape, rng),
            Self::Beta(d) => d.rsample(sample_shape, rng),
            Self::Categorical(d) => d.rsample(sample_shape, rng),
            Self::Bernoulli(d) => d.rsample(sample_shape, rng),
            Self::Dirichlet(d) => d.rsample(sample_shape, rng),
            Self::MultivariateNormal(d) => d.rsample(sample_shape, rng),
        }
    }

    fn has_rsample(&self) -> bool {
        match self {
            Self::Normal(d) => d.has_rsample(),
            Self::Uniform(d) => d.has_rsample(),
            Self::Exponential(d) => d.has_rsample(),
            Self::Laplace(d) => d.has_rsample(),
            Self::Gumbel(d) => d.has_rsample(),
            Self::Gamma(d) => d.has_rsample(),
            Self::Beta(d) => d.has_rsample(),
            Self::Categorical(d) => d.has_rsample(),
            Self::Bernoulli(d) => d.has_rsample(),
            Self::Dirichlet(d) => d.has_rsample(),
            Self::MultivariateNormal(d) => d.has_rsample(),
        }
    }
}

// ---------------------------------------------------------------------------
// Analytical KL Divergence Implementations (PyTorch `torch/distributions/kl.py`)
// ---------------------------------------------------------------------------

/// Analytical $\mathrm{KL}(p \| q)$ between two [`Normal`] distributions.
pub fn kl_normal_normal(p: &Normal, q: &Normal) -> FireResult<Tensor> {
    validate_same_float_pair("kl_normal_normal", p.loc(), q.loc())?;
    let var_ratio = p.scale().div(q.scale())?.square()?;
    let t1 = p.loc().sub(q.loc())?.div(q.scale())?.square()?;
    let half = scalar_like(0.5, &var_ratio)?;
    let one = scalar_like(1.0, &var_ratio)?;
    half.mul(&var_ratio.add(&t1)?.sub(&one)?.sub(&var_ratio.log()?)?)
}

/// Analytical $\mathrm{KL}(p \| q)$ between two [`Categorical`] distributions.
pub fn kl_categorical_categorical(p: &Categorical, q: &Categorical) -> FireResult<Tensor> {
    validate_same_float_pair("kl_categorical_categorical", p.probs(), q.probs())?;
    if p.num_events() != q.num_events() {
        return Err(FireError::InvalidArgument(format!(
            "kl_categorical_categorical: num_events mismatch ({} vs {})",
            p.num_events(),
            q.num_events()
        )));
    }
    let p_zero = p.probs().eq_scalar(0.0)?;
    let q_zero = q.probs().eq_scalar(0.0)?;
    let inf_mask = q_zero.logical_and(&p_zero.logical_not()?)?;
    let safe_p_logits = p.logits().masked_fill(&p_zero, 0.0)?;
    let safe_q_logits = q.logits().masked_fill(&q_zero, 0.0)?;
    let finite_term = p.probs().mul(&safe_p_logits.sub(&safe_q_logits)?)?;
    let inf_t = scalar_like(f64::INFINITY, p.probs())?;
    let zero_t = scalar_like(0.0, p.probs())?;
    let terms = Tensor::where_cond(
        &p_zero,
        &zero_t,
        &Tensor::where_cond(&inf_mask, &inf_t, &finite_term)?,
    )?;
    terms.sum_dim(-1, false)
}

/// Analytical $\mathrm{KL}(p \| q)$ between two [`Bernoulli`] distributions.
pub fn kl_bernoulli_bernoulli(p: &Bernoulli, q: &Bernoulli) -> FireResult<Tensor> {
    validate_same_float_pair("kl_bernoulli_bernoulli", p.probs(), q.probs())?;
    let one = scalar_like(1.0, p.probs())?;
    let zero = scalar_like(0.0, p.probs())?;
    let inf_t = scalar_like(f64::INFINITY, p.probs())?;

    let p_zero = p.probs().eq_scalar(0.0)?;
    let q_zero = q.probs().eq_scalar(0.0)?;
    let sp_neg_q = softplus_tensor(&q.logits().neg()?)?.masked_fill(&q_zero, 0.0)?;
    let sp_neg_p = softplus_tensor(&p.logits().neg()?)?.masked_fill(&p_zero, 0.0)?;
    let raw_t1 = p.probs().mul(&sp_neg_q.sub(&sp_neg_p)?)?;
    let t1 = Tensor::where_cond(
        &p_zero,
        &zero,
        &Tensor::where_cond(&q_zero, &inf_t, &raw_t1)?,
    )?;

    let p_one = p.probs().eq_scalar(1.0)?;
    let q_one = q.probs().eq_scalar(1.0)?;
    let sp_pos_q = softplus_tensor(q.logits())?.masked_fill(&q_one, 0.0)?;
    let sp_pos_p = softplus_tensor(p.logits())?.masked_fill(&p_one, 0.0)?;
    let raw_t2 = one.sub(p.probs())?.mul(&sp_pos_q.sub(&sp_pos_p)?)?;
    let t2 = Tensor::where_cond(&p_one, &zero, &Tensor::where_cond(&q_one, &inf_t, &raw_t2)?)?;

    t1.add(&t2)
}

/// Analytical $\mathrm{KL}(p \| q)$ between two [`Uniform`] distributions
/// (returns $+\infty$ whenever $\operatorname{supp}(p) \not\subseteq \operatorname{supp}(q)$).
pub fn kl_uniform_uniform(p: &Uniform, q: &Uniform) -> FireResult<Tensor> {
    validate_same_float_pair("kl_uniform_uniform", p.low(), q.low())?;
    let p_span = p.high().sub(p.low())?;
    let q_span = q.high().sub(q.low())?;
    let result = q_span.div(&p_span)?.log()?;
    let out_of_support = q
        .low()
        .gt_tensor(p.low())?
        .logical_or(&q.high().lt_tensor(p.high())?)?;
    result.masked_fill(&out_of_support, f64::INFINITY)
}

/// Analytical $\mathrm{KL}(p \| q)$ between two [`Exponential`] distributions.
pub fn kl_exponential_exponential(p: &Exponential, q: &Exponential) -> FireResult<Tensor> {
    validate_same_float_pair("kl_exponential_exponential", p.rate(), q.rate())?;
    let rate_ratio = q.rate().div(p.rate())?;
    let one = scalar_like(1.0, &rate_ratio)?;
    rate_ratio.log()?.neg()?.add(&rate_ratio)?.sub(&one)
}

/// Analytical $\mathrm{KL}(p \| q)$ between two [`Laplace`] distributions.
pub fn kl_laplace_laplace(p: &Laplace, q: &Laplace) -> FireResult<Tensor> {
    validate_same_float_pair("kl_laplace_laplace", p.loc(), q.loc())?;
    let scale_ratio = p.scale().div(q.scale())?;
    let loc_abs_diff = p.loc().sub(q.loc())?.abs()?;
    let t1 = scale_ratio.log()?.neg()?;
    let t2 = loc_abs_diff.div(q.scale())?;
    let t3 = scale_ratio.mul(&loc_abs_diff.neg()?.div(p.scale())?.exp()?)?;
    let one = scalar_like(1.0, &t1)?;
    t1.add(&t2)?.add(&t3)?.sub(&one)
}

/// Analytical $\mathrm{KL}(p \| q)$ between two [`Gumbel`] distributions.
pub fn kl_gumbel_gumbel(p: &Gumbel, q: &Gumbel) -> FireResult<Tensor> {
    validate_same_float_pair("kl_gumbel_gumbel", p.loc(), q.loc())?;
    let ct1 = p.scale().div(q.scale())?;
    let ct2 = q.loc().div(q.scale())?;
    let ct3 = p.loc().div(q.scale())?;
    let one = scalar_like(1.0, &ct1)?;
    let gamma = scalar_like(EULER_GAMMA, &ct1)?;
    let one_plus_gamma = scalar_like(1.0 + EULER_GAMMA, &ct1)?;

    let t1 = ct1.log()?.neg()?.sub(&ct2)?.add(&ct3)?;
    let t2 = ct1.mul(&gamma)?;
    let t3 = ct2
        .add(&lgamma_tensor(&one.add(&ct1)?)?)?
        .sub(&ct3)?
        .exp()?;
    t1.add(&t2)?.add(&t3)?.sub(&one_plus_gamma)
}

/// Analytical $\mathrm{KL}(p \| q)$ between two [`Gamma`] distributions.
pub fn kl_gamma_gamma(p: &Gamma, q: &Gamma) -> FireResult<Tensor> {
    validate_same_float_pair("kl_gamma_gamma", p.concentration(), q.concentration())?;
    let t1 = q.concentration().mul(&p.rate().div(q.rate())?.log()?)?;
    let t2 = lgamma_tensor(q.concentration())?.sub(&lgamma_tensor(p.concentration())?)?;
    let t3 = p
        .concentration()
        .sub(q.concentration())?
        .mul(&digamma_tensor(p.concentration())?)?;
    let t4 = q
        .rate()
        .sub(p.rate())?
        .mul(&p.concentration().div(p.rate())?)?;
    t1.add(&t2)?.add(&t3)?.add(&t4)
}

/// Analytical $\mathrm{KL}(p \| q)$ between two [`Beta`] distributions.
pub fn kl_beta_beta(p: &Beta, q: &Beta) -> FireResult<Tensor> {
    validate_same_float_pair("kl_beta_beta", p.concentration1(), q.concentration1())?;
    let sum_p = p.concentration1().add(p.concentration0())?;
    let sum_q = q.concentration1().add(q.concentration0())?;
    let t1 = lgamma_tensor(q.concentration1())?
        .add(&lgamma_tensor(q.concentration0())?)?
        .add(&lgamma_tensor(&sum_p)?)?;
    let t2 = lgamma_tensor(p.concentration1())?
        .add(&lgamma_tensor(p.concentration0())?)?
        .add(&lgamma_tensor(&sum_q)?)?;
    let t3 = p
        .concentration1()
        .sub(q.concentration1())?
        .mul(&digamma_tensor(p.concentration1())?)?;
    let t4 = p
        .concentration0()
        .sub(q.concentration0())?
        .mul(&digamma_tensor(p.concentration0())?)?;
    let t5 = sum_q.sub(&sum_p)?.mul(&digamma_tensor(&sum_p)?)?;
    t1.sub(&t2)?.add(&t3)?.add(&t4)?.add(&t5)
}

/// Analytical $\mathrm{KL}(p \| q)$ between two [`Dirichlet`] distributions.
pub fn kl_dirichlet_dirichlet(p: &Dirichlet, q: &Dirichlet) -> FireResult<Tensor> {
    validate_same_float_pair(
        "kl_dirichlet_dirichlet",
        p.concentration(),
        q.concentration(),
    )?;
    if p.event_shape() != q.event_shape() {
        return Err(FireError::InvalidArgument(format!(
            "kl_dirichlet_dirichlet: event_shape mismatch ({:?} vs {:?})",
            p.event_shape(),
            q.event_shape()
        )));
    }
    let sum_p = p.concentration().sum_dim(-1, false)?;
    let sum_q = q.concentration().sum_dim(-1, false)?;
    let t1 = lgamma_tensor(&sum_p)?.sub(&lgamma_tensor(&sum_q)?)?;
    let t2 = lgamma_tensor(p.concentration())?
        .sub(&lgamma_tensor(q.concentration())?)?
        .sum_dim(-1, false)?;
    let t3 = p.concentration().sub(q.concentration())?;
    let t4 = digamma_tensor(p.concentration())?.sub(&digamma_tensor(&sum_p)?.unsqueeze(-1)?)?;
    t1.sub(&t2)?.add(&t3.mul(&t4)?.sum_dim(-1, false)?)
}

/// Analytical $\mathrm{KL}(p \| q)$ between two [`MultivariateNormal`] distributions.
pub fn kl_multivariate_normal_multivariate_normal(
    p: &MultivariateNormal,
    q: &MultivariateNormal,
) -> FireResult<Tensor> {
    validate_same_float_pair("kl_multivariate_normal", p.loc(), q.loc())?;
    if p.event_shape() != q.event_shape() {
        return Err(FireError::InvalidArgument(format!(
            "kl_multivariate_normal: event_shape mismatch ({:?} vs {:?})",
            p.event_shape(),
            q.event_shape()
        )));
    }
    let n = p.event_shape()[0] as f64;
    let q_half_logdet = q
        .scale_tril()
        .diagonal(0, -2, -1)?
        .log()?
        .sum_dim(-1, false)?;
    let p_half_logdet = p
        .scale_tril()
        .diagonal(0, -2, -1)?
        .log()?
        .sum_dim(-1, false)?;
    let half_term1 = q_half_logdet.sub(&p_half_logdet)?;

    let solved_l = solve_lower_triangular(q.scale_tril(), p.scale_tril())?;
    let term2 = solved_l.square()?.sum_dims(&[-2, -1], false)?;

    let diff = q.loc().sub(p.loc())?.unsqueeze(-1)?;
    let solved_diff = solve_lower_triangular(q.scale_tril(), &diff)?.squeeze_dim(-1)?;
    let term3 = solved_diff.square()?.sum_dim(-1, false)?;

    let half = scalar_like(0.5, &term2)?;
    let n_t = scalar_like(n, &term2)?;
    half_term1.add(&half.mul(&term2.add(&term3)?.sub(&n_t)?)?)
}

/// Dispatches analytical $\mathrm{KL}(p \| q)$ for any supported pair of [`AnyDistribution`]s.
pub fn kl_divergence(p: &AnyDistribution, q: &AnyDistribution) -> FireResult<Tensor> {
    match (p, q) {
        (AnyDistribution::Normal(p), AnyDistribution::Normal(q)) => kl_normal_normal(p, q),
        (AnyDistribution::Uniform(p), AnyDistribution::Uniform(q)) => kl_uniform_uniform(p, q),
        (AnyDistribution::Exponential(p), AnyDistribution::Exponential(q)) => {
            kl_exponential_exponential(p, q)
        }
        (AnyDistribution::Laplace(p), AnyDistribution::Laplace(q)) => kl_laplace_laplace(p, q),
        (AnyDistribution::Gumbel(p), AnyDistribution::Gumbel(q)) => kl_gumbel_gumbel(p, q),
        (AnyDistribution::Gamma(p), AnyDistribution::Gamma(q)) => kl_gamma_gamma(p, q),
        (AnyDistribution::Beta(p), AnyDistribution::Beta(q)) => kl_beta_beta(p, q),
        (AnyDistribution::Categorical(p), AnyDistribution::Categorical(q)) => {
            kl_categorical_categorical(p, q)
        }
        (AnyDistribution::Bernoulli(p), AnyDistribution::Bernoulli(q)) => {
            kl_bernoulli_bernoulli(p, q)
        }
        (AnyDistribution::Dirichlet(p), AnyDistribution::Dirichlet(q)) => {
            kl_dirichlet_dirichlet(p, q)
        }
        (AnyDistribution::MultivariateNormal(p), AnyDistribution::MultivariateNormal(q)) => {
            kl_multivariate_normal_multivariate_normal(p, q)
        }
        _ => Err(FireError::InvalidArgument(format!(
            "No analytical KL divergence registered for ({}, {})",
            p.type_name(),
            q.type_name()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::special::{digamma_f64, lgamma_f64};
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
    fn kl_continuous_families_exact_parity() -> FireResult<()> {
        // 1. Normal || Normal
        let n_p = Normal::new(
            Tensor::from_f64(&[1.0, 0.0], &[2], Device::Cpu)?,
            Tensor::from_f64(&[2.0, 1.0], &[2], Device::Cpu)?,
        )?;
        let n_q = Normal::new(
            Tensor::from_f64(&[-1.0, 0.0], &[2], Device::Cpu)?,
            Tensor::from_f64(&[1.0, 1.0], &[2], Device::Cpu)?,
        )?;
        // p=(1,2), q=(-1,1): 0.5 * (4 + 4 - 1 - ln(4)) = 3.5 - ln(2)
        let kl_n = kl_divergence(&n_p.into(), &n_q.into())?.to_f64_vec()?;
        assert_close_f64("kl_normal", &kl_n, &[3.5 - 2.0_f64.ln(), 0.0], 1e-14);

        // 2. Uniform || Uniform (subset vs non-subset -> +inf)
        let u_p = Uniform::new(
            Tensor::from_f64(&[0.0, 0.0, 1.0], &[3], Device::Cpu)?,
            Tensor::from_f64(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?,
        )?;
        let u_q = Uniform::new(
            Tensor::from_f64(&[0.0, 0.0, 1.5], &[3], Device::Cpu)?,
            Tensor::from_f64(&[2.0, 1.0, 4.0], &[3], Device::Cpu)?,
        )?;
        let kl_u = kl_divergence(&u_p.into(), &u_q.into())?.to_f64_vec()?;
        assert_close_f64(
            "kl_uniform",
            &kl_u,
            &[2.0_f64.ln(), f64::INFINITY, f64::INFINITY],
            1e-14,
        );

        // 3. Exponential || Exponential
        let e_p = Exponential::new(Tensor::from_f64(&[2.0, 1.5], &[2], Device::Cpu)?)?;
        let e_q = Exponential::new(Tensor::from_f64(&[4.0, 1.5], &[2], Device::Cpu)?)?;
        let kl_e = kl_divergence(&e_p.clone().into(), &e_q.clone().into())?.to_f64_vec()?;
        assert_close_f64("kl_exp", &kl_e, &[-2.0_f64.ln() + 1.0, 0.0], 1e-14);

        // 4. Laplace || Laplace
        let l_p = Laplace::new(
            Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?,
            Tensor::from_f64(&[0.5, 1.5], &[2], Device::Cpu)?,
        )?;
        let l_q = Laplace::new(
            Tensor::from_f64(&[0.0, 2.0], &[2], Device::Cpu)?,
            Tensor::from_f64(&[1.0, 1.5], &[2], Device::Cpu)?,
        )?;
        // sr=0.5, diff=1.0: -ln(0.5) + 1.0 + 0.5*exp(-2.0) - 1 = ln(2) + 0.5*exp(-2)
        let kl_l = kl_divergence(&l_p.into(), &l_q.into())?.to_f64_vec()?;
        assert_close_f64(
            "kl_laplace",
            &kl_l,
            &[2.0_f64.ln() + 0.5 * (-2.0_f64).exp(), 0.0],
            1e-14,
        );

        // 5. Gamma || Gamma (also matches Exponential when alpha = 1!)
        let g_p = Gamma::new(
            Tensor::from_f64(&[1.0, 2.5], &[2], Device::Cpu)?,
            Tensor::from_f64(&[2.0, 1.2], &[2], Device::Cpu)?,
        )?;
        let g_q = Gamma::new(
            Tensor::from_f64(&[1.0, 1.5], &[2], Device::Cpu)?,
            Tensor::from_f64(&[4.0, 0.8], &[2], Device::Cpu)?,
        )?;
        let exp_g1 = 1.5 * (1.2 / 0.8_f64).ln()
            + (lgamma_f64(1.5) - lgamma_f64(2.5))
            + (2.5 - 1.5) * digamma_f64(2.5)
            + (0.8 - 1.2) * (2.5 / 1.2);
        let kl_g = kl_divergence(&g_p.into(), &g_q.into())?.to_f64_vec()?;
        assert_close_f64("kl_gamma", &kl_g, &[kl_e[0], exp_g1], 1e-13);

        // 6. Beta || Beta
        let b_p = Beta::new(
            Tensor::from_f64(&[2.0], &[1], Device::Cpu)?,
            Tensor::from_f64(&[3.0], &[1], Device::Cpu)?,
        )?;
        let b_q = Beta::new(
            Tensor::from_f64(&[1.5], &[1], Device::Cpu)?,
            Tensor::from_f64(&[2.5], &[1], Device::Cpu)?,
        )?;
        let exp_b = (lgamma_f64(1.5) + lgamma_f64(2.5) + lgamma_f64(5.0))
            - (lgamma_f64(2.0) + lgamma_f64(3.0) + lgamma_f64(4.0))
            + 0.5 * digamma_f64(2.0)
            + 0.5 * digamma_f64(3.0)
            - 1.0 * digamma_f64(5.0);
        let kl_b = kl_divergence(&b_p.into(), &b_q.into())?.to_f64_vec()?;
        assert_close_f64("kl_beta", &kl_b, &[exp_b], 1e-13);

        // 7. Gumbel || Gumbel (identity = 0)
        let gum_p = Gumbel::new(
            Tensor::from_f64(&[0.5], &[1], Device::Cpu)?,
            Tensor::from_f64(&[1.2], &[1], Device::Cpu)?,
        )?;
        let kl_gum_self = kl_divergence(&gum_p.clone().into(), &gum_p.into())?.to_f64_vec()?;
        assert_close_f64("kl_gumbel_self", &kl_gum_self, &[0.0], 1e-14);
        Ok(())
    }

    #[test]
    fn kl_discrete_and_multivariate_exact_parity() -> FireResult<()> {
        // 1. Categorical || Categorical including 0-prob edges
        let c_p = Categorical::from_probs(Tensor::from_f64(
            &[0.5, 0.5, 0.0, 1.0, 0.0, 0.0, 0.5, 0.5, 0.0],
            &[3, 3],
            Device::Cpu,
        )?)?;
        let c_q = Categorical::from_probs(Tensor::from_f64(
            &[0.25, 0.75, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            &[3, 3],
            Device::Cpu,
        )?)?;
        let exp_c0 = 0.5 * (0.5 / 0.25_f64).ln() + 0.5 * (0.5 / 0.75_f64).ln();
        let kl_c = kl_divergence(&c_p.into(), &c_q.into())?.to_f64_vec()?;
        assert_close_f64("kl_cat", &kl_c, &[exp_c0, 0.0, f64::INFINITY], 1e-14);

        // 2. Bernoulli || Bernoulli including 0/1 edges
        let br_p =
            Bernoulli::from_probs(Tensor::from_f64(&[0.25, 0.0, 1.0, 0.5], &[4], Device::Cpu)?)?;
        let br_q =
            Bernoulli::from_probs(Tensor::from_f64(&[0.75, 0.0, 0.0, 1.0], &[4], Device::Cpu)?)?;
        let exp_br0 = 0.25 * (0.25 / 0.75_f64).ln() + 0.75 * (0.75 / 0.25_f64).ln();
        let kl_br = kl_divergence(&br_p.into(), &br_q.into())?.to_f64_vec()?;
        assert_close_f64(
            "kl_bern",
            &kl_br,
            &[exp_br0, 0.0, f64::INFINITY, f64::INFINITY],
            1e-13,
        );

        // 3. Dirichlet || Dirichlet matches Beta || Beta for K = 2
        let d_p = Dirichlet::new(Tensor::from_f64(&[2.0, 3.0], &[2], Device::Cpu)?)?;
        let d_q = Dirichlet::new(Tensor::from_f64(&[1.5, 2.5], &[2], Device::Cpu)?)?;
        let b_p = Beta::new(
            Tensor::from_f64(&[2.0], &[], Device::Cpu)?,
            Tensor::from_f64(&[3.0], &[], Device::Cpu)?,
        )?;
        let b_q = Beta::new(
            Tensor::from_f64(&[1.5], &[], Device::Cpu)?,
            Tensor::from_f64(&[2.5], &[], Device::Cpu)?,
        )?;
        assert_close_f64(
            "kl_dir_vs_beta",
            &kl_divergence(&d_p.into(), &d_q.into())?.to_f64_vec()?,
            &kl_divergence(&b_p.into(), &b_q.into())?.to_f64_vec()?,
            1e-13,
        );

        // 4. MultivariateNormal || MultivariateNormal
        // Diagonal 2D case must equal sum of two 1D Normal KLs
        let m_p = MultivariateNormal::from_covariance_matrix(
            Tensor::from_f64(&[1.0, -0.5], &[2], Device::Cpu)?,
            Tensor::from_f64(&[4.0, 0.0, 0.0, 0.25], &[2, 2], Device::Cpu)?,
        )?;
        let m_q = MultivariateNormal::from_covariance_matrix(
            Tensor::from_f64(&[-1.0, 0.5], &[2], Device::Cpu)?,
            Tensor::from_f64(&[1.0, 0.0, 0.0, 4.0], &[2, 2], Device::Cpu)?,
        )?;
        let kl_mvn_diag = kl_divergence(&m_p.clone().into(), &m_q.clone().into())?.to_f64_vec()?;
        let n1_p = Normal::new(
            Tensor::from_f64(&[1.0, -0.5], &[2], Device::Cpu)?,
            Tensor::from_f64(&[2.0, 0.5], &[2], Device::Cpu)?,
        )?;
        let n1_q = Normal::new(
            Tensor::from_f64(&[-1.0, 0.5], &[2], Device::Cpu)?,
            Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?,
        )?;
        let kl_sum_1d = kl_normal_normal(&n1_p, &n1_q)?
            .sum_dims(&[], false)?
            .to_f64_vec()?;
        assert_close_f64("kl_mvn_diag", &kl_mvn_diag, &kl_sum_1d, 1e-13);

        // Self KL == 0
        let kl_mvn_self = kl_divergence(&m_p.clone().into(), &m_p.into())?.to_f64_vec()?;
        assert_close_f64("kl_mvn_self", &kl_mvn_self, &[0.0], 1e-14);

        // Unregistered cross-family pair rejected with InvalidArgument
        let err = kl_divergence(
            &AnyDistribution::from(n1_p),
            &AnyDistribution::from(Exponential::new(Tensor::from_f64(
                &[1.0],
                &[1],
                Device::Cpu,
            )?)?),
        );
        assert!(matches!(err, Err(FireError::InvalidArgument(_))));
        Ok(())
    }

    #[test]
    fn kl_divergences_differentiable_gradcheck() -> FireResult<()> {
        let cfg = GradcheckConfig::default();

        let p_loc = Tensor::from_f64(&[0.5, -1.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let p_scale = Tensor::from_f64(&[1.2, 0.7], &[2], Device::Cpu)?.with_requires_grad(true);
        let q_loc = Tensor::from_f64(&[-0.3, 0.4], &[2], Device::Cpu)?.with_requires_grad(true);
        let q_scale = Tensor::from_f64(&[0.9, 1.5], &[2], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |ins| {
                let p = Normal::new(ins[0].clone(), ins[1].clone())?;
                let q = Normal::new(ins[2].clone(), ins[3].clone())?;
                kl_normal_normal(&p, &q)
            },
            &[&p_loc, &p_scale, &q_loc, &q_scale],
            cfg,
        )?;

        let a_p = Tensor::from_f64(&[1.2, 2.5, 0.9], &[3], Device::Cpu)?.with_requires_grad(true);
        let a_q = Tensor::from_f64(&[0.8, 1.7, 2.1], &[3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |ins| {
                let p = Dirichlet::new(ins[0].clone())?;
                let q = Dirichlet::new(ins[1].clone())?;
                kl_dirichlet_dirichlet(&p, &q)
            },
            &[&a_p, &a_q],
            cfg,
        )?;

        let ml_p = Tensor::from_f64(&[0.4, -0.3], &[2], Device::Cpu)?.with_requires_grad(true);
        let ml_q = Tensor::from_f64(&[-0.2, 0.7], &[2], Device::Cpu)?.with_requires_grad(true);
        let lt_p =
            Tensor::from_f64(&[1.5, 0.0, 0.4, 1.1], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let lt_q = Tensor::from_f64(&[1.2, 0.0, -0.3, 1.4], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(
            |ins| {
                let p = MultivariateNormal::from_scale_tril(ins[0].clone(), ins[2].tril(0)?)?;
                let q = MultivariateNormal::from_scale_tril(ins[1].clone(), ins[3].tril(0)?)?;
                kl_multivariate_normal_multivariate_normal(&p, &q)
            },
            &[&ml_p, &ml_q, &lt_p, &lt_q],
            cfg,
        )?;

        // Also verify AnyDistribution Distribution trait delegation
        let any_n: AnyDistribution = Normal::new(p_loc.detach(), p_scale.detach())?.into();
        assert_eq!(any_n.batch_shape(), &[2]);
        assert_eq!(any_n.event_shape(), &[] as &[usize]);
        assert!(any_n.has_rsample());
        assert_eq!(any_n.sample(&[3], &mut Generator::new(5))?.dims(), &[3, 2]);
        Ok(())
    }
}
