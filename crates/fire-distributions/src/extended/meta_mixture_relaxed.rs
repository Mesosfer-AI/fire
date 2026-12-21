//! Composite, mixture, one-hot, and relaxed discrete distributions (`Independent`,
//! `MixtureSameFamily`, `OneHotCategorical`, `RelaxedBernoulli`, `RelaxedOneHotCategorical`).

use fire_tensor::ops::special_windows::logit;
use fire_tensor::{no_grad, Tensor};
use fire_types::{finfo, DType, FireError, FireResult, Generator, Shape};

use super::discrete_count::{binary_probs_to_logits, coerce_value_to_float, validate_unit_probs};
use crate::continuous::Distribution;
use crate::discrete_mv::Categorical;
use crate::kl::AnyDistribution;
use crate::special::{
    extended_shape, lgamma_f64, rand_tensor, scalar_like, softplus_tensor, validate_no_nan,
    validate_positive_finite, validate_same_float_pair,
};
use crate::transforms::sum_rightmost;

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
