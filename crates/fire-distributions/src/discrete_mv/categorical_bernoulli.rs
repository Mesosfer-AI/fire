//! Discrete distributions (`Categorical`, `Bernoulli`), binary cross-entropy with logits,
//! and Gumbel-Softmax sampling.

use fire_tensor::{no_grad, Tensor};
use fire_types::{finfo, DType, Device, FireError, FireResult, Generator, Shape};

use crate::continuous::Distribution;
use crate::special::{
    extended_shape, f64_vec_to_tensor, rand_tensor, scalar_like, softplus_tensor, uniform_01_f64,
    validate_float_tensor, validate_no_nan, validate_same_float_pair,
};

/// Numerically stable, differentiable elementwise binary cross-entropy with logits
/// $\operatorname{BCE}(z, y) = y \operatorname{softplus}(-z) + (1 - y) \operatorname{softplus}(z)$
/// with exact $0 \cdot \infty = 0$ handling and exact $\sigma(z) - y$ gradient everywhere
/// (including $z = 0$ and $z = \pm\infty$).
pub(crate) fn bce_with_logits(logits: &Tensor, targets: &Tensor) -> FireResult<Tensor> {
    validate_same_float_pair("bce_with_logits", logits, targets)?;
    let one = scalar_like(1.0, logits)?;
    let y_zero = targets.eq_scalar(0.0)?;
    let y_one = targets.eq_scalar(1.0)?;
    let sp_neg = softplus_tensor(&logits.neg()?)?;
    let sp_pos = softplus_tensor(logits)?;
    let safe_sp_neg = sp_neg.masked_fill(&y_zero, 0.0)?;
    let safe_sp_pos = sp_pos.masked_fill(&y_one, 0.0)?;
    let term1 = targets.mul(&safe_sp_neg)?;
    let term2 = one.sub(targets)?.mul(&safe_sp_pos)?;
    term1.add(&term2)
}

/// Categorical distribution over `{0, ..., K - 1}` parameterized by `probs` or `logits`.
#[derive(Debug, Clone)]
pub struct Categorical {
    probs: Tensor,
    logits: Tensor,
    batch_shape: Vec<usize>,
    num_events: usize,
}

impl Categorical {
    /// Creates a `Categorical` distribution from non-negative unnormalized probabilities
    /// along the last dimension (`rank >= 1`, positive finite row sums).
    pub fn from_probs(probs: Tensor) -> FireResult<Self> {
        validate_float_tensor("Categorical::from_probs", &probs)?;
        let rank = probs.rank();
        if rank < 1 {
            return Err(FireError::InvalidArgument(
                "Categorical::from_probs: `probs` must be at least 1-dimensional".into(),
            ));
        }
        let num_events = probs.dims()[rank - 1];
        if num_events == 0 {
            return Err(FireError::InvalidArgument(
                "Categorical::from_probs: last dimension (num_events) must be >= 1".into(),
            ));
        }
        if probs.device() != Device::Meta && probs.numel() > 0 {
            let vals = probs.to_f64_vec()?;
            for row in vals.chunks_exact(num_events) {
                let mut sum = 0.0f64;
                for &v in row {
                    if !v.is_finite() || v < 0.0 {
                        return Err(FireError::InvalidArgument(format!(
                            "Categorical::from_probs: probabilities must be finite and >= 0, got {v}"
                        )));
                    }
                    sum += v;
                }
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(FireError::InvalidArgument(
                        "Categorical::from_probs: probability row sum must be strictly positive and finite".into(),
                    ));
                }
            }
        }

        let norm_probs = probs.div(&probs.sum_dim(-1, true)?)?;
        let is_zero = norm_probs.eq_scalar(0.0)?;
        let safe_p = norm_probs.masked_fill(&is_zero, 1.0)?;
        let logits = safe_p.log()?.masked_fill(&is_zero, f64::NEG_INFINITY)?;
        let batch_shape = norm_probs.dims()[..rank - 1].to_vec();
        Ok(Self {
            probs: norm_probs,
            logits,
            batch_shape,
            num_events,
        })
    }

    /// Creates a `Categorical` distribution from unnormalized log-probabilities along the last
    /// dimension (`rank >= 1`), normalizing via `logits = log_softmax(raw, -1)` and
    /// `probs = softmax(logits, -1)`.
    pub fn from_logits(raw_logits: Tensor) -> FireResult<Self> {
        validate_float_tensor("Categorical::from_logits", &raw_logits)?;
        let rank = raw_logits.rank();
        if rank < 1 {
            return Err(FireError::InvalidArgument(
                "Categorical::from_logits: `logits` must be at least 1-dimensional".into(),
            ));
        }
        let num_events = raw_logits.dims()[rank - 1];
        if num_events == 0 {
            return Err(FireError::InvalidArgument(
                "Categorical::from_logits: last dimension (num_events) must be >= 1".into(),
            ));
        }
        if raw_logits.device() != Device::Meta && raw_logits.numel() > 0 {
            let vals = raw_logits.to_f64_vec()?;
            for row in vals.chunks_exact(num_events) {
                let mut has_finite = false;
                for &v in row {
                    if v.is_nan() || v == f64::INFINITY {
                        return Err(FireError::InvalidArgument(format!(
                            "Categorical::from_logits: logits must not contain NaN or +inf, got {v}"
                        )));
                    }
                    if v.is_finite() {
                        has_finite = true;
                    }
                }
                if !has_finite {
                    return Err(FireError::InvalidArgument(
                        "Categorical::from_logits: each logit row must have at least one finite entry".into(),
                    ));
                }
            }
        }

        let logits = raw_logits.log_softmax(-1)?;
        let probs = logits.softmax(-1)?;
        let batch_shape = logits.dims()[..rank - 1].to_vec();
        Ok(Self {
            probs,
            logits,
            batch_shape,
            num_events,
        })
    }

    /// Normalized event probabilities summing to 1 along the last dimension.
    #[inline]
    pub fn probs(&self) -> &Tensor {
        &self.probs
    }

    /// Canonical normalized log-probabilities (`log_softmax` along the last dimension).
    #[inline]
    pub fn logits(&self) -> &Tensor {
        &self.logits
    }

    /// Number of discrete categories $K$.
    #[inline]
    pub fn num_events(&self) -> usize {
        self.num_events
    }

    /// Most probable category index (`argmax` along the last dimension, `DType::I32`).
    pub fn mode(&self) -> FireResult<Tensor> {
        self.probs.argmax_dim(-1, false)
    }

    /// Validates and converts discrete category indices (`I32`, `I64`, `I8`, `U8`, or exact
    /// integer-valued float tensors) into an `I64` index tensor with every entry in `0..num_events`.
    fn validate_category_indices(&self, value: &Tensor) -> FireResult<Tensor> {
        if value.device() != self.logits.device() {
            return Err(FireError::DeviceMismatch(format!(
                "Categorical::log_prob: device mismatch ({} vs {})",
                self.logits.device(),
                value.device()
            )));
        }
        if value.device() == Device::Meta {
            return Tensor::zeros(value.dims(), DType::I64, Device::Meta);
        }
        let k = self.num_events as i64;
        let indices: Vec<i64> = match value.dtype() {
            DType::I64 => {
                let raw = value.to_i64_vec()?;
                for &v in &raw {
                    if v < 0 || v >= k {
                        return Err(FireError::InvalidArgument(format!(
                            "Categorical::log_prob: class index {v} out of range [0, {k})"
                        )));
                    }
                }
                raw
            }
            DType::I32 => {
                let raw = value.to_i32_vec()?;
                let mut out = Vec::with_capacity(raw.len());
                for v in raw {
                    let vi = i64::from(v);
                    if vi < 0 || vi >= k {
                        return Err(FireError::InvalidArgument(format!(
                            "Categorical::log_prob: class index {vi} out of range [0, {k})"
                        )));
                    }
                    out.push(vi);
                }
                out
            }
            DType::I8 => {
                let raw = value.to_i8_vec()?;
                let mut out = Vec::with_capacity(raw.len());
                for v in raw {
                    let vi = i64::from(v);
                    if vi < 0 || vi >= k {
                        return Err(FireError::InvalidArgument(format!(
                            "Categorical::log_prob: class index {vi} out of range [0, {k})"
                        )));
                    }
                    out.push(vi);
                }
                out
            }
            DType::U8 => {
                let raw = value.to_bytes()?;
                let mut out = Vec::with_capacity(raw.len());
                for v in raw {
                    let vi = i64::from(v);
                    if vi >= k {
                        return Err(FireError::InvalidArgument(format!(
                            "Categorical::log_prob: class index {vi} out of range [0, {k})"
                        )));
                    }
                    out.push(vi);
                }
                out
            }
            dt if dt.is_floating_point() => {
                let raw = value.to_f64_vec()?;
                let mut out = Vec::with_capacity(raw.len());
                for v in raw {
                    if !v.is_finite() || v.fract() != 0.0 || v < 0.0 || v >= k as f64 {
                        return Err(FireError::InvalidArgument(format!(
                            "Categorical::log_prob: class index {v} must be an integer in [0, {k})"
                        )));
                    }
                    out.push(v as i64);
                }
                out
            }
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "Categorical::log_prob: unsupported value dtype {other}"
                )));
            }
        };
        no_grad(|| Tensor::from_i64(&indices, value.dims(), value.device()))
    }
}

impl Distribution for Categorical {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        Tensor::full_with_dtype(
            &self.batch_shape,
            f64::NAN,
            self.probs.dtype(),
            self.probs.device(),
        )
    }

    fn variance(&self) -> FireResult<Tensor> {
        Tensor::full_with_dtype(
            &self.batch_shape,
            f64::NAN,
            self.probs.dtype(),
            self.probs.device(),
        )
    }

    fn entropy(&self) -> FireResult<Tensor> {
        // Compute -(probs * logits).sum(-1) with exact 0 * (-inf) = 0.
        let is_zero = self.probs.eq_scalar(0.0)?;
        let safe_logits = self.logits.masked_fill(&is_zero, 0.0)?;
        self.probs.mul(&safe_logits)?.sum_dim(-1, false)?.neg()
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        let idx_i64 = self.validate_category_indices(value)?;
        let out_batch = Shape::broadcast(value.shape(), &Shape::new(&self.batch_shape))?;
        let mut pmf_dims = out_batch.dims().to_vec();
        pmf_dims.push(self.num_events);
        let mut idx_dims = out_batch.dims().to_vec();
        idx_dims.push(1);

        let log_pmf = self.logits.expand(&pmf_dims)?;
        let idx = no_grad(|| idx_i64.unsqueeze(-1)?.expand(&idx_dims))?;
        log_pmf.gather(-1, &idx)?.squeeze_dim(-1)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let ext = extended_shape(sample_shape, &self.batch_shape, &[])?;
        let device = self.probs.device();
        if device == Device::Meta || ext.numel() == 0 {
            return Tensor::zeros(ext.dims(), DType::I32, device);
        }
        let num_samples: usize = sample_shape.iter().copied().product();
        let batch_numel: usize = self.batch_shape.iter().copied().product();
        let probs_2d = no_grad(|| self.probs.reshape(&[batch_numel, self.num_events]))?;
        let samples_2d = probs_2d.multinomial(num_samples, true, rng)?;
        samples_2d.transpose(0, 1)?.reshape(ext.dims())
    }
}

/// Bernoulli distribution over `{0, 1}` parameterized by either `probs` ($p \in [0, 1]$)
/// or `logits` ($\operatorname{logit}(p) \in \mathbb{R}$).
#[derive(Debug, Clone)]
pub struct Bernoulli {
    probs: Tensor,
    logits: Tensor,
}

impl Bernoulli {
    /// Creates a `Bernoulli` distribution from probabilities validated to lie in `[0, 1]`.
    pub fn from_probs(probs: Tensor) -> FireResult<Self> {
        validate_float_tensor("Bernoulli::from_probs", &probs)?;
        if probs.device() != Device::Meta && probs.numel() > 0 {
            let vals = probs.to_f64_vec()?;
            for &v in &vals {
                if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                    return Err(FireError::InvalidArgument(format!(
                        "Bernoulli::from_probs: probabilities must be in [0, 1], got {v}"
                    )));
                }
            }
        }
        // Match PyTorch `probs_to_logits(probs, is_binary=True)` clamping to [eps, 1 - eps].
        let eps = finfo(probs.dtype())?.eps;
        let clamped = probs.clamp(Some(eps), Some(1.0 - eps))?;
        let logits = clamped.log()?.sub(&clamped.neg()?.log1p()?)?;
        Ok(Self { probs, logits })
    }

    /// Creates a `Bernoulli` distribution from log-odds `logits` (rejecting `NaN`).
    pub fn from_logits(logits: Tensor) -> FireResult<Self> {
        validate_float_tensor("Bernoulli::from_logits", &logits)?;
        validate_no_nan("Bernoulli::from_logits", "logits", &logits)?;
        let probs = logits.sigmoid()?;
        Ok(Self { probs, logits })
    }

    /// Event probabilities $p = P(X = 1)$.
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

impl Distribution for Bernoulli {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.probs.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &[]
    }

    fn mean(&self) -> FireResult<Tensor> {
        Ok(self.probs.clone())
    }

    fn variance(&self) -> FireResult<Tensor> {
        let one = scalar_like(1.0, &self.probs)?;
        self.probs.mul(&one.sub(&self.probs)?)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        bce_with_logits(&self.logits, &self.probs)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        if value.device() != self.logits.device() {
            return Err(FireError::DeviceMismatch(format!(
                "Bernoulli::log_prob: device mismatch ({} vs {})",
                self.logits.device(),
                value.device()
            )));
        }
        let target = if value.dtype() == self.logits.dtype() {
            value.clone()
        } else if value.dtype().is_integer() || value.dtype() == DType::Bool {
            no_grad(|| value.to_dtype(self.logits.dtype()))?
        } else {
            return Err(FireError::DTypeMismatch(format!(
                "Bernoulli::log_prob: expected {} or integer/bool target, got {}",
                self.logits.dtype(),
                value.dtype()
            )));
        };
        bce_with_logits(&self.logits, &target)?.neg()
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
            let draw = if p <= 0.0 {
                0.0
            } else if p >= 1.0 || uniform_01_f64(rng) < p {
                1.0
            } else {
                0.0
            };
            out.push(draw);
        }
        no_grad(|| f64_vec_to_tensor(&out, shape.dims(), dtype, device))
    }
}

/// Differentiable Gumbel-Softmax using caller-supplied `gumbels` noise:
/// `y_soft = softmax((logits + gumbels) / tau, dim)`.
///
/// When `hard` is `true`, discretizes via the exact Straight-Through Estimator
/// `y_hard - y_soft.detach() + y_soft` (exact one-hot values in forward, `y_soft` gradients
/// in backward). Rejects `tau <= 0` or non-finite `tau` with `FireError::InvalidArgument`.
pub fn gumbel_softmax_with_noise(
    logits: &Tensor,
    gumbels: &Tensor,
    tau: f64,
    hard: bool,
    dim: isize,
) -> FireResult<Tensor> {
    if !tau.is_finite() || tau <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "gumbel_softmax: temperature `tau` must be finite and > 0, got {tau}"
        )));
    }
    validate_same_float_pair("gumbel_softmax", logits, gumbels)?;
    let out_shape = Shape::broadcast(logits.shape(), gumbels.shape())?;
    let d = out_shape.resolve_dim(dim)?;
    if out_shape.dims()[d] == 0 {
        return Err(FireError::InvalidArgument(
            "gumbel_softmax: softmax dimension must have size >= 1".into(),
        ));
    }

    let tau_t = scalar_like(tau, logits)?;
    let y_soft = logits.add(gumbels)?.div(&tau_t)?.softmax(d as isize)?;
    if !hard {
        return Ok(y_soft);
    }

    let index = y_soft.argmax_dim(d as isize, true)?;
    let y_hard = no_grad(|| Tensor::zeros_like(&y_soft)?.scatter_scalar(d as isize, &index, 1.0))?;
    y_hard.sub(&y_soft.detach())?.add(&y_soft)
}

/// Samples from the Gumbel-Softmax distribution and optionally discretizes via the
/// Straight-Through Estimator (`hard = true`), matching `torch.nn.functional.gumbel_softmax`.
///
/// Rejects `tau <= 0` or non-finite `tau` with `FireError::InvalidArgument`.
pub fn gumbel_softmax(
    logits: &Tensor,
    tau: f64,
    hard: bool,
    dim: isize,
    rng: &mut Generator,
) -> FireResult<Tensor> {
    if !tau.is_finite() || tau <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "gumbel_softmax: temperature `tau` must be finite and > 0, got {tau}"
        )));
    }
    validate_float_tensor("gumbel_softmax", logits)?;
    let _ = logits.shape().resolve_dim(dim)?;

    let u = rand_tensor(logits.dims(), logits.dtype(), logits.device(), rng, true)?;
    let gumbels = no_grad(|| u.log()?.neg()?.log()?.neg())?;
    gumbel_softmax_with_noise(logits, &gumbels, tau, hard, dim)
}
