//! Discrete & multivariate probability distributions (`Categorical`, `Bernoulli`, `Dirichlet`,
//! `MultivariateNormal`) and Straight-Through Gumbel-Softmax (`gumbel_softmax`,
//! `gumbel_softmax_with_noise`) matching PyTorch 2.14.1 semantics.

use std::f64::consts::PI;

use fire_tensor::autograd::reduce_grad_to_shape;
use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::{no_grad, Tensor};
use fire_types::{finfo, DType, Device, FireError, FireResult, Generator, Shape};

use crate::continuous::Distribution;
use crate::special::{
    digamma_tensor, extended_shape, f64_vec_to_tensor, lgamma_tensor, rand_tensor, randn_tensor,
    sample_standard_gamma_f64, scalar_like, softplus_tensor, uniform_01_f64, validate_float_tensor,
    validate_no_nan, validate_positive_finite, validate_same_float_pair, xlogy_tensor,
};

// ---------------------------------------------------------------------------
// Numerically stable binary cross-entropy with logits (shared with kl.rs)
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// 1. Categorical
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// 2. Bernoulli
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// 3. Dirichlet
// ---------------------------------------------------------------------------

/// Dirichlet distribution $\operatorname{Dir}(\boldsymbol{\alpha})$ over the $(K-1)$-simplex
/// with strictly positive concentration parameters (`rank >= 1`, last dim $K \ge 2$).
#[derive(Debug, Clone)]
pub struct Dirichlet {
    concentration: Tensor,
    batch_shape: Vec<usize>,
    event_shape: Vec<usize>,
}

impl Dirichlet {
    /// Creates a `Dirichlet(concentration)` distribution after validating `rank >= 1`,
    /// last dimension `>= 2`, and all elements strictly positive and finite.
    pub fn new(concentration: Tensor) -> FireResult<Self> {
        validate_float_tensor("Dirichlet::new", &concentration)?;
        let rank = concentration.rank();
        if rank < 1 {
            return Err(FireError::InvalidArgument(
                "Dirichlet::new: `concentration` must be at least 1-dimensional".into(),
            ));
        }
        let k = concentration.dims()[rank - 1];
        if k < 2 {
            return Err(FireError::InvalidArgument(format!(
                "Dirichlet::new: last dimension (num categories) must be >= 2, got {k}"
            )));
        }
        validate_positive_finite("Dirichlet::new", "concentration", &concentration)?;
        let batch_shape = concentration.dims()[..rank - 1].to_vec();
        let event_shape = vec![k];
        Ok(Self {
            concentration,
            batch_shape,
            event_shape,
        })
    }

    /// Concentration parameter tensor $\boldsymbol{\alpha}$.
    #[inline]
    pub fn concentration(&self) -> &Tensor {
        &self.concentration
    }
}

impl Distribution for Dirichlet {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &self.event_shape
    }

    fn mean(&self) -> FireResult<Tensor> {
        self.concentration
            .div(&self.concentration.sum_dim(-1, true)?)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let con0 = self.concentration.sum_dim(-1, true)?;
        let one = scalar_like(1.0, &con0)?;
        let numer = self.concentration.mul(&con0.sub(&self.concentration)?)?;
        let denom = con0.square()?.mul(&con0.add(&one)?)?;
        numer.div(&denom)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let k = scalar_like(self.event_shape[0] as f64, &self.concentration)?;
        let one = scalar_like(1.0, &self.concentration)?;
        let a0 = self.concentration.sum_dim(-1, false)?;
        let t1 = lgamma_tensor(&self.concentration)?.sum_dim(-1, false)?;
        let t2 = lgamma_tensor(&a0)?;
        let t3 = k.sub(&a0)?.mul(&digamma_tensor(&a0)?)?;
        let t4 = self
            .concentration
            .sub(&one)?
            .mul(&digamma_tensor(&self.concentration)?)?
            .sum_dim(-1, false)?;
        t1.sub(&t2)?.sub(&t3)?.sub(&t4)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Dirichlet::log_prob", &self.concentration, value)?;
        let k = self.event_shape[0];
        if value.rank() < 1 || value.dims()[value.rank() - 1] != k {
            return Err(FireError::ShapeMismatch(format!(
                "Dirichlet::log_prob: expected trailing event dim {k}, got shape {}",
                value.shape()
            )));
        }
        let is_neg = value.lt_scalar(0.0)?;
        let any_neg = is_neg.any_dim(-1, false)?;
        let safe_x = value.masked_fill(&is_neg, 0.5)?;
        let one = scalar_like(1.0, value)?;
        let t1 = xlogy_tensor(&self.concentration.sub(&one)?, &safe_x)?.sum_dim(-1, false)?;
        let t2 = lgamma_tensor(&self.concentration.sum_dim(-1, false)?)?;
        let t3 = lgamma_tensor(&self.concentration)?.sum_dim(-1, false)?;
        let valid_lp = t1.add(&t2)?.sub(&t3)?;
        valid_lp.masked_fill(&any_neg, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, &self.batch_shape, &self.event_shape)?;
        let dtype = self.concentration.dtype();
        let device = self.concentration.device();
        if device == Device::Meta || shape.numel() == 0 {
            return Tensor::zeros(shape.dims(), dtype, device);
        }
        let k = self.event_shape[0];
        let alphas = no_grad(|| self.concentration.expand(shape.dims())?.to_f64_vec())?;
        let mut out = Vec::with_capacity(alphas.len());
        let mut row_buf = vec![0.0f64; k];
        for row in alphas.chunks_exact(k) {
            let mut sum = 0.0f64;
            for (dst, &a) in row_buf.iter_mut().zip(row) {
                let g = sample_standard_gamma_f64(a, rng);
                *dst = g;
                sum += g;
            }
            for &g in &row_buf {
                out.push(g / sum);
            }
        }
        no_grad(|| f64_vec_to_tensor(&out, shape.dims(), dtype, device))
    }
}

// ---------------------------------------------------------------------------
// Self-contained pure-Rust Cholesky & Lower Triangular Solve (with autograd)
// ---------------------------------------------------------------------------

/// Computes batched lower-triangular Cholesky decomposition $A = L L^T$ in pure Rust,
/// validating symmetry, finiteness, and positive-definiteness (rejecting non-SPD matrices
/// with `FireError::InvalidArgument`) and attaching exact Murray (2016) autograd backward.
pub(crate) fn cholesky_lower(a: &Tensor) -> FireResult<Tensor> {
    validate_float_tensor("cholesky_lower", a)?;
    let rank = a.rank();
    if rank < 2 {
        return Err(FireError::InvalidArgument(format!(
            "cholesky_lower: expected rank >= 2, got shape {}",
            a.shape()
        )));
    }
    let rows = a.dims()[rank - 2];
    let cols = a.dims()[rank - 1];
    if rows != cols || rows == 0 {
        return Err(FireError::InvalidArgument(format!(
            "cholesky_lower: expected non-empty square matrix [..., k, k], got shape {}",
            a.shape()
        )));
    }
    let k = rows;
    let dtype = a.dtype();
    let device = a.device();
    if device == Device::Meta || a.numel() == 0 {
        return Tensor::zeros(a.dims(), dtype, device);
    }

    let a_vals = no_grad(|| a.to_f64_vec())?;
    let mat_elems = k * k;
    let batch = a.numel() / mat_elems;
    let mut l_vals = vec![0.0f64; a_vals.len()];

    for b in 0..batch {
        let base = b * mat_elems;
        let a_mat = &a_vals[base..base + mat_elems];
        let l_mat = &mut l_vals[base..base + mat_elems];

        for i in 0..k {
            for j in 0..k {
                let aij = a_mat[i * k + j];
                if !aij.is_finite() {
                    return Err(FireError::InvalidArgument(
                        "covariance_matrix must contain only finite entries".into(),
                    ));
                }
                if j > i {
                    let aji = a_mat[j * k + i];
                    if (aij - aji).abs() > 1e-6 + 1e-5 * aji.abs() {
                        return Err(FireError::InvalidArgument(format!(
                            "covariance_matrix is not symmetric at ({i}, {j}): {aij} vs {aji}"
                        )));
                    }
                }
            }
        }

        for i in 0..k {
            for j in 0..=i {
                let mut sum = 0.5 * (a_mat[i * k + j] + a_mat[j * k + i]);
                for m in 0..j {
                    sum -= l_mat[i * k + m] * l_mat[j * k + m];
                }
                if i == j {
                    if !sum.is_finite() || sum <= 0.0 {
                        return Err(FireError::InvalidArgument(format!(
                            "covariance_matrix is not symmetric positive-definite (pivot <= 0 at index {i})"
                        )));
                    }
                    l_mat[i * k + j] = sum.sqrt();
                } else {
                    l_mat[i * k + j] = sum / l_mat[j * k + j];
                }
            }
        }
    }

    let l_raw = no_grad(|| f64_vec_to_tensor(&l_vals, a.dims(), dtype, device))?;
    let l_saved = l_raw.clone();
    let dims_saved = a.dims().to_vec();
    apply_custom_function(
        std::slice::from_ref(a),
        l_raw,
        std::slice::from_ref(&l_saved),
        move |saved, grad_l| {
            let l_t = &saved[0];
            if grad_l.device() == Device::Meta || grad_l.numel() == 0 {
                return Ok(vec![Some(Tensor::zeros(
                    &dims_saved,
                    grad_l.dtype(),
                    grad_l.device(),
                )?)]);
            }
            let l_vec = l_t.to_f64_vec()?;
            let g_vec = grad_l.to_f64_vec()?;
            let mat_size = k * k;
            let n_batch = l_vec.len() / mat_size;
            let mut grad_a = vec![0.0f64; l_vec.len()];
            let mut p_mat = vec![0.0f64; mat_size];
            let mut y_mat = vec![0.0f64; mat_size];
            let mut s_mat = vec![0.0f64; mat_size];

            for b in 0..n_batch {
                let base = b * mat_size;
                let lm = &l_vec[base..base + mat_size];
                let gm = &g_vec[base..base + mat_size];
                let ga = &mut grad_a[base..base + mat_size];

                // 1. P = phi(L^T * tril(G)): strictly lower + 0.5 * diag
                p_mat.fill(0.0);
                for i in 0..k {
                    for j in 0..=i {
                        let mut acc = 0.0f64;
                        for m in i..k {
                            acc += lm[m * k + i] * gm[m * k + j];
                        }
                        p_mat[i * k + j] = if i == j { 0.5 * acc } else { acc };
                    }
                }

                // 2. Solve L^T * Y = P (backward substitution per column)
                y_mat.fill(0.0);
                for j in 0..k {
                    for i in (0..k).rev() {
                        let mut sum = p_mat[i * k + j];
                        for m in (i + 1)..k {
                            sum -= lm[m * k + i] * y_mat[m * k + j];
                        }
                        y_mat[i * k + j] = sum / lm[i * k + i];
                    }
                }

                // 3. Solve S * L = Y (backward substitution per row)
                s_mat.fill(0.0);
                for r in 0..k {
                    for c in (0..k).rev() {
                        let mut sum = y_mat[r * k + c];
                        for m in (c + 1)..k {
                            sum -= s_mat[r * k + m] * lm[m * k + c];
                        }
                        s_mat[r * k + c] = sum / lm[c * k + c];
                    }
                }

                // 4. Symmetrize dLoss/dA = 0.5 * (S + S^T)
                for i in 0..k {
                    for j in 0..k {
                        ga[i * k + j] = 0.5 * (s_mat[i * k + j] + s_mat[j * k + i]);
                    }
                }
            }

            let grad_tensor =
                f64_vec_to_tensor(&grad_a, &dims_saved, grad_l.dtype(), grad_l.device())?;
            Ok(vec![Some(grad_tensor)])
        },
    )
}

/// Solves batched lower-triangular systems $L X = B$ (with batch broadcasting between
/// `l [..., k, k]` and `b [..., k, m]`) with exact autograd backward wrt both `l` and `b`.
pub(crate) fn solve_lower_triangular(l: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    validate_same_float_pair("solve_lower_triangular", l, b)?;
    let rl = l.rank();
    let rb = b.rank();
    if rl < 2 || rb < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "solve_lower_triangular: expected rank >= 2 for both inputs, got {} and {}",
            l.shape(),
            b.shape()
        )));
    }
    let k = l.dims()[rl - 1];
    if l.dims()[rl - 2] != k || b.dims()[rb - 2] != k {
        return Err(FireError::ShapeMismatch(format!(
            "solve_lower_triangular: incompatible matrix shapes {} and {}",
            l.shape(),
            b.shape()
        )));
    }
    let m = b.dims()[rb - 1];
    let out_batch = Shape::broadcast(
        &Shape::new(&l.dims()[..rl - 2]),
        &Shape::new(&b.dims()[..rb - 2]),
    )?;
    let mut l_exp_dims = out_batch.dims().to_vec();
    l_exp_dims.extend_from_slice(&[k, k]);
    let mut out_dims = out_batch.dims().to_vec();
    out_dims.extend_from_slice(&[k, m]);
    let out_shape = Shape::try_new(&out_dims)?;

    let dtype = l.dtype();
    let device = l.device();
    if device == Device::Meta || out_shape.numel() == 0 {
        return Tensor::zeros(&out_dims, dtype, device);
    }

    let (l_vals, b_vals) = no_grad(|| -> FireResult<(Vec<f64>, Vec<f64>)> {
        let l_exp = l.expand(&l_exp_dims)?;
        let b_exp = b.expand(&out_dims)?;
        Ok((l_exp.to_f64_vec()?, b_exp.to_f64_vec()?))
    })?;

    let batch_total = out_batch.numel();
    let l_mat_elems = k * k;
    let b_mat_elems = k * m;
    let mut x_vals = vec![0.0f64; out_shape.numel()];

    for bi in 0..batch_total {
        let lm = &l_vals[bi * l_mat_elems..(bi + 1) * l_mat_elems];
        let bm = &b_vals[bi * b_mat_elems..(bi + 1) * b_mat_elems];
        let xm = &mut x_vals[bi * b_mat_elems..(bi + 1) * b_mat_elems];

        for i in 0..k {
            let diag = lm[i * k + i];
            if !diag.is_finite() || diag == 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "solve_lower_triangular: singular or non-finite diagonal at index {i}"
                )));
            }
            for col in 0..m {
                let mut sum = bm[i * m + col];
                for j in 0..i {
                    sum -= lm[i * k + j] * xm[j * m + col];
                }
                xm[i * m + col] = sum / diag;
            }
        }
    }

    let x_raw = no_grad(|| f64_vec_to_tensor(&x_vals, &out_dims, dtype, device))?;
    let x_saved = x_raw.clone();
    let l_shape = l.shape().clone();
    let b_shape = b.shape().clone();
    let l_req = l.requires_grad();
    let b_req = b.requires_grad();

    apply_custom_function(
        &[l.clone(), b.clone()],
        x_raw,
        &[l.clone(), x_saved],
        move |saved, grad_x| {
            let l_in = &saved[0];
            let x_t = &saved[1];
            let dev = grad_x.device();
            let dt = grad_x.dtype();
            if dev == Device::Meta || grad_x.numel() == 0 {
                let gl = l_req
                    .then(|| Tensor::zeros(l_shape.dims(), dt, dev))
                    .transpose()?;
                let gb = b_req
                    .then(|| Tensor::zeros(b_shape.dims(), dt, dev))
                    .transpose()?;
                return Ok(vec![gl, gb]);
            }

            // Solve L^T * dB = grad_x by backward substitution across all batches.
            let l_vec = l_in.expand(&l_exp_dims)?.to_f64_vec()?;
            let gx_vec = grad_x.to_f64_vec()?;
            let mut db_vals = vec![0.0f64; gx_vec.len()];
            for bi in 0..batch_total {
                let lm = &l_vec[bi * l_mat_elems..(bi + 1) * l_mat_elems];
                let gm = &gx_vec[bi * b_mat_elems..(bi + 1) * b_mat_elems];
                let dbm = &mut db_vals[bi * b_mat_elems..(bi + 1) * b_mat_elems];

                for i in (0..k).rev() {
                    let diag = lm[i * k + i];
                    for col in 0..m {
                        let mut sum = gm[i * m + col];
                        for j in (i + 1)..k {
                            sum -= lm[j * k + i] * dbm[j * m + col];
                        }
                        dbm[i * m + col] = sum / diag;
                    }
                }
            }
            let db_full = f64_vec_to_tensor(&db_vals, &out_dims, dt, dev)?;

            let gl = if l_req {
                let dl_full = db_full.matmul(&x_t.transpose(-2, -1)?)?.neg()?.tril(0)?;
                Some(reduce_grad_to_shape(&dl_full, &l_shape)?)
            } else {
                None
            };
            let gb = if b_req {
                Some(reduce_grad_to_shape(&db_full, &b_shape)?)
            } else {
                None
            };
            Ok(vec![gl, gb])
        },
    )
}

// ---------------------------------------------------------------------------
// 4. MultivariateNormal
// ---------------------------------------------------------------------------

/// Multivariate normal distribution $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$
/// parameterized by `loc` ($\boldsymbol{\mu}$) and either a symmetric positive-definite
/// `covariance_matrix` ($\boldsymbol{\Sigma}$) or lower-triangular Cholesky factor
/// `scale_tril` ($\mathbf{L}$ with $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^T$).
#[derive(Debug, Clone)]
pub struct MultivariateNormal {
    loc: Tensor,
    scale_tril: Tensor,
    batch_shape: Vec<usize>,
    event_shape: Vec<usize>,
}

impl MultivariateNormal {
    /// Creates a `MultivariateNormal` from `loc [..., k]` and symmetric positive-definite
    /// `covariance_matrix [..., k, k]`, rejecting non-SPD matrices with `FireError::InvalidArgument`.
    pub fn from_covariance_matrix(loc: Tensor, covariance_matrix: Tensor) -> FireResult<Self> {
        validate_same_float_pair(
            "MultivariateNormal::from_covariance_matrix",
            &loc,
            &covariance_matrix,
        )?;
        Self::validate_shapes(&loc, &covariance_matrix, "covariance_matrix")?;
        validate_no_nan("MultivariateNormal::from_covariance_matrix", "loc", &loc)?;
        let scale_tril = cholesky_lower(&covariance_matrix)?;
        Self::build_broadcasted(loc, scale_tril)
    }

    /// Creates a `MultivariateNormal` from `loc [..., k]` and lower-triangular Cholesky factor
    /// `scale_tril [..., k, k]` with strictly positive diagonal entries.
    pub fn from_scale_tril(loc: Tensor, scale_tril: Tensor) -> FireResult<Self> {
        validate_same_float_pair("MultivariateNormal::from_scale_tril", &loc, &scale_tril)?;
        Self::validate_shapes(&loc, &scale_tril, "scale_tril")?;
        validate_no_nan("MultivariateNormal::from_scale_tril", "loc", &loc)?;
        Self::validate_lower_cholesky(&scale_tril)?;
        Self::build_broadcasted(loc, scale_tril)
    }

    fn validate_shapes(loc: &Tensor, mat: &Tensor, mat_name: &str) -> FireResult<()> {
        if loc.rank() < 1 {
            return Err(FireError::InvalidArgument(
                "MultivariateNormal: `loc` must be at least 1-dimensional".into(),
            ));
        }
        if mat.rank() < 2 {
            return Err(FireError::InvalidArgument(format!(
                "MultivariateNormal: `{mat_name}` must be at least 2-dimensional, got shape {}",
                mat.shape()
            )));
        }
        let k = loc.dims()[loc.rank() - 1];
        if k == 0 {
            return Err(FireError::InvalidArgument(
                "MultivariateNormal: event dimension k must be >= 1".into(),
            ));
        }
        let mr = mat.dims()[mat.rank() - 2];
        let mc = mat.dims()[mat.rank() - 1];
        if mr != mc {
            return Err(FireError::InvalidArgument(format!(
                "MultivariateNormal: `{mat_name}` must be square in its last two dims, got shape {}",
                mat.shape()
            )));
        }
        if mr != k {
            return Err(FireError::ShapeMismatch(format!(
                "MultivariateNormal: `{mat_name}` event dim {mr} does not match `loc` event dim {k}"
            )));
        }
        Ok(())
    }

    fn validate_lower_cholesky(scale_tril: &Tensor) -> FireResult<()> {
        if scale_tril.device() == Device::Meta || scale_tril.numel() == 0 {
            return Ok(());
        }
        let rank = scale_tril.rank();
        let k = scale_tril.dims()[rank - 1];
        let vals = scale_tril.to_f64_vec()?;
        for mat in vals.chunks_exact(k * k) {
            for i in 0..k {
                for j in 0..k {
                    let v = mat[i * k + j];
                    if !v.is_finite() {
                        return Err(FireError::InvalidArgument(
                            "MultivariateNormal::from_scale_tril: scale_tril must be finite".into(),
                        ));
                    }
                    if j > i && v != 0.0 {
                        return Err(FireError::InvalidArgument(format!(
                            "MultivariateNormal::from_scale_tril: scale_tril must be lower-triangular (non-zero entry {v} at ({i}, {j}))"
                        )));
                    }
                    if i == j && v <= 0.0 {
                        return Err(FireError::InvalidArgument(format!(
                            "MultivariateNormal::from_scale_tril: diagonal entries must be strictly positive, got {v} at ({i}, {i})"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    fn build_broadcasted(loc: Tensor, scale_tril: Tensor) -> FireResult<Self> {
        let k = loc.dims()[loc.rank() - 1];
        let loc_batch = Shape::new(&loc.dims()[..loc.rank() - 1]);
        let tril_batch = Shape::new(&scale_tril.dims()[..scale_tril.rank() - 2]);
        let batch = Shape::broadcast(&loc_batch, &tril_batch)?;

        let mut loc_dims = batch.dims().to_vec();
        loc_dims.push(k);
        let mut tril_dims = batch.dims().to_vec();
        tril_dims.extend_from_slice(&[k, k]);

        let loc_exp = if loc.dims() == loc_dims.as_slice() {
            loc
        } else {
            loc.expand(&loc_dims)?
        };
        let tril_exp = if scale_tril.dims() == tril_dims.as_slice() {
            scale_tril
        } else {
            scale_tril.expand(&tril_dims)?
        };

        Ok(Self {
            loc: loc_exp,
            scale_tril: tril_exp,
            batch_shape: batch.dims().to_vec(),
            event_shape: vec![k],
        })
    }

    /// Mean vector parameter $\boldsymbol{\mu}$.
    #[inline]
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }

    /// Lower-triangular Cholesky factor $\mathbf{L}$ such that $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^T$.
    #[inline]
    pub fn scale_tril(&self) -> &Tensor {
        &self.scale_tril
    }

    /// Reconstructs the covariance matrix $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^T$.
    pub fn covariance_matrix(&self) -> FireResult<Tensor> {
        self.scale_tril.matmul(&self.scale_tril.transpose(-2, -1)?)
    }
}

impl Distribution for MultivariateNormal {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &self.event_shape
    }

    fn mean(&self) -> FireResult<Tensor> {
        Ok(self.loc.clone())
    }

    fn variance(&self) -> FireResult<Tensor> {
        self.scale_tril.square()?.sum_dim(-1, false)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let k = self.event_shape[0] as f64;
        let half_log_det = self
            .scale_tril
            .diagonal(0, -2, -1)?
            .log()?
            .sum_dim(-1, false)?;
        let c = scalar_like(0.5 * k * (1.0 + (2.0 * PI).ln()), &half_log_det)?;
        c.add(&half_log_det)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("MultivariateNormal::log_prob", &self.loc, value)?;
        let k = self.event_shape[0];
        if value.rank() < 1 || value.dims()[value.rank() - 1] != k {
            return Err(FireError::ShapeMismatch(format!(
                "MultivariateNormal::log_prob: expected trailing event dim {k}, got shape {}",
                value.shape()
            )));
        }
        let diff = value.sub(&self.loc)?;
        let solved =
            solve_lower_triangular(&self.scale_tril, &diff.unsqueeze(-1)?)?.squeeze_dim(-1)?;
        let mahalanobis = solved.square()?.sum_dim(-1, false)?;
        let half_log_det = self
            .scale_tril
            .diagonal(0, -2, -1)?
            .log()?
            .sum_dim(-1, false)?;
        let log_2pi_k = scalar_like((k as f64) * (2.0 * PI).ln(), &mahalanobis)?;
        let neg_half = scalar_like(-0.5, &mahalanobis)?;
        neg_half
            .mul(&log_2pi_k.add(&mahalanobis)?)?
            .sub(&half_log_det)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, &self.batch_shape, &self.event_shape)?;
        let eps = randn_tensor(shape.dims(), self.loc.dtype(), self.loc.device(), rng)?;
        let delta = eps
            .unsqueeze(-2)?
            .matmul(&self.scale_tril.transpose(-2, -1)?)?
            .squeeze_dim(-2)?;
        self.loc.add(&delta)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 5. Gumbel-Softmax (Reparameterized & Straight-Through Estimator)
// ---------------------------------------------------------------------------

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuous::Beta;
    use crate::special::{digamma_f64, lgamma_f64};
    use fire_tensor::{gradcheck, GradcheckConfig};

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
    fn categorical_parity_gradcheck_and_zero_prob_entropy() -> FireResult<()> {
        // From unnormalized probs
        let raw_p = Tensor::from_f64(&[2.0, 3.0, 5.0], &[3], Device::Cpu)?;
        let cat = Categorical::from_probs(raw_p)?;
        assert_eq!(cat.batch_shape(), &[] as &[usize]);
        assert_eq!(cat.event_shape(), &[] as &[usize]);
        assert_close_f64("probs", &cat.probs().to_f64_vec()?, &[0.2, 0.3, 0.5], 1e-14);

        let exp_ent = -(0.2 * 0.2_f64.ln() + 0.3 * 0.3_f64.ln() + 0.5 * 0.5_f64.ln());
        assert_close_f64("ent", &cat.entropy()?.to_f64_vec()?, &[exp_ent], 1e-14);

        let idx = Tensor::from_i32(&[0, 2, 1], &[3], Device::Cpu)?;
        assert_close_f64(
            "log_prob",
            &cat.log_prob(&idx)?.to_f64_vec()?,
            &[0.2_f64.ln(), 0.5_f64.ln(), 0.3_f64.ln()],
            1e-14,
        );

        // Zero probability category: 0 * (-inf) = 0 -> entropy == 0.0
        let det_cat =
            Categorical::from_probs(Tensor::from_f64(&[1.0, 0.0, 0.0], &[3], Device::Cpu)?)?;
        assert_close_f64("det_ent", &det_cat.entropy()?.to_f64_vec()?, &[0.0], 1e-14);
        assert_eq!(
            det_cat
                .log_prob(&Tensor::from_i32(&[1], &[1], Device::Cpu)?)?
                .to_f64_vec()?[0],
            f64::NEG_INFINITY
        );

        // From logits with -inf and differentiable log_prob gradcheck
        let logits = Tensor::from_f64(&[0.5, -0.3, 1.2, -0.8, 0.1, 0.4], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let targets = Tensor::from_i32(&[2, 0], &[2], Device::Cpu)?;
        let cfg = GradcheckConfig::default();
        gradcheck(
            |ins| Categorical::from_logits(ins[0].clone())?.log_prob(&targets),
            &[&logits],
            cfg,
        )?;

        // Sampling frequency check
        let mut rng = Generator::new(99);
        let draws = cat.sample(&[5_000], &mut rng)?.to_i32_vec()?;
        let c2 = draws.iter().filter(|&&v| v == 2).count() as f64 / 5_000.0;
        assert!((c2 - 0.5).abs() < 0.03);

        // Invalid rejections
        assert!(matches!(
            Categorical::from_probs(Tensor::from_f32(&[0.5], &[], Device::Cpu)?),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Categorical::from_probs(Tensor::from_f32(&[-0.1, 1.1], &[2], Device::Cpu)?),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Categorical::from_probs(Tensor::from_f32(&[0.0, 0.0], &[2], Device::Cpu)?),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            cat.log_prob(&Tensor::from_i32(&[3], &[1], Device::Cpu)?),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            cat.log_prob(&Tensor::from_i32(&[-1], &[1], Device::Cpu)?),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn bernoulli_parity_stability_and_gradcheck() -> FireResult<()> {
        let probs = Tensor::from_f64(&[0.25, 0.75], &[2], Device::Cpu)?;
        let bern = Bernoulli::from_probs(probs)?;
        assert_close_f64("mean", &bern.mean()?.to_f64_vec()?, &[0.25, 0.75], 1e-14);
        assert_close_f64(
            "var",
            &bern.variance()?.to_f64_vec()?,
            &[0.1875, 0.1875],
            1e-14,
        );
        let exp_ent = -(0.25 * 0.25_f64.ln() + 0.75 * 0.75_f64.ln());
        assert_close_f64(
            "ent",
            &bern.entropy()?.to_f64_vec()?,
            &[exp_ent, exp_ent],
            1e-14,
        );

        let y = Tensor::from_f64(&[1.0, 0.0], &[2], Device::Cpu)?;
        assert_close_f64(
            "lp",
            &bern.log_prob(&y)?.to_f64_vec()?,
            &[0.25_f64.ln(), 0.25_f64.ln()],
            1e-14,
        );

        // Stability at extreme logits and exact gradient at logit = 0.0
        let ext_logits =
            Tensor::from_f64(&[-100.0, 0.0, 100.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let ext_y = Tensor::from_f64(&[0.0, 1.0, 1.0], &[3], Device::Cpu)?;
        let ext_b = Bernoulli::from_logits(ext_logits.clone())?;
        assert_close_f64(
            "ext_lp",
            &ext_b.log_prob(&ext_y)?.to_f64_vec()?,
            &[0.0, -2.0_f64.ln(), 0.0],
            1e-14,
        );
        let cfg = GradcheckConfig::default();
        gradcheck(
            |ins| Bernoulli::from_logits(ins[0].clone())?.log_prob(&ext_y),
            &[&ext_logits],
            cfg,
        )?;

        // Invalid probs
        assert!(matches!(
            Bernoulli::from_probs(Tensor::from_f32(&[-0.01], &[1], Device::Cpu)?),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Bernoulli::from_probs(Tensor::from_f32(&[1.01], &[1], Device::Cpu)?),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn dirichlet_parity_gradcheck_and_sampling() -> FireResult<()> {
        let alpha = Tensor::from_f64(&[0.7, 1.5, 2.8], &[3], Device::Cpu)?.with_requires_grad(true);
        let dir = Dirichlet::new(alpha.clone())?;
        assert_eq!(dir.batch_shape(), &[] as &[usize]);
        assert_eq!(dir.event_shape(), &[3]);

        assert_close_f64(
            "mean",
            &dir.mean()?.to_f64_vec()?,
            &[0.7 / 5.0, 1.5 / 5.0, 2.8 / 5.0],
            1e-14,
        );
        assert_close_f64(
            "var",
            &dir.variance()?.to_f64_vec()?,
            &[
                0.7 * 4.3 / (25.0 * 6.0),
                1.5 * 3.5 / (25.0 * 6.0),
                2.8 * 2.2 / (25.0 * 6.0),
            ],
            1e-14,
        );

        let x = Tensor::from_f64(&[0.2, 0.3, 0.5], &[3], Device::Cpu)?;
        let exp_lp =
            -0.3 * 0.2_f64.ln() + 0.5 * 0.3_f64.ln() + 1.8 * 0.5_f64.ln() + lgamma_f64(5.0)
                - (lgamma_f64(0.7) + lgamma_f64(1.5) + lgamma_f64(2.8));
        assert_close_f64("dir_lp", &dir.log_prob(&x)?.to_f64_vec()?, &[exp_lp], 1e-13);

        let exp_ent = (lgamma_f64(0.7) + lgamma_f64(1.5) + lgamma_f64(2.8))
            - lgamma_f64(5.0)
            - (3.0 - 5.0) * digamma_f64(5.0)
            - (-0.3 * digamma_f64(0.7) + 0.5 * digamma_f64(1.5) + 1.8 * digamma_f64(2.8));
        assert_close_f64("dir_ent", &dir.entropy()?.to_f64_vec()?, &[exp_ent], 1e-13);

        // Matches Beta for K = 2
        let b_dir = Dirichlet::new(Tensor::from_f64(&[1.3, 2.7], &[2], Device::Cpu)?)?;
        let beta = Beta::new(
            Tensor::from_f64(&[1.3], &[], Device::Cpu)?,
            Tensor::from_f64(&[2.7], &[], Device::Cpu)?,
        )?;
        assert_close_f64(
            "dir_vs_beta_ent",
            &b_dir.entropy()?.to_f64_vec()?,
            &beta.entropy()?.to_f64_vec()?,
            1e-13,
        );
        assert_close_f64(
            "dir_vs_beta_lp",
            &b_dir
                .log_prob(&Tensor::from_f64(&[0.4, 0.6], &[2], Device::Cpu)?)?
                .to_f64_vec()?,
            &beta
                .log_prob(&Tensor::from_f64(&[0.4], &[], Device::Cpu)?)?
                .to_f64_vec()?,
            1e-13,
        );

        // Differentiability wrt concentration
        let cfg = GradcheckConfig::default();
        gradcheck(
            |ins| Dirichlet::new(ins[0].clone())?.log_prob(&x),
            &[&alpha],
            cfg,
        )?;
        gradcheck(
            |ins| Dirichlet::new(ins[0].clone())?.entropy(),
            &[&alpha],
            cfg,
        )?;

        // Simplex samples
        let mut rng = Generator::new(55);
        let samples = dir.sample(&[2_000], &mut rng)?.to_f64_vec()?;
        let mut sums = [0.0f64; 3];
        for row in samples.as_chunks::<3>().0 {
            let row_sum = row[0] + row[1] + row[2];
            assert!((row_sum - 1.0).abs() < 1e-12);
            assert!(row.iter().all(|&v| v >= 0.0));
            for (s, &v) in sums.iter_mut().zip(row) {
                *s += v;
            }
        }
        assert!((sums[0] / 2_000.0 - 0.14).abs() < 0.02);
        assert!((sums[2] / 2_000.0 - 0.56).abs() < 0.02);

        // Rejections: rank < 1, last dim < 2, non-positive
        assert!(matches!(
            Dirichlet::new(Tensor::from_f32(&[1.0], &[], Device::Cpu)?),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Dirichlet::new(Tensor::from_f32(&[1.0], &[1], Device::Cpu)?),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Dirichlet::new(Tensor::from_f32(&[1.0, 0.0], &[2], Device::Cpu)?),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn multivariate_normal_cholesky_parity_gradcheck_and_rejections() -> FireResult<()> {
        let loc = Tensor::from_f64(&[1.0, -0.5], &[2], Device::Cpu)?.with_requires_grad(true);
        // SPD cov = [[4.0, 1.2], [1.2, 2.25]]
        // L = [[2.0, 0.0], [0.6, sqrt(2.25 - 0.36) = sqrt(1.89)]]
        let cov = Tensor::from_f64(&[4.0, 1.2, 1.2, 2.25], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let mvn = MultivariateNormal::from_covariance_matrix(loc.clone(), cov.clone())?;
        assert_eq!(mvn.batch_shape(), &[] as &[usize]);
        assert_eq!(mvn.event_shape(), &[2]);
        assert!(mvn.has_rsample());

        let l11 = 1.89_f64.sqrt();
        assert_close_f64(
            "scale_tril",
            &mvn.scale_tril().to_f64_vec()?,
            &[2.0, 0.0, 0.6, l11],
            1e-14,
        );
        assert_close_f64(
            "variance",
            &mvn.variance()?.to_f64_vec()?,
            &[4.0, 2.25],
            1e-14,
        );

        let exp_ent = 0.5 * 2.0 * (1.0 + (2.0 * PI).ln()) + 2.0_f64.ln() + l11.ln();
        assert_close_f64("mvn_ent", &mvn.entropy()?.to_f64_vec()?, &[exp_ent], 1e-14);

        let x = Tensor::from_f64(&[2.0, 0.5], &[2], Device::Cpu)?.with_requires_grad(true);
        // diff = [1.0, 1.0]; L^{-1} diff = [0.5, (1.0 - 0.3) / l11]
        let y0 = 0.5;
        let y1 = 0.7 / l11;
        let exp_lp = -0.5 * (2.0 * (2.0 * PI).ln() + y0 * y0 + y1 * y1) - (2.0_f64.ln() + l11.ln());
        assert_close_f64("mvn_lp", &mvn.log_prob(&x)?.to_f64_vec()?, &[exp_lp], 1e-14);

        // Equivalent via from_scale_tril
        let tril = Tensor::from_f64(&[2.0, 0.0, 0.6, l11], &[2, 2], Device::Cpu)?;
        let mvn_tril = MultivariateNormal::from_scale_tril(loc.detach(), tril)?;
        assert_close_f64(
            "tril_vs_cov_lp",
            &mvn_tril.log_prob(&x.detach())?.to_f64_vec()?,
            &[exp_lp],
            1e-14,
        );

        // Full gradcheck wrt loc, scale_tril, x, and SPD covariance_matrix!
        let cfg = GradcheckConfig::default();
        let tril_g =
            Tensor::from_f64(&[2.0, 0.0, 0.6, l11], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |ins| {
                // Keep upper triangle zeroed during perturbation by masking via tril(0)
                let l = ins[1].tril(0)?;
                MultivariateNormal::from_scale_tril(ins[0].clone(), l)?.log_prob(&ins[2])
            },
            &[&loc, &tril_g, &x],
            cfg,
        )?;
        // Symmetrize perturbed matrix inside closure so finite-diff checks symmetric tangent space
        gradcheck(
            |ins| {
                let sym = ins[1]
                    .add(&ins[1].transpose(-2, -1)?)?
                    .mul(&Tensor::full_with_dtype(&[], 0.5, DType::F64, Device::Cpu)?)?;
                MultivariateNormal::from_covariance_matrix(ins[0].clone(), sym)?
                    .log_prob(&x.detach())
            },
            &[&loc, &cov],
            cfg,
        )?;

        // Reparameterized rsample gradient wrt loc
        let loc_r = Tensor::from_f64(&[1.0, -0.5], &[2], Device::Cpu)?.with_requires_grad(true);
        let mvn_r = MultivariateNormal::from_covariance_matrix(loc_r.clone(), cov.detach())?;
        let mut rng = Generator::new(77);
        let s = mvn_r.rsample(&[3], &mut rng)?;
        assert_eq!(s.dims(), &[3, 2]);
        assert!(s.requires_grad());
        s.sum_dims(&[], false)?.backward()?;
        let gl = loc_r
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
        assert_close_f64(
            "mvn_rsample_grad_loc",
            &gl.to_f64_vec()?,
            &[3.0, 3.0],
            1e-12,
        );

        // Reject non-SPD, non-symmetric, non-triangular inputs
        let non_pd = Tensor::from_f64(&[1.0, 2.0, 2.0, 1.0], &[2, 2], Device::Cpu)?;
        assert!(matches!(
            MultivariateNormal::from_covariance_matrix(loc.detach(), non_pd),
            Err(FireError::InvalidArgument(_))
        ));
        let singular = Tensor::from_f64(&[1.0, 1.0, 1.0, 1.0], &[2, 2], Device::Cpu)?;
        assert!(matches!(
            MultivariateNormal::from_covariance_matrix(loc.detach(), singular),
            Err(FireError::InvalidArgument(_))
        ));
        let asym = Tensor::from_f64(&[2.0, 0.5, 0.0, 2.0], &[2, 2], Device::Cpu)?;
        assert!(matches!(
            MultivariateNormal::from_covariance_matrix(loc.detach(), asym),
            Err(FireError::InvalidArgument(_))
        ));
        let bad_tril = Tensor::from_f64(&[2.0, 0.1, 0.0, 2.0], &[2, 2], Device::Cpu)?;
        assert!(matches!(
            MultivariateNormal::from_scale_tril(loc.detach(), bad_tril),
            Err(FireError::InvalidArgument(_))
        ));
        let neg_diag_tril = Tensor::from_f64(&[2.0, 0.0, 0.5, -1.0], &[2, 2], Device::Cpu)?;
        assert!(matches!(
            MultivariateNormal::from_scale_tril(loc.detach(), neg_diag_tril),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn gumbel_softmax_soft_and_straight_through_hard() -> FireResult<()> {
        let logits_s = Tensor::from_f64(&[0.5, 1.2, -0.4, -0.2, 0.3, 0.9], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let logits_h = logits_s.detach().with_requires_grad(true);
        let gumbels = Tensor::from_f64(&[0.1, -0.3, 0.4, 0.8, -0.2, 0.05], &[2, 3], Device::Cpu)?;
        let weights = Tensor::from_f64(&[0.7, -1.1, 0.4, 0.2, 0.9, -0.5], &[2, 3], Device::Cpu)?;

        let y_soft = gumbel_softmax_with_noise(&logits_s, &gumbels, 0.5, false, -1)?;
        let y_hard = gumbel_softmax_with_noise(&logits_h, &gumbels, 0.5, true, -1)?;

        // Soft sums to 1 per row
        assert_close_f64(
            "soft_row_sums",
            &y_soft.sum_dim(-1, false)?.to_f64_vec()?,
            &[1.0, 1.0],
            1e-14,
        );
        // Hard is exact one-hot matching argmax of y_soft
        let hard_vals = y_hard.to_f64_vec()?;
        assert_close_f64(
            "hard_one_hot",
            &hard_vals,
            &[0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            1e-14,
        );

        // Straight-through gradient must EXACTLY match soft gradient!
        y_soft.mul(&weights)?.sum_dims(&[], false)?.backward()?;
        y_hard.mul(&weights)?.sum_dims(&[], false)?.backward()?;
        let g_soft = logits_s
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?;
        let g_hard = logits_h
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?;
        assert_close_f64("ste_grad_match", &g_hard, &g_soft, 1e-14);

        // Gradcheck soft path
        let cfg = GradcheckConfig::default();
        gradcheck(
            |ins| gumbel_softmax_with_noise(&ins[0], &gumbels, 0.5, false, -1),
            &[&logits_s.detach().with_requires_grad(true)],
            cfg,
        )?;

        // Stochastic wrapper + invalid tau rejection
        let mut rng = Generator::new(321);
        let sampled_hard = gumbel_softmax(&logits_s.detach(), 0.7, true, -1, &mut rng)?;
        assert_close_f64(
            "stochastic_hard_sums",
            &sampled_hard.sum_dim(-1, false)?.to_f64_vec()?,
            &[1.0, 1.0],
            1e-14,
        );
        assert!(matches!(
            gumbel_softmax(&logits_s.detach(), 0.0, false, -1, &mut rng),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            gumbel_softmax(&logits_s.detach(), -1.0, true, -1, &mut rng),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn batched_multivariate_normal_and_f32_parity() -> FireResult<()> {
        // Batched [2, 3] loc broadcasted with shared [3, 3] cov
        let loc = Tensor::from_f32(&[0.0, 1.0, -1.0, 2.0, 0.5, 0.0], &[2, 3], Device::Cpu)?;
        let cov = Tensor::from_f32(
            &[2.0, 0.4, 0.0, 0.4, 1.5, 0.2, 0.0, 0.2, 1.0],
            &[3, 3],
            Device::Cpu,
        )?;
        let mvn = MultivariateNormal::from_covariance_matrix(loc, cov)?;
        assert_eq!(mvn.batch_shape(), &[2]);
        assert_eq!(mvn.event_shape(), &[3]);
        assert_eq!(mvn.entropy()?.dims(), &[2]);

        let mut rng = Generator::new(88);
        let samples = mvn.rsample(&[5], &mut rng)?;
        assert_eq!(samples.dims(), &[5, 2, 3]);
        let lp = mvn.log_prob(&samples)?;
        assert_eq!(lp.dims(), &[5, 2]);
        assert!(lp.to_f64_vec()?.iter().all(|v| v.is_finite()));
        Ok(())
    }
}
