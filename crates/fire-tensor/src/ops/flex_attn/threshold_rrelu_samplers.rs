//! Differentiable `threshold` / `rrelu` activations, `binomial` / `poisson` samplers, and shared
//! RNG / tensor-encoding helpers.

use std::sync::Arc;

use fire_backend::cpu::special_ops::lgamma_f64;
use fire_backend::dispatch_flex_sparse;
use fire_backend::StorageBuffer;
use fire_types::{with_default_generator, DType, Device, FireError, FireResult, Generator, Shape};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::tensor::factories::encode_scalar;
use crate::tensor::{checked_byte_len, Tensor};

pub(super) fn with_opt_generator<R>(
    generator: Option<&mut Generator>,
    f: impl FnOnce(&mut Generator) -> FireResult<R>,
) -> FireResult<R> {
    match generator {
        Some(rng) => f(rng),
        None => with_default_generator(f),
    }
}

#[inline]
fn uniform_01_f64(rng: &mut Generator) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn uniform_open_01_f64(rng: &mut Generator) -> f64 {
    (((rng.next_u64() >> 12) as f64) + 0.5) * (1.0 / ((1u64 << 52) as f64))
}

#[inline]
fn normal_f64(rng: &mut Generator) -> f64 {
    let u1 = uniform_open_01_f64(rng);
    let u2 = uniform_01_f64(rng);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

pub(super) fn f64_vec_to_tensor(
    vals: &[f64],
    dims: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let shape = Shape::try_new(dims)?;
    let byte_len = checked_byte_len(shape.numel(), dtype)?;
    if device == Device::Meta {
        let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
        return Ok(Tensor::from_storage_buffer(buf, shape, dtype));
    }
    let mut bytes = Vec::with_capacity(byte_len);
    for &v in vals {
        let (pat, width) = encode_scalar(v, dtype);
        bytes.extend_from_slice(&pat[..width]);
    }
    Tensor::from_bytes(&bytes, dims, dtype, device)
}

/// Marsaglia & Tsang (2000) exact standard Gamma(`shape`, scale = 1) sampler.
fn sample_standard_gamma_f64(shape: f64, rng: &mut Generator) -> f64 {
    if shape < 1.0 {
        let g = sample_standard_gamma_f64(shape + 1.0, rng);
        let u = uniform_open_01_f64(rng);
        return g * u.powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = normal_f64(rng);
        let v_root = 1.0 + c * x;
        if v_root <= 0.0 {
            continue;
        }
        let v = v_root * v_root * v_root;
        let u = uniform_open_01_f64(rng);
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return d * v;
        }
        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

#[inline]
fn sample_beta_f64(a: f64, b: f64, rng: &mut Generator) -> f64 {
    let g1 = sample_standard_gamma_f64(a, rng);
    let g2 = sample_standard_gamma_f64(b, rng);
    g1 / (g1 + g2)
}

/// Exact `Binomial(n, p)` sampler: direct Bernoulli sum for small `n <= 32` and exact
/// `O(log n)` Beta order-statistic splitting for large `n`.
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

/// Exact `Poisson(rate)` sampler using Knuth (`rate < 10`), Hörmann PTRS (`10 <= rate < 1e12`),
/// and normal approximation (`rate >= 1e12`).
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
    if rate >= 1e12 {
        return (rate + rate.sqrt() * normal_f64(rng)).max(0.0).floor();
    }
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

struct ThresholdBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    threshold: f64,
}

impl GradNode for ThresholdBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let x = saved_x.check_and_get()?;
        if is_grad_enabled() {
            let mask = no_grad(|| x.le_scalar(self.threshold))?;
            let zero = Tensor::zeros_like(grad_output)?;
            return Ok(vec![Some(Tensor::where_cond(&mask, &zero, grad_output)?)]);
        }
        let buf = Tensor::with_two_views(grad_output, x, |vgo, vx| {
            dispatch_flex_sparse::run_threshold_bwd(vgo, vx, self.threshold)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            buf,
            x.shape().clone(),
            x.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Elementwise `threshold(x, threshold, value)` (`x <= threshold ? value : x`) with full autograd,
/// matching `torch.nn.functional.threshold`.
pub fn threshold(input: &Tensor, threshold: f64, value: f64) -> FireResult<Tensor> {
    validate_float_dtype("threshold", input)?;
    if !threshold.is_finite() || !value.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "threshold: threshold ({threshold}) and value ({value}) must be finite"
        )));
    }
    let out_buf =
        input.with_view(|vx| dispatch_flex_sparse::run_threshold_fwd(vx, threshold, value))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && input.requires_grad() {
        Some(Arc::new(ThresholdBackward {
            state: SavedSlot::new((input.clone(), SavedTensor::save(input)?)),
            threshold,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        input.shape().clone(),
        input.dtype(),
        grad_fn,
    ))
}

/// In-place `threshold_(input, threshold, value)` with version bump and autograd leaf guards.
pub fn threshold_(input: &Tensor, threshold_val: f64, value: f64) -> FireResult<()> {
    input.ensure_inplace_allowed("threshold_")?;
    let out = no_grad(|| threshold(input, threshold_val, value))?;
    input.copy_(&out)
}

struct RreluBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for RreluBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x, saved_noise) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let x = saved_x.check_and_get()?;
        let noise = saved_noise.check_and_get()?;
        if is_grad_enabled() {
            let pos = no_grad(|| x.gt_scalar(0.0))?;
            return Ok(vec![Some(Tensor::where_cond(
                &pos,
                grad_output,
                &grad_output.mul(noise)?,
            )?)]);
        }
        let buf = Tensor::with_three_views(grad_output, x, noise, |vgo, vx, vn| {
            dispatch_flex_sparse::run_rrelu_bwd(vgo, vx, vn)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            buf,
            x.shape().clone(),
            x.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Randomized Leaky ReLU matching `torch.nn.functional.rrelu`.
///
/// During training (`training == true`), negative entries are scaled by per-element uniform noise
/// in `[lower, upper)`. During evaluation (`training == false`), uses midpoint slope
/// `(lower + upper) / 2`.
pub fn rrelu(
    input: &Tensor,
    lower: f64,
    upper: f64,
    training: bool,
    generator: Option<&mut Generator>,
) -> FireResult<Tensor> {
    validate_float_dtype("rrelu", input)?;
    if !lower.is_finite() || !upper.is_finite() || lower > upper {
        return Err(FireError::InvalidArgument(format!(
            "rrelu: requires finite lower <= upper, got lower={lower}, upper={upper}"
        )));
    }
    let noise = no_grad(|| -> FireResult<Tensor> {
        if !training || input.numel() == 0 || input.device() == Device::Meta || lower == upper {
            let mid = 0.5 * (lower + upper);
            return Tensor::full_like(input, mid);
        }
        let span = upper - lower;
        let vals = with_opt_generator(generator, |rng| {
            let mut out = Vec::with_capacity(input.numel());
            for _ in 0..input.numel() {
                out.push(lower + uniform_01_f64(rng) * span);
            }
            Ok(out)
        })?;
        f64_vec_to_tensor(&vals, input.dims(), input.dtype(), input.device())
    })?;

    let out_buf = Tensor::with_two_views(input, &noise, |vx, vn| {
        dispatch_flex_sparse::run_rrelu_fwd(vx, vn)
    })?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && input.requires_grad() {
        Some(Arc::new(RreluBackward {
            state: SavedSlot::new((
                input.clone(),
                SavedTensor::save(input)?,
                SavedTensor::save(&noise)?,
            )),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        input.shape().clone(),
        input.dtype(),
        grad_fn,
    ))
}

/// In-place `rrelu_(input, lower, upper, training, generator)` with version bump and leaf guards.
pub fn rrelu_(
    input: &Tensor,
    lower: f64,
    upper: f64,
    training: bool,
    generator: Option<&mut Generator>,
) -> FireResult<()> {
    input.ensure_inplace_allowed("rrelu_")?;
    let out = no_grad(|| rrelu(input, lower, upper, training, generator))?;
    input.copy_(&out)
}

/// Draws independent `Binomial(count, prob)` samples elementwise (broadcasting `count` and `prob`),
/// matching `torch.binomial`.
pub fn binomial(
    count: &Tensor,
    prob: &Tensor,
    generator: Option<&mut Generator>,
) -> FireResult<Tensor> {
    validate_same_device("binomial", count, prob)?;
    validate_float_dtype("binomial", count)?;
    validate_float_dtype("binomial", prob)?;
    validate_same_dtype("binomial", count, prob)?;

    let out_shape = Shape::broadcast(count.shape(), prob.shape())?;
    let dev = count.device();
    let dtype = count.dtype();
    if dev == Device::Meta || out_shape.numel() == 0 {
        return Tensor::zeros(out_shape.dims(), dtype, dev);
    }

    crate::record_host_fallback(dev);
    let c_exp = no_grad(|| {
        if count.shape() == &out_shape {
            Ok(count.clone())
        } else {
            count.expand(out_shape.dims())
        }
    })?;
    let p_exp = no_grad(|| {
        if prob.shape() == &out_shape {
            Ok(prob.clone())
        } else {
            prob.expand(out_shape.dims())
        }
    })?;
    let c_vals = c_exp.to_f64_vec()?;
    let p_vals = p_exp.to_f64_vec()?;

    let samples = with_opt_generator(generator, |rng| {
        let mut out = Vec::with_capacity(c_vals.len());
        for (&cf, &pf) in c_vals.iter().zip(&p_vals) {
            if !cf.is_finite() || cf < 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "binomial: count must be finite and >= 0, got {cf}"
                )));
            }
            if !pf.is_finite() || !(0.0..=1.0).contains(&pf) {
                return Err(FireError::InvalidArgument(format!(
                    "binomial: prob must be in [0, 1], got {pf}"
                )));
            }
            let sample = if pf == 0.0 {
                0.0
            } else if pf == 1.0 {
                cf.floor()
            } else if cf >= (1u64 << 53) as f64 {
                (cf * pf + cf.sqrt() * (pf * (1.0 - pf)).sqrt() * normal_f64(rng))
                    .round()
                    .clamp(0.0, cf)
            } else {
                let n = cf.floor() as u64;
                sample_binomial_f64(n, pf, rng)
            };
            out.push(sample);
        }
        Ok(out)
    })?;
    f64_vec_to_tensor(&samples, out_shape.dims(), dtype, dev)
}

/// Draws independent `Poisson(rates)` samples elementwise, matching `torch.poisson`.
pub fn poisson(rates: &Tensor, generator: Option<&mut Generator>) -> FireResult<Tensor> {
    validate_float_dtype("poisson", rates)?;
    let dev = rates.device();
    let dtype = rates.dtype();
    if dev == Device::Meta || rates.numel() == 0 {
        return Tensor::zeros(rates.dims(), dtype, dev);
    }

    crate::record_host_fallback(dev);
    let rate_vals = rates.to_f64_vec()?;
    let samples = with_opt_generator(generator, |rng| {
        let mut out = Vec::with_capacity(rate_vals.len());
        for &r in &rate_vals {
            if !r.is_finite() || r < 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "poisson: rate must be finite and >= 0, got {r}"
                )));
            }
            out.push(sample_poisson_f64(r, rng));
        }
        Ok(out)
    })?;
    f64_vec_to_tensor(&samples, rates.dims(), dtype, dev)
}

impl Tensor {
    /// Elementwise `threshold(self, threshold, value)`, matching `torch.nn.functional.threshold`.
    pub fn threshold(&self, thresh: f64, value: f64) -> FireResult<Self> {
        threshold(self, thresh, value)
    }

    /// In-place `threshold_(threshold, value)`.
    pub fn threshold_(&self, thresh: f64, value: f64) -> FireResult<()> {
        threshold_(self, thresh, value)
    }

    /// Randomized Leaky ReLU matching `torch.nn.functional.rrelu`.
    pub fn rrelu(
        &self,
        lower: f64,
        upper: f64,
        training: bool,
        generator: Option<&mut Generator>,
    ) -> FireResult<Self> {
        rrelu(self, lower, upper, training, generator)
    }

    /// In-place `rrelu_(lower, upper, training, generator)`.
    pub fn rrelu_(
        &self,
        lower: f64,
        upper: f64,
        training: bool,
        generator: Option<&mut Generator>,
    ) -> FireResult<()> {
        rrelu_(self, lower, upper, training, generator)
    }

    /// Elementwise `Poisson(self)` sampler matching `torch.poisson`.
    pub fn poisson(&self, generator: Option<&mut Generator>) -> FireResult<Self> {
        poisson(self, generator)
    }
}
