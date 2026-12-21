use fire_tensor::{no_grad, Tensor};
use fire_types::{with_default_generator, DType, Device, FireError, FireResult, Generator};

use super::validate_float_tensor;
use crate::linear::Linear;
use crate::module::Module;

/// Exact PyTorch SELU negative saturation fixed point (`-SELU_ALPHA * SELU_SCALE`).
const ALPHA_DROPOUT_PRIME: f64 = -1.758_099_340_847_376_6;

fn validate_dropout_p(op: &str, p: f64) -> FireResult<()> {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dropout probability p must be in [0.0, 1.0], got {p}"
        )));
    }
    Ok(())
}

fn with_rng<R, F>(gen: Option<&mut Generator>, f: F) -> FireResult<R>
where
    F: FnOnce(&mut Generator) -> FireResult<R>,
{
    match gen {
        Some(g) => f(g),
        None => with_default_generator(f),
    }
}

#[inline]
fn next_uniform_01_f64(rng: &mut Generator) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn f64_vec_to_tensor(
    vals: &[f64],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    match dtype {
        DType::F64 => Tensor::from_f64(vals, shape, device),
        DType::F32 => {
            let f32s: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
            Tensor::from_f32(&f32s, shape, device)
        }
        other => {
            let t = Tensor::from_f64(vals, shape, Device::Cpu)?.to_dtype(other)?;
            if device == Device::Cpu {
                Ok(t)
            } else {
                t.to_device(device)
            }
        }
    }
}

/// Applies channel-wise self-normalizing SELU alpha dropout matching
/// `torch.nn.functional.feature_alpha_dropout`.
///
/// Drops entire feature channels of shape `[N, C, 1, ...]` with probability `p`, replacing
/// dropped channels with `alpha = -1.7580993408473766` and applying the affine rescaling
/// `a = (q + alpha^2 * q * p)^(-0.5)`, `b = -a * (1 - q) * alpha` where `q = 1 - p` so that
/// zero mean and unit variance are preserved.
pub fn feature_alpha_dropout(x: &Tensor, p: f64, training: bool) -> FireResult<Tensor> {
    feature_alpha_dropout_with_gen(x, p, training, None)
}

/// Applies [`feature_alpha_dropout`] using an explicit optional [`Generator`] (or the global
/// default generator when `gen` is `None`).
pub fn feature_alpha_dropout_with_gen(
    x: &Tensor,
    p: f64,
    training: bool,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    validate_float_tensor("feature_alpha_dropout", x)?;
    validate_dropout_p("feature_alpha_dropout", p)?;
    if !training || p == 0.0 || x.numel() == 0 {
        return Ok(x.clone());
    }
    if p == 1.0 {
        let zeros = Tensor::zeros_like(x)?;
        return x.mul(&zeros);
    }
    let rank = x.rank();
    if rank < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "feature_alpha_dropout requires input with rank >= 2 ([N, C, ...]), got {}",
            x.shape()
        )));
    }

    let mut mask_shape = Vec::with_capacity(rank);
    mask_shape.push(x.dims()[0]);
    mask_shape.push(x.dims()[1]);
    mask_shape.resize(rank, 1);

    if x.device() == Device::Meta {
        let mask = Tensor::zeros(&mask_shape, x.dtype(), Device::Meta)?;
        return x.mul(&mask);
    }

    let q = 1.0 - p;
    let alpha = ALPHA_DROPOUT_PRIME;
    let a = (q + alpha * alpha * q * p).powf(-0.5);
    let b = -a * (1.0 - q) * alpha;
    let drop_shift = a * alpha + b;

    let num_channels = x.dims()[0].checked_mul(x.dims()[1]).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "feature_alpha_dropout: channel count overflow for shape {}",
            x.shape()
        ))
    })?;

    let (scale_vals, shift_vals) = with_rng(gen, |rng| {
        let mut sv = Vec::with_capacity(num_channels);
        let mut bv = Vec::with_capacity(num_channels);
        for _ in 0..num_channels {
            if next_uniform_01_f64(rng) >= p {
                sv.push(a);
                bv.push(b);
            } else {
                sv.push(0.0);
                bv.push(drop_shift);
            }
        }
        Ok((sv, bv))
    })?;

    let (scale_t, shift_t) = no_grad(|| -> FireResult<(Tensor, Tensor)> {
        Ok((
            f64_vec_to_tensor(&scale_vals, &mask_shape, x.dtype(), x.device())?,
            f64_vec_to_tensor(&shift_vals, &mask_shape, x.dtype(), x.device())?,
        ))
    })?;
    x.mul(&scale_t)?.add(&shift_t)
}

/// Channel-wise self-normalizing SELU alpha dropout layer matching `torch.nn.FeatureAlphaDropout`.
#[derive(Debug, Clone)]
pub struct FeatureAlphaDropout {
    pub p: f64,
    pub training: bool,
}

impl FeatureAlphaDropout {
    /// Exact PyTorch SELU negative saturation fixed point (`-SELU_ALPHA * SELU_SCALE`).
    pub const ALPHA: f64 = ALPHA_DROPOUT_PRIME;

    /// Creates a `FeatureAlphaDropout` layer with drop probability `p` in `[0.0, 1.0]`
    /// (PyTorch default `0.5`).
    pub fn new(p: f64) -> FireResult<Self> {
        validate_dropout_p("FeatureAlphaDropout", p)?;
        Ok(Self { p, training: true })
    }

    /// Returns the configured drop probability `p`.
    #[inline]
    pub fn p(&self) -> f64 {
        self.p
    }

    /// Sets training (`true`) or evaluation (`false`) mode.
    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    /// Sets evaluation mode (`training = false`).
    pub fn eval(&mut self) {
        self.training = false;
    }

    /// Returns `true` when in training mode.
    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }

    /// Applies channel-wise self-normalizing alpha dropout to `x`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        feature_alpha_dropout(x, self.p, self.training)
    }
}

impl Default for FeatureAlphaDropout {
    fn default() -> Self {
        Self {
            p: 0.5,
            training: true,
        }
    }
}

impl Module for FeatureAlphaDropout {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        FeatureAlphaDropout::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Differentiable parameter transform applied dynamically before module forward passes,
/// mirroring `torch.nn.utils.parametrize`.
pub trait Parametrization: Send + Sync {
    /// Transforms `original` into the effective parameter tensor used during `forward`.
    fn forward(&self, original: &Tensor) -> FireResult<Tensor>;
}

/// Elementwise affine parametrization computing `original * scale + bias`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffineParametrization {
    pub scale: f64,
    pub bias: f64,
}

impl AffineParametrization {
    /// Creates an affine parametrization `w' = w * scale + bias`.
    #[inline]
    pub fn new(scale: f64, bias: f64) -> Self {
        Self { scale, bias }
    }
}

impl Parametrization for AffineParametrization {
    fn forward(&self, original: &Tensor) -> FireResult<Tensor> {
        let scaled = if self.scale == 1.0 {
            original.clone()
        } else {
            let scale_t =
                Tensor::full_with_dtype(&[], self.scale, original.dtype(), original.device())?;
            original.mul(&scale_t)?
        };
        if self.bias == 0.0 {
            Ok(scaled)
        } else {
            let bias_t = Tensor::full_with_dtype(&[], self.bias, scaled.dtype(), scaled.device())?;
            scaled.add(&bias_t)
        }
    }
}

/// Lightweight wrapper around [`Linear`] supporting dynamically composed weight parametrizations
/// (`torch.nn.utils.parametrize.register_parametrization` / `remove_parametrizations` semantics).
pub struct ParametrizedLinear {
    base: Linear,
    weight_parametrizations: Vec<Box<dyn Parametrization>>,
}

impl std::fmt::Debug for ParametrizedLinear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParametrizedLinear")
            .field("base", &self.base)
            .field(
                "weight_parametrizations",
                &self.weight_parametrizations.len(),
            )
            .finish()
    }
}

impl ParametrizedLinear {
    /// Wraps `base` with an initially empty weight parametrization chain.
    #[inline]
    pub fn new(base: Linear) -> Self {
        Self {
            base,
            weight_parametrizations: Vec::new(),
        }
    }

    /// Appends a parametrization to the weight transform chain (applied in registration order).
    pub fn register_weight_parametrization(&mut self, p: impl Parametrization + 'static) {
        self.weight_parametrizations.push(Box::new(p));
    }

    /// Returns `true` when at least one weight parametrization is currently registered.
    #[inline]
    pub fn is_parametrized(&self) -> bool {
        !self.weight_parametrizations.is_empty()
    }

    /// Evaluates all registered weight parametrizations in order on `self.base.weight()`.
    pub fn effective_weight(&self) -> FireResult<Tensor> {
        let mut weight = self.base.weight().clone();
        for p in &self.weight_parametrizations {
            weight = p.forward(&weight)?;
        }
        Ok(weight)
    }

    /// Projects `x [..., in_features]` using [`Self::effective_weight`] and the optional bias.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let eff_w = self.effective_weight()?;
        if eff_w.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "ParametrizedLinear effective weight must be 2D [out_f, in_f], got {}",
                eff_w.shape()
            )));
        }
        let out_features = eff_w.dims()[0];
        let in_features = eff_w.dims()[1];
        if x.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "ParametrizedLinear expects rank >= 2 input [..., {in_features}], got {}",
                x.shape()
            )));
        }
        let last_dim = x.dims()[x.rank() - 1];
        if last_dim != in_features {
            return Err(FireError::ShapeMismatch(format!(
                "ParametrizedLinear input trailing dim {last_dim} does not match in_features {in_features}"
            )));
        }
        if x.device() != eff_w.device() {
            return Err(FireError::DeviceMismatch(format!(
                "ParametrizedLinear input on {} does not match weight on {}",
                x.device(),
                eff_w.device()
            )));
        }

        let add_bias = |y: Tensor, b: &Tensor| -> FireResult<Tensor> {
            if fire_tensor::is_autocast_enabled()
                && b.dtype() == DType::F32
                && matches!(y.dtype(), DType::BF16 | DType::F16)
            {
                let b_cast = b.to_dtype(y.dtype())?;
                y.add(&b_cast)
            } else {
                y.add(b)
            }
        };

        let wt = eff_w.t()?;
        if x.rank() == 2 {
            let y = x.matmul(&wt)?;
            return match self.base.bias() {
                Some(b) => add_bias(y, b),
                None => Ok(y),
            };
        }

        let leading = &x.dims()[..x.rank() - 1];
        let rows: usize = leading.iter().copied().product();
        let x2d = x.reshape(&[rows, in_features])?;
        let mut y2d = x2d.matmul(&wt)?;
        if let Some(b) = self.base.bias() {
            y2d = add_bias(y2d, b)?;
        }
        let mut out_dims = Vec::with_capacity(x.rank());
        out_dims.extend_from_slice(leading);
        out_dims.push(out_features);
        y2d.reshape(&out_dims)
    }

    /// Removes all weight parametrizations.
    ///
    /// If `leave_parametrized` is `true`, replaces `self.base`'s weight with
    /// `self.effective_weight()?.detach()` (preserving `requires_grad`) before clearing the chain.
    /// Otherwise restores the original unparametrized weight and clears the chain.
    pub fn remove_weight_parametrizations(&mut self, leave_parametrized: bool) -> FireResult<()> {
        if self.weight_parametrizations.is_empty() {
            return Ok(());
        }
        if leave_parametrized {
            let req_grad = self.base.weight().requires_grad();
            let eff = no_grad(|| self.effective_weight())?.detach();
            let materialized = if req_grad {
                eff.with_requires_grad(true)
            } else {
                eff
            };
            self.base = Linear::from_weights(materialized, self.base.bias().cloned())?;
        }
        self.weight_parametrizations.clear();
        Ok(())
    }

    /// Consumes the wrapper and returns the underlying [`Linear`] layer.
    #[inline]
    pub fn into_inner(self) -> Linear {
        self.base
    }

    /// Returns a shared reference to the underlying [`Linear`] layer.
    #[inline]
    pub fn linear(&self) -> &Linear {
        &self.base
    }
}

impl Module for ParametrizedLinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ParametrizedLinear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.base.parameters()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.base.named_parameters()
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.base.to_device_dtype(device, dtype)
    }
}
