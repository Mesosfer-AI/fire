//! Wave 9 vision, metric/NLL loss, 1D/3D pooling/unpooling, 3D normalization,
//! channel/self-normalizing dropout, and structural `Module` layers matching PyTorch 2.14.1.
//!
//! Includes 28 `nn` modules:
//! - Metric & NLL losses: [`CosineSimilarity`], [`PairwiseDistance`], [`TripletMarginLoss`],
//!   [`MarginRankingLoss`], [`HingeEmbeddingLoss`], [`PoissonNLLLoss`], [`GaussianNLLLoss`].
//! - 1D/3D pooling & unpooling: [`MaxPool1d`], [`AvgPool1d`], [`AdaptiveAvgPool1d`],
//!   [`AdaptiveMaxPool1d`], [`MaxPool3d`], [`AvgPool3d`], [`AdaptiveAvgPool3d`],
//!   [`AdaptiveMaxPool3d`], [`MaxUnpool2d`].
//! - 3D norms & vision structural: [`BatchNorm3d`], [`InstanceNorm3d`], [`LocalResponseNorm`],
//!   [`ChannelShuffle`].
//! - Channel & self-normalizing dropouts: [`Dropout1d`], [`Dropout2d`], [`Dropout3d`],
//!   [`AlphaDropout`].
//! - Structural modules: [`Bilinear`], [`Flatten`], [`Unflatten`], [`Identity`].

use std::fmt;
use std::sync::Mutex;

pub use fire_backend::LossReduction;
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

use crate::module::{convert_tensor, Module};

// ============================================================================
// Shared validation & dropout helpers
// ============================================================================

fn reject_batch_mean(op: &str, reduction: LossReduction) -> FireResult<()> {
    if reduction == LossReduction::BatchMean {
        return Err(FireError::InvalidArgument(format!(
            "{op}: LossReduction::BatchMean is not supported"
        )));
    }
    Ok(())
}

fn validate_float_tensor(op: &str, x: &Tensor) -> FireResult<()> {
    if !x.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: expected floating-point dtype, got {}",
            x.dtype()
        )));
    }
    Ok(())
}

fn validate_dropout_prob(op: &str, p: f32) -> FireResult<()> {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(FireError::InvalidArgument(format!(
            "{op} probability p must be in [0.0, 1.0], got {p}"
        )));
    }
    Ok(())
}

fn validate_1d_channel_tensor(
    op: &str,
    name: &str,
    t: &Tensor,
    num_features: usize,
    expected_dev: Option<Device>,
) -> FireResult<()> {
    if !t.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op} {name} requires floating-point dtype, got {}",
            t.dtype()
        )));
    }
    if t.rank() != 1 || t.dims()[0] != num_features {
        return Err(FireError::ShapeMismatch(format!(
            "{op} {name} expected shape [{num_features}], got {}",
            t.shape()
        )));
    }
    if let Some(dev) = expected_dev {
        if t.device() != dev {
            return Err(FireError::DeviceMismatch(format!(
                "{op} {name} on {} differs from expected device {dev}",
                t.device()
            )));
        }
    }
    Ok(())
}

/// Shared channel-wise inverted dropout over `spatial_dims` trailing axes (`1`, `2`, or `3`).
///
/// Supports both unbatched `[C, S...]` and batched `[N, C, S...]` inputs on CPU, iGPU
/// (`cpu_fallback_ops == 0`), and `Meta`.
fn channel_dropout_forward(
    op: &str,
    spatial_dims: usize,
    p: f32,
    training: bool,
    rng: &Mutex<Generator>,
    x: &Tensor,
) -> FireResult<Tensor> {
    validate_float_tensor(op, x)?;
    let rank = x.rank();
    let min_rank = spatial_dims + 1;
    let max_rank = spatial_dims + 2;
    if rank < min_rank || rank > max_rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op} expects {min_rank}D or {max_rank}D input, got {}",
            x.shape()
        )));
    }
    if !training || p == 0.0 || x.numel() == 0 {
        return Ok(x.clone());
    }
    if p == 1.0 {
        let zeros = Tensor::zeros(x.dims(), x.dtype(), x.device())?;
        return x.mul(&zeros);
    }

    let prefix_len = rank - spatial_dims;
    let mut mask_shape = Vec::with_capacity(rank);
    mask_shape.extend_from_slice(&x.dims()[..prefix_len]);
    mask_shape.resize(rank, 1);

    if x.device() == Device::Meta {
        let mask = Tensor::zeros(&mask_shape, x.dtype(), Device::Meta)?;
        return x.mul(&mask);
    }

    let num_channels: usize = x.dims()[..prefix_len].iter().copied().product();
    let dtype = x.dtype();
    let device = x.device();

    let mask = if dtype == DType::F64 {
        let scale = 1.0 / (1.0 - f64::from(p));
        let vals = {
            let mut gen = rng.lock().unwrap_or_else(|e| e.into_inner());
            let mut v = Vec::with_capacity(num_channels);
            for _ in 0..num_channels {
                v.push(if gen.next_uniform_f32(0.0, 1.0) >= p {
                    scale
                } else {
                    0.0
                });
            }
            v
        };
        no_grad(|| Tensor::from_f64(&vals, &mask_shape, device))?
    } else {
        let scale = 1.0f32 / (1.0f32 - p);
        let vals = {
            let mut gen = rng.lock().unwrap_or_else(|e| e.into_inner());
            let mut v = Vec::with_capacity(num_channels);
            for _ in 0..num_channels {
                v.push(if gen.next_uniform_f32(0.0, 1.0) >= p {
                    scale
                } else {
                    0.0
                });
            }
            v
        };
        no_grad(|| -> FireResult<Tensor> {
            let m = Tensor::from_f32(&vals, &mask_shape, device)?;
            if dtype == DType::F32 {
                Ok(m)
            } else {
                m.to_dtype(dtype)
            }
        })?
    };

    x.mul(&mask)
}

// ============================================================================
// 1. Metric & NLL Losses (7 modules)
// ============================================================================

/// Cosine similarity between two tensors along `dim`, matching `torch.nn.CosineSimilarity`.
#[derive(Debug, Clone)]
pub struct CosineSimilarity {
    pub dim: isize,
    pub eps: f64,
    training: bool,
}

impl CosineSimilarity {
    /// Creates a `CosineSimilarity` module reducing along `dim` with clamp floor `eps >= 0`.
    pub fn new(dim: isize, eps: f64) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "CosineSimilarity eps must be finite and >= 0, got {eps}"
            )));
        }
        Ok(Self {
            dim,
            eps,
            training: true,
        })
    }

    /// Computes cosine similarity between `x1` and `x2` along `self.dim`.
    pub fn forward(&self, x1: &Tensor, x2: &Tensor) -> FireResult<Tensor> {
        x1.cosine_similarity(x2, self.dim, self.eps)
    }
}

impl Default for CosineSimilarity {
    fn default() -> Self {
        Self {
            dim: 1,
            eps: 1e-8,
            training: true,
        }
    }
}

impl Module for CosineSimilarity {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "CosineSimilarity requires (x1, x2); call CosineSimilarity::forward(&x1, &x2)".into(),
        ))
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

/// Pairwise `L_p` distance matching `torch.nn.PairwiseDistance`.
#[derive(Debug, Clone)]
pub struct PairwiseDistance {
    pub p: f64,
    pub eps: f64,
    pub keepdim: bool,
    training: bool,
}

impl PairwiseDistance {
    /// Creates a `PairwiseDistance` module with norm degree `p`, stability term `eps`, and `keepdim`.
    pub fn new(p: f64, eps: f64, keepdim: bool) -> FireResult<Self> {
        if p.is_nan() {
            return Err(FireError::InvalidArgument(
                "PairwiseDistance p must not be NaN".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "PairwiseDistance eps must be finite and >= 0, got {eps}"
            )));
        }
        Ok(Self {
            p,
            eps,
            keepdim,
            training: true,
        })
    }

    /// Computes pairwise `L_p` distance between `x1` and `x2`.
    pub fn forward(&self, x1: &Tensor, x2: &Tensor) -> FireResult<Tensor> {
        x1.pairwise_distance(x2, self.p, self.eps, self.keepdim)
    }
}

impl Default for PairwiseDistance {
    fn default() -> Self {
        Self {
            p: 2.0,
            eps: 1e-6,
            keepdim: false,
            training: true,
        }
    }
}

impl Module for PairwiseDistance {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "PairwiseDistance requires (x1, x2); call PairwiseDistance::forward(&x1, &x2)".into(),
        ))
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

/// Triplet margin metric loss matching `torch.nn.TripletMarginLoss`.
#[derive(Debug, Clone)]
pub struct TripletMarginLoss {
    pub margin: f64,
    pub p: f64,
    pub eps: f64,
    pub swap: bool,
    pub reduction: LossReduction,
    training: bool,
}

impl TripletMarginLoss {
    /// Creates a `TripletMarginLoss` module.
    pub fn new(
        margin: f64,
        p: f64,
        eps: f64,
        swap: bool,
        reduction: LossReduction,
    ) -> FireResult<Self> {
        if !margin.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "TripletMarginLoss margin must be finite, got {margin}"
            )));
        }
        if p.is_nan() {
            return Err(FireError::InvalidArgument(
                "TripletMarginLoss p must not be NaN".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "TripletMarginLoss eps must be finite and >= 0, got {eps}"
            )));
        }
        reject_batch_mean("TripletMarginLoss", reduction)?;
        Ok(Self {
            margin,
            p,
            eps,
            swap,
            reduction,
            training: true,
        })
    }

    /// Computes triplet margin loss for `(anchor, positive, negative)`.
    pub fn forward(
        &self,
        anchor: &Tensor,
        positive: &Tensor,
        negative: &Tensor,
    ) -> FireResult<Tensor> {
        anchor.triplet_margin_loss(
            positive,
            negative,
            self.margin,
            self.p,
            self.eps,
            self.swap,
            self.reduction,
        )
    }
}

impl Default for TripletMarginLoss {
    fn default() -> Self {
        Self {
            margin: 1.0,
            p: 2.0,
            eps: 1e-6,
            swap: false,
            reduction: LossReduction::Mean,
            training: true,
        }
    }
}

impl Module for TripletMarginLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "TripletMarginLoss requires (anchor, positive, negative); call TripletMarginLoss::forward(&anchor, &positive, &negative)".into(),
        ))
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

/// Margin ranking loss matching `torch.nn.MarginRankingLoss`.
#[derive(Debug, Clone)]
pub struct MarginRankingLoss {
    pub margin: f64,
    pub reduction: LossReduction,
    training: bool,
}

impl MarginRankingLoss {
    /// Creates a `MarginRankingLoss` module.
    pub fn new(margin: f64, reduction: LossReduction) -> FireResult<Self> {
        if !margin.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "MarginRankingLoss margin must be finite, got {margin}"
            )));
        }
        reject_batch_mean("MarginRankingLoss", reduction)?;
        Ok(Self {
            margin,
            reduction,
            training: true,
        })
    }

    /// Computes `max(0, -target * (input1 - input2) + margin)`.
    pub fn forward(&self, input1: &Tensor, input2: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        input1.margin_ranking_loss(input2, target, self.margin, self.reduction)
    }
}

impl Default for MarginRankingLoss {
    fn default() -> Self {
        Self {
            margin: 0.0,
            reduction: LossReduction::Mean,
            training: true,
        }
    }
}

impl Module for MarginRankingLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "MarginRankingLoss requires (input1, input2, target); call MarginRankingLoss::forward(&x1, &x2, &target)".into(),
        ))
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

/// Hinge embedding loss matching `torch.nn.HingeEmbeddingLoss`.
#[derive(Debug, Clone)]
pub struct HingeEmbeddingLoss {
    pub margin: f64,
    pub reduction: LossReduction,
    training: bool,
}

impl HingeEmbeddingLoss {
    /// Creates a `HingeEmbeddingLoss` module.
    pub fn new(margin: f64, reduction: LossReduction) -> FireResult<Self> {
        if !margin.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "HingeEmbeddingLoss margin must be finite, got {margin}"
            )));
        }
        reject_batch_mean("HingeEmbeddingLoss", reduction)?;
        Ok(Self {
            margin,
            reduction,
            training: true,
        })
    }

    /// Computes hinge embedding loss between `input` and `target` (`+1` or `-1`).
    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        input.hinge_embedding_loss(target, self.margin, self.reduction)
    }
}

impl Default for HingeEmbeddingLoss {
    fn default() -> Self {
        Self {
            margin: 1.0,
            reduction: LossReduction::Mean,
            training: true,
        }
    }
}

impl Module for HingeEmbeddingLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "HingeEmbeddingLoss requires (input, target); call HingeEmbeddingLoss::forward(&input, &target)".into(),
        ))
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

/// Negative log-likelihood loss with Poisson target distribution matching `torch.nn.PoissonNLLLoss`.
#[derive(Debug, Clone)]
pub struct PoissonNLLLoss {
    pub log_input: bool,
    pub full: bool,
    pub eps: f64,
    pub reduction: LossReduction,
    training: bool,
}

impl PoissonNLLLoss {
    /// Creates a `PoissonNLLLoss` module.
    pub fn new(
        log_input: bool,
        full: bool,
        eps: f64,
        reduction: LossReduction,
    ) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "PoissonNLLLoss eps must be finite and >= 0, got {eps}"
            )));
        }
        reject_batch_mean("PoissonNLLLoss", reduction)?;
        Ok(Self {
            log_input,
            full,
            eps,
            reduction,
            training: true,
        })
    }

    /// Computes Poisson NLL loss for `(input, target)`.
    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        input.poisson_nll_loss(target, self.log_input, self.full, self.eps, self.reduction)
    }
}

impl Default for PoissonNLLLoss {
    fn default() -> Self {
        Self {
            log_input: true,
            full: false,
            eps: 1e-8,
            reduction: LossReduction::Mean,
            training: true,
        }
    }
}

impl Module for PoissonNLLLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "PoissonNLLLoss requires (input, target); call PoissonNLLLoss::forward(&input, &target)".into(),
        ))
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

/// Gaussian negative log-likelihood loss matching `torch.nn.GaussianNLLLoss`.
#[derive(Debug, Clone)]
pub struct GaussianNLLLoss {
    pub full: bool,
    pub eps: f64,
    pub reduction: LossReduction,
    training: bool,
}

impl GaussianNLLLoss {
    /// Creates a `GaussianNLLLoss` module.
    pub fn new(full: bool, eps: f64, reduction: LossReduction) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "GaussianNLLLoss eps must be finite and >= 0, got {eps}"
            )));
        }
        reject_batch_mean("GaussianNLLLoss", reduction)?;
        Ok(Self {
            full,
            eps,
            reduction,
            training: true,
        })
    }

    /// Computes Gaussian NLL loss for `(input, target, var)`.
    pub fn forward(&self, input: &Tensor, target: &Tensor, var: &Tensor) -> FireResult<Tensor> {
        input.gaussian_nll_loss(target, var, self.full, self.eps, self.reduction)
    }
}

impl Default for GaussianNLLLoss {
    fn default() -> Self {
        Self {
            full: false,
            eps: 1e-6,
            reduction: LossReduction::Mean,
            training: true,
        }
    }
}

impl Module for GaussianNLLLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "GaussianNLLLoss requires (input, target, var); call GaussianNLLLoss::forward(&input, &target, &var)".into(),
        ))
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

// ============================================================================
// 2. 1D/3D Pooling & Unpooling (9 modules)
// ============================================================================

/// 1D max pooling matching `torch.nn.MaxPool1d`.
#[derive(Debug, Clone)]
pub struct MaxPool1d {
    pub kernel_size: usize,
    pub stride: Option<usize>,
    pub padding: usize,
    pub dilation: usize,
    pub ceil_mode: bool,
    training: bool,
}

impl MaxPool1d {
    /// Creates a `MaxPool1d` layer (`stride == None` defaults to `kernel_size`).
    pub fn new(
        kernel_size: usize,
        stride: Option<usize>,
        padding: usize,
        dilation: usize,
        ceil_mode: bool,
    ) -> FireResult<Self> {
        if kernel_size == 0 || stride == Some(0) || dilation == 0 {
            return Err(FireError::InvalidArgument(format!(
                "MaxPool1d requires kernel_size, stride, dilation > 0, got k={kernel_size}, s={stride:?}, d={dilation}"
            )));
        }
        Ok(Self {
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            training: true,
        })
    }

    /// Runs 1D max pooling on `[N, C, L]` or `[C, L]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.max_pool1d(
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.ceil_mode,
        )
    }

    /// Runs 1D max pooling returning `(values, argmax_indices)`.
    pub fn forward_with_indices(&self, x: &Tensor) -> FireResult<(Tensor, Tensor)> {
        x.max_pool1d_with_indices(
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.ceil_mode,
        )
    }
}

impl Module for MaxPool1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        MaxPool1d::forward(self, x)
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

/// 1D average pooling matching `torch.nn.AvgPool1d`.
#[derive(Debug, Clone)]
pub struct AvgPool1d {
    pub kernel_size: usize,
    pub stride: Option<usize>,
    pub padding: usize,
    pub ceil_mode: bool,
    pub count_include_pad: bool,
    training: bool,
}

impl AvgPool1d {
    /// Creates an `AvgPool1d` layer (`stride == None` defaults to `kernel_size`).
    pub fn new(
        kernel_size: usize,
        stride: Option<usize>,
        padding: usize,
        ceil_mode: bool,
        count_include_pad: bool,
    ) -> FireResult<Self> {
        if kernel_size == 0 || stride == Some(0) {
            return Err(FireError::InvalidArgument(format!(
                "AvgPool1d requires kernel_size, stride > 0, got k={kernel_size}, s={stride:?}"
            )));
        }
        Ok(Self {
            kernel_size,
            stride,
            padding,
            ceil_mode,
            count_include_pad,
            training: true,
        })
    }

    /// Runs 1D average pooling on `[N, C, L]` or `[C, L]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.avg_pool1d(
            self.kernel_size,
            self.stride,
            self.padding,
            self.ceil_mode,
            self.count_include_pad,
        )
    }
}

impl Module for AvgPool1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AvgPool1d::forward(self, x)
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

/// 1D adaptive average pooling matching `torch.nn.AdaptiveAvgPool1d`.
#[derive(Debug, Clone)]
pub struct AdaptiveAvgPool1d {
    pub output_size: usize,
    training: bool,
}

impl AdaptiveAvgPool1d {
    /// Creates an `AdaptiveAvgPool1d` module targeting `output_size`.
    pub fn new(output_size: usize) -> FireResult<Self> {
        if output_size == 0 {
            return Err(FireError::InvalidArgument(
                "AdaptiveAvgPool1d output_size must be > 0".into(),
            ));
        }
        Ok(Self {
            output_size,
            training: true,
        })
    }

    /// Runs 1D adaptive average pooling on `[N, C, L]` or `[C, L]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.adaptive_avg_pool1d(self.output_size)
    }
}

impl Module for AdaptiveAvgPool1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AdaptiveAvgPool1d::forward(self, x)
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

/// 1D adaptive max pooling matching `torch.nn.AdaptiveMaxPool1d`.
#[derive(Debug, Clone)]
pub struct AdaptiveMaxPool1d {
    pub output_size: usize,
    training: bool,
}

impl AdaptiveMaxPool1d {
    /// Creates an `AdaptiveMaxPool1d` module targeting `output_size`.
    pub fn new(output_size: usize) -> FireResult<Self> {
        if output_size == 0 {
            return Err(FireError::InvalidArgument(
                "AdaptiveMaxPool1d output_size must be > 0".into(),
            ));
        }
        Ok(Self {
            output_size,
            training: true,
        })
    }

    /// Runs 1D adaptive max pooling returning pooled values.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(x.adaptive_max_pool1d(self.output_size)?.0)
    }

    /// Runs 1D adaptive max pooling returning `(values, argmax_indices)`.
    pub fn forward_with_indices(&self, x: &Tensor) -> FireResult<(Tensor, Tensor)> {
        x.adaptive_max_pool1d(self.output_size)
    }
}

impl Module for AdaptiveMaxPool1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AdaptiveMaxPool1d::forward(self, x)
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

/// 3D max pooling matching `torch.nn.MaxPool3d`.
#[derive(Debug, Clone)]
pub struct MaxPool3d {
    pub kernel_size: [usize; 3],
    pub stride: Option<[usize; 3]>,
    pub padding: [usize; 3],
    pub dilation: [usize; 3],
    pub ceil_mode: bool,
    training: bool,
}

impl MaxPool3d {
    /// Creates a `MaxPool3d` layer (`stride == None` defaults to `kernel_size`).
    pub fn new(
        kernel_size: [usize; 3],
        stride: Option<[usize; 3]>,
        padding: [usize; 3],
        dilation: [usize; 3],
        ceil_mode: bool,
    ) -> FireResult<Self> {
        if kernel_size.contains(&0)
            || stride.is_some_and(|s| s.contains(&0))
            || dilation.contains(&0)
        {
            return Err(FireError::InvalidArgument(format!(
                "MaxPool3d requires kernel_size, stride, dilation > 0, got k={kernel_size:?}, s={stride:?}, d={dilation:?}"
            )));
        }
        Ok(Self {
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            training: true,
        })
    }

    /// Runs 3D max pooling on `[N, C, D, H, W]` or `[C, D, H, W]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.max_pool3d(
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.ceil_mode,
        )
    }

    /// Runs 3D max pooling returning `(values, argmax_indices)`.
    pub fn forward_with_indices(&self, x: &Tensor) -> FireResult<(Tensor, Tensor)> {
        x.max_pool3d_with_indices(
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.ceil_mode,
        )
    }
}

impl Module for MaxPool3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        MaxPool3d::forward(self, x)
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

/// 3D average pooling matching `torch.nn.AvgPool3d`.
#[derive(Debug, Clone)]
pub struct AvgPool3d {
    pub kernel_size: [usize; 3],
    pub stride: Option<[usize; 3]>,
    pub padding: [usize; 3],
    pub ceil_mode: bool,
    pub count_include_pad: bool,
    training: bool,
}

impl AvgPool3d {
    /// Creates an `AvgPool3d` layer (`stride == None` defaults to `kernel_size`).
    pub fn new(
        kernel_size: [usize; 3],
        stride: Option<[usize; 3]>,
        padding: [usize; 3],
        ceil_mode: bool,
        count_include_pad: bool,
    ) -> FireResult<Self> {
        if kernel_size.contains(&0) || stride.is_some_and(|s| s.contains(&0)) {
            return Err(FireError::InvalidArgument(format!(
                "AvgPool3d requires kernel_size, stride > 0, got k={kernel_size:?}, s={stride:?}"
            )));
        }
        Ok(Self {
            kernel_size,
            stride,
            padding,
            ceil_mode,
            count_include_pad,
            training: true,
        })
    }

    /// Runs 3D average pooling on `[N, C, D, H, W]` or `[C, D, H, W]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.avg_pool3d(
            self.kernel_size,
            self.stride,
            self.padding,
            self.ceil_mode,
            self.count_include_pad,
        )
    }
}

impl Module for AvgPool3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AvgPool3d::forward(self, x)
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

/// 3D adaptive average pooling matching `torch.nn.AdaptiveAvgPool3d`.
#[derive(Debug, Clone)]
pub struct AdaptiveAvgPool3d {
    pub output_size: [usize; 3],
    training: bool,
}

impl AdaptiveAvgPool3d {
    /// Creates an `AdaptiveAvgPool3d` module targeting `[out_d, out_h, out_w]`.
    pub fn new(output_size: [usize; 3]) -> FireResult<Self> {
        if output_size.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "AdaptiveAvgPool3d output_size must be > 0, got {output_size:?}"
            )));
        }
        Ok(Self {
            output_size,
            training: true,
        })
    }

    /// Runs 3D adaptive average pooling on `[N, C, D, H, W]` or `[C, D, H, W]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.adaptive_avg_pool3d(self.output_size)
    }
}

impl Module for AdaptiveAvgPool3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AdaptiveAvgPool3d::forward(self, x)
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

/// 3D adaptive max pooling matching `torch.nn.AdaptiveMaxPool3d`.
#[derive(Debug, Clone)]
pub struct AdaptiveMaxPool3d {
    pub output_size: [usize; 3],
    training: bool,
}

impl AdaptiveMaxPool3d {
    /// Creates an `AdaptiveMaxPool3d` module targeting `[out_d, out_h, out_w]`.
    pub fn new(output_size: [usize; 3]) -> FireResult<Self> {
        if output_size.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "AdaptiveMaxPool3d output_size must be > 0, got {output_size:?}"
            )));
        }
        Ok(Self {
            output_size,
            training: true,
        })
    }

    /// Runs 3D adaptive max pooling returning pooled values.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(x.adaptive_max_pool3d(self.output_size)?.0)
    }

    /// Runs 3D adaptive max pooling returning `(values, argmax_indices)`.
    pub fn forward_with_indices(&self, x: &Tensor) -> FireResult<(Tensor, Tensor)> {
        x.adaptive_max_pool3d(self.output_size)
    }
}

impl Module for AdaptiveMaxPool3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AdaptiveMaxPool3d::forward(self, x)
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

/// 2D partial inverse of `MaxPool2d` matching `torch.nn.MaxUnpool2d`.
#[derive(Debug, Clone)]
pub struct MaxUnpool2d {
    pub kernel_size: [usize; 2],
    pub stride: Option<[usize; 2]>,
    pub padding: [usize; 2],
    training: bool,
}

impl MaxUnpool2d {
    /// Creates a `MaxUnpool2d` layer (`stride == None` defaults to `kernel_size`).
    pub fn new(
        kernel_size: [usize; 2],
        stride: Option<[usize; 2]>,
        padding: [usize; 2],
    ) -> FireResult<Self> {
        if kernel_size.contains(&0) || stride.is_some_and(|s| s.contains(&0)) {
            return Err(FireError::InvalidArgument(format!(
                "MaxUnpool2d requires kernel_size, stride > 0, got k={kernel_size:?}, s={stride:?}"
            )));
        }
        Ok(Self {
            kernel_size,
            stride,
            padding,
            training: true,
        })
    }

    /// Unpools `x` using argmax `indices` from `max_pool2d` and optional spatial `output_size [H, W]`.
    pub fn forward(
        &self,
        x: &Tensor,
        indices: &Tensor,
        output_size: Option<[usize; 2]>,
    ) -> FireResult<Tensor> {
        x.max_unpool2d(
            indices,
            self.kernel_size,
            self.stride,
            self.padding,
            output_size,
        )
    }
}

impl Module for MaxUnpool2d {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "MaxUnpool2d requires (input, indices, output_size); call MaxUnpool2d::forward(&input, &indices, output_size)".into(),
        ))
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

// ============================================================================
// 3. 3D Norms & Vision Structural (4 modules)
// ============================================================================

/// 3D Batch Normalization over `[N, C, D, H, W]` matching `torch.nn.BatchNorm3d`.
#[derive(Debug, Clone)]
pub struct BatchNorm3d {
    pub num_features: usize,
    pub eps: f64,
    pub momentum: f64,
    pub affine: bool,
    pub track_running_stats: bool,
    pub weight: Option<Tensor>,
    pub bias: Option<Tensor>,
    pub running_mean: Option<Tensor>,
    pub running_var: Option<Tensor>,
    pub num_batches_tracked: Option<Tensor>,
    training: bool,
}

impl BatchNorm3d {
    /// Creates a `BatchNorm3d` layer initialized to `weight=1`, `bias=0`, `running_mean=0`,
    /// `running_var=1`, and `num_batches_tracked=0` (`I64` scalar buffer).
    pub fn new(
        num_features: usize,
        eps: f64,
        momentum: f64,
        affine: bool,
        track_running_stats: bool,
        device: Device,
    ) -> FireResult<Self> {
        if num_features == 0 {
            return Err(FireError::InvalidArgument(
                "BatchNorm3d num_features must be > 0".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm3d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm3d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        let (weight, bias) = if affine {
            (
                Some(Tensor::ones(&[num_features], DType::F32, device)?.with_requires_grad(true)),
                Some(Tensor::zeros(&[num_features], DType::F32, device)?.with_requires_grad(true)),
            )
        } else {
            (None, None)
        };
        let (running_mean, running_var, num_batches_tracked) = if track_running_stats {
            (
                Some(Tensor::zeros(&[num_features], DType::F32, device)?),
                Some(Tensor::ones(&[num_features], DType::F32, device)?),
                Some(Tensor::zeros(&[], DType::I64, device)?),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            num_features,
            eps,
            momentum,
            affine,
            track_running_stats,
            weight,
            bias,
            running_mean,
            running_var,
            num_batches_tracked,
            training: true,
        })
    }

    /// Constructs a `BatchNorm3d` layer from explicit optional parameter and buffer tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        num_features: usize,
        weight: Option<Tensor>,
        bias: Option<Tensor>,
        running_mean: Option<Tensor>,
        running_var: Option<Tensor>,
        eps: f64,
        momentum: f64,
        training: bool,
    ) -> FireResult<Self> {
        if num_features == 0 {
            return Err(FireError::InvalidArgument(
                "BatchNorm3d num_features must be > 0".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm3d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm3d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        if running_mean.is_some() != running_var.is_some() {
            return Err(FireError::InvalidArgument(
                "BatchNorm3d running_mean and running_var must either both be Some or both be None"
                    .into(),
            ));
        }
        let expected_dev = weight
            .as_ref()
            .or(bias.as_ref())
            .or(running_mean.as_ref())
            .or(running_var.as_ref())
            .map(Tensor::device);
        if let Some(ref w) = weight {
            validate_1d_channel_tensor("BatchNorm3d", "weight", w, num_features, expected_dev)?;
        }
        if let Some(ref b) = bias {
            validate_1d_channel_tensor("BatchNorm3d", "bias", b, num_features, expected_dev)?;
        }
        if let Some(ref rm) = running_mean {
            validate_1d_channel_tensor(
                "BatchNorm3d",
                "running_mean",
                rm,
                num_features,
                expected_dev,
            )?;
        }
        if let Some(ref rv) = running_var {
            validate_1d_channel_tensor(
                "BatchNorm3d",
                "running_var",
                rv,
                num_features,
                expected_dev,
            )?;
        }
        let affine = weight.is_some() || bias.is_some();
        let track_running_stats = running_mean.is_some();
        let num_batches_tracked = if track_running_stats {
            let dev = expected_dev.unwrap_or(Device::Cpu);
            Some(Tensor::zeros(&[], DType::I64, dev)?)
        } else {
            None
        };
        Ok(Self {
            num_features,
            eps,
            momentum,
            affine,
            track_running_stats,
            weight,
            bias,
            running_mean: running_mean.map(|t| t.detach()),
            running_var: running_var.map(|t| t.detach()),
            num_batches_tracked,
            training,
        })
    }

    /// Applies 3D batch normalization to `x [N, C, D, H, W]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 5 || x.dims()[1] != self.num_features {
            return Err(FireError::ShapeMismatch(format!(
                "BatchNorm3d expects 5D [N, {}, D, H, W], got {}",
                self.num_features,
                x.shape()
            )));
        }
        let use_batch_stats = self.training || !self.track_running_stats;
        let out = x.batch_norm3d(
            self.running_mean.as_ref(),
            self.running_var.as_ref(),
            self.weight.as_ref(),
            self.bias.as_ref(),
            use_batch_stats,
            self.momentum,
            self.eps,
        )?;
        if self.training && self.track_running_stats {
            if let Some(ref nbt) = self.num_batches_tracked {
                if nbt.device() != Device::Meta {
                    no_grad(|| -> FireResult<()> {
                        let cur = nbt.to_i64_vec()?.first().copied().unwrap_or(0);
                        let next = Tensor::from_i64(&[cur.saturating_add(1)], &[], nbt.device())?;
                        nbt.copy_(&next)
                    })?;
                }
            }
        }
        Ok(out)
    }

    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    pub fn eval(&mut self) {
        self.training = false;
    }

    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut p = Vec::new();
        if let Some(ref w) = self.weight {
            p.push(w.clone());
        }
        if let Some(ref b) = self.bias {
            p.push(b.clone());
        }
        p
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = Vec::new();
        if let Some(ref w) = self.weight {
            p.push(("weight".to_string(), w.clone()));
        }
        if let Some(ref b) = self.bias {
            p.push(("bias".to_string(), b.clone()));
        }
        p
    }

    pub fn buffers(&self) -> Vec<Tensor> {
        self.named_buffers().into_iter().map(|(_, t)| t).collect()
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut b = Vec::new();
        if let Some(ref rm) = self.running_mean {
            b.push(("running_mean".to_string(), rm.clone()));
        }
        if let Some(ref rv) = self.running_var {
            b.push(("running_var".to_string(), rv.clone()));
        }
        if let Some(ref nbt) = self.num_batches_tracked {
            b.push(("num_batches_tracked".to_string(), nbt.clone()));
        }
        b
    }
}

impl Module for BatchNorm3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        BatchNorm3d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        BatchNorm3d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        BatchNorm3d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        BatchNorm3d::named_buffers(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(ref w) = self.weight {
            self.weight = Some(convert_tensor(w, device, dtype, true)?);
        }
        if let Some(ref b) = self.bias {
            self.bias = Some(convert_tensor(b, device, dtype, true)?);
        }
        if let Some(ref rm) = self.running_mean {
            self.running_mean = Some(convert_tensor(rm, device, dtype, false)?);
        }
        if let Some(ref rv) = self.running_var {
            self.running_var = Some(convert_tensor(rv, device, dtype, false)?);
        }
        // Keep `num_batches_tracked` as integer I64 when moving across devices.
        if let Some(ref nbt) = self.num_batches_tracked {
            self.num_batches_tracked = Some(convert_tensor(nbt, device, None, false)?);
        }
        Ok(())
    }
}

/// 3D Instance Normalization over `[N, C, D, H, W]` or `[C, D, H, W]` matching `torch.nn.InstanceNorm3d`.
#[derive(Debug, Clone)]
pub struct InstanceNorm3d {
    pub num_features: usize,
    pub eps: f64,
    pub momentum: f64,
    pub affine: bool,
    pub track_running_stats: bool,
    pub weight: Option<Tensor>,
    pub bias: Option<Tensor>,
    pub running_mean: Option<Tensor>,
    pub running_var: Option<Tensor>,
    training: bool,
}

impl InstanceNorm3d {
    /// Creates an `InstanceNorm3d` layer with configurable `affine` and `track_running_stats`.
    pub fn new(
        num_features: usize,
        eps: f64,
        momentum: f64,
        affine: bool,
        track_running_stats: bool,
        device: Device,
    ) -> FireResult<Self> {
        if num_features == 0 {
            return Err(FireError::InvalidArgument(
                "InstanceNorm3d num_features must be > 0".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "InstanceNorm3d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "InstanceNorm3d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        let (weight, bias) = if affine {
            (
                Some(Tensor::ones(&[num_features], DType::F32, device)?.with_requires_grad(true)),
                Some(Tensor::zeros(&[num_features], DType::F32, device)?.with_requires_grad(true)),
            )
        } else {
            (None, None)
        };
        let (running_mean, running_var) = if track_running_stats {
            (
                Some(Tensor::zeros(&[num_features], DType::F32, device)?),
                Some(Tensor::ones(&[num_features], DType::F32, device)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            num_features,
            eps,
            momentum,
            affine,
            track_running_stats,
            weight,
            bias,
            running_mean,
            running_var,
            training: true,
        })
    }

    /// Constructs an `InstanceNorm3d` layer from explicit optional parameter and buffer tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        num_features: usize,
        weight: Option<Tensor>,
        bias: Option<Tensor>,
        running_mean: Option<Tensor>,
        running_var: Option<Tensor>,
        eps: f64,
        momentum: f64,
        training: bool,
    ) -> FireResult<Self> {
        if num_features == 0 {
            return Err(FireError::InvalidArgument(
                "InstanceNorm3d num_features must be > 0".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "InstanceNorm3d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "InstanceNorm3d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        if running_mean.is_some() != running_var.is_some() {
            return Err(FireError::InvalidArgument(
                "InstanceNorm3d running_mean and running_var must either both be Some or both be None"
                    .into(),
            ));
        }
        let expected_dev = weight
            .as_ref()
            .or(bias.as_ref())
            .or(running_mean.as_ref())
            .or(running_var.as_ref())
            .map(Tensor::device);
        if let Some(ref w) = weight {
            validate_1d_channel_tensor("InstanceNorm3d", "weight", w, num_features, expected_dev)?;
        }
        if let Some(ref b) = bias {
            validate_1d_channel_tensor("InstanceNorm3d", "bias", b, num_features, expected_dev)?;
        }
        if let Some(ref rm) = running_mean {
            validate_1d_channel_tensor(
                "InstanceNorm3d",
                "running_mean",
                rm,
                num_features,
                expected_dev,
            )?;
        }
        if let Some(ref rv) = running_var {
            validate_1d_channel_tensor(
                "InstanceNorm3d",
                "running_var",
                rv,
                num_features,
                expected_dev,
            )?;
        }
        Ok(Self {
            num_features,
            eps,
            momentum,
            affine: weight.is_some() || bias.is_some(),
            track_running_stats: running_mean.is_some(),
            weight,
            bias,
            running_mean: running_mean.map(|t| t.detach()),
            running_var: running_var.map(|t| t.detach()),
            training,
        })
    }

    /// Applies 3D instance normalization to `[N, C, D, H, W]` or `[C, D, H, W]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let ch = match x.rank() {
            4 => x.dims()[0],
            5 => x.dims()[1],
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "InstanceNorm3d expects 4D [C, D, H, W] or 5D [N, C, D, H, W], got {}",
                    x.shape()
                )));
            }
        };
        if ch != self.num_features {
            return Err(FireError::ShapeMismatch(format!(
                "InstanceNorm3d expected C={}, got {}",
                self.num_features,
                x.shape()
            )));
        }
        let use_input_stats = self.training || !self.track_running_stats;
        x.instance_norm3d(
            self.running_mean.as_ref(),
            self.running_var.as_ref(),
            self.weight.as_ref(),
            self.bias.as_ref(),
            use_input_stats,
            self.momentum,
            self.eps,
        )
    }

    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    pub fn eval(&mut self) {
        self.training = false;
    }

    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut p = Vec::new();
        if let Some(ref w) = self.weight {
            p.push(w.clone());
        }
        if let Some(ref b) = self.bias {
            p.push(b.clone());
        }
        p
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = Vec::new();
        if let Some(ref w) = self.weight {
            p.push(("weight".to_string(), w.clone()));
        }
        if let Some(ref b) = self.bias {
            p.push(("bias".to_string(), b.clone()));
        }
        p
    }

    pub fn buffers(&self) -> Vec<Tensor> {
        self.named_buffers().into_iter().map(|(_, t)| t).collect()
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut b = Vec::new();
        if let Some(ref rm) = self.running_mean {
            b.push(("running_mean".to_string(), rm.clone()));
        }
        if let Some(ref rv) = self.running_var {
            b.push(("running_var".to_string(), rv.clone()));
        }
        b
    }
}

impl Module for InstanceNorm3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        InstanceNorm3d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        InstanceNorm3d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        InstanceNorm3d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        InstanceNorm3d::named_buffers(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(ref w) = self.weight {
            self.weight = Some(convert_tensor(w, device, dtype, true)?);
        }
        if let Some(ref b) = self.bias {
            self.bias = Some(convert_tensor(b, device, dtype, true)?);
        }
        if let Some(ref rm) = self.running_mean {
            self.running_mean = Some(convert_tensor(rm, device, dtype, false)?);
        }
        if let Some(ref rv) = self.running_var {
            self.running_var = Some(convert_tensor(rv, device, dtype, false)?);
        }
        Ok(())
    }
}

/// Local Response Normalization across neighboring channels matching `torch.nn.LocalResponseNorm`.
#[derive(Debug, Clone)]
pub struct LocalResponseNorm {
    pub size: usize,
    pub alpha: f64,
    pub beta: f64,
    pub k: f64,
    training: bool,
}

impl LocalResponseNorm {
    /// Creates a `LocalResponseNorm` layer with window `size > 0`, `alpha`, `beta`, and `k`.
    pub fn new(size: usize, alpha: f64, beta: f64, k: f64) -> FireResult<Self> {
        if size == 0 {
            return Err(FireError::InvalidArgument(
                "LocalResponseNorm size must be > 0".into(),
            ));
        }
        if !alpha.is_finite() || !beta.is_finite() || !k.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "LocalResponseNorm alpha ({alpha}), beta ({beta}), k ({k}) must be finite"
            )));
        }
        Ok(Self {
            size,
            alpha,
            beta,
            k,
            training: true,
        })
    }

    /// Applies local response normalization to `x` (`rank >= 3`).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.local_response_norm(self.size, self.alpha, self.beta, self.k)
    }
}

impl Module for LocalResponseNorm {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LocalResponseNorm::forward(self, x)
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

/// Channel shuffle layer matching `torch.nn.ChannelShuffle`.
#[derive(Debug, Clone)]
pub struct ChannelShuffle {
    pub groups: usize,
    training: bool,
}

impl ChannelShuffle {
    /// Creates a `ChannelShuffle` module with `groups > 0`.
    pub fn new(groups: usize) -> FireResult<Self> {
        if groups == 0 {
            return Err(FireError::InvalidArgument(
                "ChannelShuffle groups must be > 0".into(),
            ));
        }
        Ok(Self {
            groups,
            training: true,
        })
    }

    /// Shuffles channels along dim 1 into `self.groups` interleaved groups.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.channel_shuffle(self.groups)
    }
}

impl Module for ChannelShuffle {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ChannelShuffle::forward(self, x)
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

// ============================================================================
// 4. Channel & Self-Normalizing Dropouts (4 modules)
// ============================================================================

/// 1D channel dropout (`[N, C, L]` or `[C, L]`) matching `torch.nn.Dropout1d`.
pub struct Dropout1d {
    pub p: f32,
    training: bool,
    rng: Mutex<Generator>,
}

impl Dropout1d {
    /// Creates a `Dropout1d` layer with drop probability `p` in `[0.0, 1.0]` and deterministic `seed`.
    pub fn new(p: f32, seed: u64) -> FireResult<Self> {
        validate_dropout_prob("Dropout1d", p)?;
        Ok(Self {
            p,
            training: true,
            rng: Mutex::new(Generator::new(seed)),
        })
    }

    /// Zeroes entire 1D channels independently with probability `self.p` during training.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        channel_dropout_forward("Dropout1d", 1, self.p, self.training, &self.rng, x)
    }

    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    pub fn eval(&mut self) {
        self.training = false;
    }

    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }
}

impl Clone for Dropout1d {
    fn clone(&self) -> Self {
        let gen = self.rng.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            p: self.p,
            training: self.training,
            rng: Mutex::new(gen),
        }
    }
}

impl fmt::Debug for Dropout1d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dropout1d")
            .field("p", &self.p)
            .field("training", &self.training)
            .finish()
    }
}

impl Module for Dropout1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Dropout1d::forward(self, x)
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

/// 2D spatial feature-map dropout (`[N, C, H, W]` or `[C, H, W]`) matching `torch.nn.Dropout2d`.
pub struct Dropout2d {
    pub p: f32,
    training: bool,
    rng: Mutex<Generator>,
}

impl Dropout2d {
    /// Creates a `Dropout2d` layer with drop probability `p` in `[0.0, 1.0]` and deterministic `seed`.
    pub fn new(p: f32, seed: u64) -> FireResult<Self> {
        validate_dropout_prob("Dropout2d", p)?;
        Ok(Self {
            p,
            training: true,
            rng: Mutex::new(Generator::new(seed)),
        })
    }

    /// Zeroes entire 2D feature maps independently with probability `self.p` during training.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        channel_dropout_forward("Dropout2d", 2, self.p, self.training, &self.rng, x)
    }

    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    pub fn eval(&mut self) {
        self.training = false;
    }

    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }
}

impl Clone for Dropout2d {
    fn clone(&self) -> Self {
        let gen = self.rng.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            p: self.p,
            training: self.training,
            rng: Mutex::new(gen),
        }
    }
}

impl fmt::Debug for Dropout2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dropout2d")
            .field("p", &self.p)
            .field("training", &self.training)
            .finish()
    }
}

impl Module for Dropout2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Dropout2d::forward(self, x)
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

/// 3D volumetric feature-map dropout (`[N, C, D, H, W]` or `[C, D, H, W]`) matching `torch.nn.Dropout3d`.
pub struct Dropout3d {
    pub p: f32,
    training: bool,
    rng: Mutex<Generator>,
}

impl Dropout3d {
    /// Creates a `Dropout3d` layer with drop probability `p` in `[0.0, 1.0]` and deterministic `seed`.
    pub fn new(p: f32, seed: u64) -> FireResult<Self> {
        validate_dropout_prob("Dropout3d", p)?;
        Ok(Self {
            p,
            training: true,
            rng: Mutex::new(Generator::new(seed)),
        })
    }

    /// Zeroes entire 3D feature maps independently with probability `self.p` during training.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        channel_dropout_forward("Dropout3d", 3, self.p, self.training, &self.rng, x)
    }

    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    pub fn eval(&mut self) {
        self.training = false;
    }

    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }
}

impl Clone for Dropout3d {
    fn clone(&self) -> Self {
        let gen = self.rng.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            p: self.p,
            training: self.training,
            rng: Mutex::new(gen),
        }
    }
}

impl fmt::Debug for Dropout3d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dropout3d")
            .field("p", &self.p)
            .field("training", &self.training)
            .finish()
    }
}

impl Module for Dropout3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Dropout3d::forward(self, x)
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

/// Self-normalizing SELU Alpha Dropout matching `torch.nn.AlphaDropout`.
///
/// Uses exact PyTorch constants `alpha = -1.7580993408473766`, `keep_prob = 1 - p`,
/// `a = (keep_prob + alpha^2 * keep_prob * (1 - keep_prob))^-0.5`,
/// `b = -a * (1 - keep_prob) * alpha`, and computes
/// `y = a * (x * mask + alpha * (1 - mask)) + b`.
pub struct AlphaDropout {
    pub p: f32,
    training: bool,
    rng: Mutex<Generator>,
}

impl AlphaDropout {
    /// Exact PyTorch SELU negative saturation point (`-SELU_ALPHA * SELU_SCALE`).
    pub const ALPHA: f64 = -1.758_099_340_847_376_6;

    /// Creates an `AlphaDropout` layer with drop probability `p` in `[0.0, 1.0]` and deterministic `seed`.
    pub fn new(p: f32, seed: u64) -> FireResult<Self> {
        validate_dropout_prob("AlphaDropout", p)?;
        Ok(Self {
            p,
            training: true,
            rng: Mutex::new(Generator::new(seed)),
        })
    }

    /// Runs self-normalizing alpha dropout on `x` (CPU, iGPU `cpu_fallback_ops == 0`, and `Meta`).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("AlphaDropout", x)?;
        if !self.training || self.p == 0.0 || x.numel() == 0 {
            return Ok(x.clone());
        }
        if self.p == 1.0 {
            let zeros = Tensor::zeros(x.dims(), x.dtype(), x.device())?;
            return x.mul(&zeros);
        }
        if x.device() == Device::Meta {
            let mask = Tensor::zeros(x.dims(), x.dtype(), Device::Meta)?;
            return x.mul(&mask);
        }

        let keep_prob = 1.0 - f64::from(self.p);
        let alpha = Self::ALPHA;
        let a = (keep_prob + alpha * alpha * keep_prob * (1.0 - keep_prob)).powf(-0.5);
        let b = -a * (1.0 - keep_prob) * alpha;
        let drop_shift = a * alpha + b;

        let numel = x.numel();
        let dtype = x.dtype();
        let device = x.device();

        let (scale_t, shift_t) = if dtype == DType::F64 {
            let (scale_vals, shift_vals) = {
                let mut gen = self.rng.lock().unwrap_or_else(|e| e.into_inner());
                let mut sv = Vec::with_capacity(numel);
                let mut bv = Vec::with_capacity(numel);
                for _ in 0..numel {
                    if gen.next_uniform_f32(0.0, 1.0) >= self.p {
                        sv.push(a);
                        bv.push(b);
                    } else {
                        sv.push(0.0);
                        bv.push(drop_shift);
                    }
                }
                (sv, bv)
            };
            no_grad(|| -> FireResult<(Tensor, Tensor)> {
                Ok((
                    Tensor::from_f64(&scale_vals, x.dims(), device)?,
                    Tensor::from_f64(&shift_vals, x.dims(), device)?,
                ))
            })?
        } else {
            let a32 = a as f32;
            let b32 = b as f32;
            let drop_shift32 = drop_shift as f32;
            let (scale_vals, shift_vals) = {
                let mut gen = self.rng.lock().unwrap_or_else(|e| e.into_inner());
                let mut sv = Vec::with_capacity(numel);
                let mut bv = Vec::with_capacity(numel);
                for _ in 0..numel {
                    if gen.next_uniform_f32(0.0, 1.0) >= self.p {
                        sv.push(a32);
                        bv.push(b32);
                    } else {
                        sv.push(0.0);
                        bv.push(drop_shift32);
                    }
                }
                (sv, bv)
            };
            no_grad(|| -> FireResult<(Tensor, Tensor)> {
                let s = Tensor::from_f32(&scale_vals, x.dims(), device)?;
                let sh = Tensor::from_f32(&shift_vals, x.dims(), device)?;
                if dtype == DType::F32 {
                    Ok((s, sh))
                } else {
                    Ok((s.to_dtype(dtype)?, sh.to_dtype(dtype)?))
                }
            })?
        };

        x.mul(&scale_t)?.add(&shift_t)
    }

    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    pub fn eval(&mut self) {
        self.training = false;
    }

    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }
}

impl Clone for AlphaDropout {
    fn clone(&self) -> Self {
        let gen = self.rng.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            p: self.p,
            training: self.training,
            rng: Mutex::new(gen),
        }
    }
}

impl fmt::Debug for AlphaDropout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlphaDropout")
            .field("p", &self.p)
            .field("training", &self.training)
            .finish()
    }
}

impl Module for AlphaDropout {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AlphaDropout::forward(self, x)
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

// ============================================================================
// 5. Structural Modules (4 modules)
// ============================================================================

/// Bilinear transformation `y = x1^T A x2 + b` matching `torch.nn.Bilinear`.
#[derive(Debug, Clone)]
pub struct Bilinear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub in1_features: usize,
    pub in2_features: usize,
    pub out_features: usize,
    training: bool,
}

impl Bilinear {
    /// Creates a `Bilinear` layer with PyTorch uniform `[-1/sqrt(in1_features), 1/sqrt(in1_features)]`
    /// initialization for `weight [out, in1, in2]` and optional `bias [out]`.
    pub fn new(
        in1_features: usize,
        in2_features: usize,
        out_features: usize,
        bias: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if in1_features == 0 || in2_features == 0 || out_features == 0 {
            return Err(FireError::InvalidArgument(format!(
                "Bilinear dimensions must be > 0, got in1={in1_features}, in2={in2_features}, out={out_features}"
            )));
        }
        let mut rng = Generator::new(seed);
        let bound = 1.0 / (in1_features as f32).sqrt();
        let w_numel = out_features
            .checked_mul(in1_features)
            .and_then(|v| v.checked_mul(in2_features))
            .ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "Bilinear weight size overflow: {out_features} * {in1_features} * {in2_features}"
                ))
            })?;
        let weight = if device == Device::Meta {
            Tensor::zeros(
                &[out_features, in1_features, in2_features],
                DType::F32,
                device,
            )?
            .with_requires_grad(true)
        } else {
            let mut vals = Vec::with_capacity(w_numel);
            for _ in 0..w_numel {
                vals.push(rng.next_uniform_f32(-bound, bound));
            }
            Tensor::from_f32(&vals, &[out_features, in1_features, in2_features], device)?
                .with_requires_grad(true)
        };
        let bias_tensor = if bias {
            let b = if device == Device::Meta {
                Tensor::zeros(&[out_features], DType::F32, device)?.with_requires_grad(true)
            } else {
                let mut vals = Vec::with_capacity(out_features);
                for _ in 0..out_features {
                    vals.push(rng.next_uniform_f32(-bound, bound));
                }
                Tensor::from_f32(&vals, &[out_features], device)?.with_requires_grad(true)
            };
            Some(b)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias: bias_tensor,
            in1_features,
            in2_features,
            out_features,
            training: true,
        })
    }

    /// Constructs a `Bilinear` layer from explicit `weight [out, in1, in2]` and optional `bias [out]`.
    pub fn from_tensors(weight: Tensor, bias: Option<Tensor>) -> FireResult<Self> {
        if !weight.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Bilinear weight requires floating-point dtype, got {}",
                weight.dtype()
            )));
        }
        if weight.rank() != 3 || weight.dims().contains(&0) {
            return Err(FireError::ShapeMismatch(format!(
                "Bilinear weight must be non-empty 3D [out, in1, in2], got {}",
                weight.shape()
            )));
        }
        let out_features = weight.dims()[0];
        let in1_features = weight.dims()[1];
        let in2_features = weight.dims()[2];
        if let Some(ref b) = bias {
            if b.rank() != 1 || b.dims()[0] != out_features {
                return Err(FireError::ShapeMismatch(format!(
                    "Bilinear bias expected shape [{out_features}], got {}",
                    b.shape()
                )));
            }
            if b.device() != weight.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "Bilinear bias device {} differs from weight device {}",
                    b.device(),
                    weight.device()
                )));
            }
            if b.dtype() != weight.dtype() {
                return Err(FireError::DTypeMismatch(format!(
                    "Bilinear bias dtype {} differs from weight dtype {}",
                    b.dtype(),
                    weight.dtype()
                )));
            }
        }
        Ok(Self {
            weight,
            bias,
            in1_features,
            in2_features,
            out_features,
            training: true,
        })
    }

    /// Computes bilinear transformation `x1.bilinear(x2, &self.weight, self.bias.as_ref())`.
    pub fn forward(&self, x1: &Tensor, x2: &Tensor) -> FireResult<Tensor> {
        x1.bilinear(x2, &self.weight, self.bias.as_ref())
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut p = vec![self.weight.clone()];
        if let Some(ref b) = self.bias {
            p.push(b.clone());
        }
        p
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![("weight".to_string(), self.weight.clone())];
        if let Some(ref b) = self.bias {
            p.push(("bias".to_string(), b.clone()));
        }
        p
    }

    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    pub fn eval(&mut self) {
        self.training = false;
    }

    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }
}

impl Module for Bilinear {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "Bilinear requires (x1, x2); call Bilinear::forward(&x1, &x2)".into(),
        ))
    }

    fn parameters(&self) -> Vec<Tensor> {
        Bilinear::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Bilinear::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight = convert_tensor(&self.weight, device, dtype, true)?;
        if let Some(ref b) = self.bias {
            self.bias = Some(convert_tensor(b, device, dtype, true)?);
        }
        Ok(())
    }
}

/// Flattens a contiguous range of dims `[start_dim, end_dim]` matching `torch.nn.Flatten`.
#[derive(Debug, Clone)]
pub struct Flatten {
    pub start_dim: isize,
    pub end_dim: isize,
    training: bool,
}

impl Flatten {
    /// Creates a `Flatten` module over `[start_dim, end_dim]` (defaults: `1`, `-1`).
    pub fn new(start_dim: isize, end_dim: isize) -> Self {
        Self {
            start_dim,
            end_dim,
            training: true,
        }
    }

    /// Flattens `x` along `[self.start_dim, self.end_dim]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.flatten(self.start_dim, self.end_dim)
    }
}

impl Default for Flatten {
    fn default() -> Self {
        Self::new(1, -1)
    }
}

impl Module for Flatten {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Flatten::forward(self, x)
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

/// Expands a single dimension `dim` into `unflattened_size` matching `torch.nn.Unflatten`.
#[derive(Debug, Clone)]
pub struct Unflatten {
    pub dim: isize,
    pub unflattened_size: Vec<usize>,
    training: bool,
}

impl Unflatten {
    /// Creates an `Unflatten` module expanding dimension `dim` into `unflattened_size`.
    pub fn new(dim: isize, unflattened_size: Vec<usize>) -> FireResult<Self> {
        if unflattened_size.is_empty() {
            return Err(FireError::InvalidArgument(
                "Unflatten unflattened_size must be non-empty".into(),
            ));
        }
        Ok(Self {
            dim,
            unflattened_size,
            training: true,
        })
    }

    /// Reshapes dimension `self.dim` of `x` into `self.unflattened_size`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() == 0 {
            return Err(FireError::ShapeMismatch(
                "Unflatten cannot be applied to a 0-dim scalar tensor".into(),
            ));
        }
        let d = x.shape().resolve_dim(self.dim)?;
        let mut prod = 1usize;
        for &sz in &self.unflattened_size {
            prod = prod.checked_mul(sz).ok_or_else(|| {
                FireError::InvalidArgument("Unflatten unflattened_size product overflow".into())
            })?;
        }
        let target_dim = x.dims()[d];
        if prod != target_dim {
            return Err(FireError::ShapeMismatch(format!(
                "Unflatten: unflattened_size {:?} (product {prod}) does not match dim {d} size {target_dim}",
                self.unflattened_size
            )));
        }
        let mut new_dims = Vec::with_capacity(x.rank() - 1 + self.unflattened_size.len());
        new_dims.extend_from_slice(&x.dims()[..d]);
        new_dims.extend_from_slice(&self.unflattened_size);
        new_dims.extend_from_slice(&x.dims()[d + 1..]);
        x.reshape(&new_dims)
    }
}

impl Module for Unflatten {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Unflatten::forward(self, x)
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

/// Placeholder identity operator returning its input unchanged, matching `torch.nn.Identity`.
#[derive(Debug, Clone)]
pub struct Identity {
    training: bool,
}

impl Identity {
    /// Creates an `Identity` module.
    pub fn new() -> Self {
        Self { training: true }
    }

    /// Returns a cheap handle clone of `x` preserving autograd.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(x.clone())
    }
}

impl Default for Identity {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Identity {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Identity::forward(self, x)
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

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use fire_tensor::Tensor;
    use fire_types::{DType, Device, FireError, FireResult};

    use super::*;
    use crate::module::Module;

    fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn metric_and_nll_loss_modules_forward_and_backward() -> FireResult<()> {
        // CosineSimilarity
        let x1 =
            Tensor::from_f32(&[1.0, 0.0, 0.0, 2.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let x2 =
            Tensor::from_f32(&[1.0, 0.0, 2.0, 0.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let cos = CosineSimilarity::default();
        let c_out = cos.forward(&x1, &x2)?;
        assert_close("CosineSimilarity", &c_out.to_f32_vec()?, &[1.0, 0.0], 1e-5);
        c_out.sum_dims(&[], false)?.backward()?;
        assert!(x1.grad().is_some() && x2.grad().is_some());

        // PairwiseDistance
        let pdist = PairwiseDistance::new(2.0, 1e-6, true)?;
        let pd_out = pdist.forward(&x1.detach(), &x2.detach())?;
        assert_eq!(pd_out.dims(), &[2, 1]);

        // TripletMarginLoss
        let a =
            Tensor::deterministic_sin(&[3, 4], 156.0, 1.0, Device::Cpu)?.with_requires_grad(true);
        let p =
            Tensor::deterministic_sin(&[3, 4], 157.0, 1.0, Device::Cpu)?.with_requires_grad(true);
        let n =
            Tensor::deterministic_sin(&[3, 4], 158.0, 1.0, Device::Cpu)?.with_requires_grad(true);
        let triplet = TripletMarginLoss::new(1.0, 2.0, 1e-6, false, LossReduction::Mean)?;
        let tl = triplet.forward(&a, &p, &n)?;
        assert_eq!(tl.rank(), 0);
        tl.backward()?;
        assert!(a.grad().is_some() && p.grad().is_some() && n.grad().is_some());

        // MarginRankingLoss
        let rx1 = Tensor::from_f32(&[1.0, -0.5, 0.2], &[3], Device::Cpu)?.with_requires_grad(true);
        let rx2 = Tensor::from_f32(&[0.5, 0.5, 0.1], &[3], Device::Cpu)?.with_requires_grad(true);
        let ry = Tensor::from_f32(&[1.0, -1.0, 1.0], &[3], Device::Cpu)?;
        let mrl = MarginRankingLoss::new(0.4, LossReduction::Mean)?;
        let ml = mrl.forward(&rx1, &rx2, &ry)?;
        ml.backward()?;
        assert!(rx1.grad().is_some() && rx2.grad().is_some());

        // HingeEmbeddingLoss
        let hi = Tensor::from_f32(&[0.2, 0.3, 1.5], &[3], Device::Cpu)?.with_requires_grad(true);
        let ht = Tensor::from_f32(&[1.0, -1.0, -1.0], &[3], Device::Cpu)?;
        let hinge = HingeEmbeddingLoss::new(1.0, LossReduction::Mean)?;
        let hl = hinge.forward(&hi, &ht)?;
        hl.backward()?;
        assert!(hi.grad().is_some());

        // PoissonNLLLoss
        let pi = Tensor::from_f32(&[0.1, 0.5, -0.2], &[3], Device::Cpu)?.with_requires_grad(true);
        let pt = Tensor::from_f32(&[1.0, 2.0, 0.0], &[3], Device::Cpu)?;
        let pnll = PoissonNLLLoss::new(true, true, 1e-8, LossReduction::Mean)?;
        let pl = pnll.forward(&pi, &pt)?;
        pl.backward()?;
        assert!(pi.grad().is_some());

        // GaussianNLLLoss + negative var error
        let gi = Tensor::from_f32(&[0.5, -0.2], &[2], Device::Cpu)?.with_requires_grad(true);
        let gt = Tensor::from_f32(&[0.3, 0.1], &[2], Device::Cpu)?;
        let gv = Tensor::from_f32(&[0.5, 1.2], &[2], Device::Cpu)?.with_requires_grad(true);
        let gnll = GaussianNLLLoss::new(false, 1e-6, LossReduction::Mean)?;
        let gl = gnll.forward(&gi, &gt, &gv)?;
        gl.backward()?;
        assert!(gi.grad().is_some() && gv.grad().is_some());

        let neg_v = Tensor::from_f32(&[0.5, -0.1], &[2], Device::Cpu)?;
        assert!(matches!(
            gnll.forward(&gi.detach(), &gt, &neg_v),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn pool_unpool_norm_lrn_shuffle_and_bilinear_modules() -> FireResult<()> {
        // 1D pooling
        let x1d =
            Tensor::deterministic_sin(&[2, 3, 8], 10.0, 1.0, Device::Cpu)?.with_requires_grad(true);
        let mp1 = MaxPool1d::new(2, Some(2), 0, 1, false)?;
        let (mp1_v, mp1_i) = mp1.forward_with_indices(&x1d)?;
        assert_eq!(mp1_v.dims(), &[2, 3, 4]);
        assert_eq!(mp1_i.dims(), &[2, 3, 4]);
        assert_eq!(Module::forward(&mp1, &x1d)?.dims(), &[2, 3, 4]);

        let ap1 = AvgPool1d::new(2, Some(2), 0, false, true)?;
        assert_eq!(Module::forward(&ap1, &x1d)?.dims(), &[2, 3, 4]);

        let aap1 = AdaptiveAvgPool1d::new(3)?;
        assert_eq!(Module::forward(&aap1, &x1d)?.dims(), &[2, 3, 3]);

        let amp1 = AdaptiveMaxPool1d::new(3)?;
        let (amp1_v, amp1_i) = amp1.forward_with_indices(&x1d)?;
        assert_eq!(amp1_v.dims(), &[2, 3, 3]);
        assert_eq!(amp1_i.dims(), &[2, 3, 3]);

        // 3D pooling
        let x3d = Tensor::deterministic_sin(&[1, 2, 4, 4, 4], 11.0, 1.0, Device::Cpu)?
            .with_requires_grad(true);
        let mp3 = MaxPool3d::new([2, 2, 2], None, [0, 0, 0], [1, 1, 1], false)?;
        let (mp3_v, mp3_i) = mp3.forward_with_indices(&x3d)?;
        assert_eq!(mp3_v.dims(), &[1, 2, 2, 2, 2]);
        assert_eq!(mp3_i.dims(), &[1, 2, 2, 2, 2]);
        let ap3 = AvgPool3d::new([2, 2, 2], None, [0, 0, 0], false, true)?;
        assert_eq!(Module::forward(&ap3, &x3d)?.dims(), &[1, 2, 2, 2, 2]);
        let aap3 = AdaptiveAvgPool3d::new([2, 2, 1])?;
        assert_eq!(Module::forward(&aap3, &x3d)?.dims(), &[1, 2, 2, 2, 1]);
        let amp3 = AdaptiveMaxPool3d::new([2, 1, 2])?;
        assert_eq!(amp3.forward_with_indices(&x3d)?.0.dims(), &[1, 2, 2, 1, 2]);

        // MaxUnpool2d
        let x2d = Tensor::deterministic_sin(&[1, 2, 4, 4], 12.0, 1.0, Device::Cpu)?
            .with_requires_grad(true);
        let (pooled, indices) = x2d.max_pool2d([2, 2], [2, 2], [0, 0])?;
        let unpool = MaxUnpool2d::new([2, 2], Some([2, 2]), [0, 0])?;
        let unpooled = unpool.forward(&pooled, &indices, Some([4, 4]))?;
        assert_eq!(unpooled.dims(), &[1, 2, 4, 4]);
        unpooled.sum_dims(&[], false)?.backward()?;
        assert!(x2d.grad().is_some());

        // BatchNorm3d train -> eval + num_batches_tracked
        let mut bn3 = BatchNorm3d::new(2, 1e-5, 0.1, true, true, Device::Cpu)?;
        assert!(bn3.is_training());
        let bn_in = Tensor::deterministic_sin(&[2, 2, 2, 2, 2], 13.0, 1.0, Device::Cpu)?
            .with_requires_grad(true);
        let bn_out = bn3.forward(&bn_in)?;
        assert_eq!(bn_out.dims(), &[2, 2, 2, 2, 2]);
        assert_eq!(
            bn3.num_batches_tracked
                .as_ref()
                .expect("nbt")
                .to_i64_vec()?,
            vec![1]
        );
        bn3.eval();
        assert!(!bn3.is_training());
        let _ = bn3.forward(&bn_in.detach())?;
        // Eval must not increment num_batches_tracked.
        assert_eq!(
            bn3.num_batches_tracked
                .as_ref()
                .expect("nbt")
                .to_i64_vec()?,
            vec![1]
        );
        assert_eq!(bn3.named_buffers().len(), 3);

        // InstanceNorm3d
        let mut in3 = InstanceNorm3d::new(2, 1e-5, 0.1, true, true, Device::Cpu)?;
        let in_out = in3.forward(&bn_in.detach())?;
        assert_eq!(in_out.dims(), &[2, 2, 2, 2, 2]);
        in3.eval();
        let _ = in3.forward(&bn_in.detach())?;

        // LocalResponseNorm & ChannelShuffle
        let x4d = Tensor::deterministic_sin(&[2, 6, 2, 2], 183.0, 1.0, Device::Cpu)?
            .with_requires_grad(true);
        let lrn = LocalResponseNorm::new(3, 1e-4, 0.75, 1.0)?;
        assert_eq!(Module::forward(&lrn, &x4d)?.dims(), &[2, 6, 2, 2]);

        let cs = ChannelShuffle::new(3)?;
        let cs_out = Module::forward(&cs, &x4d)?;
        assert_eq!(cs_out.dims(), &[2, 6, 2, 2]);

        // Bilinear (exact golden case `adv_bilinear` from baseline.jsonl)
        let bx1 =
            Tensor::deterministic_sin(&[2, 3], 184.0, 0.8, Device::Cpu)?.with_requires_grad(true);
        let bx2 =
            Tensor::deterministic_sin(&[2, 4], 185.0, 0.8, Device::Cpu)?.with_requires_grad(true);
        let bw = Tensor::deterministic_sin(&[5, 3, 4], 186.0, 0.5, Device::Cpu)?
            .with_requires_grad(true);
        let bb = Tensor::deterministic_sin(&[5], 187.0, 0.2, Device::Cpu)?.with_requires_grad(true);
        let bilin = Bilinear::from_tensors(bw.clone(), Some(bb.clone()))?;
        let bout = bilin.forward(&bx1, &bx2)?;
        assert_eq!(bout.dims(), &[2, 5]);
        assert_close(
            "Bilinear forward",
            &bout.to_f32_vec()?,
            &[
                -0.781, -0.262, 0.441, -0.425, -0.57, 0.658, -0.396, -0.925, 0.444, 0.329,
            ],
            2e-3,
        );
        // Verify Bilinear::new uniform init bounds [-1/sqrt(in1), 1/sqrt(in1)]
        let bilin_init = Bilinear::new(4, 5, 3, true, 77, Device::Cpu)?;
        let bound = 1.0 / (4.0f32).sqrt();
        for v in bilin_init.weight.to_f32_vec()? {
            assert!(v >= -bound && v <= bound);
        }
        Ok(())
    }

    #[test]
    fn channel_dropouts_and_alpha_dropout_semantics_and_autograd() -> FireResult<()> {
        // Dropout1d zeroes entire [L] channels and scales kept channels by 1/(1-p).
        let x1 = Tensor::ones(&[2, 16, 4], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let mut d1 = Dropout1d::new(0.5, 42)?;
        let y1 = d1.forward(&x1)?;
        let y1_vals = y1.to_f32_vec()?;
        for ch in y1_vals.as_chunks::<4>().0 {
            // Every element in a channel must be identically 0.0 or identically 2.0.
            assert!(ch.iter().all(|&v| v == 0.0) || ch.iter().all(|&v| (v - 2.0).abs() < 1e-6));
        }
        y1.sum_dims(&[], false)?.backward()?;
        assert_close(
            "Dropout1d grad == mask",
            &x1.grad().expect("d1 grad").to_f32_vec()?,
            &y1_vals,
            1e-6,
        );
        d1.eval();
        assert_close(
            "Dropout1d eval identity",
            &d1.forward(&x1.detach())?.to_f32_vec()?,
            &vec![1.0; 128],
            1e-6,
        );

        // Dropout2d zeroes entire [H, W] planes.
        let x2 = Tensor::ones(&[2, 8, 2, 3], DType::F32, Device::Cpu)?;
        let d2 = Dropout2d::new(0.5, 43)?;
        let y2_vals = d2.forward(&x2)?.to_f32_vec()?;
        for plane in y2_vals.as_chunks::<6>().0 {
            assert!(
                plane.iter().all(|&v| v == 0.0) || plane.iter().all(|&v| (v - 2.0).abs() < 1e-6)
            );
        }
        // Invalid rank -> ShapeMismatch
        assert!(matches!(
            d2.forward(&Tensor::ones(&[2, 3], DType::F32, Device::Cpu)?),
            Err(FireError::ShapeMismatch(_))
        ));

        // Dropout3d zeroes entire [D, H, W] volumes.
        let x3 = Tensor::ones(&[2, 8, 2, 2, 2], DType::F32, Device::Cpu)?;
        let d3 = Dropout3d::new(0.5, 44)?;
        let y3_vals = d3.forward(&x3)?.to_f32_vec()?;
        for vol in y3_vals.as_chunks::<8>().0 {
            assert!(vol.iter().all(|&v| v == 0.0) || vol.iter().all(|&v| (v - 2.0).abs() < 1e-6));
        }

        // AlphaDropout exact self-normalizing formula & backward
        let p = 0.2f32;
        let alpha = AlphaDropout::ALPHA;
        let keep_prob = 1.0 - f64::from(p);
        let a = (keep_prob + alpha * alpha * keep_prob * (1.0 - keep_prob)).powf(-0.5);
        let b = -a * (1.0 - keep_prob) * alpha;
        let kept_val = (a * 1.5 + b) as f32;
        let drop_val = (a * alpha + b) as f32;

        let xa = Tensor::full(&[200], 1.5, Device::Cpu)?.with_requires_grad(true);
        let mut ad = AlphaDropout::new(p, 77)?;
        let ya = ad.forward(&xa)?;
        let ya_vals = ya.to_f32_vec()?;
        let mut kept_cnt = 0usize;
        let mut drop_cnt = 0usize;
        for &v in &ya_vals {
            if (v - kept_val).abs() < 1e-5 {
                kept_cnt += 1;
            } else if (v - drop_val).abs() < 1e-5 {
                drop_cnt += 1;
            } else {
                panic!("unexpected AlphaDropout value {v} (kept={kept_val}, drop={drop_val})");
            }
        }
        assert!(kept_cnt > 0 && drop_cnt > 0);
        ya.sum_dims(&[], false)?.backward()?;
        let ga_vals = xa.grad().expect("ad grad").to_f32_vec()?;
        for (&yv, &gv) in ya_vals.iter().zip(&ga_vals) {
            if (yv - kept_val).abs() < 1e-5 {
                assert!((gv - a as f32).abs() < 1e-5);
            } else {
                assert!(gv.abs() < 1e-6);
            }
        }
        ad.eval();
        assert_close(
            "AlphaDropout eval",
            &ad.forward(&xa.detach())?.to_f32_vec()?,
            &vec![1.5; 200],
            1e-6,
        );
        // p == 1.0 returns zeros with zero gradient
        let ad1 = AlphaDropout::new(1.0, 1)?;
        let xa1 = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let ya1 = ad1.forward(&xa1)?;
        assert_close("AlphaDropout p=1", &ya1.to_f32_vec()?, &[0.0, 0.0], 1e-6);
        ya1.sum_dims(&[], false)?.backward()?;
        assert_close(
            "AlphaDropout p=1 grad",
            &xa1.grad().expect("p=1 grad").to_f32_vec()?,
            &[0.0, 0.0],
            1e-6,
        );
        Ok(())
    }

    #[test]
    fn flatten_unflatten_identity_and_validation() -> FireResult<()> {
        let x = Tensor::deterministic_sin(&[2, 3, 4, 5], 50.0, 1.0, Device::Cpu)?
            .with_requires_grad(true);
        let flat = Flatten::default();
        let xf = Module::forward(&flat, &x)?;
        assert_eq!(xf.dims(), &[2, 60]);

        let unflat = Unflatten::new(1, vec![3, 4, 5])?;
        let xu = Module::forward(&unflat, &xf)?;
        assert_eq!(xu.dims(), &[2, 3, 4, 5]);
        assert_close(
            "Flatten->Unflatten",
            &xu.to_f32_vec()?,
            &x.to_f32_vec()?,
            1e-6,
        );

        let id = Identity::default();
        let xi = Module::forward(&id, &xu)?;
        xi.sum_dims(&[], false)?.backward()?;
        assert_close(
            "Flatten->Unflatten->Identity grad",
            &x.grad().expect("x grad").to_f32_vec()?,
            &vec![1.0; 120],
            1e-6,
        );

        // Invalid Unflatten cases
        assert!(matches!(
            Unflatten::new(1, vec![]),
            Err(FireError::InvalidArgument(_))
        ));
        let bad_unflat = Unflatten::new(1, vec![7, 8])?;
        assert!(matches!(
            bad_unflat.forward(&xf.detach()),
            Err(FireError::ShapeMismatch(_))
        ));
        Ok(())
    }

    #[test]
    fn live_igpu_zero_fallback_dropouts_norms_and_structural() -> FireResult<()> {
        if !fire_backend::igpu_is_available() {
            return Ok(());
        }
        let before = fire_backend::execution_stats();

        // Channel dropouts + AlphaDropout on iGPU with backward
        let x1 = Tensor::deterministic_sin(&[2, 8, 4], 60.0, 1.0, Device::Igpu)?
            .with_requires_grad(true);
        let d1 = Dropout1d::new(0.25, 101)?;
        let y1 = d1.forward(&x1)?;
        y1.sum_dims(&[], false)?.backward()?;
        assert!(x1.grad().is_some());

        let x2 = Tensor::deterministic_sin(&[2, 6, 3, 3], 61.0, 1.0, Device::Igpu)?
            .with_requires_grad(true);
        let d2 = Dropout2d::new(0.25, 102)?;
        let y2 = d2.forward(&x2)?;
        y2.sum_dims(&[], false)?.backward()?;
        assert!(x2.grad().is_some());

        let x3 = Tensor::deterministic_sin(&[2, 4, 2, 2, 2], 62.0, 1.0, Device::Igpu)?
            .with_requires_grad(true);
        let d3 = Dropout3d::new(0.25, 103)?;
        let y3 = d3.forward(&x3)?;
        y3.sum_dims(&[], false)?.backward()?;
        assert!(x3.grad().is_some());

        let xa =
            Tensor::deterministic_sin(&[4, 16], 63.0, 1.0, Device::Igpu)?.with_requires_grad(true);
        let ad = AlphaDropout::new(0.2, 104)?;
        let ya = ad.forward(&xa)?;
        ya.sum_dims(&[], false)?.backward()?;
        assert!(xa.grad().is_some());

        // BatchNorm3d, InstanceNorm3d, Bilinear, Flatten, Unflatten, Identity on iGPU
        let bn3 = BatchNorm3d::new(4, 1e-5, 0.1, true, true, Device::Igpu)?;
        let in3 = InstanceNorm3d::new(4, 1e-5, 0.1, true, false, Device::Igpu)?;
        let x_bn = Tensor::deterministic_sin(&[2, 4, 2, 2, 2], 64.0, 1.0, Device::Igpu)?
            .with_requires_grad(true);
        let y_bn = in3.forward(&bn3.forward(&x_bn)?)?;
        let y_flat = Flatten::default().forward(&y_bn)?;
        let y_unflat = Unflatten::new(1, vec![4, 2, 2, 2])?.forward(&y_flat)?;
        let y_id = Identity::default().forward(&y_unflat)?;
        y_id.sum_dims(&[], false)?.backward()?;
        assert!(x_bn.grad().is_some());

        let bilin = Bilinear::new(3, 4, 5, true, 105, Device::Igpu)?;
        let bx1 =
            Tensor::deterministic_sin(&[2, 3], 65.0, 0.8, Device::Igpu)?.with_requires_grad(true);
        let bx2 =
            Tensor::deterministic_sin(&[2, 4], 66.0, 0.8, Device::Igpu)?.with_requires_grad(true);
        let bout = bilin.forward(&bx1, &bx2)?;
        bout.sum_dims(&[], false)?.backward()?;
        assert!(bx1.grad().is_some() && bx2.grad().is_some());

        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "vision_metric_layers triggered CPU fallback on iGPU"
        );
        Ok(())
    }
}
