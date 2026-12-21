//! Metric and negative log-likelihood loss modules matching PyTorch 2.14.1.

use fire_backend::LossReduction;
use fire_tensor::Tensor;
use fire_types::{FireError, FireResult};

use crate::module::Module;

fn reject_batch_mean(op: &str, reduction: LossReduction) -> FireResult<()> {
    if reduction == LossReduction::BatchMean {
        return Err(FireError::InvalidArgument(format!(
            "{op}: LossReduction::BatchMean is not supported"
        )));
    }
    Ok(())
}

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
