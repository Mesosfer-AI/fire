//! Parameter groups (`ParamGroup`), checkpointable optimizer state dictionaries
//! (`OptimizerStateDict`), and shared device-resident tensor arithmetic helpers.

use std::collections::BTreeMap;

use fire_tensor::Tensor;
use fire_types::FireResult;

/// Per-group parameter list and optimizer hyperparameters.
///
/// Mirrors PyTorch `param_groups` entries so different subsets of model parameters
/// (e.g. matrix weights vs biases/norms) can use distinct learning rates, weight decay,
/// AdamW betas/eps, or SGD/Muon momentum and Nesterov settings.
#[derive(Debug, Clone)]
pub struct ParamGroup {
    pub params: Vec<Tensor>,
    pub lr: f64,
    pub weight_decay: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub momentum: f64,
    pub nesterov: bool,
}

impl ParamGroup {
    /// Creates a parameter group with learning rate `lr` and standard defaults
    /// (`weight_decay = 0.0`, `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`,
    /// `momentum = 0.0`, `nesterov = false`).
    pub fn new(params: Vec<Tensor>, lr: f64) -> Self {
        Self {
            params,
            lr,
            weight_decay: 0.0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            momentum: 0.0,
            nesterov: false,
        }
    }

    /// Sets the group's weight decay coefficient.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Sets the group's Adam/AdamW exponential moving average decay coefficients `(beta1, beta2)`.
    pub fn with_betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    /// Sets the group's numerical stability denominator epsilon.
    pub fn with_eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Sets the group's momentum factor (used by `Sgd` and `Muon`).
    pub fn with_momentum(mut self, momentum: f64) -> Self {
        self.momentum = momentum;
        self
    }

    /// Enables or disables Nesterov momentum for this group (used by `Sgd` and `Muon`).
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.nesterov = nesterov;
        self
    }
}

/// Checkpointable optimizer state dictionary holding device-resident state tensors and scalar metadata.
///
/// The `tensors` map uses flat string keys suitable for direct serialization via
/// `fire_nn::safetensors::save_safetensors`.
#[derive(Debug, Clone, Default)]
pub struct OptimizerStateDict {
    pub step: usize,
    pub tensors: BTreeMap<String, Tensor>,
    pub scalars: BTreeMap<String, f64>,
}

/// Creates a 1-element scalar tensor on `like`'s device and dtype that broadcasts to `like`
/// without widening 0-D scalars.
pub(crate) fn scalar_like(val: f64, like: &Tensor) -> FireResult<Tensor> {
    let shape: &[usize] = if like.rank() == 0 { &[] } else { &[1] };
    Tensor::full_with_dtype(shape, val, like.dtype(), like.device())
}

/// Scales `t` by `scalar` completely on-device across `F32`, `F64`, `F16`, and `BF16`
/// using a broadcast scalar tensor (`0` host-CPU fallbacks on `Device::Igpu`).
pub(crate) fn scale_tensor(t: &Tensor, scalar: f64) -> FireResult<Tensor> {
    let s = scalar_like(scalar, t)?;
    t.mul(&s)
}
