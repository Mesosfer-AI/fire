use std::fmt;
use std::sync::Mutex;

use fire_tensor::Tensor;
use fire_types::{FireError, FireResult, Generator};

use super::functional_ops::{hardshrink, relu6, rrelu, softmin, softshrink, tanhshrink, threshold};
use crate::module::Module;

macro_rules! impl_stateless_activation_module {
    ($name:ident, $doc:expr, $method:expr) => {
        #[doc = $doc]
        #[derive(Debug, Clone)]
        pub struct $name {
            training: bool,
        }

        impl $name {
            pub fn new() -> Self {
                Self { training: true }
            }

            pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
                let f: fn(&Tensor) -> FireResult<Tensor> = $method;
                f(x)
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl Module for $name {
            fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
                Self::forward(self, x)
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
    };
}

impl_stateless_activation_module!(
    ReLU,
    "ReLU activation module matching `torch.nn.ReLU`.",
    Tensor::relu
);
impl_stateless_activation_module!(
    GELU,
    "GELU activation module matching `torch.nn.GELU`.",
    Tensor::gelu
);
impl_stateless_activation_module!(
    SiLU,
    "SiLU/Swish activation module matching `torch.nn.SiLU`.",
    Tensor::silu
);
impl_stateless_activation_module!(
    Sigmoid,
    "Sigmoid activation module matching `torch.nn.Sigmoid`.",
    Tensor::sigmoid
);
impl_stateless_activation_module!(
    Tanh,
    "Tanh activation module matching `torch.nn.Tanh`.",
    Tensor::tanh
);
impl_stateless_activation_module!(
    ReLU6,
    "ReLU6 activation module matching `torch.nn.ReLU6`.",
    relu6
);
impl_stateless_activation_module!(
    Tanhshrink,
    "Tanhshrink activation module matching `torch.nn.Tanhshrink`.",
    tanhshrink
);

/// Softmax activation module along `dim`, matching `torch.nn.Softmax`.
#[derive(Debug, Clone)]
pub struct Softmax {
    pub dim: isize,
    training: bool,
}

impl Softmax {
    pub fn new(dim: isize) -> Self {
        Self {
            dim,
            training: true,
        }
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.softmax(self.dim)
    }
}

impl Default for Softmax {
    fn default() -> Self {
        Self::new(-1)
    }
}

impl Module for Softmax {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Softmax::forward(self, x)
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

/// 2D channel-wise softmax over 3D `[C, H, W]` or 4D `[N, C, H, W]` inputs matching `torch.nn.Softmax2d`.
#[derive(Debug, Clone)]
pub struct Softmax2d {
    training: bool,
}

impl Softmax2d {
    pub fn new() -> Self {
        Self { training: true }
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 3 && x.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "Softmax2d expects 3D [C, H, W] or 4D [N, C, H, W] input, got {}",
                x.shape()
            )));
        }
        x.softmax(-3)
    }
}

impl Default for Softmax2d {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Softmax2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Softmax2d::forward(self, x)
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

/// LogSoftmax activation module along `dim`, matching `torch.nn.LogSoftmax`.
#[derive(Debug, Clone)]
pub struct LogSoftmax {
    pub dim: isize,
    training: bool,
}

impl LogSoftmax {
    pub fn new(dim: isize) -> Self {
        Self {
            dim,
            training: true,
        }
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.log_softmax(self.dim)
    }
}

impl Default for LogSoftmax {
    fn default() -> Self {
        Self::new(-1)
    }
}

impl Module for LogSoftmax {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LogSoftmax::forward(self, x)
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

/// Softmin activation module along `dim`, matching `torch.nn.Softmin`.
#[derive(Debug, Clone)]
pub struct Softmin {
    pub dim: isize,
    training: bool,
}

impl Softmin {
    pub fn new(dim: isize) -> Self {
        Self {
            dim,
            training: true,
        }
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        softmin(x, self.dim)
    }
}

impl Default for Softmin {
    fn default() -> Self {
        Self::new(-1)
    }
}

impl Module for Softmin {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Softmin::forward(self, x)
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

/// Randomized Leaky ReLU module matching `torch.nn.RReLU`.
pub struct RReLU {
    pub lower: f64,
    pub upper: f64,
    training: bool,
    rng: Mutex<Generator>,
}

impl RReLU {
    /// Creates an `RReLU` module (`lower <= upper`; PyTorch defaults: `1/8`, `1/3`).
    pub fn new(lower: f64, upper: f64, seed: u64) -> FireResult<Self> {
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err(FireError::InvalidArgument(format!(
                "RReLU requires finite lower <= upper, got lower={lower}, upper={upper}"
            )));
        }
        Ok(Self {
            lower,
            upper,
            training: true,
            rng: Mutex::new(Generator::new(seed)),
        })
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let mut guard = self.rng.lock().unwrap_or_else(|e| e.into_inner());
        rrelu(x, self.lower, self.upper, self.training, Some(&mut *guard))
    }
}

impl Default for RReLU {
    fn default() -> Self {
        Self {
            lower: 1.0 / 8.0,
            upper: 1.0 / 3.0,
            training: true,
            rng: Mutex::new(Generator::new(0)),
        }
    }
}

impl Clone for RReLU {
    fn clone(&self) -> Self {
        let gen = self.rng.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            lower: self.lower,
            upper: self.upper,
            training: self.training,
            rng: Mutex::new(gen),
        }
    }
}

impl fmt::Debug for RReLU {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RReLU")
            .field("lower", &self.lower)
            .field("upper", &self.upper)
            .field("training", &self.training)
            .finish()
    }
}

impl Module for RReLU {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        RReLU::forward(self, x)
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

/// Hard shrinkage activation module matching `torch.nn.Hardshrink`.
#[derive(Debug, Clone)]
pub struct Hardshrink {
    pub lambd: f64,
    training: bool,
}

impl Hardshrink {
    pub fn new(lambd: f64) -> FireResult<Self> {
        if !lambd.is_finite() || lambd < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "Hardshrink lambd must be finite and >= 0, got {lambd}"
            )));
        }
        Ok(Self {
            lambd,
            training: true,
        })
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        hardshrink(x, self.lambd)
    }
}

impl Default for Hardshrink {
    fn default() -> Self {
        Self {
            lambd: 0.5,
            training: true,
        }
    }
}

impl Module for Hardshrink {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Hardshrink::forward(self, x)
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

/// Soft shrinkage activation module matching `torch.nn.Softshrink`.
#[derive(Debug, Clone)]
pub struct Softshrink {
    pub lambd: f64,
    training: bool,
}

impl Softshrink {
    pub fn new(lambd: f64) -> FireResult<Self> {
        if !lambd.is_finite() || lambd < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "Softshrink lambd must be finite and >= 0, got {lambd}"
            )));
        }
        Ok(Self {
            lambd,
            training: true,
        })
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        softshrink(x, self.lambd)
    }
}

impl Default for Softshrink {
    fn default() -> Self {
        Self {
            lambd: 0.5,
            training: true,
        }
    }
}

impl Module for Softshrink {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Softshrink::forward(self, x)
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

/// Threshold activation module matching `torch.nn.Threshold`.
#[derive(Debug, Clone)]
pub struct Threshold {
    pub threshold: f64,
    pub value: f64,
    training: bool,
}

impl Threshold {
    pub fn new(threshold: f64, value: f64) -> FireResult<Self> {
        if !threshold.is_finite() || !value.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "Threshold requires finite threshold ({threshold}) and value ({value})"
            )));
        }
        Ok(Self {
            threshold,
            value,
            training: true,
        })
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        threshold(x, self.threshold, self.value)
    }
}

impl Module for Threshold {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Threshold::forward(self, x)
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
