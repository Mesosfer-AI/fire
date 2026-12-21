use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

use super::{scalar_like, validate_float_pair, validate_float_single};
use crate::module::{convert_tensor, Module};

/// Numerically stable softplus `softplus(x, beta, threshold)` with exact derivative `sigmoid(beta * x)`
/// everywhere (including `x == 0`) and overflow protection above `beta * x > threshold`.
fn softplus_fn(x: &Tensor, beta: f32, threshold: f32) -> FireResult<Tensor> {
    let beta_t = scalar_like(f64::from(beta), x)?;
    let bx = x.mul(&beta_t)?;
    let above = bx.gt_scalar(f64::from(threshold))?;
    let bx_safe = bx.clamp(None, Some(f64::from(threshold)))?;
    let sp = bx_safe.exp()?.log1p()?.div(&beta_t)?;
    Tensor::where_cond(&above, x, &sp)
}

/// Leaky ReLU activation matching `torch.nn.LeakyReLU(negative_slope)`.
#[derive(Debug, Clone)]
pub struct LeakyReLU {
    pub negative_slope: f32,
    training: bool,
}

impl LeakyReLU {
    /// Creates a `LeakyReLU` module (`negative_slope` must be finite; PyTorch default `0.01`).
    pub fn new(negative_slope: f32) -> FireResult<Self> {
        if !negative_slope.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "LeakyReLU negative_slope must be finite, got {negative_slope}"
            )));
        }
        Ok(Self {
            negative_slope,
            training: true,
        })
    }

    /// Applies `where(x > 0, x, negative_slope * x)`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("LeakyReLU", x)?;
        let slope = scalar_like(f64::from(self.negative_slope), x)?;
        Tensor::where_cond(&x.gt_scalar(0.0)?, x, &x.mul(&slope)?)
    }
}

impl Default for LeakyReLU {
    fn default() -> Self {
        Self {
            negative_slope: 0.01,
            training: true,
        }
    }
}

impl Module for LeakyReLU {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LeakyReLU::forward(self, x)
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

/// Exponential Linear Unit matching `torch.nn.ELU(alpha)`.
#[derive(Debug, Clone)]
pub struct ELU {
    pub alpha: f32,
    training: bool,
}

impl ELU {
    /// Creates an `ELU` module (PyTorch default `alpha = 1.0`).
    pub fn new(alpha: f32) -> FireResult<Self> {
        if !alpha.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "ELU alpha must be finite, got {alpha}"
            )));
        }
        Ok(Self {
            alpha,
            training: true,
        })
    }

    /// Applies `where(x > 0, x, alpha * (exp(x) - 1))` without overflow for large positive `x`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("ELU", x)?;
        let alpha_t = scalar_like(f64::from(self.alpha), x)?;
        let neg_x = x.clamp(None, Some(0.0))?;
        let neg_branch = neg_x.expm1()?.mul(&alpha_t)?;
        Tensor::where_cond(&x.gt_scalar(0.0)?, x, &neg_branch)
    }
}

impl Default for ELU {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            training: true,
        }
    }
}

impl Module for ELU {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ELU::forward(self, x)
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

const SELU_ALPHA: f64 = 1.673_263_242_354_377_2;
const SELU_SCALE: f64 = 1.050_700_987_355_480_5;

/// Scaled Exponential Linear Unit matching `torch.nn.SELU`.
#[derive(Debug, Clone)]
pub struct SELU {
    training: bool,
}

impl SELU {
    /// Creates a `SELU` module.
    pub fn new() -> Self {
        Self { training: true }
    }

    /// Applies `SCALE * where(x > 0, x, ALPHA * expm1(x))`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("SELU", x)?;
        let alpha_t = scalar_like(SELU_ALPHA, x)?;
        let scale_t = scalar_like(SELU_SCALE, x)?;
        let neg_x = x.clamp(None, Some(0.0))?;
        let neg_branch = neg_x.expm1()?.mul(&alpha_t)?;
        Tensor::where_cond(&x.gt_scalar(0.0)?, x, &neg_branch)?.mul(&scale_t)
    }
}

impl Default for SELU {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for SELU {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        SELU::forward(self, x)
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

/// Continuously Differentiable Exponential Linear Unit matching `torch.nn.CELU(alpha)`.
#[derive(Debug, Clone)]
pub struct CELU {
    pub alpha: f32,
    training: bool,
}

impl CELU {
    /// Creates a `CELU` module (`alpha` must be finite and non-zero; PyTorch default `1.0`).
    pub fn new(alpha: f32) -> FireResult<Self> {
        if !alpha.is_finite() || alpha == 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "CELU alpha must be finite and non-zero, got {alpha}"
            )));
        }
        Ok(Self {
            alpha,
            training: true,
        })
    }

    /// Applies `max(0, x) + min(0, alpha * (exp(x / alpha) - 1))`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("CELU", x)?;
        let alpha_t = scalar_like(f64::from(self.alpha), x)?;
        let neg_x = x.clamp(None, Some(0.0))?;
        let neg_branch = neg_x.div(&alpha_t)?.expm1()?.mul(&alpha_t)?;
        Tensor::where_cond(&x.gt_scalar(0.0)?, x, &neg_branch)
    }
}

impl Default for CELU {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            training: true,
        }
    }
}

impl Module for CELU {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        CELU::forward(self, x)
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

/// Mish activation (`x * tanh(softplus(x))`) matching `torch.nn.Mish`.
#[derive(Debug, Clone)]
pub struct Mish {
    training: bool,
}

impl Mish {
    /// Creates a `Mish` module.
    pub fn new() -> Self {
        Self { training: true }
    }

    /// Applies `x * tanh(softplus(x))`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("Mish", x)?;
        let sp = softplus_fn(x, 1.0, 20.0)?;
        x.mul(&sp.tanh()?)
    }
}

impl Default for Mish {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Mish {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Mish::forward(self, x)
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

/// Hardswish activation matching `torch.nn.Hardswish`.
#[derive(Debug, Clone)]
pub struct Hardswish {
    training: bool,
}

impl Hardswish {
    /// Creates a `Hardswish` module.
    pub fn new() -> Self {
        Self { training: true }
    }

    /// Applies `x * clamp(x + 3, 0, 6) / 6`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("Hardswish", x)?;
        let three = scalar_like(3.0, x)?;
        let six = scalar_like(6.0, x)?;
        let gate = x.add(&three)?.clamp(Some(0.0), Some(6.0))?.div(&six)?;
        x.mul(&gate)
    }
}

impl Default for Hardswish {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Hardswish {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Hardswish::forward(self, x)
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

/// Hardsigmoid activation matching `torch.nn.Hardsigmoid`.
#[derive(Debug, Clone)]
pub struct Hardsigmoid {
    training: bool,
}

impl Hardsigmoid {
    /// Creates a `Hardsigmoid` module.
    pub fn new() -> Self {
        Self { training: true }
    }

    /// Applies `clamp(x + 3, 0, 6) / 6`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("Hardsigmoid", x)?;
        let three = scalar_like(3.0, x)?;
        let six = scalar_like(6.0, x)?;
        x.add(&three)?.clamp(Some(0.0), Some(6.0))?.div(&six)
    }
}

impl Default for Hardsigmoid {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Hardsigmoid {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Hardsigmoid::forward(self, x)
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

/// Hardtanh activation matching `torch.nn.Hardtanh(min_val, max_val)`.
#[derive(Debug, Clone)]
pub struct Hardtanh {
    pub min_val: f32,
    pub max_val: f32,
    training: bool,
}

impl Hardtanh {
    /// Creates a `Hardtanh` module (`min_val <= max_val`; PyTorch defaults `-1.0, 1.0`).
    pub fn new(min_val: f32, max_val: f32) -> FireResult<Self> {
        if !min_val.is_finite() || !max_val.is_finite() || min_val > max_val {
            return Err(FireError::InvalidArgument(format!(
                "Hardtanh requires finite min_val <= max_val, got ({min_val}, {max_val})"
            )));
        }
        Ok(Self {
            min_val,
            max_val,
            training: true,
        })
    }

    /// Applies `clamp(x, min_val, max_val)`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("Hardtanh", x)?;
        x.clamp(Some(f64::from(self.min_val)), Some(f64::from(self.max_val)))
    }
}

impl Default for Hardtanh {
    fn default() -> Self {
        Self {
            min_val: -1.0,
            max_val: 1.0,
            training: true,
        }
    }
}

impl Module for Hardtanh {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Hardtanh::forward(self, x)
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

/// Softplus activation matching `torch.nn.Softplus(beta, threshold)`.
#[derive(Debug, Clone)]
pub struct Softplus {
    pub beta: f32,
    pub threshold: f32,
    training: bool,
}

impl Softplus {
    /// Creates a `Softplus` module (PyTorch defaults `beta = 1.0, threshold = 20.0`).
    pub fn new(beta: f32, threshold: f32) -> FireResult<Self> {
        if !beta.is_finite() || beta == 0.0 || !threshold.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "Softplus requires finite non-zero beta and finite threshold, got ({beta}, {threshold})"
            )));
        }
        Ok(Self {
            beta,
            threshold,
            training: true,
        })
    }

    /// Applies `where(beta * x > threshold, x, log1p(exp(beta * x)) / beta)`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("Softplus", x)?;
        softplus_fn(x, self.beta, self.threshold)
    }
}

impl Default for Softplus {
    fn default() -> Self {
        Self {
            beta: 1.0,
            threshold: 20.0,
            training: true,
        }
    }
}

impl Module for Softplus {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Softplus::forward(self, x)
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

/// Softsign activation (`x / (1 + |x|)`) matching `torch.nn.Softsign`.
#[derive(Debug, Clone)]
pub struct Softsign {
    training: bool,
}

impl Softsign {
    /// Creates a `Softsign` module.
    pub fn new() -> Self {
        Self { training: true }
    }

    /// Applies `x / (1 + |x|)`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("Softsign", x)?;
        let one = scalar_like(1.0, x)?;
        x.div(&one.add(&x.abs()?)?)
    }
}

impl Default for Softsign {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Softsign {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Softsign::forward(self, x)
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

/// LogSigmoid activation (`log(sigmoid(x)) = -softplus(-x)`) matching `torch.nn.LogSigmoid`.
#[derive(Debug, Clone)]
pub struct LogSigmoid {
    training: bool,
}

impl LogSigmoid {
    /// Creates a `LogSigmoid` module.
    pub fn new() -> Self {
        Self { training: true }
    }

    /// Applies `-softplus(-x)` stably across all real inputs.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("LogSigmoid", x)?;
        softplus_fn(&x.neg()?, 1.0, 20.0)?.neg()
    }
}

impl Default for LogSigmoid {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for LogSigmoid {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LogSigmoid::forward(self, x)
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

/// Parametric ReLU with learnable `weight` parameter `[num_parameters]` matching `torch.nn.PReLU`.
#[derive(Debug, Clone)]
pub struct PReLU {
    pub weight: Tensor,
    pub num_parameters: usize,
    training: bool,
}

impl PReLU {
    /// Creates a `PReLU` layer with `num_parameters` learnable slopes initialized to `init`
    /// (PyTorch defaults: `num_parameters = 1, init = 0.25`).
    pub fn new(num_parameters: usize, init: f32, device: Device) -> FireResult<Self> {
        if num_parameters == 0 {
            return Err(FireError::InvalidArgument(
                "PReLU num_parameters must be > 0".into(),
            ));
        }
        if !init.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "PReLU init must be finite, got {init}"
            )));
        }
        let weight =
            Tensor::full_with_dtype(&[num_parameters], f64::from(init), DType::F32, device)?
                .with_requires_grad(true);
        Ok(Self {
            weight,
            num_parameters,
            training: true,
        })
    }

    /// Constructs a `PReLU` layer from an existing 1D `weight` tensor.
    pub fn from_weight(weight: Tensor) -> FireResult<Self> {
        validate_float_single("PReLU weight", &weight)?;
        if weight.rank() != 1 || weight.dims()[0] == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "PReLU weight must be non-empty 1D [num_parameters], got {}",
                weight.shape()
            )));
        }
        let num_parameters = weight.dims()[0];
        Ok(Self {
            weight,
            num_parameters,
            training: true,
        })
    }

    /// Applies `where(x > 0, x, weight * x)` broadcasting `weight` over channel dim 1 (or dim 0 for 1D `x`).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_pair("PReLU", x, &self.weight)?;
        let w_broadcast = if self.num_parameters == 1 {
            if x.rank() == 0 {
                self.weight.reshape(&[])?
            } else {
                self.weight.clone()
            }
        } else if x.rank() == 1 {
            if x.dims()[0] != self.num_parameters {
                return Err(FireError::ShapeMismatch(format!(
                    "PReLU expected 1D input of length {}, got {}",
                    self.num_parameters,
                    x.shape()
                )));
            }
            self.weight.clone()
        } else if x.rank() >= 2 {
            if x.dims()[1] != self.num_parameters {
                return Err(FireError::ShapeMismatch(format!(
                    "PReLU expected dim 1 == {}, got input shape {}",
                    self.num_parameters,
                    x.shape()
                )));
            }
            let mut shape = vec![1usize; x.rank()];
            shape[1] = self.num_parameters;
            self.weight.reshape(&shape)?
        } else {
            return Err(FireError::ShapeMismatch(format!(
                "PReLU with num_parameters={} cannot broadcast onto 0D scalar",
                self.num_parameters
            )));
        };

        Tensor::where_cond(&x.gt_scalar(0.0)?, x, &x.mul(&w_broadcast)?)
    }

    /// Returns `[self.weight]`.
    pub fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }

    /// Returns `[("weight", self.weight)]`.
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("weight".to_string(), self.weight.clone())]
    }
}

impl Module for PReLU {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        PReLU::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        PReLU::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        PReLU::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight = convert_tensor(&self.weight, device, dtype, true)?;
        Ok(())
    }
}

/// Gated Linear Unit (`a * sigmoid(b)` splitting along `dim`) matching `torch.nn.GLU(dim)`.
#[derive(Debug, Clone)]
pub struct GLU {
    pub dim: isize,
    training: bool,
}

impl GLU {
    /// Creates a `GLU` module splitting along `dim` (PyTorch default `-1`).
    pub fn new(dim: isize) -> Self {
        Self {
            dim,
            training: true,
        }
    }

    /// Splits `x` into two equal halves along `dim` and returns `a * sigmoid(b)`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("GLU", x)?;
        let d = x.shape().resolve_dim(self.dim)?;
        let size = x.dims()[d];
        if !size.is_multiple_of(2) {
            return Err(FireError::ShapeMismatch(format!(
                "GLU requires even size along dim {} (got {size} in shape {})",
                self.dim,
                x.shape()
            )));
        }
        let half = size / 2;
        let a = x.narrow(d as isize, 0, half)?;
        let b = x.narrow(d as isize, half, half)?;
        a.mul(&b.sigmoid()?)
    }
}

impl Default for GLU {
    fn default() -> Self {
        Self::new(-1)
    }
}

impl Module for GLU {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        GLU::forward(self, x)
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
