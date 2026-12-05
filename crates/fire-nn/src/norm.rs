//! Normalization layers (`RMSNorm` and `LayerNorm`) matching PyTorch semantics.

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

use crate::module::{convert_tensor, Module};

/// Root Mean Square Layer Normalization (`y = x * rsqrt(mean(x^2, -1) + eps) * weight`).
///
/// Supports both learnable affine scaling (`weight: Some(...)`) and parameterless
/// RMS normalization (`weight: None`, e.g. for QK-Norm or parameterless pre-norm).
#[derive(Debug, Clone)]
pub struct RMSNorm {
    weight: Option<Tensor>,
    dim: usize,
    eps: f32,
}

impl RMSNorm {
    /// Creates a weighted `RMSNorm` layer over trailing dimension `dim` with weight initialized to ones.
    pub fn new(dim: usize, eps: f32, device: Device) -> FireResult<Self> {
        if dim == 0 {
            return Err(FireError::InvalidArgument(
                "RMSNorm dim must be > 0".to_string(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "RMSNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        let weight = Tensor::ones(&[dim], DType::F32, device)?.with_requires_grad(true);
        Ok(Self {
            weight: Some(weight),
            dim,
            eps,
        })
    }

    /// Creates a parameterless `RMSNorm` layer over trailing dimension `dim` (`weight = None`).
    pub fn new_unweighted(dim: usize, eps: f32) -> FireResult<Self> {
        if dim == 0 {
            return Err(FireError::InvalidArgument(
                "RMSNorm dim must be > 0".to_string(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "RMSNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        Ok(Self {
            weight: None,
            dim,
            eps,
        })
    }

    /// Constructs a weighted `RMSNorm` layer from an existing 1D `weight [dim]` tensor.
    pub fn from_weight(weight: Tensor, eps: f32) -> FireResult<Self> {
        if weight.rank() != 1 || weight.dims()[0] == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "RMSNorm weight must be non-empty 1D [dim], got {}",
                weight.shape()
            )));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "RMSNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        let dim = weight.dims()[0];
        Ok(Self {
            weight: Some(weight),
            dim,
            eps,
        })
    }

    /// Returns a reference to the optional `[dim]` scale weight tensor.
    #[inline]
    pub fn weight(&self) -> Option<&Tensor> {
        self.weight.as_ref()
    }

    /// Normalized trailing feature dimension.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// Moves parameters (if weighted) to `dev`, preserving `requires_grad`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        let weight = match &self.weight {
            Some(w) => Some(convert_tensor(w, Some(dev), None, true)?),
            None => None,
        };
        Ok(Self {
            weight,
            dim: self.dim,
            eps: self.eps,
        })
    }

    /// Applies RMSNorm across the last dimension of `x`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() == 0 || x.dims()[x.rank() - 1] != self.dim {
            return Err(FireError::ShapeMismatch(format!(
                "RMSNorm expected trailing dim {}, got shape {}",
                self.dim,
                x.shape()
            )));
        }
        x.rms_norm_opt(self.weight.as_ref(), self.eps)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        match &self.weight {
            Some(w) => vec![w.clone()],
            None => Vec::new(),
        }
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        match &self.weight {
            Some(w) => vec![("weight".to_string(), w.clone())],
            None => Vec::new(),
        }
    }
}

impl Module for RMSNorm {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        RMSNorm::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        RMSNorm::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        RMSNorm::named_parameters(self)
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(ref w) = self.weight {
            self.weight = Some(convert_tensor(w, device, dtype, true)?);
        }
        Ok(())
    }
}

/// Standard Layer Normalization (`y = (x - mean) / sqrt(var + eps) * weight + bias`).
///
/// Uses the biased variance estimator (`correction=0`) matching `torch.nn.LayerNorm`.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    weight: Tensor,
    bias: Tensor,
    eps: f32,
}

impl LayerNorm {
    /// Creates a `LayerNorm` layer over trailing dimension `dim` with ones weight and zeros bias.
    pub fn new(dim: usize, eps: f32, device: Device) -> FireResult<Self> {
        if dim == 0 {
            return Err(FireError::InvalidArgument(
                "LayerNorm dim must be > 0".to_string(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LayerNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        let weight = Tensor::ones(&[dim], DType::F32, device)?.with_requires_grad(true);
        let bias = Tensor::zeros(&[dim], DType::F32, device)?.with_requires_grad(true);
        Ok(Self { weight, bias, eps })
    }

    /// Constructs a `LayerNorm` layer from existing 1D `weight [dim]` and `bias [dim]` tensors.
    pub fn from_weights(weight: Tensor, bias: Tensor, eps: f32) -> FireResult<Self> {
        Self::from_tensors(weight, bias, eps)
    }

    /// Constructs a `LayerNorm` layer from existing 1D `weight [dim]` and `bias [dim]` tensors.
    pub fn from_tensors(weight: Tensor, bias: Tensor, eps: f32) -> FireResult<Self> {
        if weight.rank() != 1 || bias.rank() != 1 || weight.dims()[0] != bias.dims()[0] {
            return Err(FireError::ShapeMismatch(format!(
                "LayerNorm weight {} and bias {} must be matching 1D tensors",
                weight.shape(),
                bias.shape()
            )));
        }
        if weight.dims()[0] == 0 {
            return Err(FireError::InvalidArgument(
                "LayerNorm dim must be > 0".to_string(),
            ));
        }
        if weight.device() != bias.device() {
            return Err(FireError::DeviceMismatch(format!(
                "LayerNorm weight on {} differs from bias on {}",
                weight.device(),
                bias.device()
            )));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LayerNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        Ok(Self { weight, bias, eps })
    }

    #[inline]
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    #[inline]
    pub fn bias(&self) -> &Tensor {
        &self.bias
    }

    #[inline]
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// Moves weight and bias to `dev`, preserving `requires_grad`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        let weight = convert_tensor(&self.weight, Some(dev), None, true)?;
        let bias = convert_tensor(&self.bias, Some(dev), None, true)?;
        Ok(Self {
            weight,
            bias,
            eps: self.eps,
        })
    }

    /// Applies LayerNorm across the last dimension of `x`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.layer_norm(&self.weight, &self.bias, self.eps)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.bias.clone()]
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![
            ("weight".to_string(), self.weight.clone()),
            ("bias".to_string(), self.bias.clone()),
        ]
    }
}

impl Module for LayerNorm {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LayerNorm::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LayerNorm::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LayerNorm::named_parameters(self)
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight = convert_tensor(&self.weight, device, dtype, true)?;
        self.bias = convert_tensor(&self.bias, device, dtype, true)?;
        Ok(())
    }
}
