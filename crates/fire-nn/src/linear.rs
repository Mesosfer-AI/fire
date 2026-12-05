//! Dense affine projection layer (`y = x W^T + b`) supporting 2D, 3D, and N-D inputs.

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Generator};

use crate::module::{convert_tensor, Module};

/// Linear (fully connected) projection layer with weight `[out_features, in_features]`
/// and optional bias `[out_features]`.
#[derive(Debug, Clone)]
pub struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
    in_features: usize,
    out_features: usize,
}

impl Linear {
    /// Creates a new `Linear` layer with deterministic Kaiming-style scaled normal weights
    /// (`std = 1 / sqrt(in_f)`). Allocates `0 B` when `device == Device::Meta`.
    pub fn new(
        in_f: usize,
        out_f: usize,
        bias: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if in_f == 0 || out_f == 0 {
            return Err(FireError::InvalidArgument(format!(
                "Linear dimensions must be > 0, got in_f={in_f}, out_f={out_f}"
            )));
        }

        let weight = if device == Device::Meta {
            Tensor::zeros(&[out_f, in_f], DType::F32, Device::Meta)?.with_requires_grad(true)
        } else {
            let scale = 1.0 / (in_f as f32).sqrt();
            let mut rng = Generator::new(seed);
            let numel = out_f.checked_mul(in_f).ok_or_else(|| {
                FireError::InvalidArgument(format!("Linear weight size overflow: {out_f} * {in_f}"))
            })?;
            let mut vals = Vec::with_capacity(numel);
            for _ in 0..numel {
                vals.push(rng.next_normal_f32() * scale);
            }
            Tensor::from_f32(&vals, &[out_f, in_f], device)?.with_requires_grad(true)
        };

        let bias_tensor = if bias {
            Some(Tensor::zeros(&[out_f], DType::F32, device)?.with_requires_grad(true))
        } else {
            None
        };

        Ok(Self {
            weight,
            bias: bias_tensor,
            in_features: in_f,
            out_features: out_f,
        })
    }

    /// Constructs a `Linear` layer from pre-existing `weight [out_f, in_f]` and optional `bias [out_f]`.
    pub fn from_weights(weight: Tensor, bias: Option<Tensor>) -> FireResult<Self> {
        Self::from_tensors(weight, bias)
    }

    /// Constructs a `Linear` layer from pre-existing `weight [out_f, in_f]` and optional `bias [out_f]`.
    pub fn from_tensors(weight: Tensor, bias: Option<Tensor>) -> FireResult<Self> {
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "Linear weight must be 2D [out_f, in_f], got {}",
                weight.shape()
            )));
        }
        let out_features = weight.dims()[0];
        let in_features = weight.dims()[1];
        if out_features == 0 || in_features == 0 {
            return Err(FireError::InvalidArgument(format!(
                "Linear weight dimensions must be > 0, got {}",
                weight.shape()
            )));
        }

        if let Some(ref b) = bias {
            if b.rank() != 1 || b.dims()[0] != out_features {
                return Err(FireError::ShapeMismatch(format!(
                    "Linear bias expected shape [{out_features}], got {}",
                    b.shape()
                )));
            }
            if b.device() != weight.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "Linear bias device {} differs from weight device {}",
                    b.device(),
                    weight.device()
                )));
            }
        }

        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
        })
    }

    /// Returns a reference to the `[out_features, in_features]` weight tensor.
    #[inline]
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Returns a reference to the optional `[out_features]` bias tensor.
    #[inline]
    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    /// Input feature dimension.
    #[inline]
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// Output feature dimension.
    #[inline]
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Moves all parameters to `dev`, preserving `requires_grad` flags.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        let weight = convert_tensor(&self.weight, Some(dev), None, true)?;
        let bias = match &self.bias {
            Some(b) => Some(convert_tensor(b, Some(dev), None, true)?),
            None => None,
        };
        Ok(Self {
            weight,
            bias,
            in_features: self.in_features,
            out_features: self.out_features,
        })
    }

    /// Projects `x` of shape `[..., in_features]` to `[..., out_features]`.
    ///
    /// Supports 2D `[M, in_f]`, 3D `[B, T, in_f]`, and arbitrary higher-rank inputs.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "Linear expects rank >= 2 input [..., {}], got {}",
                self.in_features,
                x.shape()
            )));
        }
        let last_dim = x.dims()[x.rank() - 1];
        if last_dim != self.in_features {
            return Err(FireError::ShapeMismatch(format!(
                "Linear input trailing dim {last_dim} does not match in_features {}",
                self.in_features
            )));
        }
        if x.device() != self.weight.device() {
            return Err(FireError::DeviceMismatch(format!(
                "Linear input on {} does not match weight on {}",
                x.device(),
                self.weight.device()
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

        let wt = self.weight.t()?;
        if x.rank() == 2 {
            let y = x.matmul(&wt)?;
            return match &self.bias {
                Some(b) => add_bias(y, b),
                None => Ok(y),
            };
        }

        let leading = &x.dims()[..x.rank() - 1];
        let rows: usize = leading.iter().copied().product();
        let x2d = x.reshape(&[rows, self.in_features])?;
        let mut y2d = x2d.matmul(&wt)?;
        if let Some(ref b) = self.bias {
            y2d = add_bias(y2d, b)?;
        }
        let mut out_dims = Vec::with_capacity(x.rank());
        out_dims.extend_from_slice(leading);
        out_dims.push(self.out_features);
        y2d.reshape(&out_dims)
    }

    /// Returns all trainable parameters (`[weight]` or `[weight, bias]`).
    pub fn parameters(&self) -> Vec<Tensor> {
        let mut params = Vec::with_capacity(2);
        params.push(self.weight.clone());
        if let Some(ref b) = self.bias {
            params.push(b.clone());
        }
        params
    }

    /// Returns named parameters (`"weight"` and optional `"bias"`).
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut params = Vec::with_capacity(2);
        params.push(("weight".to_string(), self.weight.clone()));
        if let Some(ref b) = self.bias {
            params.push(("bias".to_string(), b.clone()));
        }
        params
    }
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Linear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Linear::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Linear::named_parameters(self)
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight = convert_tensor(&self.weight, device, dtype, true)?;
        if let Some(ref b) = self.bias {
            self.bias = Some(convert_tensor(b, device, dtype, true)?);
        }
        Ok(())
    }
}
