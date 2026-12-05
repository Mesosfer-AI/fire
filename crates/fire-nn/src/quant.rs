//! Per-output-channel symmetric weight-only Int8 quantized linear projection.

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

use crate::linear::Linear;
use crate::module::{convert_tensor, Module};

/// Weight-only Int8 quantized linear layer storing `[out_f, in_f]` `I8` weights and
/// per-channel `[out_f]` `F32` scales (~4x weight memory reduction vs FP32).
#[derive(Debug, Clone)]
pub struct Int8Linear {
    w_q: Tensor,
    scales: Tensor,
    bias: Option<Tensor>,
    in_features: usize,
    out_features: usize,
}

impl Int8Linear {
    /// Quantizes an FP32 [`Linear`] layer using per-output-channel symmetric Int8 quantization:
    /// `scale_i = max(|row_i|) / 127.0`, `q = round(w / scale_i).clamp(-127, 127) as i8`.
    pub fn quantize_from_linear(linear: &Linear) -> FireResult<Self> {
        let w = linear.weight();
        let out_f = linear.out_features();
        let in_f = linear.in_features();
        let device = w.device();

        if device == Device::Meta {
            let w_q = Tensor::zeros(&[out_f, in_f], DType::I8, Device::Meta)?;
            let scales = Tensor::ones(&[out_f], DType::F32, Device::Meta)?;
            let bias = linear.bias().map(Tensor::detach);
            return Ok(Self {
                w_q,
                scales,
                bias,
                in_features: in_f,
                out_features: out_f,
            });
        }

        let w_vals = w.to_f32_vec()?;
        let mut q_vals = Vec::with_capacity(w_vals.len());
        let mut scales_vals = Vec::with_capacity(out_f);

        for o in 0..out_f {
            let row = &w_vals[o * in_f..(o + 1) * in_f];
            let max_abs = row.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            let inv_scale = 1.0 / scale;
            scales_vals.push(scale);

            for &v in row {
                let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
                q_vals.push(q);
            }
        }

        let w_q = Tensor::from_i8(&q_vals, &[out_f, in_f], device)?;
        let scales = Tensor::from_f32(&scales_vals, &[out_f], device)?;
        let bias = linear.bias().map(Tensor::detach);

        Ok(Self {
            w_q,
            scales,
            bias,
            in_features: in_f,
            out_features: out_f,
        })
    }

    /// Total weight storage in bytes (`w_q.numel() + scales.numel() * scales.dtype().byte_size()`).
    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.w_q.numel() + self.scales.numel() * self.scales.dtype().byte_size()
    }

    /// Returns the quantized `I8` weight tensor `[out_features, in_features]`.
    #[inline]
    pub fn weight_q(&self) -> &Tensor {
        &self.w_q
    }

    /// Returns the per-channel `F32` dequantization scale tensor `[out_features]`.
    #[inline]
    pub fn scales(&self) -> &Tensor {
        &self.scales
    }

    /// Returns the optional `F32` bias tensor `[out_features]`.
    #[inline]
    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    /// Executes fused dequantize-and-matmul on `Cpu`, `Igpu`, or `Meta` via `fire_backend::run_int8_linear`.
    ///
    /// Supports 2D `[M, in_f]`, 3D `[B, T, in_f]`, and higher-rank `[..., in_f]` inputs.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "Int8Linear expects rank >= 2 input [..., {}], got {}",
                self.in_features,
                x.shape()
            )));
        }
        let last_dim = x.dims()[x.rank() - 1];
        if last_dim != self.in_features {
            return Err(FireError::ShapeMismatch(format!(
                "Int8Linear input trailing dim {last_dim} does not match in_features {}",
                self.in_features
            )));
        }
        if x.device() != self.w_q.device() {
            return Err(FireError::DeviceMismatch(format!(
                "Int8Linear input on {} does not match weights on {}",
                x.device(),
                self.w_q.device()
            )));
        }
        if x.dtype() != self.scales.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "Int8Linear expects {} activations, got {}",
                self.scales.dtype(),
                x.dtype()
            )));
        }

        let out_dtype = x.dtype();
        let leading = &x.dims()[..x.rank() - 1];
        let rows: usize = leading.iter().copied().product();
        let x2d = if x.rank() == 2 {
            x.contiguous()?
        } else {
            x.reshape(&[rows, self.in_features])?.contiguous()?
        };

        let x2d_f32 = if x2d.dtype() == DType::F32 {
            x2d
        } else {
            x2d.to_dtype(DType::F32)?
        };
        let scales_f32 = if self.scales.dtype() == DType::F32 {
            self.scales.clone()
        } else {
            self.scales.to_dtype(DType::F32)?
        };
        let bias_f32 = match &self.bias {
            Some(b) if b.dtype() == DType::F32 => Some(b.clone()),
            Some(b) => Some(b.to_dtype(DType::F32)?),
            None => None,
        };

        let (out_shape, out_buf) = x2d_f32.with_view(|xv| {
            self.w_q.with_view(|wv| {
                scales_f32.with_view(|sv| match &bias_f32 {
                    Some(b) => {
                        b.with_view(|bv| fire_backend::run_int8_linear(xv, wv, sv, Some(bv)))
                    }
                    None => fire_backend::run_int8_linear(xv, wv, sv, None),
                })
            })
        })?;

        let y2d_f32 = Tensor::from_storage_buffer(out_buf, out_shape, DType::F32);
        let y2d = if out_dtype == DType::F32 {
            y2d_f32
        } else {
            y2d_f32.to_dtype(out_dtype)?
        };
        if x.rank() == 2 {
            Ok(y2d)
        } else {
            let mut out_dims = Vec::with_capacity(x.rank());
            out_dims.extend_from_slice(leading);
            out_dims.push(self.out_features);
            y2d.reshape(&out_dims)
        }
    }

    /// Moves quantized weights, scales, and optional bias to `dev`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        let w_q = convert_tensor(&self.w_q, Some(dev), None, false)?;
        let scales = convert_tensor(&self.scales, Some(dev), None, false)?;
        let bias = match &self.bias {
            Some(b) => Some(convert_tensor(b, Some(dev), None, true)?),
            None => None,
        };
        Ok(Self {
            w_q,
            scales,
            bias,
            in_features: self.in_features,
            out_features: self.out_features,
        })
    }
}

impl Module for Int8Linear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Int8Linear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        match &self.bias {
            Some(b) => vec![b.clone()],
            None => Vec::new(),
        }
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        match &self.bias {
            Some(b) => vec![("bias".to_string(), b.clone())],
            None => Vec::new(),
        }
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(dt) = dtype {
            if !dt.is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "Int8Linear::to_device_dtype requires floating-point dtype, got {dt}"
                )));
            }
        }
        let mut next = if let Some(dev) = device {
            self.to_device(dev)?
        } else {
            self.clone()
        };
        if let Some(dt) = dtype {
            next.scales = convert_tensor(&next.scales, None, Some(dt), false)?;
            if let Some(ref b) = next.bias {
                next.bias = Some(convert_tensor(b, None, Some(dt), true)?);
            }
        }
        *self = next;
        Ok(())
    }
}
