//! Tensor materialization, host/device transfer, and dtype conversion.

use std::sync::Arc;

use fire_backend::StorageBuffer;
use fire_types::{DType, Device, FireError, FireResult};

use crate::autograd::{is_grad_enabled, GradNode};
use crate::tensor::{checked_byte_len, Tensor};

struct ContiguousBackward {
    input: Tensor,
}

impl GradNode for ContiguousBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.clone())])
    }
}

struct ToDeviceBackward {
    input: Tensor,
    src_device: Device,
}

impl GradNode for ToDeviceBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.to_device(self.src_device)?)])
    }
}

struct ToDTypeBackward {
    input: Tensor,
    src_dtype: DType,
}

impl GradNode for ToDTypeBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.to_dtype(self.src_dtype)?)])
    }
}

impl Tensor {
    /// Returns a dense C-contiguous tensor with `storage_offset == 0` (no-op if already packed).
    pub fn contiguous(&self) -> FireResult<Self> {
        if self.is_dense_packed() {
            return Ok(self.clone());
        }
        let buf = self.with_view(fire_backend::materialize_contiguous)?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(ContiguousBackward {
                input: self.clone(),
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            buf,
            self.shape().clone(),
            self.dtype(),
            grad_fn,
        ))
    }

    /// Moves or copies this tensor onto `device` (no-op if already on `device`).
    pub fn to_device(&self, device: Device) -> FireResult<Self> {
        if self.device() == device {
            return Ok(self.clone());
        }
        let byte_len = checked_byte_len(self.numel(), self.dtype())?;
        let buf = if device == Device::Meta {
            StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?
        } else if self.device() == Device::Meta {
            return Err(FireError::InvalidArgument(format!(
                "Cannot copy materialized data from Meta device to {device}"
            )));
        } else {
            let bytes = self.to_bytes()?;
            StorageBuffer::from_bytes(device, &bytes)?
        };

        if self.is_leaf() {
            Ok(Self::from_buffer_leaf(
                buf,
                self.shape().clone(),
                self.dtype(),
                self.requires_grad(),
            ))
        } else {
            let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
                Some(Arc::new(ToDeviceBackward {
                    input: self.clone(),
                    src_device: self.device(),
                }))
            } else {
                None
            };
            Ok(Self::from_buffer_with_grad(
                buf,
                self.shape().clone(),
                self.dtype(),
                grad_fn,
            ))
        }
    }

    /// Casts this tensor to `dtype` using `fire_types::DType` bit conversions (zero `unsafe`).
    pub fn to_dtype(&self, dtype: DType) -> FireResult<Self> {
        if self.dtype() == dtype {
            return Ok(self.clone());
        }
        let dst_byte_len = checked_byte_len(self.numel(), dtype)?;
        let buf = if self.device() == Device::Meta {
            StorageBuffer::alloc_zeroed(Device::Meta, dst_byte_len)?
        } else {
            crate::record_host_fallback(self.device());
            let src_bytes = self.to_bytes()?;
            let dst_bytes = convert_raw_bytes(&src_bytes, self.dtype(), dtype)?;
            StorageBuffer::from_bytes(self.device(), &dst_bytes)?
        };

        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled()
            && self.requires_grad()
            && self.dtype().is_floating_point()
            && dtype.is_floating_point()
        {
            Some(Arc::new(ToDTypeBackward {
                input: self.clone(),
                src_dtype: self.dtype(),
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            buf,
            self.shape().clone(),
            dtype,
            grad_fn,
        ))
    }

    /// Copies the logical row-major bytes of this tensor to host memory.
    pub fn to_bytes(&self) -> FireResult<Vec<u8>> {
        if self.is_dense_packed() {
            self.storage()
                .with_buffer(StorageBuffer::copy_to_host_bytes)
        } else {
            let buf = self.with_view(fire_backend::materialize_contiguous)?;
            buf.copy_to_host_bytes()
        }
    }

    /// Copies floating-point logical elements to a host `Vec<f32>`.
    pub fn to_f32_vec(&self) -> FireResult<Vec<f32>> {
        match self.dtype() {
            DType::F32 => {
                if self.is_dense_packed() {
                    self.storage().with_buffer(StorageBuffer::copy_to_host_f32)
                } else {
                    let buf = self.with_view(fire_backend::materialize_contiguous)?;
                    buf.copy_to_host_f32()
                }
            }
            DType::F16 => {
                let bytes = self.to_bytes()?;
                Ok(bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| DType::f16_bits_to_f32(u16::from_le_bytes(c)))
                    .collect())
            }
            DType::BF16 => {
                let bytes = self.to_bytes()?;
                Ok(bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| DType::bf16_bits_to_f32(u16::from_le_bytes(c)))
                    .collect())
            }
            other => Err(FireError::DTypeMismatch(format!(
                "to_f32_vec() requires floating-point dtype, got {other}"
            ))),
        }
    }

    /// Copies `I32` logical elements to a host `Vec<i32>`.
    pub fn to_i32_vec(&self) -> FireResult<Vec<i32>> {
        if self.dtype() != DType::I32 {
            return Err(FireError::DTypeMismatch(format!(
                "to_i32_vec() requires I32 dtype, got {}",
                self.dtype()
            )));
        }
        if self.is_dense_packed() {
            self.storage().with_buffer(StorageBuffer::copy_to_host_i32)
        } else {
            let buf = self.with_view(fire_backend::materialize_contiguous)?;
            buf.copy_to_host_i32()
        }
    }

    /// Copies `I8` logical elements to a host `Vec<i8>`.
    pub fn to_i8_vec(&self) -> FireResult<Vec<i8>> {
        if self.dtype() != DType::I8 {
            return Err(FireError::DTypeMismatch(format!(
                "to_i8_vec() requires I8 dtype, got {}",
                self.dtype()
            )));
        }
        if self.is_dense_packed() {
            self.storage().with_buffer(StorageBuffer::copy_to_host_i8)
        } else {
            let buf = self.with_view(fire_backend::materialize_contiguous)?;
            buf.copy_to_host_i8()
        }
    }

    /// Extracts the single scalar value from a 1-element floating-point tensor.
    pub fn item_f32(&self) -> FireResult<f32> {
        if self.numel() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "item_f32() requires a 1-element tensor, got shape {}",
                self.shape()
            )));
        }
        let vals = self.to_f32_vec()?;
        vals.first()
            .copied()
            .ok_or_else(|| FireError::InvalidArgument("Scalar tensor has no data".into()))
    }
}

fn convert_raw_bytes(src: &[u8], from: DType, to: DType) -> FireResult<Vec<u8>> {
    let src_size = from.byte_size();
    if !src.len().is_multiple_of(src_size) {
        return Err(FireError::InvalidArgument(format!(
            "Source byte length {} is not divisible by {from} element size {src_size}",
            src.len()
        )));
    }
    let count = src.len() / src_size;
    let mut out = Vec::with_capacity(checked_byte_len(count, to)?);

    for chunk in src.chunks_exact(src_size) {
        let v: f64 = match from {
            DType::F32 => f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64,
            DType::F16 => DType::f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])) as f64,
            DType::BF16 => DType::bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])) as f64,
            DType::I32 => i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64,
            DType::I8 => (chunk[0] as i8) as f64,
            DType::U8 => chunk[0] as f64,
            DType::Bool => {
                if chunk[0] != 0 {
                    1.0
                } else {
                    0.0
                }
            }
        };

        match to {
            DType::F32 => out.extend_from_slice(&(v as f32).to_le_bytes()),
            DType::F16 => out.extend_from_slice(&DType::f32_to_f16_bits(v as f32).to_le_bytes()),
            DType::BF16 => out.extend_from_slice(&DType::f32_to_bf16_bits(v as f32).to_le_bytes()),
            DType::I32 => out.extend_from_slice(&(v as i32).to_le_bytes()),
            DType::I8 => out.push((v as i8) as u8),
            DType::U8 => out.push(v as u8),
            DType::Bool => out.push(u8::from(v != 0.0)),
        }
    }

    Ok(out)
}
