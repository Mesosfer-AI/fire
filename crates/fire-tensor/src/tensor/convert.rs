//! Tensor materialization, host/device transfer, and dtype conversion.

use std::fmt::Display;
use std::sync::Arc;

use fire_backend::StorageBuffer;
use fire_types::{DType, Device, FireError, FireResult};

use crate::autograd::{is_grad_enabled, GradNode, SavedSlot};
use crate::tensor::{checked_byte_len, Tensor};

struct ContiguousBackward {
    input: SavedSlot<Tensor>,
}

impl GradNode for ContiguousBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.clone())])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct ToDeviceBackward {
    input: SavedSlot<Tensor>,
    src_device: Device,
}

impl GradNode for ToDeviceBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.to_device(self.src_device)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct ToDTypeBackward {
    input: SavedSlot<Tensor>,
    src_dtype: DType,
}

impl GradNode for ToDTypeBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.to_dtype(self.src_dtype)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

fn validate_indices<T: Copy + Display>(
    vals: Vec<T>,
    bound: usize,
    op: &str,
) -> FireResult<Vec<usize>>
where
    usize: TryFrom<T>,
{
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        let idx = usize::try_from(v).map_err(|_| {
            FireError::OutOfBounds(format!("{op}: index {v} out of bounds for size {bound}"))
        })?;
        if idx >= bound {
            return Err(FireError::OutOfBounds(format!(
                "{op}: index {v} out of bounds for size {bound}"
            )));
        }
        out.push(idx);
    }
    Ok(out)
}

impl Tensor {
    /// Returns a dense C-contiguous tensor with `storage_offset == 0` (no-op if already packed).
    pub fn contiguous(&self) -> FireResult<Self> {
        if self.is_dense_packed() {
            return Ok(self.clone());
        }
        let buf = self.with_view(fire_backend::materialize_contiguous)?;
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
                Some(Arc::new(ContiguousBackward {
                    input: SavedSlot::new(self.clone()),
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

    /// Allocates a deep, independent contiguous copy of this tensor backed by a new `StorageBuffer`.
    pub fn clone_tensor(&self) -> FireResult<Self> {
        let buf = if self.device() == Device::Meta {
            StorageBuffer::alloc_zeroed(
                Device::Meta,
                checked_byte_len(self.numel(), self.dtype())?,
            )?
        } else {
            self.with_view(fire_backend::materialize_contiguous)?
        };
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
                Some(Arc::new(ContiguousBackward {
                    input: SavedSlot::new(self.clone()),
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

        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
                Some(Arc::new(ToDeviceBackward {
                    input: SavedSlot::new(self.clone()),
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

    /// Casts this tensor to `dtype` natively on iGPU or via `fire_types::DType` bit conversions
    /// on CPU (zero `unsafe`).
    pub fn to_dtype(&self, dtype: DType) -> FireResult<Self> {
        if self.dtype() == dtype {
            return Ok(self.clone());
        }
        let dst_byte_len = checked_byte_len(self.numel(), dtype)?;
        let buf = if self.device() == Device::Meta {
            StorageBuffer::alloc_zeroed(Device::Meta, dst_byte_len)?
        } else if self.numel() == 0 {
            StorageBuffer::alloc_zeroed(self.device(), 0)?
        } else if self.device() == Device::Igpu && self.dtype() != DType::F64 && dtype != DType::F64
        {
            self.with_view(|vx| fire_backend::run_cast(vx, dtype))?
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
                input: SavedSlot::new(self.clone()),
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

    fn read_packed<T>(&self, read: fn(&StorageBuffer) -> FireResult<T>) -> FireResult<T> {
        if self.is_dense_packed() {
            self.storage().with_buffer(read)
        } else {
            let buf = self.with_view(fire_backend::materialize_contiguous)?;
            read(&buf)
        }
    }

    /// Copies the logical row-major bytes of this tensor to host memory.
    pub fn to_bytes(&self) -> FireResult<Vec<u8>> {
        self.read_packed(StorageBuffer::copy_to_host_bytes)
    }

    /// Copies floating-point logical elements to a host `Vec<f32>`.
    pub fn to_f32_vec(&self) -> FireResult<Vec<f32>> {
        match self.dtype() {
            DType::F32 => self.read_packed(StorageBuffer::copy_to_host_f32),
            DType::F64 => {
                let bytes = self.to_bytes()?;
                Ok(bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&c| f64::from_le_bytes(c) as f32)
                    .collect())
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
            DType::F8E4M3Fn => {
                let bytes = self.to_bytes()?;
                Ok(bytes.into_iter().map(DType::f8e4m3fn_bits_to_f32).collect())
            }
            DType::F8E5M2 => {
                let bytes = self.to_bytes()?;
                Ok(bytes.into_iter().map(DType::f8e5m2_bits_to_f32).collect())
            }
            other => Err(FireError::DTypeMismatch(format!(
                "to_f32_vec() requires floating-point dtype, got {other}"
            ))),
        }
    }

    /// Copies floating-point logical elements (`F64`, `F32`, `F16`, `BF16`) to a host `Vec<f64>`.
    pub fn to_f64_vec(&self) -> FireResult<Vec<f64>> {
        match self.dtype() {
            DType::F64 => self.read_packed(StorageBuffer::copy_to_host_f64),
            DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2 => {
                Ok(self.to_f32_vec()?.into_iter().map(f64::from).collect())
            }
            other => Err(FireError::DTypeMismatch(format!(
                "to_f64_vec() requires floating-point dtype, got {other}"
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
        self.read_packed(StorageBuffer::copy_to_host_i32)
    }

    /// Copies `I64` logical elements to a host `Vec<i64>`.
    pub fn to_i64_vec(&self) -> FireResult<Vec<i64>> {
        if self.dtype() != DType::I64 {
            return Err(FireError::DTypeMismatch(format!(
                "to_i64_vec() requires I64 dtype, got {}",
                self.dtype()
            )));
        }
        self.read_packed(StorageBuffer::copy_to_host_i64)
    }

    /// Extracts integer indices (`I32` or `I64`) validated to lie in `0..bound`.
    pub fn to_index_usize_vec(&self, bound: usize, op: &str) -> FireResult<Vec<usize>> {
        match self.dtype() {
            DType::I32 => validate_indices(self.to_i32_vec()?, bound, op),
            DType::I64 => validate_indices(self.to_i64_vec()?, bound, op),
            other => Err(FireError::DTypeMismatch(format!(
                "{op}: index tensor requires I32 or I64 dtype, got {other}"
            ))),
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
        self.read_packed(StorageBuffer::copy_to_host_i8)
    }

    /// Copies `Bool` logical elements to a host `Vec<bool>`.
    pub fn to_bool_vec(&self) -> FireResult<Vec<bool>> {
        if self.dtype() != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "to_bool_vec() requires Bool dtype, got {}",
                self.dtype()
            )));
        }
        self.read_packed(StorageBuffer::copy_to_host_bool)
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

    /// Extracts the single scalar value from a 1-element integer tensor (`I64`, `I32`, `I8`, `U8`).
    pub fn item_i64(&self) -> FireResult<i64> {
        if self.numel() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "item_i64() requires a 1-element tensor, got shape {}",
                self.shape()
            )));
        }
        let val = match self.dtype() {
            DType::I64 => self.to_i64_vec()?.first().copied(),
            DType::I32 => self.to_i32_vec()?.first().map(|&v| i64::from(v)),
            DType::I8 => self.to_i8_vec()?.first().map(|&v| i64::from(v)),
            DType::U8 => self.to_bytes()?.first().map(|&v| i64::from(v)),
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "item_i64() requires integer dtype, got {other}"
                )));
            }
        };
        val.ok_or_else(|| FireError::InvalidArgument("Scalar tensor has no data".into()))
    }

    /// Extracts the single scalar value from a 1-element `Bool` tensor.
    pub fn item_bool(&self) -> FireResult<bool> {
        if self.numel() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "item_bool() requires a 1-element tensor, got shape {}",
                self.shape()
            )));
        }
        let vals = self.to_bool_vec()?;
        vals.first()
            .copied()
            .ok_or_else(|| FireError::InvalidArgument("Scalar tensor has no data".into()))
    }
}

pub(crate) fn convert_raw_bytes(src: &[u8], from: DType, to: DType) -> FireResult<Vec<u8>> {
    let src_size = from.byte_size();
    if !src.len().is_multiple_of(src_size) {
        return Err(FireError::InvalidArgument(format!(
            "Source byte length {} is not divisible by {from} element size {src_size}",
            src.len()
        )));
    }
    if from == to {
        return Ok(src.to_vec());
    }
    let count = src.len() / src_size;
    let mut out = Vec::with_capacity(checked_byte_len(count, to)?);

    // Preserve exact 64-bit integer precision when converting among integer/bool dtypes.
    if !from.is_floating_point()
        && !to.is_floating_point()
        && !from.is_complex()
        && !to.is_complex()
    {
        for chunk in src.chunks_exact(src_size) {
            let v: i64 = match from {
                DType::I64 => i64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]),
                DType::I32 => {
                    i64::from(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                }
                DType::I8 => i64::from(chunk[0] as i8),
                DType::U8 => i64::from(chunk[0]),
                DType::Bool => i64::from(chunk[0] != 0),
                DType::F64
                | DType::F32
                | DType::F16
                | DType::BF16
                | DType::F8E4M3Fn
                | DType::F8E5M2
                | DType::Complex64
                | DType::Complex128 => unreachable!(),
            };
            match to {
                DType::I64 => out.extend_from_slice(&v.to_le_bytes()),
                DType::I32 => out.extend_from_slice(&(v as i32).to_le_bytes()),
                DType::I8 => out.push((v as i8) as u8),
                DType::U8 => out.push(v as u8),
                DType::Bool => out.push(u8::from(v != 0)),
                DType::F64
                | DType::F32
                | DType::F16
                | DType::BF16
                | DType::F8E4M3Fn
                | DType::F8E5M2
                | DType::Complex64
                | DType::Complex128 => unreachable!(),
            }
        }
        return Ok(out);
    }

    // Complex-to-complex cast preserves both real and imaginary parts.
    if from.is_complex() && to.is_complex() {
        for chunk in src.chunks_exact(src_size) {
            let (re, im) = match from {
                DType::Complex64 => (
                    f64::from(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])),
                    f64::from(f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]])),
                ),
                DType::Complex128 => (
                    f64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]),
                    f64::from_le_bytes([
                        chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                        chunk[15],
                    ]),
                ),
                _ => unreachable!(),
            };
            match to {
                DType::Complex64 => {
                    out.extend_from_slice(&(re as f32).to_le_bytes());
                    out.extend_from_slice(&(im as f32).to_le_bytes());
                }
                DType::Complex128 => {
                    out.extend_from_slice(&re.to_le_bytes());
                    out.extend_from_slice(&im.to_le_bytes());
                }
                _ => unreachable!(),
            }
        }
        return Ok(out);
    }

    for chunk in src.chunks_exact(src_size) {
        let v: f64 = match from {
            DType::F64 => f64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]),
            DType::F32 => f64::from(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])),
            DType::F16 => f64::from(DType::f16_bits_to_f32(u16::from_le_bytes([
                chunk[0], chunk[1],
            ]))),
            DType::BF16 => f64::from(DType::bf16_bits_to_f32(u16::from_le_bytes([
                chunk[0], chunk[1],
            ]))),
            DType::F8E4M3Fn => f64::from(DType::f8e4m3fn_bits_to_f32(chunk[0])),
            DType::F8E5M2 => f64::from(DType::f8e5m2_bits_to_f32(chunk[0])),
            DType::I64 => i64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]) as f64,
            DType::I32 => f64::from(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])),
            DType::I8 => f64::from(chunk[0] as i8),
            DType::U8 => f64::from(chunk[0]),
            DType::Bool => {
                if chunk[0] != 0 {
                    1.0
                } else {
                    0.0
                }
            }
            DType::Complex64 => {
                f64::from(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            }
            DType::Complex128 => f64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]),
        };

        match to {
            DType::F64 => out.extend_from_slice(&v.to_le_bytes()),
            DType::F32 => out.extend_from_slice(&(v as f32).to_le_bytes()),
            DType::F16 => out.extend_from_slice(&DType::f32_to_f16_bits(v as f32).to_le_bytes()),
            DType::BF16 => out.extend_from_slice(&DType::f32_to_bf16_bits(v as f32).to_le_bytes()),
            DType::F8E4M3Fn => out.push(DType::f32_to_f8e4m3fn_bits(v as f32)),
            DType::F8E5M2 => out.push(DType::f32_to_f8e5m2_bits(v as f32)),
            DType::I64 => out.extend_from_slice(&(v as i64).to_le_bytes()),
            DType::I32 => out.extend_from_slice(&(v as i32).to_le_bytes()),
            DType::I8 => out.push((v as i8) as u8),
            DType::U8 => out.push(v as u8),
            DType::Bool => out.push(u8::from(v != 0.0)),
            DType::Complex64 => {
                out.extend_from_slice(&(v as f32).to_le_bytes());
                out.extend_from_slice(&0.0f32.to_le_bytes());
            }
            DType::Complex128 => {
                out.extend_from_slice(&v.to_le_bytes());
                out.extend_from_slice(&0.0f64.to_le_bytes());
            }
        }
    }

    Ok(out)
}
