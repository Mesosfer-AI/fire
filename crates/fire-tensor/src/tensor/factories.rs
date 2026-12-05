//! Tensor factory constructors (`from_f32`, `from_i32`, `from_i8`, `from_bytes`, `zeros`, `ones`, `full`, `randn`, `deterministic_sin`).

use fire_backend::StorageBuffer;
use fire_types::{DType, Device, FireError, FireResult, Generator, Shape};

use crate::tensor::{checked_byte_len, Tensor};

impl Tensor {
    /// Creates a contiguous `F32` tensor from host `f32` values on `device`.
    pub fn from_f32(data: &[f32], shape: &[usize], device: Device) -> FireResult<Self> {
        let shape_obj = Shape::new(shape);
        let numel = shape_obj.numel();
        if data.len() != numel {
            return Err(FireError::ShapeMismatch(format!(
                "from_f32: expected {numel} elements for shape {shape_obj}, got {}",
                data.len()
            )));
        }
        let byte_len = checked_byte_len(numel, DType::F32)?;
        let buf = if device == Device::Meta {
            StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?
        } else {
            let mut bytes = Vec::with_capacity(byte_len);
            for &v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            StorageBuffer::from_bytes(device, &bytes)?
        };
        Ok(Self::from_storage_buffer(buf, shape_obj, DType::F32))
    }

    /// Creates a contiguous `I32` tensor from host `i32` values on `device`.
    pub fn from_i32(data: &[i32], shape: &[usize], device: Device) -> FireResult<Self> {
        let shape_obj = Shape::new(shape);
        let numel = shape_obj.numel();
        if data.len() != numel {
            return Err(FireError::ShapeMismatch(format!(
                "from_i32: expected {numel} elements for shape {shape_obj}, got {}",
                data.len()
            )));
        }
        let byte_len = checked_byte_len(numel, DType::I32)?;
        let buf = if device == Device::Meta {
            StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?
        } else {
            let mut bytes = Vec::with_capacity(byte_len);
            for &v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            StorageBuffer::from_bytes(device, &bytes)?
        };
        Ok(Self::from_storage_buffer(buf, shape_obj, DType::I32))
    }

    /// Creates a contiguous `I8` tensor from host `i8` values on `device`.
    pub fn from_i8(data: &[i8], shape: &[usize], device: Device) -> FireResult<Self> {
        let shape_obj = Shape::new(shape);
        let numel = shape_obj.numel();
        if data.len() != numel {
            return Err(FireError::ShapeMismatch(format!(
                "from_i8: expected {numel} elements for shape {shape_obj}, got {}",
                data.len()
            )));
        }
        let buf = if device == Device::Meta {
            StorageBuffer::alloc_zeroed(Device::Meta, numel)?
        } else {
            let bytes: Vec<u8> = data.iter().map(|&v| v as u8).collect();
            StorageBuffer::from_bytes(device, &bytes)?
        };
        Ok(Self::from_storage_buffer(buf, shape_obj, DType::I8))
    }

    /// Creates a contiguous tensor from raw little-endian bytes for `dtype` on `device`.
    pub fn from_bytes(
        bytes: &[u8],
        shape: &[usize],
        dtype: DType,
        device: Device,
    ) -> FireResult<Self> {
        let shape_obj = Shape::new(shape);
        let expected = checked_byte_len(shape_obj.numel(), dtype)?;
        if bytes.len() != expected {
            return Err(FireError::ShapeMismatch(format!(
                "from_bytes: expected {expected} bytes for shape {shape_obj} ({dtype}), got {}",
                bytes.len()
            )));
        }
        let buf = if device == Device::Meta {
            StorageBuffer::alloc_zeroed(Device::Meta, expected)?
        } else {
            StorageBuffer::from_bytes(device, bytes)?
        };
        Ok(Self::from_storage_buffer(buf, shape_obj, dtype))
    }

    /// Allocates a zero-filled tensor of `shape` and `dtype` on `device`.
    pub fn zeros(shape: &[usize], dtype: DType, device: Device) -> FireResult<Self> {
        let shape_obj = Shape::new(shape);
        let byte_len = checked_byte_len(shape_obj.numel(), dtype)?;
        let buf = StorageBuffer::alloc_zeroed(device, byte_len)?;
        Ok(Self::from_storage_buffer(buf, shape_obj, dtype))
    }

    /// Allocates a tensor filled with `1` in `dtype` on `device`.
    pub fn ones(shape: &[usize], dtype: DType, device: Device) -> FireResult<Self> {
        let shape_obj = Shape::new(shape);
        let numel = shape_obj.numel();
        let byte_len = checked_byte_len(numel, dtype)?;
        if device == Device::Meta {
            let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
            return Ok(Self::from_storage_buffer(buf, shape_obj, dtype));
        }

        let mut bytes = Vec::with_capacity(byte_len);
        match dtype {
            DType::F32 => {
                let pat = 1.0f32.to_le_bytes();
                for _ in 0..numel {
                    bytes.extend_from_slice(&pat);
                }
            }
            DType::F16 => {
                let pat = DType::f32_to_f16_bits(1.0).to_le_bytes();
                for _ in 0..numel {
                    bytes.extend_from_slice(&pat);
                }
            }
            DType::BF16 => {
                let pat = DType::f32_to_bf16_bits(1.0).to_le_bytes();
                for _ in 0..numel {
                    bytes.extend_from_slice(&pat);
                }
            }
            DType::I32 => {
                let pat = 1i32.to_le_bytes();
                for _ in 0..numel {
                    bytes.extend_from_slice(&pat);
                }
            }
            DType::I8 | DType::U8 | DType::Bool => {
                bytes.resize(numel, 1u8);
            }
        }
        let buf = StorageBuffer::from_bytes(device, &bytes)?;
        Ok(Self::from_storage_buffer(buf, shape_obj, dtype))
    }

    /// Allocates an `F32` tensor filled with constant `val` on `device`.
    pub fn full(shape: &[usize], val: f32, device: Device) -> FireResult<Self> {
        let shape_obj = Shape::new(shape);
        let numel = shape_obj.numel();
        let byte_len = checked_byte_len(numel, DType::F32)?;
        if device == Device::Meta {
            let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
            return Ok(Self::from_storage_buffer(buf, shape_obj, DType::F32));
        }
        let pat = val.to_le_bytes();
        let mut bytes = Vec::with_capacity(byte_len);
        for _ in 0..numel {
            bytes.extend_from_slice(&pat);
        }
        let buf = StorageBuffer::from_bytes(device, &bytes)?;
        Ok(Self::from_storage_buffer(buf, shape_obj, DType::F32))
    }

    /// Allocates a deterministic standard-normal `N(0, 1)` `F32` tensor seeded by `seed`.
    pub fn randn(shape: &[usize], seed: u64, device: Device) -> FireResult<Self> {
        let shape_obj = Shape::new(shape);
        let numel = shape_obj.numel();
        let byte_len = checked_byte_len(numel, DType::F32)?;
        if device == Device::Meta {
            let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
            return Ok(Self::from_storage_buffer(buf, shape_obj, DType::F32));
        }
        let mut rng = Generator::new(seed);
        let mut bytes = Vec::with_capacity(byte_len);
        for _ in 0..numel {
            bytes.extend_from_slice(&rng.next_normal_f32().to_le_bytes());
        }
        let buf = StorageBuffer::from_bytes(device, &bytes)?;
        Ok(Self::from_storage_buffer(buf, shape_obj, DType::F32))
    }

    /// Allocates a bit-identical deterministic sinusoidal `F32` tensor shared with the oracle.
    pub fn deterministic_sin(
        shape: &[usize],
        seed: f64,
        scale: f64,
        device: Device,
    ) -> FireResult<Self> {
        let shape_obj = Shape::new(shape);
        let numel = shape_obj.numel();
        let byte_len = checked_byte_len(numel, DType::F32)?;
        if device == Device::Meta {
            let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
            return Ok(Self::from_storage_buffer(buf, shape_obj, DType::F32));
        }
        let vals = Generator::deterministic_sin_f32(numel, seed, scale);
        Self::from_f32(&vals, shape, device)
    }
}
