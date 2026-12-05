//! Version-bumping in-place storage mutations (`add_scaled_`, `copy_from_f32_`).

use fire_types::{DType, Device, FireError, FireResult};

use crate::tensor::{checked_byte_len, Tensor};

impl Tensor {
    /// In-place scaled addition `self += alpha * other`, bumping the shared storage version.
    ///
    /// Any `SavedTensor` referencing this storage (or any view of it) will fail with
    /// `FireError::VersionMismatch` during `backward()`.
    pub fn add_scaled_(&self, other: &Tensor, alpha: f32) -> FireResult<()> {
        if self.device() != other.device() {
            return Err(FireError::DeviceMismatch(format!(
                "add_scaled_: device mismatch ({} vs {})",
                self.device(),
                other.device()
            )));
        }
        if self.dtype() != other.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "add_scaled_: dtype mismatch ({} vs {})",
                self.dtype(),
                other.dtype()
            )));
        }
        if !self.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "add_scaled_ requires floating-point dtype, got {}",
                self.dtype()
            )));
        }

        let aligned_other = if self.shape() == other.shape() {
            other.clone()
        } else {
            other.expand(self.dims())?
        };

        if self.device() == Device::Meta {
            self.storage().bump_version();
            return Ok(());
        }

        // Read RHS before acquiring write lock on `self` to avoid self-aliasing lock deadlock.
        crate::record_host_fallback(self.device());
        let rhs = aligned_other.to_f32_vec()?;
        let dtype = self.dtype();

        self.storage().with_buffer_mut(|buf| {
            if self.device() == Device::Cpu && dtype == DType::F32 && self.is_dense_packed() {
                let bytes = buf.cpu_bytes_mut()?;
                let (chunks, _) = bytes.as_chunks_mut::<4>();
                for (chunk, &delta) in chunks.iter_mut().zip(&rhs) {
                    let cur = f32::from_le_bytes(*chunk);
                    *chunk = (cur + alpha * delta).to_le_bytes();
                }
                return Ok(());
            }

            let mut raw = buf.copy_to_host_bytes()?;
            for (flat, &delta) in rhs.iter().enumerate() {
                let elem_off =
                    self.strides()
                        .offset_for_flat(self.shape(), self.storage_offset(), flat);
                let cur = read_float_at(&raw, elem_off, dtype)?;
                write_float_at(&mut raw, elem_off, dtype, cur + alpha * delta)?;
            }
            buf.write_from_host_bytes(&raw)
        })?;

        self.storage().bump_version();
        Ok(())
    }

    /// Overwrites this tensor's storage elements in place from `vals`, bumping storage version.
    pub fn copy_from_f32_(&self, vals: &[f32]) -> FireResult<()> {
        if !self.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "copy_from_f32_ requires floating-point dtype, got {}",
                self.dtype()
            )));
        }
        if vals.len() != self.numel() {
            return Err(FireError::ShapeMismatch(format!(
                "copy_from_f32_: expected {} elements for shape {}, got {}",
                self.numel(),
                self.shape(),
                vals.len()
            )));
        }
        if self.device() == Device::Meta {
            self.storage().bump_version();
            return Ok(());
        }

        let dtype = self.dtype();
        crate::record_host_fallback(self.device());
        self.storage().with_buffer_mut(|buf| {
            if self.is_dense_packed() {
                let encoded = encode_f32_slice(vals, dtype)?;
                return buf.write_from_host_bytes(&encoded);
            }
            let mut raw = buf.copy_to_host_bytes()?;
            for (flat, &v) in vals.iter().enumerate() {
                let elem_off =
                    self.strides()
                        .offset_for_flat(self.shape(), self.storage_offset(), flat);
                write_float_at(&mut raw, elem_off, dtype, v)?;
            }
            buf.write_from_host_bytes(&raw)
        })?;

        self.storage().bump_version();
        Ok(())
    }
}

fn read_float_at(raw: &[u8], elem_off: usize, dtype: DType) -> FireResult<f32> {
    let elem_size = dtype.byte_size();
    let byte_off = elem_off
        .checked_mul(elem_size)
        .ok_or_else(|| FireError::OutOfBounds("Element byte offset overflow".into()))?;
    let byte_end = byte_off
        .checked_add(elem_size)
        .ok_or_else(|| FireError::OutOfBounds("Element byte end overflow".into()))?;
    let slice = raw
        .get(byte_off..byte_end)
        .ok_or_else(|| FireError::OutOfBounds("Storage read out of bounds".into()))?;
    match dtype {
        DType::F32 => Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])),
        DType::F16 => Ok(DType::f16_bits_to_f32(u16::from_le_bytes([
            slice[0], slice[1],
        ]))),
        DType::BF16 => Ok(DType::bf16_bits_to_f32(u16::from_le_bytes([
            slice[0], slice[1],
        ]))),
        other => Err(FireError::DTypeMismatch(format!(
            "Expected floating-point dtype, got {other}"
        ))),
    }
}

fn write_float_at(raw: &mut [u8], elem_off: usize, dtype: DType, val: f32) -> FireResult<()> {
    let elem_size = dtype.byte_size();
    let byte_off = elem_off
        .checked_mul(elem_size)
        .ok_or_else(|| FireError::OutOfBounds("Element byte offset overflow".into()))?;
    let byte_end = byte_off
        .checked_add(elem_size)
        .ok_or_else(|| FireError::OutOfBounds("Element byte end overflow".into()))?;
    let slice = raw
        .get_mut(byte_off..byte_end)
        .ok_or_else(|| FireError::OutOfBounds("Storage write out of bounds".into()))?;
    match dtype {
        DType::F32 => slice.copy_from_slice(&val.to_le_bytes()),
        DType::F16 => slice.copy_from_slice(&DType::f32_to_f16_bits(val).to_le_bytes()),
        DType::BF16 => slice.copy_from_slice(&DType::f32_to_bf16_bits(val).to_le_bytes()),
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "Expected floating-point dtype, got {other}"
            )));
        }
    }
    Ok(())
}

fn encode_f32_slice(vals: &[f32], dtype: DType) -> FireResult<Vec<u8>> {
    let mut out = Vec::with_capacity(checked_byte_len(vals.len(), dtype)?);
    match dtype {
        DType::F32 => {
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        DType::F16 => {
            for &v in vals {
                out.extend_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes());
            }
        }
        DType::BF16 => {
            for &v in vals {
                out.extend_from_slice(&DType::f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "Expected floating-point dtype, got {other}"
            )));
        }
    }
    Ok(out)
}
