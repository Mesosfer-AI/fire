#![forbid(unsafe_code)]
//! CPU kernels and validators for grouped GEMM / MoE (`grouped_mm`, `scaled_grouped_mm`,
//! `grouped_mm_backward`), Kronecker product (`kron`), `renorm` + analytical VJP (`renorm_backward`),
//! `hardshrink` + `hardshrink_backward`, and `unfold1d_view_backward`.
//!
//! Zero `unsafe` code and zero panics in production paths.

mod grouped_mm;
mod misc_ops;
#[cfg(test)]
mod tests;

use fire_types::{DType, FireError, FireResult};

use crate::cpu::read_f64_at;
use crate::TensorView;

pub use grouped_mm::{
    grouped_mm_dbias_shape, run_grouped_mm, run_grouped_mm_backward, run_scaled_grouped_mm,
    validate_grouped_mm, validate_scaled_grouped_mm, GroupedMmMode,
};
pub use misc_ops::{
    run_hardshrink, run_hardshrink_backward, run_kron, run_renorm, run_renorm_backward,
    run_unfold1d_view_backward, validate_hardshrink, validate_kron, validate_renorm,
    validate_unfold1d_view_backward,
};

// Shared Validation & Element-Access Helpers

#[inline]
fn validate_view_strides(view: &TensorView<'_>, op: &str) -> FireResult<()> {
    if view.strides.as_slice().len() != view.shape.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: stride rank {} does not match shape rank {}",
            view.strides.as_slice().len(),
            view.shape.rank()
        )));
    }
    Ok(())
}

#[inline]
fn checked_byte_len(numel: usize, dtype: DType, op: &str) -> FireResult<usize> {
    numel
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: byte size overflows usize")))
}

#[inline]
fn is_grouped_mm_float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16)
}

#[inline]
fn view_elem_offset(view: &TensorView<'_>, flat: usize, op: &str) -> FireResult<usize> {
    if view.is_contiguous() {
        view.offset
            .checked_add(flat)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: contiguous index overflow")))
    } else {
        Ok(view.strides.offset_for_flat(view.shape, view.offset, flat))
    }
}

#[inline]
fn idx_2d(view: &TensorView<'_>, r: usize, c: usize, op: &str) -> FireResult<usize> {
    let s = view.strides.as_slice();
    r.checked_mul(s[0])
        .and_then(|v| view.offset.checked_add(v))
        .and_then(|v| c.checked_mul(s[1]).and_then(|w| v.checked_add(w)))
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: 2D index ({r}, {c}) overflow")))
}

#[inline]
fn idx_3d(view: &TensorView<'_>, b: usize, r: usize, c: usize, op: &str) -> FireResult<usize> {
    let s = view.strides.as_slice();
    b.checked_mul(s[0])
        .and_then(|v| view.offset.checked_add(v))
        .and_then(|v| r.checked_mul(s[1]).and_then(|w| v.checked_add(w)))
        .and_then(|v| c.checked_mul(s[2]).and_then(|w| v.checked_add(w)))
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: 3D index ({b}, {r}, {c}) overflow")))
}

#[inline]
fn sign_f64(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

#[inline]
fn read_complex_f64_at(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<(f64, f64)> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Complex index {elem_idx} overflows byte offset"))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Complex index {elem_idx} overflows byte end"))
    })?;
    let slice = bytes.get(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Complex index {elem_idx} (bytes {start}..{end}) out of bounds for buffer of {} bytes",
            bytes.len()
        ))
    })?;
    match dtype {
        DType::Complex64 => {
            let re = f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
            let im = f32::from_le_bytes([slice[4], slice[5], slice[6], slice[7]]);
            Ok((f64::from(re), f64::from(im)))
        }
        DType::Complex128 => {
            let re = f64::from_le_bytes([
                slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
            ]);
            let im = f64::from_le_bytes([
                slice[8], slice[9], slice[10], slice[11], slice[12], slice[13], slice[14],
                slice[15],
            ]);
            Ok((re, im))
        }
        _ => Err(FireError::DTypeMismatch(format!(
            "Expected complex dtype, got {dtype}"
        ))),
    }
}

#[inline]
fn write_complex_f64_at(
    bytes: &mut [u8],
    dtype: DType,
    elem_idx: usize,
    re: f64,
    im: f64,
) -> FireResult<()> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Complex output index {elem_idx} overflows byte offset"
        ))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Complex output index {elem_idx} overflows byte end"
        ))
    })?;
    let byte_len = bytes.len();
    let slot = bytes.get_mut(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Complex output index {elem_idx} out of bounds for buffer of {byte_len} bytes"
        ))
    })?;
    match dtype {
        DType::Complex64 => {
            slot[0..4].copy_from_slice(&(re as f32).to_le_bytes());
            slot[4..8].copy_from_slice(&(im as f32).to_le_bytes());
            Ok(())
        }
        DType::Complex128 => {
            slot[0..8].copy_from_slice(&re.to_le_bytes());
            slot[8..16].copy_from_slice(&im.to_le_bytes());
            Ok(())
        }
        _ => Err(FireError::DTypeMismatch(format!(
            "Expected complex dtype, got {dtype}"
        ))),
    }
}

#[inline]
fn read_any_as_complex_f64(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<(f64, f64)> {
    if dtype.is_complex() {
        read_complex_f64_at(bytes, dtype, elem_idx)
    } else {
        Ok((read_scalar_as_f64(bytes, dtype, elem_idx)?, 0.0))
    }
}

#[inline]
fn read_scalar_as_f64(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<f64> {
    if dtype.is_floating_point() {
        return read_f64_at(bytes, dtype, elem_idx);
    }
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Scalar index {elem_idx} overflows byte offset"))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Scalar index {elem_idx} overflows byte end"))
    })?;
    let slice = bytes.get(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Scalar index {elem_idx} out of bounds for buffer of {} bytes",
            bytes.len()
        ))
    })?;
    match dtype {
        DType::I8 => Ok(f64::from(slice[0] as i8)),
        DType::U8 => Ok(f64::from(slice[0])),
        DType::Bool => Ok(if slice[0] != 0 { 1.0 } else { 0.0 }),
        DType::I16 => Ok(f64::from(i16::from_le_bytes([slice[0], slice[1]]))),
        DType::U16 => Ok(f64::from(u16::from_le_bytes([slice[0], slice[1]]))),
        DType::I32 => Ok(f64::from(i32::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3],
        ]))),
        DType::U32 => Ok(f64::from(u32::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3],
        ]))),
        DType::I64 => Ok(i64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]) as f64),
        DType::U64 => Ok(u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]) as f64),
        _ => Err(FireError::DTypeMismatch(format!(
            "Cannot read {dtype} as real scalar"
        ))),
    }
}

/// Reads any integer or `Bool` element into two's-complement `u64` (sign-extending signed types
/// and zero-extending unsigned/bool types) for exact low-bit wrapping multiplication.
#[inline]
fn read_int_or_bool_as_u64(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<u64> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Integer index {elem_idx} overflows byte offset"))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Integer index {elem_idx} overflows byte end"))
    })?;
    let slice = bytes.get(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Integer index {elem_idx} out of bounds for buffer of {} bytes",
            bytes.len()
        ))
    })?;
    match dtype {
        DType::I8 => Ok(i64::from(slice[0] as i8) as u64),
        DType::U8 => Ok(u64::from(slice[0])),
        DType::Bool => Ok(u64::from(slice[0] != 0)),
        DType::I16 => Ok(i64::from(i16::from_le_bytes([slice[0], slice[1]])) as u64),
        DType::U16 => Ok(u64::from(u16::from_le_bytes([slice[0], slice[1]]))),
        DType::I32 => {
            Ok(i64::from(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])) as u64)
        }
        DType::U32 => Ok(u64::from(u32::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3],
        ]))),
        DType::I64 => Ok(i64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]) as u64),
        DType::U64 => Ok(u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ])),
        _ => Err(FireError::DTypeMismatch(format!(
            "Expected integer or Bool dtype, got {dtype}"
        ))),
    }
}

#[inline]
fn write_int_from_u64(bytes: &mut [u8], dtype: DType, elem_idx: usize, val: u64) -> FireResult<()> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Integer output index {elem_idx} overflows byte offset"
        ))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Integer output index {elem_idx} overflows byte end"
        ))
    })?;
    let byte_len = bytes.len();
    let slot = bytes.get_mut(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Integer output index {elem_idx} out of bounds for buffer of {byte_len} bytes"
        ))
    })?;
    match dtype {
        DType::I8 => {
            slot[0] = (val as i8) as u8;
            Ok(())
        }
        DType::U8 => {
            slot[0] = val as u8;
            Ok(())
        }
        DType::I16 => {
            slot.copy_from_slice(&(val as i16).to_le_bytes());
            Ok(())
        }
        DType::U16 => {
            slot.copy_from_slice(&(val as u16).to_le_bytes());
            Ok(())
        }
        DType::I32 => {
            slot.copy_from_slice(&(val as i32).to_le_bytes());
            Ok(())
        }
        DType::U32 => {
            slot.copy_from_slice(&(val as u32).to_le_bytes());
            Ok(())
        }
        DType::I64 => {
            slot.copy_from_slice(&(val as i64).to_le_bytes());
            Ok(())
        }
        DType::U64 => {
            slot.copy_from_slice(&val.to_le_bytes());
            Ok(())
        }
        _ => Err(FireError::DTypeMismatch(format!(
            "Expected integer dtype, got {dtype}"
        ))),
    }
}
