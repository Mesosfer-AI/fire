//! CPU complementary tensor, distance, search, histogram, scan,
//! float-manipulation, and integer/bitwise kernels with PyTorch 2.14.1 edge-case parity.

mod cum_bitwise;
mod distance_hist;

use std::cmp::Ordering;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::read_f64_at;
use crate::dispatch_comp_tensor::CompIntBinaryOp;
use crate::TensorView;

pub use cum_bitwise::{
    run_bitwise_not, run_comp_float_binary, run_comp_int_binary, run_cumextremum_backward,
    run_cummax_or_cummin, run_frexp, run_int_sub_wrap, run_ldexp, run_logcumsumexp,
    run_logcumsumexp_backward,
};
pub(crate) use cum_bitwise::{validate_cumextremum_backward, validate_logcumsumexp_backward};
pub use distance_hist::{
    run_cdist, run_cdist_backward, run_histc, run_histogram, run_isin, run_searchsorted,
};
pub(crate) use distance_hist::{
    validate_cdist, validate_cdist_backward, validate_histc, validate_histogram,
    validate_searchsorted, CdistSpec, SearchsortedSpec,
};

// Shared Low-Level Indexing & Scalar Codec Helpers (Zero-Panic, Bounds-Checked)

#[inline]
pub(crate) fn checked_out_bytes(numel: usize, dtype: DType, op: &str) -> FireResult<usize> {
    numel
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: output byte size overflow")))
}

#[inline]
fn checked_elem_range(
    elem_idx: usize,
    elem_size: usize,
    buf_len: usize,
    op: &str,
) -> FireResult<(usize, usize)> {
    let start = elem_idx.checked_mul(elem_size).ok_or_else(|| {
        FireError::OutOfBounds(format!("{op}: element index {elem_idx} overflow"))
    })?;
    let end = start
        .checked_add(elem_size)
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: element end {elem_idx} overflow")))?;
    if end > buf_len {
        return Err(FireError::OutOfBounds(format!(
            "{op}: element index {elem_idx} (bytes {start}..{end}) out of bounds for {buf_len} bytes"
        )));
    }
    Ok((start, end))
}

#[inline]
fn view_elem_offset(view: &TensorView<'_>, flat: usize) -> usize {
    if view.is_contiguous() {
        view.offset + flat
    } else {
        view.strides.offset_for_flat(view.shape, view.offset, flat)
    }
}

#[inline]
fn slice_base_offset(
    shape: &Shape,
    strides: &Strides,
    storage_offset: usize,
    dim: usize,
    mut o: usize,
    mut i: usize,
) -> usize {
    let dims = shape.dims();
    let s = strides.as_slice();
    let mut pos = storage_offset;
    for d in (0..dim).rev() {
        let sz = dims[d];
        if sz > 0 {
            let coord = o % sz;
            o /= sz;
            pos += coord * s[d];
        }
    }
    for d in (dim + 1..dims.len()).rev() {
        let sz = dims[d];
        if sz > 0 {
            let coord = i % sz;
            i /= sz;
            pos += coord * s[d];
        }
    }
    pos
}

#[inline]
pub(crate) fn is_int_or_bool_dtype(dtype: DType) -> bool {
    dtype.is_integer() || dtype == DType::Bool
}

#[inline]
pub(crate) fn is_real_scalar_dtype(dtype: DType) -> bool {
    dtype.is_floating_point() || is_int_or_bool_dtype(dtype)
}

#[inline]
pub(crate) fn ensure_real_scalar_dtype(dtype: DType, op: &str) -> FireResult<()> {
    if is_real_scalar_dtype(dtype) {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op} requires a real numeric or Bool dtype, got {dtype}"
        )))
    }
}

#[inline]
pub(crate) fn ensure_int_or_bool_dtype(dtype: DType, op: &str) -> FireResult<()> {
    if is_int_or_bool_dtype(dtype) {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op} requires an integer or Bool dtype, got {dtype}"
        )))
    }
}

#[inline]
pub(crate) fn ensure_int_dtype(dtype: DType, op: &str) -> FireResult<()> {
    if dtype.is_integer() {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op} requires an integer dtype (I8/U8/I16/U16/I32/U32/I64/U64), got {dtype}"
        )))
    }
}

#[inline]
pub(crate) fn ensure_comp_int_dtype(op: CompIntBinaryOp, dtype: DType) -> FireResult<()> {
    let ok = match op {
        CompIntBinaryOp::BitwiseAnd | CompIntBinaryOp::BitwiseOr | CompIntBinaryOp::BitwiseXor => {
            is_int_or_bool_dtype(dtype)
        }
        CompIntBinaryOp::Gcd
        | CompIntBinaryOp::Lcm
        | CompIntBinaryOp::BitwiseLeftShift
        | CompIntBinaryOp::BitwiseRightShift => dtype.is_integer(),
    };
    if ok {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op:?} does not support dtype {dtype}"
        )))
    }
}

#[inline]
pub(crate) fn validate_dim_or_scalar(shape: &Shape, dim: usize, op: &str) -> FireResult<()> {
    let rank = shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dimension {dim} out of range for 0-D scalar"
            )));
        }
    } else if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {shape}"
        )));
    }
    Ok(())
}

#[inline]
fn read_i128_any(bytes: &[u8], dtype: DType, elem_idx: usize, op: &str) -> FireResult<i128> {
    let (s, _) = checked_elem_range(elem_idx, dtype.byte_size(), bytes.len(), op)?;
    match dtype {
        DType::I64 => Ok(i128::from(i64::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
            bytes[s + 4],
            bytes[s + 5],
            bytes[s + 6],
            bytes[s + 7],
        ]))),
        DType::U64 => Ok(i128::from(u64::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
            bytes[s + 4],
            bytes[s + 5],
            bytes[s + 6],
            bytes[s + 7],
        ]))),
        DType::I32 => Ok(i128::from(i32::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
        ]))),
        DType::U32 => Ok(i128::from(u32::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
        ]))),
        DType::I16 => Ok(i128::from(i16::from_le_bytes([bytes[s], bytes[s + 1]]))),
        DType::U16 => Ok(i128::from(u16::from_le_bytes([bytes[s], bytes[s + 1]]))),
        DType::I8 => Ok(i128::from(bytes[s] as i8)),
        DType::U8 => Ok(i128::from(bytes[s])),
        DType::Bool => Ok(i128::from(bytes[s] != 0)),
        _ => Err(FireError::DTypeMismatch(format!(
            "{op}: expected integer or Bool dtype, got {dtype}"
        ))),
    }
}

#[inline]
fn write_i128_any(
    bytes: &mut [u8],
    dtype: DType,
    elem_idx: usize,
    val: i128,
    op: &str,
) -> FireResult<()> {
    let (s, e) = checked_elem_range(elem_idx, dtype.byte_size(), bytes.len(), op)?;
    match dtype {
        DType::I64 => bytes[s..e].copy_from_slice(&(val as i64).to_le_bytes()),
        DType::U64 => bytes[s..e].copy_from_slice(&(val as u64).to_le_bytes()),
        DType::I32 => bytes[s..e].copy_from_slice(&(val as i32).to_le_bytes()),
        DType::U32 => bytes[s..e].copy_from_slice(&(val as u32).to_le_bytes()),
        DType::I16 => bytes[s..e].copy_from_slice(&(val as i16).to_le_bytes()),
        DType::U16 => bytes[s..e].copy_from_slice(&(val as u16).to_le_bytes()),
        DType::I8 => bytes[s] = (val as i8) as u8,
        DType::U8 => bytes[s] = val as u8,
        DType::Bool => bytes[s] = u8::from(val != 0),
        _ => {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: expected integer or Bool dtype, got {dtype}"
            )))
        }
    }
    Ok(())
}

#[inline]
fn read_real_as_f64(bytes: &[u8], dtype: DType, elem_idx: usize, op: &str) -> FireResult<f64> {
    if dtype.is_floating_point() {
        read_f64_at(bytes, dtype, elem_idx)
    } else {
        Ok(read_i128_any(bytes, dtype, elem_idx, op)? as f64)
    }
}

#[inline]
fn read_u8_at(bytes: &[u8], elem_idx: usize, op: &str) -> FireResult<u8> {
    let (s, _) = checked_elem_range(elem_idx, 1, bytes.len(), op)?;
    Ok(bytes[s])
}

#[inline]
fn write_u8_at(bytes: &mut [u8], elem_idx: usize, val: u8, op: &str) -> FireResult<()> {
    let (s, _) = checked_elem_range(elem_idx, 1, bytes.len(), op)?;
    bytes[s] = val;
    Ok(())
}

/// Converts a finite `f64` to an exact `i64` iff it represents an exact signed 64-bit integer.
#[inline]
pub(crate) fn f64_to_exact_i64(f: f64) -> Option<i64> {
    const TWO_63: f64 = 9_223_372_036_854_775_808.0;
    const NEG_TWO_63: f64 = -9_223_372_036_854_775_808.0;
    if !f.is_finite() || !(NEG_TWO_63..TWO_63).contains(&f) {
        return None;
    }
    if f == NEG_TWO_63 {
        return Some(i64::MIN);
    }
    if f.floor() == f {
        Some(f as i64)
    } else {
        None
    }
}

/// Converts a finite `f64` to an exact `i128` in `[i64::MIN, u64::MAX]` iff it is an exact integer.
#[inline]
fn f64_to_exact_i128(f: f64) -> Option<i128> {
    const TWO_64: f64 = 18_446_744_073_709_551_616.0;
    const NEG_TWO_63: f64 = -9_223_372_036_854_775_808.0;
    if !f.is_finite() || !(NEG_TWO_63..TWO_64).contains(&f) {
        return None;
    }
    if f.floor() == f {
        Some(f as i128)
    } else {
        None
    }
}

/// Exact mathematical ordering between an integer `i` (in `[i64::MIN, u64::MAX]`) and a non-NaN `f64` `f`.
#[inline]
fn cmp_i128_f64(i: i128, f: f64) -> Ordering {
    const TWO_64: f64 = 18_446_744_073_709_551_616.0;
    const NEG_TWO_63: f64 = -9_223_372_036_854_775_808.0;
    if f >= TWO_64 {
        return Ordering::Less;
    }
    if f < NEG_TWO_63 {
        return Ordering::Greater;
    }
    let fl = f.floor();
    let fl_i = fl as i128;
    if fl == f {
        i.cmp(&fl_i)
    } else if i <= fl_i {
        Ordering::Less
    } else {
        Ordering::Greater
    }
}

#[inline]
fn read_u16_at(bytes: &[u8], elem_idx: usize, op: &str) -> FireResult<u16> {
    let (s, _) = checked_elem_range(elem_idx, 2, bytes.len(), op)?;
    Ok(u16::from_le_bytes([bytes[s], bytes[s + 1]]))
}

#[inline]
fn write_u16_at(bytes: &mut [u8], elem_idx: usize, val: u16, op: &str) -> FireResult<()> {
    let (s, e) = checked_elem_range(elem_idx, 2, bytes.len(), op)?;
    bytes[s..e].copy_from_slice(&val.to_le_bytes());
    Ok(())
}

#[inline]
fn read_u32_at(bytes: &[u8], elem_idx: usize, op: &str) -> FireResult<u32> {
    let (s, _) = checked_elem_range(elem_idx, 4, bytes.len(), op)?;
    Ok(u32::from_le_bytes([
        bytes[s],
        bytes[s + 1],
        bytes[s + 2],
        bytes[s + 3],
    ]))
}

#[inline]
fn write_u32_at(bytes: &mut [u8], elem_idx: usize, val: u32, op: &str) -> FireResult<()> {
    let (s, e) = checked_elem_range(elem_idx, 4, bytes.len(), op)?;
    bytes[s..e].copy_from_slice(&val.to_le_bytes());
    Ok(())
}

#[inline]
fn read_u64_at(bytes: &[u8], elem_idx: usize, op: &str) -> FireResult<u64> {
    let (s, _) = checked_elem_range(elem_idx, 8, bytes.len(), op)?;
    Ok(u64::from_le_bytes([
        bytes[s],
        bytes[s + 1],
        bytes[s + 2],
        bytes[s + 3],
        bytes[s + 4],
        bytes[s + 5],
        bytes[s + 6],
        bytes[s + 7],
    ]))
}

#[inline]
fn write_u64_at(bytes: &mut [u8], elem_idx: usize, val: u64, op: &str) -> FireResult<()> {
    let (s, e) = checked_elem_range(elem_idx, 8, bytes.len(), op)?;
    bytes[s..e].copy_from_slice(&val.to_le_bytes());
    Ok(())
}

#[inline]
fn quantize_to_dtype_f64(val: f64, dtype: DType) -> f64 {
    match dtype {
        DType::F64 => val,
        DType::F32 => f64::from(val as f32),
        DType::F16 => f64::from(DType::f16_bits_to_f32(DType::f32_to_f16_bits(val as f32))),
        DType::BF16 => f64::from(DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(val as f32))),
        DType::F8E4M3Fn => f64::from(DType::f8e4m3fn_bits_to_f32(DType::f32_to_f8e4m3fn_bits(
            val as f32,
        ))),
        DType::F8E5M2 => f64::from(DType::f8e5m2_bits_to_f32(DType::f32_to_f8e5m2_bits(
            val as f32,
        ))),
        _ => val,
    }
}
