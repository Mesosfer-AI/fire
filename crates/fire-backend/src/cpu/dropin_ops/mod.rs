//! CPU compute kernels for predicates, order statistics, NaN reductions,
//! scatter/segment reductions (forward + analytical backward), and special math tails.
//!
//! Zero `unsafe` code and zero panics in production paths.

mod order_pred;
mod scatter_special;
#[cfg(test)]
mod tests;

use std::cmp::Ordering;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::read_f64_at;
use crate::dispatch_dropin::DropinPredOp;
use crate::TensorView;

pub use order_pred::{
    run_dropin_pred, run_isclose, run_kthvalue_dim, run_logical_xor, run_median_dim, run_mode_dim,
    run_nan_reduce_dim, run_quantile_dim,
};
pub(crate) use order_pred::{
    validate_isclose_tolerances, validate_kthvalue_dim, validate_nan_reduce_dim,
    validate_order_stat_dim, validate_quantile_dim,
};
pub use scatter_special::{
    airy_ai_f64, airy_ai_prime_f64, apply_dropin_special_unary_f64, eval_dropin_chebyshev_f64,
    modified_bessel_k0_f64, modified_bessel_k1_f64, run_dropin_chebyshev, run_dropin_special_unary,
    run_scatter_reduce, run_scatter_reduce_backward, run_segment_reduce,
    run_segment_reduce_backward, scaled_modified_bessel_k0_f64, scaled_modified_bessel_k1_f64,
    spherical_bessel_j0_f64,
};
pub(crate) use scatter_special::{
    empty_segment_value_f64, empty_segment_value_i64, validate_scatter_reduce,
    validate_scatter_reduce_backward, validate_segment_reduce, validate_segment_reduce_backward,
};

// Shared Validation & Safe Byte-Level Indexing Helpers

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
pub(crate) fn ensure_pred_dtype(op: DropinPredOp, dtype: DType) -> FireResult<()> {
    if is_real_scalar_dtype(dtype) {
        return Ok(());
    }
    if op == DropinPredOp::IsFinite && dtype.is_complex() {
        return Ok(());
    }
    Err(FireError::DTypeMismatch(format!(
        "{op:?} does not support dtype {dtype}"
    )))
}

#[inline]
pub(crate) fn ensure_index_dtype(dtype: DType, op: &str) -> FireResult<()> {
    if matches!(dtype, DType::I32 | DType::I64) {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}: index tensor must have dtype I32 or I64, got {dtype}"
        )))
    }
}

#[inline]
pub(crate) fn ensure_chebyshev_degree_dtype(dtype: DType) -> FireResult<()> {
    if is_real_scalar_dtype(dtype) {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "dropin_chebyshev: degree tensor n requires integer or real dtype, got {dtype}"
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

/// Computes the reduced shape along `dim` (returning `Shape::scalar()` for 0-D input).
pub(crate) fn reduce_shape_or_scalar(
    shape: &Shape,
    dim: usize,
    keepdim: bool,
    op: &str,
) -> FireResult<Shape> {
    validate_dim_or_scalar(shape, dim, op)?;
    let dims = shape.dims();
    if dims.is_empty() {
        return Ok(Shape::scalar());
    }
    let mut out_dims = Vec::with_capacity(if keepdim { dims.len() } else { dims.len() - 1 });
    for (i, &d) in dims.iter().enumerate() {
        if i == dim {
            if keepdim {
                out_dims.push(1);
            }
        } else {
            out_dims.push(d);
        }
    }
    Shape::try_new(&out_dims)
}

#[inline]
fn axis_layout(shape: &Shape, dim: usize) -> (usize, usize, usize) {
    let dims = shape.dims();
    if dims.is_empty() {
        (1, 1, 1)
    } else {
        let outer: usize = dims[..dim].iter().copied().product();
        let axis_len = dims[dim];
        let inner: usize = dims[dim + 1..].iter().copied().product();
        (outer, axis_len, inner)
    }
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
fn read_complex_parts(
    bytes: &[u8],
    dtype: DType,
    elem_idx: usize,
    op: &str,
) -> FireResult<(f64, f64)> {
    let (s, _) = checked_elem_range(elem_idx, dtype.byte_size(), bytes.len(), op)?;
    match dtype {
        DType::Complex64 => {
            let re = f32::from_le_bytes([bytes[s], bytes[s + 1], bytes[s + 2], bytes[s + 3]]);
            let im = f32::from_le_bytes([bytes[s + 4], bytes[s + 5], bytes[s + 6], bytes[s + 7]]);
            Ok((f64::from(re), f64::from(im)))
        }
        DType::Complex128 => {
            let re = f64::from_le_bytes([
                bytes[s],
                bytes[s + 1],
                bytes[s + 2],
                bytes[s + 3],
                bytes[s + 4],
                bytes[s + 5],
                bytes[s + 6],
                bytes[s + 7],
            ]);
            let im = f64::from_le_bytes([
                bytes[s + 8],
                bytes[s + 9],
                bytes[s + 10],
                bytes[s + 11],
                bytes[s + 12],
                bytes[s + 13],
                bytes[s + 14],
                bytes[s + 15],
            ]);
            Ok((re, im))
        }
        _ => Err(FireError::DTypeMismatch(format!(
            "{op}: expected complex dtype, got {dtype}"
        ))),
    }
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

#[inline]
fn total_cmp_nan_last(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}
