#![forbid(unsafe_code)]
//! CPU kernels for FlexAttention, layout transforms, TBC convolution,
//! fractional max pooling, threshold/RReLU activations, and BSR/CSR/2:4 sparse ops.
//!
//! Supports `F32`, `F64`, `F16`, `BF16` (plus arbitrary dtypes for structural byte-copy ops),
//! non-contiguous strided views, unaligned external buffers, and zero `unsafe` code.

mod flex_attention;
mod fractional_sparse;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult};

use crate::cpu::{read_f64_at, read_i32_at, require_cpu_buf, try_as_f32_slice, write_f64_at};
use crate::TensorView;

#[allow(unused_imports)]
pub(crate) use flex_attention::FlexAttnLayout;
pub(crate) use flex_attention::{
    run_as_strided_scatter, run_channels_last_permute, run_flex_attention_bwd,
    run_flex_attention_fwd, validate_as_strided_scatter, validate_channels_last_permute,
    validate_flex_attention_bwd, validate_flex_attention_fwd,
};
pub(crate) use fractional_sparse::{
    run_bsr_spmm, run_conv_tbc_bwd, run_conv_tbc_fwd, run_fractional_max_pool2d_bwd,
    run_fractional_max_pool2d_fwd, run_fractional_max_pool3d_bwd, run_fractional_max_pool3d_fwd,
    run_rrelu_bwd, run_rrelu_fwd, run_sampled_addmm_csr, run_semi_structured_2_4_mm,
    run_threshold_bwd, run_threshold_fwd, validate_bsr_spmm, validate_conv_tbc_bwd,
    validate_conv_tbc_fwd, validate_fractional_max_pool2d_bwd, validate_fractional_max_pool2d_fwd,
    validate_fractional_max_pool3d_bwd, validate_fractional_max_pool3d_fwd, validate_rrelu_bwd,
    validate_rrelu_fwd, validate_sampled_addmm_csr, validate_semi_structured_2_4_mm,
    validate_threshold_bwd, validate_threshold_fwd,
};
#[allow(unused_imports)]
pub(crate) use fractional_sparse::{Fmp2dLayout, Fmp3dLayout, Pool3dBwdDims};

// Score-Mod code constants matching `dispatch_flex_sparse::FlexScoreModKind`.
#[allow(dead_code)]
pub(crate) const SCORE_MOD_NOOP: u8 = 0;
pub(crate) const SCORE_MOD_CAUSAL: u8 = 1;
pub(crate) const SCORE_MOD_SLIDING_WINDOW: u8 = 2;
pub(crate) const SCORE_MOD_ALIBI: u8 = 3;
pub(crate) const SCORE_MOD_SOFTCAP: u8 = 4;
pub(crate) const SCORE_MOD_SOFTCAP_CAUSAL: u8 = 5;
pub(crate) const SCORE_MOD_DOCUMENT_MASK: u8 = 6;
pub(crate) const SCORE_MOD_BIAS_TENSOR: u8 = 7;

// Low-level safe typed element readers and writers.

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
fn checked_mul_all(dims: &[usize], label: &str) -> FireResult<usize> {
    dims.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| FireError::OutOfBounds(format!("{label}: size overflow for dims {dims:?}")))
}

#[inline]
fn checked_byte_len(numel: usize, dtype: DType, op: &str) -> FireResult<usize> {
    numel
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: output byte size overflow")))
}

#[inline]
fn read_indexed_f64(
    f32_slice: Option<&[f32]>,
    bytes: &[u8],
    dtype: DType,
    idx: usize,
) -> FireResult<f64> {
    if let Some(s) = f32_slice {
        s.get(idx).copied().map(f64::from).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "wave14 index {idx} out of bounds for length {}",
                s.len()
            ))
        })
    } else {
        read_f64_at(bytes, dtype, idx)
    }
}

#[inline]
fn read_view_flat_f64(
    view: &TensorView<'_>,
    bytes: &[u8],
    f32_slice: Option<&[f32]>,
    flat: usize,
) -> FireResult<f64> {
    let idx = if view.is_contiguous() {
        view.offset + flat
    } else {
        view.strides.offset_for_flat(view.shape, view.offset, flat)
    };
    read_indexed_f64(f32_slice, bytes, view.dtype, idx)
}

#[inline]
fn read_i64_at(bytes: &[u8], elem_idx: usize) -> FireResult<i64> {
    let start = elem_idx
        .checked_mul(8)
        .ok_or_else(|| FireError::OutOfBounds(format!("i64 index {elem_idx} overflows offset")))?;
    let end = start
        .checked_add(8)
        .ok_or_else(|| FireError::OutOfBounds(format!("i64 index {elem_idx} overflows end")))?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "i64 element index {elem_idx} out of bounds for buffer of {} bytes",
            bytes.len()
        )));
    }
    Ok(i64::from_le_bytes([
        bytes[start],
        bytes[start + 1],
        bytes[start + 2],
        bytes[start + 3],
        bytes[start + 4],
        bytes[start + 5],
        bytes[start + 6],
        bytes[start + 7],
    ]))
}

#[inline]
fn read_index_i64(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<i64> {
    match dtype {
        DType::I32 => read_i32_at(bytes, elem_idx).map(i64::from),
        DType::I64 => read_i64_at(bytes, elem_idx),
        other => Err(FireError::DTypeMismatch(format!(
            "Expected I32 or I64 index dtype, got {other}"
        ))),
    }
}

#[inline]
fn read_bool_at(bytes: &[u8], elem_idx: usize) -> FireResult<bool> {
    bytes.get(elem_idx).copied().map(|b| b != 0).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "bool index {elem_idx} out of bounds for buffer of {} bytes",
            bytes.len()
        ))
    })
}

fn f64_vec_to_cpu_buf(
    pool: &Arc<CpuSlabPool>,
    dtype: DType,
    vals: &[f64],
) -> FireResult<PooledCpuBuffer> {
    let out_bytes = checked_byte_len(vals.len(), dtype, "wave14_write")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if vals.is_empty() {
        return Ok(out);
    }
    if dtype == DType::F32 {
        let dst = out.as_f32_mut_slice();
        for (o, &v) in dst.iter_mut().zip(vals) {
            *o = v as f32;
        }
        return Ok(out);
    }
    let out_raw = out.as_mut_slice();
    for (idx, &v) in vals.iter().enumerate() {
        write_f64_at(out_raw, dtype, idx, v)?;
    }
    Ok(out)
}

fn i64_vec_to_cpu_buf(pool: &Arc<CpuSlabPool>, vals: &[i64]) -> FireResult<PooledCpuBuffer> {
    let out_bytes = checked_byte_len(vals.len(), DType::I64, "wave14_write_i64")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    let dst = out.as_mut_slice();
    for (idx, &v) in vals.iter().enumerate() {
        let start = idx * 8;
        dst[start..start + 8].copy_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

fn materialize_f64(view: &TensorView<'_>) -> FireResult<Vec<f64>> {
    let buf = require_cpu_buf(view)?;
    let bytes = buf.as_slice();
    let f32_s = try_as_f32_slice(buf, view.dtype);
    let numel = view.shape.numel();
    let mut out = Vec::with_capacity(numel);
    for flat in 0..numel {
        out.push(read_view_flat_f64(view, bytes, f32_s, flat)?);
    }
    Ok(out)
}

fn materialize_i64(view: &TensorView<'_>) -> FireResult<Vec<i64>> {
    let buf = require_cpu_buf(view)?;
    let bytes = buf.as_slice();
    let numel = view.shape.numel();
    let mut out = Vec::with_capacity(numel);
    for flat in 0..numel {
        let idx = if view.is_contiguous() {
            view.offset + flat
        } else {
            view.strides.offset_for_flat(view.shape, view.offset, flat)
        };
        out.push(read_index_i64(bytes, view.dtype, idx)?);
    }
    Ok(out)
}
