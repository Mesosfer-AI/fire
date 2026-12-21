//! Fused CPU Transformer primitives: RMSNorm, LayerNorm, CrossEntropy, Flash-style SDPA, Embedding, Int8Linear.

pub mod norms_ce;
pub mod sdpa_embed_int8;

pub(crate) use norms_ce::*;
pub(crate) use sdpa_embed_int8::*;

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult};

use crate::cpu::{read_f64_at, read_i32_at, write_f64_at};
use crate::TensorView;

/// Helper to read a floating-point element at logical flat index from any strided CPU view as `f64`.
#[inline]
fn read_view_f64(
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
    if let Some(s) = f32_slice {
        s.get(idx).copied().map(f64::from).ok_or_else(|| {
            FireError::OutOfBounds(format!("Index {idx} out of bounds for length {}", s.len()))
        })
    } else {
        read_f64_at(bytes, view.dtype, idx)
    }
}

#[inline]
fn read_index_i64(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<i64> {
    match dtype {
        DType::I32 => read_i32_at(bytes, elem_idx).map(i64::from),
        DType::I64 => {
            let start = elem_idx.checked_mul(8).ok_or_else(|| {
                FireError::OutOfBounds(format!("i64 index {elem_idx} overflows byte offset"))
            })?;
            let end = start.checked_add(8).ok_or_else(|| {
                FireError::OutOfBounds(format!("i64 index {elem_idx} overflows byte end"))
            })?;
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
        _ => Err(FireError::DTypeMismatch(format!(
            "Expected integer index dtype I32 or I64, got {dtype}"
        ))),
    }
}

fn f64_vec_to_cpu_buf(
    pool: &Arc<CpuSlabPool>,
    dtype: DType,
    vals: &[f64],
) -> FireResult<PooledCpuBuffer> {
    let mut out = pool.alloc_zeroed(vals.len() * dtype.byte_size())?;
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
    let out_bytes = out.as_mut_slice();
    for (idx, &v) in vals.iter().enumerate() {
        write_f64_at(out_bytes, dtype, idx, v)?;
    }
    Ok(out)
}
