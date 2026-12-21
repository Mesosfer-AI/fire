//! CPU kernels for extended losses, activations, and non-constant padding modes.
//!
//! All numeric computations execute in `f64` intermediate precision on CPU so `DType::F64`
//! `gradcheck` achieves full 53-bit precision while `F32`/`F16`/`BF16`/`FP8` match PyTorch 2.14.1.

pub mod activations;
pub mod losses;
pub mod padding;
#[cfg(test)]
mod tests;

pub use activations::*;

pub(crate) use activations::{
    run_ext_activation, run_ext_activation_backward, run_prelu, run_prelu_backward,
    validate_ext_activation_params, validate_prelu_shapes,
};
pub(crate) use losses::*;
pub(crate) use padding::*;

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
#[cfg(test)]
use fire_types::Shape;
use fire_types::{DType, FireError, FireResult};

use crate::cpu::{read_f64_at, write_f64_at};
use crate::TensorView;

#[inline]
fn checked_byte_len(numel: usize, dtype: DType, op: &str) -> FireResult<usize> {
    numel
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: byte size overflow")))
}

#[inline]
fn read_view_f64(
    view: &TensorView<'_>,
    bytes: &[u8],
    f32_slice: Option<&[f32]>,
    flat: usize,
) -> FireResult<f64> {
    let idx = if view.is_contiguous() {
        view.offset
            .checked_add(flat)
            .ok_or_else(|| FireError::OutOfBounds("Element index overflow".into()))?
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
fn write_buf_f64(out: &mut PooledCpuBuffer, dtype: DType, idx: usize, val: f64) -> FireResult<()> {
    if dtype == DType::F32 {
        let slice = out.as_f32_mut_slice();
        let slot = slice
            .get_mut(idx)
            .ok_or_else(|| FireError::OutOfBounds(format!("Output index {idx} out of bounds")))?;
        *slot = val as f32;
        Ok(())
    } else {
        write_f64_at(out.as_mut_slice(), dtype, idx, val)
    }
}

fn f64_vec_to_cpu_buf(
    pool: &Arc<CpuSlabPool>,
    dtype: DType,
    vals: &[f64],
    op: &str,
) -> FireResult<PooledCpuBuffer> {
    let byte_len = checked_byte_len(vals.len(), dtype, op)?;
    let mut out = pool.alloc_zeroed(byte_len)?;
    if vals.is_empty() {
        return Ok(out);
    }
    if dtype == DType::F32 {
        let dst = out.as_f32_mut_slice();
        for (d, &v) in dst.iter_mut().zip(vals.iter()) {
            *d = v as f32;
        }
        return Ok(out);
    }
    let out_bytes = out.as_mut_slice();
    for (i, &v) in vals.iter().enumerate() {
        write_f64_at(out_bytes, dtype, i, v)?;
    }
    Ok(out)
}
