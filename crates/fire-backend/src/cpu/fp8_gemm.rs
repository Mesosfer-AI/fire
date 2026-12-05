//! CPU FP8 `scaled_mm` GEMM kernel (`F8E4M3Fn` / `F8E5M2` with FP32 accumulation).

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult};

use crate::cpu::{read_float_at, require_cpu_buf, write_float_at};
use crate::TensorView;

#[inline]
fn is_fp8_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F8E4M3Fn | DType::F8E5M2)
}

#[inline]
fn dequant_fp8_byte(byte: u8, dtype: DType) -> f32 {
    match dtype {
        DType::F8E4M3Fn => DType::f8e4m3fn_bits_to_f32(byte),
        DType::F8E5M2 => DType::f8e5m2_bits_to_f32(byte),
        _ => unreachable!("validated FP8 dtype"),
    }
}

fn validate_2d_bounds(
    view: &TensorView<'_>,
    rows: usize,
    cols: usize,
    buf_elems: usize,
    name: &str,
) -> FireResult<()> {
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    let s = view.strides.as_slice();
    let max_idx = (rows - 1)
        .checked_mul(s[0])
        .and_then(|v| view.offset.checked_add(v))
        .and_then(|v| (cols - 1).checked_mul(s[1]).and_then(|w| v.checked_add(w)))
        .ok_or_else(|| FireError::OutOfBounds(format!("scaled_mm: {name} index overflow")))?;
    if max_idx >= buf_elems {
        return Err(FireError::OutOfBounds(format!(
            "scaled_mm: {name} max index {max_idx} out of bounds for length {buf_elems}"
        )));
    }
    Ok(())
}

/// Executes 2D FP8 scaled matrix multiplication `((a * scale_a) @ (b * scale_b)) + bias`.
///
/// Validates that `a` (`[M, K]`) and `b` (`[K, N]`) are 2D FP8 (`F8E4M3Fn` or `F8E5M2`) tensors,
/// `out_dtype` is `F32`, `BF16`, or `F16`, and optional `bias` is 1D `[N]` floating-point.
/// Supports arbitrary strided layouts (including column-major `b.t()`), accumulates dot products
/// in `f32`, applies `scale_a * scale_b` and optional `bias`, and converts to `out_dtype`.
#[allow(clippy::too_many_arguments)]
pub fn run_scaled_mm(
    pool: &Arc<CpuSlabPool>,
    a: TensorView<'_>,
    b: TensorView<'_>,
    scale_a: f32,
    scale_b: f32,
    bias: Option<TensorView<'_>>,
    out_dtype: DType,
    use_fast_accum: bool,
) -> FireResult<PooledCpuBuffer> {
    let _ = use_fast_accum;

    if a.shape.rank() != 2 || b.shape.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "scaled_mm requires 2D inputs, got {} and {}",
            a.shape, b.shape
        )));
    }
    let m = a.shape.dims()[0];
    let k_a = a.shape.dims()[1];
    let k_b = b.shape.dims()[0];
    let n = b.shape.dims()[1];
    if k_a != k_b {
        return Err(FireError::ShapeMismatch(format!(
            "scaled_mm inner dimension mismatch: {} vs {}",
            a.shape, b.shape
        )));
    }
    let k = k_a;

    if !is_fp8_dtype(a.dtype) || !is_fp8_dtype(b.dtype) {
        return Err(FireError::DTypeMismatch(format!(
            "scaled_mm requires FP8 inputs (F8E4M3Fn or F8E5M2), got {} and {}",
            a.dtype, b.dtype
        )));
    }
    if !matches!(out_dtype, DType::F32 | DType::BF16 | DType::F16) {
        return Err(FireError::DTypeMismatch(format!(
            "scaled_mm out_dtype must be F32, BF16, or F16, got {out_dtype}"
        )));
    }

    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;

    let bias_f32 = if let Some(bv) = bias {
        if bv.shape.rank() != 1 || bv.shape.dims()[0] != n {
            return Err(FireError::ShapeMismatch(format!(
                "scaled_mm bias must have shape [{n}], got {}",
                bv.shape
            )));
        }
        if !bv.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "scaled_mm bias must have a floating-point dtype, got {}",
                bv.dtype
            )));
        }
        let bias_buf = require_cpu_buf(&bv)?;
        let bias_bytes = bias_buf.as_slice();
        let b_stride = bv.strides.as_slice()[0];
        let mut vals = Vec::with_capacity(n);
        for col in 0..n {
            let pos = col
                .checked_mul(b_stride)
                .and_then(|v| bv.offset.checked_add(v))
                .ok_or_else(|| FireError::OutOfBounds("scaled_mm bias offset overflow".into()))?;
            vals.push(read_float_at(bias_bytes, bv.dtype, pos)?);
        }
        Some(vals)
    } else {
        None
    };

    let out_numel = m
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("scaled_mm output numel overflow".into()))?;
    let out_bytes = out_numel
        .checked_mul(out_dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("scaled_mm output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        return Ok(out);
    }

    let a_bytes = a_buf.as_slice();
    let b_bytes = b_buf.as_slice();
    validate_2d_bounds(&a, m, k, a_bytes.len(), "a")?;
    validate_2d_bounds(&b, k, n, b_bytes.len(), "b")?;

    // Dequantize strided FP8 matrices into contiguous row-major `a [M, K]` and
    // transposed `b_t [N, K]` so the inner dot product walks contiguous f32 slices.
    let a_s = a.strides.as_slice();
    let b_s = b.strides.as_slice();
    let a_numel = m
        .checked_mul(k)
        .ok_or_else(|| FireError::InvalidArgument("scaled_mm a numel overflow".into()))?;
    let mut a_f32 = vec![0.0f32; a_numel];
    for r in 0..m {
        let a_row_off = a.offset + r * a_s[0];
        let dst_row = &mut a_f32[r * k..(r + 1) * k];
        for p in 0..k {
            dst_row[p] = dequant_fp8_byte(a_bytes[a_row_off + p * a_s[1]], a.dtype);
        }
    }

    let b_numel = n
        .checked_mul(k)
        .ok_or_else(|| FireError::InvalidArgument("scaled_mm b numel overflow".into()))?;
    let mut b_t_f32 = vec![0.0f32; b_numel];
    for c in 0..n {
        let b_col_off = b.offset + c * b_s[1];
        let dst_col = &mut b_t_f32[c * k..(c + 1) * k];
        for p in 0..k {
            dst_col[p] = dequant_fp8_byte(b_bytes[b_col_off + p * b_s[0]], b.dtype);
        }
    }

    let combined_scale = scale_a * scale_b;

    if out_dtype == DType::F32 {
        let dst = out.as_f32_mut_slice();
        for r in 0..m {
            let a_row = &a_f32[r * k..(r + 1) * k];
            let out_row = &mut dst[r * n..(r + 1) * n];
            for c in 0..n {
                let b_col = &b_t_f32[c * k..(c + 1) * k];
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += a_row[p] * b_col[p];
                }
                let mut val = acc * combined_scale;
                if let Some(ref bf) = bias_f32 {
                    val += bf[c];
                }
                out_row[c] = val;
            }
        }
        return Ok(out);
    }

    let dst_bytes = out.as_mut_slice();
    for r in 0..m {
        let a_row = &a_f32[r * k..(r + 1) * k];
        let out_base = r * n;
        for c in 0..n {
            let b_col = &b_t_f32[c * k..(c + 1) * k];
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a_row[p] * b_col[p];
            }
            let mut val = acc * combined_scale;
            if let Some(ref bf) = bias_f32 {
                val += bf[c];
            }
            write_float_at(dst_bytes, out_dtype, out_base + c, val)?;
        }
    }
    Ok(out)
}
