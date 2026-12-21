//! CPU unary, clamp, cast, and `nan_to_num` elementwise tensor kernels.

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult};

use crate::cpu::{
    ensure_float_dtype, is_aligned_4, read_f64_at, read_float_at, require_cpu_buf,
    try_as_f32_slice, write_f64_at, write_float_at,
};
use crate::{TensorView, UnaryOp};

use super::scalar_math::{
    apply_clamp_f32, apply_clamp_f64, apply_unary_f32, apply_unary_f64, checked_elem_range,
    erf_f64, read_complex_at, read_i16_at, read_int_or_bool_at, read_u64_at, write_cast_from_f64,
    write_cast_from_i64, write_cast_from_u64, write_i16_at,
};

/// Executes a unary kernel over any contiguous or strided CPU `TensorView`.
pub(crate) fn run_unary(
    pool: &Arc<CpuSlabPool>,
    op: UnaryOp,
    x: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    if x.dtype == DType::I16 {
        return run_unary_i16(pool, op, x);
    }
    ensure_float_dtype(x.dtype, "unary")?;
    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(numel * x.dtype.byte_size())?;
    if numel == 0 {
        return Ok(out);
    }

    if x.dtype == DType::F32 && is_aligned_4(src_buf) {
        let src = src_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        if x.is_contiguous() {
            let end = x
                .offset
                .checked_add(numel)
                .ok_or_else(|| FireError::OutOfBounds("Offset overflow in unary op".into()))?;
            if end > src.len() {
                return Err(FireError::OutOfBounds(format!(
                    "Unary contiguous slice {}..{} exceeds storage length {}",
                    x.offset,
                    end,
                    src.len()
                )));
            }
            for (o, &v) in dst.iter_mut().zip(&src[x.offset..end]) {
                *o = apply_unary_f32(op, v);
            }
        } else {
            for (flat, o) in dst.iter_mut().enumerate() {
                let idx = x.strides.offset_for_flat(x.shape, x.offset, flat);
                let v = *src.get(idx).ok_or_else(|| {
                    FireError::OutOfBounds(format!(
                        "Unary strided index {idx} out of bounds for length {}",
                        src.len()
                    ))
                })?;
                *o = apply_unary_f32(op, v);
            }
        }
        return Ok(out);
    }

    if x.dtype == DType::F64 {
        let src_bytes = src_buf.as_slice();
        let dst_bytes = out.as_mut_slice();
        for flat in 0..numel {
            let idx = if x.is_contiguous() {
                x.offset + flat
            } else {
                x.strides.offset_for_flat(x.shape, x.offset, flat)
            };
            let v = read_f64_at(src_bytes, DType::F64, idx)?;
            write_f64_at(dst_bytes, DType::F64, flat, apply_unary_f64(op, v))?;
        }
        return Ok(out);
    }

    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    for flat in 0..numel {
        let idx = if x.is_contiguous() {
            x.offset + flat
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let v = read_float_at(src_bytes, x.dtype, idx)?;
        write_float_at(dst_bytes, x.dtype, flat, apply_unary_f32(op, v))?;
    }
    Ok(out)
}

/// Executes integer unary kernels (`Neg` wrapping, `Abs` wrapping, `Sign`) for `DType::I16`.
fn run_unary_i16(
    pool: &Arc<CpuSlabPool>,
    op: UnaryOp,
    x: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    if !matches!(op, UnaryOp::Neg | UnaryOp::Abs | UnaryOp::Sign) {
        return Err(FireError::DTypeMismatch(format!(
            "unary {op:?} requires a floating-point dtype, got {}",
            x.dtype
        )));
    }
    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let out_bytes = numel
        .checked_mul(DType::I16.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("unary I16 output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }
    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let is_contig = x.is_contiguous();
    for flat in 0..numel {
        let idx = if is_contig {
            x.offset
                .checked_add(flat)
                .ok_or_else(|| FireError::OutOfBounds("Offset overflow in unary I16 op".into()))?
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let v = read_i16_at(src_bytes, idx, "unary")?;
        let res = match op {
            UnaryOp::Neg => v.wrapping_neg(),
            UnaryOp::Abs => v.wrapping_abs(),
            UnaryOp::Sign => v.signum(),
            _ => {
                return Err(FireError::DTypeMismatch(format!(
                    "unary {op:?} requires a floating-point dtype, got {}",
                    x.dtype
                )));
            }
        };
        write_i16_at(dst_bytes, flat, res, "unary")?;
    }
    Ok(out)
}

/// Executes elementwise `clamp(x, min, max)` over any contiguous or strided CPU `TensorView`.
///
/// Matches PyTorch `torch.clamp`: NaNs propagate as NaN, and if `min > max` all non-NaN elements
/// are clamped to `max`.
pub(crate) fn run_clamp(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    min: Option<f64>,
    max: Option<f64>,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "clamp")?;
    if min.is_none() && max.is_none() {
        return Err(FireError::InvalidArgument(
            "clamp requires at least one of min or max".into(),
        ));
    }
    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(numel * x.dtype.byte_size())?;
    if numel == 0 {
        return Ok(out);
    }

    if x.dtype == DType::F32 && is_aligned_4(src_buf) {
        let min_f32 = min.map(|v| v as f32);
        let max_f32 = max.map(|v| v as f32);
        let src = src_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        if x.is_contiguous() {
            let end = x
                .offset
                .checked_add(numel)
                .ok_or_else(|| FireError::OutOfBounds("Offset overflow in clamp op".into()))?;
            if end > src.len() {
                return Err(FireError::OutOfBounds(format!(
                    "Clamp contiguous slice {}..{} exceeds storage length {}",
                    x.offset,
                    end,
                    src.len()
                )));
            }
            for (o, &v) in dst.iter_mut().zip(&src[x.offset..end]) {
                *o = apply_clamp_f32(v, min_f32, max_f32);
            }
        } else {
            for (flat, o) in dst.iter_mut().enumerate() {
                let idx = x.strides.offset_for_flat(x.shape, x.offset, flat);
                let v = *src.get(idx).ok_or_else(|| {
                    FireError::OutOfBounds(format!(
                        "Clamp strided index {idx} out of bounds for length {}",
                        src.len()
                    ))
                })?;
                *o = apply_clamp_f32(v, min_f32, max_f32);
            }
        }
        return Ok(out);
    }

    if x.dtype == DType::F64 {
        let src_bytes = src_buf.as_slice();
        let dst_bytes = out.as_mut_slice();
        for flat in 0..numel {
            let idx = if x.is_contiguous() {
                x.offset + flat
            } else {
                x.strides.offset_for_flat(x.shape, x.offset, flat)
            };
            let v = read_f64_at(src_bytes, DType::F64, idx)?;
            write_f64_at(dst_bytes, DType::F64, flat, apply_clamp_f64(v, min, max))?;
        }
        return Ok(out);
    }

    let min_f32 = min.map(|v| v as f32);
    let max_f32 = max.map(|v| v as f32);
    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    for flat in 0..numel {
        let idx = if x.is_contiguous() {
            x.offset + flat
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let v = read_float_at(src_bytes, x.dtype, idx)?;
        write_float_at(
            dst_bytes,
            x.dtype,
            flat,
            apply_clamp_f32(v, min_f32, max_f32),
        )?;
    }
    Ok(out)
}

/// Rounds a scalar `f64` clamp bound to `dtype` representation for exact PyTorch `clamp_backward` parity.
#[inline]
pub(crate) fn quantize_bound_f64(v: f64, dtype: DType) -> f64 {
    match dtype {
        DType::F64 => v,
        DType::F32 => f64::from(v as f32),
        DType::F16 => f64::from(DType::f16_bits_to_f32(DType::f32_to_f16_bits(v as f32))),
        DType::BF16 => f64::from(DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(v as f32))),
        DType::F8E4M3Fn => f64::from(DType::f8e4m3fn_bits_to_f32(DType::f32_to_f8e4m3fn_bits(
            v as f32,
        ))),
        DType::F8E5M2 => f64::from(DType::f8e5m2_bits_to_f32(DType::f32_to_f8e5m2_bits(
            v as f32,
        ))),
        _ => v,
    }
}

/// Executes elementwise `clamp` backward on CPU across all float dtypes (`F32`/`F16`/`BF16`/`F64`).
///
/// Rounds `min`/`max` to `x.dtype` and outputs `grad_out` strictly where `(x > min_q) & (x < max_q)`,
/// else `0.0` (returns all zeros when `min_q >= max_q` or either bound is `NaN`).
pub(crate) fn run_clamp_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    min: Option<f64>,
    max: Option<f64>,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "clamp_backward")?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "clamp_backward dtype mismatch: grad_out={} vs x={}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "clamp_backward shape mismatch: grad_out={} vs x={}",
            grad_out.shape, x.shape
        )));
    }
    if min.is_none() && max.is_none() {
        return Err(FireError::InvalidArgument(
            "clamp_backward requires at least one of min or max".into(),
        ));
    }

    let go_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(numel * x.dtype.byte_size())?;
    if numel == 0 {
        return Ok(out);
    }

    let min_q = min.map(|v| quantize_bound_f64(v, x.dtype));
    let max_q = max.map(|v| quantize_bound_f64(v, x.dtype));
    if min_q.is_some_and(f64::is_nan)
        || max_q.is_some_and(f64::is_nan)
        || matches!((min_q, max_q), (Some(lo), Some(hi)) if lo >= hi)
    {
        return Ok(out);
    }

    let go_bytes = go_buf.as_slice();
    let x_bytes = x_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);

    for flat in 0..numel {
        let gx_idx = if grad_out.is_contiguous() {
            grad_out.offset + flat
        } else {
            grad_out
                .strides
                .offset_for_flat(grad_out.shape, grad_out.offset, flat)
        };
        let x_idx = if x.is_contiguous() {
            x.offset + flat
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let xv = match x_f32 {
            Some(s) => f64::from(*s.get(x_idx).ok_or_else(|| {
                FireError::OutOfBounds(format!("clamp_backward x index {x_idx} out of bounds"))
            })?),
            None => read_f64_at(x_bytes, x.dtype, x_idx)?,
        };
        let gv = match go_f32 {
            Some(s) => f64::from(*s.get(gx_idx).ok_or_else(|| {
                FireError::OutOfBounds(format!(
                    "clamp_backward grad_out index {gx_idx} out of bounds"
                ))
            })?),
            None => read_f64_at(go_bytes, grad_out.dtype, gx_idx)?,
        };
        let in_bounds = min_q.is_none_or(|lo| xv > lo) && max_q.is_none_or(|hi| xv < hi);
        let res = if in_bounds { gv } else { 0.0 };
        write_f64_at(dst_bytes, x.dtype, flat, res)?;
    }
    Ok(out)
}

/// Validates and executes analytical unary backward on CPU in `f64`.
///
/// Supports `Relu`, `Abs`, `Gelu`, and all Wave 7 extended unary ops (`Asin`, `Acos`, `Atan`,
/// `Sinh`, `Cosh`, `Erf`, `Erfc`, `Expm1`, `Log1p`, `Floor`, `Ceil`, `Round`, `Trunc`, `Sign`).
pub fn run_unary_backward(
    pool: &Arc<CpuSlabPool>,
    op: UnaryOp,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    if !matches!(
        op,
        UnaryOp::Relu
            | UnaryOp::Abs
            | UnaryOp::Gelu
            | UnaryOp::Asin
            | UnaryOp::Acos
            | UnaryOp::Atan
            | UnaryOp::Sinh
            | UnaryOp::Cosh
            | UnaryOp::Erf
            | UnaryOp::Erfc
            | UnaryOp::Expm1
            | UnaryOp::Log1p
            | UnaryOp::Floor
            | UnaryOp::Ceil
            | UnaryOp::Round
            | UnaryOp::Trunc
            | UnaryOp::Sign
            | UnaryOp::Acosh
            | UnaryOp::Asinh
            | UnaryOp::Atanh
    ) {
        return Err(FireError::InvalidArgument(format!(
            "unary_backward does not support {op:?}"
        )));
    }
    ensure_float_dtype(x.dtype, "unary_backward")?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "unary_backward dtype mismatch: grad_out={} vs x={}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "unary_backward shape mismatch: grad_out={} vs x={}",
            grad_out.shape, x.shape
        )));
    }

    let go_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(numel * x.dtype.byte_size())?;
    if numel == 0 {
        return Ok(out);
    }

    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    let go_bytes = go_buf.as_slice();
    let x_bytes = x_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);

    for flat in 0..numel {
        let g_idx = if grad_out.is_contiguous() {
            grad_out.offset + flat
        } else {
            grad_out
                .strides
                .offset_for_flat(grad_out.shape, grad_out.offset, flat)
        };
        let x_idx = if x.is_contiguous() {
            x.offset + flat
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let xv = match x_f32 {
            Some(s) => f64::from(*s.get(x_idx).ok_or_else(|| {
                FireError::OutOfBounds(format!("unary_backward x index {x_idx} out of bounds"))
            })?),
            None => read_f64_at(x_bytes, x.dtype, x_idx)?,
        };
        let gv = match go_f32 {
            Some(s) => f64::from(*s.get(g_idx).ok_or_else(|| {
                FireError::OutOfBounds(format!(
                    "unary_backward grad_out index {g_idx} out of bounds"
                ))
            })?),
            None => read_f64_at(go_bytes, grad_out.dtype, g_idx)?,
        };
        let res = match op {
            UnaryOp::Relu => {
                if xv <= 0.0 {
                    0.0
                } else {
                    gv
                }
            }
            UnaryOp::Abs => {
                if xv.is_nan() {
                    f64::NAN
                } else if xv > 0.0 {
                    gv
                } else if xv < 0.0 {
                    -gv
                } else {
                    0.0
                }
            }
            UnaryOp::Gelu => {
                let cdf = 0.5 * (1.0 + erf_f64(xv * std::f64::consts::FRAC_1_SQRT_2));
                let x_pdf = if xv.is_infinite() {
                    0.0
                } else {
                    xv * (-0.5 * xv * xv).exp() * INV_SQRT_2PI
                };
                gv * (cdf + x_pdf)
            }
            UnaryOp::Asin => gv / (1.0 - xv * xv).sqrt(),
            UnaryOp::Acos => -gv / (1.0 - xv * xv).sqrt(),
            UnaryOp::Atan => gv / (1.0 + xv * xv),
            UnaryOp::Sinh => gv * xv.cosh(),
            UnaryOp::Cosh => gv * xv.sinh(),
            UnaryOp::Erf => gv * std::f64::consts::FRAC_2_SQRT_PI * (-xv * xv).exp(),
            UnaryOp::Erfc => -gv * std::f64::consts::FRAC_2_SQRT_PI * (-xv * xv).exp(),
            UnaryOp::Expm1 => gv * xv.exp(),
            UnaryOp::Log1p => gv / (1.0 + xv),
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round | UnaryOp::Trunc | UnaryOp::Sign => 0.0,
            UnaryOp::Acosh => gv / ((xv - 1.0) * (xv + 1.0) + 0.0).sqrt(),
            UnaryOp::Asinh => gv / (xv * xv + 1.0).sqrt(),
            UnaryOp::Atanh => gv / (1.0 - xv * xv),
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "unary_backward does not support {op:?}"
                )));
            }
        };
        write_f64_at(dst_bytes, x.dtype, flat, res)?;
    }
    Ok(out)
}

/// Casts any CPU `TensorView` (contiguous or strided, any of the 17 `DType`s) into a contiguous `dst_dtype` buffer.
pub(crate) fn run_cast(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dst_dtype: DType,
) -> FireResult<PooledCpuBuffer> {
    if x.dtype == dst_dtype {
        return crate::cpu::materialize_contiguous(pool, x);
    }
    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let out_bytes = numel
        .checked_mul(dst_dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("cast output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let is_contig = x.is_contiguous();

    if x.dtype.is_floating_point() {
        for flat in 0..numel {
            let pos = if is_contig {
                x.offset
                    .checked_add(flat)
                    .ok_or_else(|| FireError::OutOfBounds("cast offset overflow".into()))?
            } else {
                x.strides.offset_for_flat(x.shape, x.offset, flat)
            };
            let v = read_f64_at(src_bytes, x.dtype, pos)?;
            write_cast_from_f64(dst_bytes, dst_dtype, flat, v)?;
        }
    } else if x.dtype.is_complex() {
        for flat in 0..numel {
            let pos = if is_contig {
                x.offset
                    .checked_add(flat)
                    .ok_or_else(|| FireError::OutOfBounds("cast offset overflow".into()))?
            } else {
                x.strides.offset_for_flat(x.shape, x.offset, flat)
            };
            let (re, im) = read_complex_at(src_bytes, x.dtype, pos, "cast")?;
            match dst_dtype {
                DType::Complex64 => {
                    let (s, _) = checked_elem_range(flat, 8, dst_bytes.len(), "cast")?;
                    dst_bytes[s..s + 4].copy_from_slice(&(re as f32).to_le_bytes());
                    dst_bytes[s + 4..s + 8].copy_from_slice(&(im as f32).to_le_bytes());
                }
                DType::Complex128 => {
                    let (s, _) = checked_elem_range(flat, 16, dst_bytes.len(), "cast")?;
                    dst_bytes[s..s + 8].copy_from_slice(&re.to_le_bytes());
                    dst_bytes[s + 8..s + 16].copy_from_slice(&im.to_le_bytes());
                }
                DType::Bool => {
                    let (s, _) = checked_elem_range(flat, 1, dst_bytes.len(), "cast")?;
                    dst_bytes[s] = u8::from(re != 0.0 || im != 0.0);
                }
                _ => write_cast_from_f64(dst_bytes, dst_dtype, flat, re)?,
            }
        }
    } else if x.dtype == DType::U64 {
        for flat in 0..numel {
            let pos = if is_contig {
                x.offset
                    .checked_add(flat)
                    .ok_or_else(|| FireError::OutOfBounds("cast offset overflow".into()))?
            } else {
                x.strides.offset_for_flat(x.shape, x.offset, flat)
            };
            let v = read_u64_at(src_bytes, pos, "cast")?;
            write_cast_from_u64(dst_bytes, dst_dtype, flat, v)?;
        }
    } else {
        for flat in 0..numel {
            let pos = if is_contig {
                x.offset
                    .checked_add(flat)
                    .ok_or_else(|| FireError::OutOfBounds("cast offset overflow".into()))?
            } else {
                x.strides.offset_for_flat(x.shape, x.offset, flat)
            };
            let v = read_int_or_bool_at(src_bytes, x.dtype, pos)?;
            write_cast_from_i64(dst_bytes, dst_dtype, flat, v)?;
        }
    }
    Ok(out)
}

/// Replaces `NaN`, `+Inf`, and `-Inf` entries with `nan`, `posinf`, and `neginf`.
///
/// For non-floating-point dtypes, returns a contiguous copy unchanged (matching PyTorch).
pub fn run_nan_to_num(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    nan: f64,
    posinf: f64,
    neginf: f64,
) -> FireResult<PooledCpuBuffer> {
    if !x.dtype.is_floating_point() {
        return crate::cpu::materialize_contiguous(pool, x);
    }
    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let out_bytes = numel
        .checked_mul(x.dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("nan_to_num output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    if x.dtype == DType::F32 && is_aligned_4(src_buf) {
        let nan_f = nan as f32;
        let pos_f = posinf as f32;
        let neg_f = neginf as f32;
        let src = src_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        let is_contig = x.is_contiguous();
        for (flat, o) in dst.iter_mut().enumerate() {
            let idx = if is_contig {
                x.offset + flat
            } else {
                x.strides.offset_for_flat(x.shape, x.offset, flat)
            };
            let v = *src.get(idx).ok_or_else(|| {
                FireError::OutOfBounds(format!("nan_to_num index {idx} out of bounds"))
            })?;
            *o = if v.is_nan() {
                nan_f
            } else if v.is_infinite() {
                if v.is_sign_positive() {
                    pos_f
                } else {
                    neg_f
                }
            } else {
                v
            };
        }
        return Ok(out);
    }

    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let is_contig = x.is_contiguous();
    for flat in 0..numel {
        let idx = if is_contig {
            x.offset + flat
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let v = read_f64_at(src_bytes, x.dtype, idx)?;
        let res = if v.is_nan() {
            nan
        } else if v.is_infinite() {
            if v.is_sign_positive() {
                posinf
            } else {
                neginf
            }
        } else {
            v
        };
        write_f64_at(dst_bytes, x.dtype, flat, res)?;
    }
    Ok(out)
}
