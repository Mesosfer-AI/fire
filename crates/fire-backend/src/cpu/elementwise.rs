//! CPU elementwise unary, broadcast binary, and fused pointwise kernels.

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::{
    ensure_float_dtype, is_aligned_4, read_f64_at, read_float_at, require_cpu_buf,
    try_as_f32_slice, write_f64_at, write_float_at,
};
use crate::{BinaryOp, FusedStep, TensorView, UnaryOp};

const FRAC_1_SQRT_PI: f64 = 0.5 * std::f64::consts::FRAC_2_SQRT_PI;

/// Computes `exp(-x^2)` for `0 <= x < 27.3` with a 4-bit high/low split to prevent
/// catastrophic precision loss in `x * x` at large `x`.
#[inline]
fn exp_neg_x2(x: f64) -> f64 {
    let x_hi = (x * 16.0).trunc() * 0.0625;
    let x_lo = x - x_hi;
    (-x_hi * x_hi).exp() * (-(x + x_hi) * x_lo).exp()
}

/// Evaluates `erf(x)` for `0 <= x <= 1.5` via the all-positive power series
/// `2/sqrt(pi) * exp(-x^2) * sum_{n>=0} (2 x^2)^n * x / (2n+1)!!` (no cancellation).
#[inline]
fn erf_pos_series(x: f64) -> f64 {
    let two_x2 = 2.0 * x * x;
    let mut term = x;
    let mut sum = x;
    let mut denom = 1.0f64;
    for _ in 0..200 {
        denom += 2.0;
        term *= two_x2 / denom;
        let next = sum + term;
        if next == sum {
            break;
        }
        sum = next;
    }
    std::f64::consts::FRAC_2_SQRT_PI * exp_neg_x2(x) * sum
}

/// Evaluates `erfc(x)` for `0.5 <= x < 27.3` via backward evaluation of Laplace's
/// all-positive continued fraction `exp(-x^2) / (sqrt(pi) * (x + 0.5/(x + 1.0/(x + ...))))`.
#[inline]
fn erfc_pos_cf(x: f64) -> f64 {
    let n = ((210.0 / (x * x)) as usize + 16).max(12);
    let mut v = x;
    for k in (1..=n).rev() {
        v = x + (0.5 * (k as f64)) / v;
    }
    let x_hi = (x * 16.0).trunc() * 0.0625;
    let x_lo = x - x_hi;
    ((-x_hi * x_hi).exp() * FRAC_1_SQRT_PI / v) * (-(x + x_hi) * x_lo).exp()
}

/// Pure-Rust IEEE-754 double-precision `erf(x)` (max relative error `< 1e-15` in `f64`, `< 1e-7` in `f32`).
#[inline]
pub fn erf_f64(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 {
        return x;
    }
    let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax >= 6.0 {
        return sign;
    }
    if ax < 1.5 {
        sign * erf_pos_series(ax)
    } else {
        sign * (1.0 - erfc_pos_cf(ax))
    }
}

/// Pure-Rust IEEE-754 double-precision `erfc(x)` (max relative error `< 1e-15` across all normal outputs).
#[inline]
pub fn erfc_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x < 0.0 {
        if x <= -6.0 {
            return 2.0;
        }
        let ax = -x;
        return if ax < 1.5 {
            1.0 + erf_pos_series(ax)
        } else {
            2.0 - erfc_pos_cf(ax)
        };
    }
    if x >= 27.3 {
        return 0.0;
    }
    if x < 0.5 {
        1.0 - erf_pos_series(x)
    } else {
        erfc_pos_cf(x)
    }
}

/// Applies a scalar unary math operation in `f64`-backed precision where needed for PyTorch parity.
#[inline]
pub fn apply_unary_f32(op: UnaryOp, x: f32) -> f32 {
    let x64 = x as f64;
    match op {
        UnaryOp::Neg => -x,
        UnaryOp::Abs => x.abs(),
        UnaryOp::Exp => x64.exp() as f32,
        UnaryOp::Log => x64.ln() as f32,
        UnaryOp::Sqrt => x64.sqrt() as f32,
        UnaryOp::Rsqrt => (1.0 / x64.sqrt()) as f32,
        UnaryOp::Silu => (x64 / (1.0 + (-x64).exp())) as f32,
        UnaryOp::Gelu => {
            (0.5 * x64 * (1.0 + erf_f64(x64 * std::f64::consts::FRAC_1_SQRT_2))) as f32
        }
        UnaryOp::Relu => {
            if x.is_nan() || x > 0.0 {
                x
            } else {
                0.0
            }
        }
        UnaryOp::Tanh => x64.tanh() as f32,
        UnaryOp::Sigmoid => (1.0 / (1.0 + (-x64).exp())) as f32,
        UnaryOp::Sin => x64.sin() as f32,
        UnaryOp::Cos => x64.cos() as f32,
        UnaryOp::Square => x * x,
        UnaryOp::Reciprocal => 1.0f32 / x,
        UnaryOp::Asin => x64.asin() as f32,
        UnaryOp::Acos => x64.acos() as f32,
        UnaryOp::Atan => x64.atan() as f32,
        UnaryOp::Sinh => x64.sinh() as f32,
        UnaryOp::Cosh => x64.cosh() as f32,
        UnaryOp::Erf => erf_f64(x64) as f32,
        UnaryOp::Erfc => erfc_f64(x64) as f32,
        UnaryOp::Expm1 => x64.exp_m1() as f32,
        UnaryOp::Log1p => x64.ln_1p() as f32,
        UnaryOp::Floor => x.floor(),
        UnaryOp::Ceil => x.ceil(),
        UnaryOp::Round => x.round_ties_even(),
        UnaryOp::Trunc => x.trunc(),
        UnaryOp::Sign => {
            if x.is_nan() {
                f32::NAN
            } else if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        UnaryOp::Acosh => x64.acosh() as f32,
        UnaryOp::Asinh => x64.asinh() as f32,
        UnaryOp::Atanh => x64.atanh() as f32,
    }
}

/// Applies a scalar binary math operation with PyTorch-compatible NaN propagation.
#[inline]
pub fn apply_binary_f32(op: BinaryOp, a: f32, b: f32) -> f32 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Maximum => {
            if a.is_nan() || b.is_nan() {
                f32::NAN
            } else {
                a.max(b)
            }
        }
        BinaryOp::Minimum => {
            if a.is_nan() || b.is_nan() {
                f32::NAN
            } else {
                a.min(b)
            }
        }
    }
}

/// Applies a scalar unary math operation in native 64-bit `f64` precision.
#[inline]
pub fn apply_unary_f64(op: UnaryOp, x: f64) -> f64 {
    match op {
        UnaryOp::Neg => -x,
        UnaryOp::Abs => x.abs(),
        UnaryOp::Exp => x.exp(),
        UnaryOp::Log => x.ln(),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Rsqrt => 1.0 / x.sqrt(),
        UnaryOp::Silu => x / (1.0 + (-x).exp()),
        UnaryOp::Gelu => 0.5 * x * (1.0 + erf_f64(x * std::f64::consts::FRAC_1_SQRT_2)),
        UnaryOp::Relu => {
            if x.is_nan() || x > 0.0 {
                x
            } else {
                0.0
            }
        }
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        UnaryOp::Sin => x.sin(),
        UnaryOp::Cos => x.cos(),
        UnaryOp::Square => x * x,
        UnaryOp::Reciprocal => 1.0 / x,
        UnaryOp::Asin => x.asin(),
        UnaryOp::Acos => x.acos(),
        UnaryOp::Atan => x.atan(),
        UnaryOp::Sinh => x.sinh(),
        UnaryOp::Cosh => x.cosh(),
        UnaryOp::Erf => erf_f64(x),
        UnaryOp::Erfc => erfc_f64(x),
        UnaryOp::Expm1 => x.exp_m1(),
        UnaryOp::Log1p => x.ln_1p(),
        UnaryOp::Floor => x.floor(),
        UnaryOp::Ceil => x.ceil(),
        UnaryOp::Round => x.round_ties_even(),
        UnaryOp::Trunc => x.trunc(),
        UnaryOp::Sign => {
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
        UnaryOp::Acosh => x.acosh(),
        UnaryOp::Asinh => x.asinh(),
        UnaryOp::Atanh => x.atanh(),
    }
}

/// Applies a scalar binary math operation in native `f64` precision with NaN propagation.
#[inline]
pub fn apply_binary_f64(op: BinaryOp, a: f64, b: f64) -> f64 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Maximum => {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                a.max(b)
            }
        }
        BinaryOp::Minimum => {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                a.min(b)
            }
        }
    }
}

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

/// Applies PyTorch-compatible scalar `clamp` in `f32` (NaN propagates; `min > max` yields `max`).
#[inline]
fn apply_clamp_f32(x: f32, min: Option<f32>, max: Option<f32>) -> f32 {
    if x.is_nan() {
        return x;
    }
    let mut v = x;
    if let Some(lo) = min {
        if lo.is_nan() {
            return f32::NAN;
        }
        if v < lo {
            v = lo;
        }
    }
    if let Some(hi) = max {
        if hi.is_nan() {
            return f32::NAN;
        }
        if v > hi {
            v = hi;
        }
    }
    v
}

/// Applies PyTorch-compatible scalar `clamp` in native `f64` (NaN propagates; `min > max` yields `max`).
#[inline]
fn apply_clamp_f64(x: f64, min: Option<f64>, max: Option<f64>) -> f64 {
    if x.is_nan() {
        return x;
    }
    let mut v = x;
    if let Some(lo) = min {
        if lo.is_nan() {
            return f64::NAN;
        }
        if v < lo {
            v = lo;
        }
    }
    if let Some(hi) = max {
        if hi.is_nan() {
            return f64::NAN;
        }
        if v > hi {
            v = hi;
        }
    }
    v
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

/// Executes a broadcast/strided binary kernel on CPU.
pub(crate) fn run_binary(
    pool: &Arc<CpuSlabPool>,
    op: BinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "Binary op dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    if a.dtype == DType::I16 {
        return run_binary_i16(pool, op, a, b, out_shape);
    }
    ensure_float_dtype(a.dtype, "binary")?;
    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;
    let a_strides = a.strides.expand(a.shape, out_shape)?;
    let b_strides = b.strides.expand(b.shape, out_shape)?;

    let numel = out_shape.numel();
    let mut out = pool.alloc_zeroed(numel * a.dtype.byte_size())?;
    if numel == 0 {
        return Ok(out);
    }

    if a.dtype == DType::F32 && is_aligned_4(a_buf) && is_aligned_4(b_buf) {
        let a_s = a_buf.as_f32_slice();
        let b_s = b_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        let dense_same_shape =
            a.shape == out_shape && b.shape == out_shape && a.is_contiguous() && b.is_contiguous();

        if dense_same_shape {
            let a_end = a.offset + numel;
            let b_end = b.offset + numel;
            if a_end > a_s.len() || b_end > b_s.len() {
                return Err(FireError::OutOfBounds(
                    "Binary contiguous view exceeds storage length".into(),
                ));
            }
            for ((o, &av), &bv) in dst
                .iter_mut()
                .zip(&a_s[a.offset..a_end])
                .zip(&b_s[b.offset..b_end])
            {
                *o = apply_binary_f32(op, av, bv);
            }
        } else {
            for (flat, o) in dst.iter_mut().enumerate() {
                let ia = a_strides.offset_for_flat(out_shape, a.offset, flat);
                let ib = b_strides.offset_for_flat(out_shape, b.offset, flat);
                let av = *a_s.get(ia).ok_or_else(|| {
                    FireError::OutOfBounds(format!("Binary LHS index {ia} out of bounds"))
                })?;
                let bv = *b_s.get(ib).ok_or_else(|| {
                    FireError::OutOfBounds(format!("Binary RHS index {ib} out of bounds"))
                })?;
                *o = apply_binary_f32(op, av, bv);
            }
        }
        return Ok(out);
    }

    if a.dtype == DType::F64 {
        let a_bytes = a_buf.as_slice();
        let b_bytes = b_buf.as_slice();
        let dst_bytes = out.as_mut_slice();
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(out_shape, b.offset, flat);
            let av = read_f64_at(a_bytes, DType::F64, ia)?;
            let bv = read_f64_at(b_bytes, DType::F64, ib)?;
            write_f64_at(dst_bytes, DType::F64, flat, apply_binary_f64(op, av, bv))?;
        }
        return Ok(out);
    }

    let a_bytes = a_buf.as_slice();
    let b_bytes = b_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    for flat in 0..numel {
        let ia = a_strides.offset_for_flat(out_shape, a.offset, flat);
        let ib = b_strides.offset_for_flat(out_shape, b.offset, flat);
        let av = read_float_at(a_bytes, a.dtype, ia)?;
        let bv = read_float_at(b_bytes, b.dtype, ib)?;
        write_float_at(dst_bytes, a.dtype, flat, apply_binary_f32(op, av, bv))?;
    }
    Ok(out)
}

/// Executes broadcast/strided `DType::I16` integer binary kernels (`Add`/`Sub`/`Mul` wrapping,
/// truncating `Div` rejecting division by zero, `Maximum`, `Minimum`).
fn run_binary_i16(
    pool: &Arc<CpuSlabPool>,
    op: BinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;
    let a_strides = a.strides.expand(a.shape, out_shape)?;
    let b_strides = b.strides.expand(b.shape, out_shape)?;
    let numel = out_shape.numel();
    let out_bytes = numel
        .checked_mul(DType::I16.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("binary I16 output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    let a_bytes = a_buf.as_slice();
    let b_bytes = b_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    for flat in 0..numel {
        let ia = a_strides.offset_for_flat(out_shape, a.offset, flat);
        let ib = b_strides.offset_for_flat(out_shape, b.offset, flat);
        let av = read_i16_at(a_bytes, ia, "binary")?;
        let bv = read_i16_at(b_bytes, ib, "binary")?;
        let res = match op {
            BinaryOp::Add => av.wrapping_add(bv),
            BinaryOp::Sub => av.wrapping_sub(bv),
            BinaryOp::Mul => av.wrapping_mul(bv),
            BinaryOp::Div => {
                if bv == 0 {
                    return Err(FireError::InvalidArgument(
                        "binary Div: integer division by zero".into(),
                    ));
                }
                av.wrapping_div(bv)
            }
            BinaryOp::Maximum => av.max(bv),
            BinaryOp::Minimum => av.min(bv),
        };
        write_i16_at(dst_bytes, flat, res, "binary")?;
    }
    Ok(out)
}

/// Validates a fused pointwise program against `num_inputs`.
pub(crate) fn validate_fused_steps(steps: &[FusedStep], num_inputs: usize) -> FireResult<()> {
    if steps.is_empty() {
        return Err(FireError::InvalidArgument(
            "Fused pointwise chain cannot be empty".into(),
        ));
    }
    for &step in steps {
        match step {
            FusedStep::LoadInput(idx) | FusedStep::BinaryWithInput(_, idx) => {
                if idx >= num_inputs {
                    return Err(FireError::OutOfBounds(format!(
                        "FusedStep references input {idx}, but only {num_inputs} inputs provided"
                    )));
                }
            }
            FusedStep::AddConst(_) | FusedStep::MulConst(_) | FusedStep::Unary(_) => {}
        }
    }
    Ok(())
}

/// Executes an arbitrary `&[FusedStep]` chain in a single fused CPU pass with zero intermediates.
pub(crate) fn run_fused_pointwise(
    pool: &Arc<CpuSlabPool>,
    steps: &[FusedStep],
    inputs: &[TensorView<'_>],
    out_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    validate_fused_steps(steps, inputs.len())?;

    let dtype = inputs.first().map_or(DType::F32, |v| v.dtype);
    ensure_float_dtype(dtype, "fused_pointwise")?;

    let mut bufs: Vec<&PooledCpuBuffer> = Vec::with_capacity(inputs.len());
    let mut expanded_strides: Vec<Strides> = Vec::with_capacity(inputs.len());
    let mut all_dense_f32 = dtype == DType::F32;

    for inp in inputs {
        if inp.dtype != dtype {
            return Err(FireError::DTypeMismatch(format!(
                "Fused pointwise input dtype mismatch: expected {dtype}, got {}",
                inp.dtype
            )));
        }
        let buf = require_cpu_buf(inp)?;
        if inp.shape != out_shape || !inp.is_dense_zero_offset() || !is_aligned_4(buf) {
            all_dense_f32 = false;
        }
        bufs.push(buf);
        expanded_strides.push(inp.strides.expand(inp.shape, out_shape)?);
    }

    let numel = out_shape.numel();
    let mut out = pool.alloc_zeroed(numel * dtype.byte_size())?;
    if numel == 0 {
        return Ok(out);
    }

    if all_dense_f32 {
        let slices: Vec<&[f32]> = bufs.iter().map(|b| b.as_f32_slice()).collect();
        for (i, s) in slices.iter().enumerate() {
            if s.len() < numel {
                return Err(FireError::OutOfBounds(format!(
                    "Fused input {i} length {} < output numel {numel}",
                    s.len()
                )));
            }
        }
        let dst = out.as_f32_mut_slice();
        for (flat, o) in dst.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for &step in steps {
                acc = match step {
                    FusedStep::LoadInput(idx) => slices[idx][flat],
                    FusedStep::AddConst(c) => acc + c,
                    FusedStep::MulConst(c) => acc * c,
                    FusedStep::Unary(op) => apply_unary_f32(op, acc),
                    FusedStep::BinaryWithInput(op, idx) => {
                        apply_binary_f32(op, acc, slices[idx][flat])
                    }
                };
            }
            *o = acc;
        }
        return Ok(out);
    }

    if dtype == DType::F64 {
        let dst_bytes = out.as_mut_slice();
        for flat in 0..numel {
            let mut acc = 0.0f64;
            for &step in steps {
                acc = match step {
                    FusedStep::LoadInput(idx) => {
                        let pos = expanded_strides[idx].offset_for_flat(
                            out_shape,
                            inputs[idx].offset,
                            flat,
                        );
                        read_f64_at(bufs[idx].as_slice(), DType::F64, pos)?
                    }
                    FusedStep::AddConst(c) => acc + f64::from(c),
                    FusedStep::MulConst(c) => acc * f64::from(c),
                    FusedStep::Unary(op) => apply_unary_f64(op, acc),
                    FusedStep::BinaryWithInput(op, idx) => {
                        let pos = expanded_strides[idx].offset_for_flat(
                            out_shape,
                            inputs[idx].offset,
                            flat,
                        );
                        let rhs = read_f64_at(bufs[idx].as_slice(), DType::F64, pos)?;
                        apply_binary_f64(op, acc, rhs)
                    }
                };
            }
            write_f64_at(dst_bytes, DType::F64, flat, acc)?;
        }
        return Ok(out);
    }

    let dst_bytes = out.as_mut_slice();
    for flat in 0..numel {
        let mut acc = 0.0f32;
        for &step in steps {
            acc = match step {
                FusedStep::LoadInput(idx) => {
                    let pos =
                        expanded_strides[idx].offset_for_flat(out_shape, inputs[idx].offset, flat);
                    read_float_at(bufs[idx].as_slice(), dtype, pos)?
                }
                FusedStep::AddConst(c) => acc + c,
                FusedStep::MulConst(c) => acc * c,
                FusedStep::Unary(op) => apply_unary_f32(op, acc),
                FusedStep::BinaryWithInput(op, idx) => {
                    let pos =
                        expanded_strides[idx].offset_for_flat(out_shape, inputs[idx].offset, flat);
                    let rhs = read_float_at(bufs[idx].as_slice(), dtype, pos)?;
                    apply_binary_f32(op, acc, rhs)
                }
            };
        }
        write_float_at(dst_bytes, dtype, flat, acc)?;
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

#[inline]
fn checked_elem_range(
    elem_idx: usize,
    elem_size: usize,
    buf_len: usize,
    op: &str,
) -> FireResult<(usize, usize)> {
    let start = elem_idx.checked_mul(elem_size).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "{op}: element index {elem_idx} overflows byte offset"
        ))
    })?;
    let end = start.checked_add(elem_size).ok_or_else(|| {
        FireError::OutOfBounds(format!("{op}: element index {elem_idx} overflows byte end"))
    })?;
    if end > buf_len {
        return Err(FireError::OutOfBounds(format!(
            "{op}: element index {elem_idx} out of bounds for buffer of {buf_len} bytes"
        )));
    }
    Ok((start, end))
}

#[inline]
fn read_i16_at(bytes: &[u8], elem_idx: usize, op: &str) -> FireResult<i16> {
    let (s, _) = checked_elem_range(elem_idx, 2, bytes.len(), op)?;
    Ok(i16::from_le_bytes([bytes[s], bytes[s + 1]]))
}

#[inline]
fn write_i16_at(bytes: &mut [u8], elem_idx: usize, val: i16, op: &str) -> FireResult<()> {
    let (s, e) = checked_elem_range(elem_idx, 2, bytes.len(), op)?;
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
fn read_complex_at(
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
fn read_int_or_bool_at(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<i64> {
    let (start, _) = checked_elem_range(elem_idx, dtype.byte_size(), bytes.len(), "cast")?;
    Ok(match dtype {
        DType::I64 => i64::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
            bytes[start + 4],
            bytes[start + 5],
            bytes[start + 6],
            bytes[start + 7],
        ]),
        DType::I32 => i64::from(i32::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
        ])),
        DType::U32 => i64::from(u32::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
        ])),
        DType::I16 => i64::from(i16::from_le_bytes([bytes[start], bytes[start + 1]])),
        DType::U16 => i64::from(u16::from_le_bytes([bytes[start], bytes[start + 1]])),
        DType::I8 => i64::from(bytes[start] as i8),
        DType::U8 => i64::from(bytes[start]),
        DType::Bool => i64::from(bytes[start] != 0),
        _ => {
            return Err(FireError::DTypeMismatch(format!(
                "Expected integer or Bool dtype, got {dtype}"
            )))
        }
    })
}

#[inline]
fn write_cast_from_f64(bytes: &mut [u8], dtype: DType, idx: usize, v: f64) -> FireResult<()> {
    match dtype {
        DType::F64 | DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2 => {
            write_f64_at(bytes, dtype, idx, v)
        }
        DType::I64 => {
            let (s, e) = checked_elem_range(idx, 8, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&(v as i64).to_le_bytes());
            Ok(())
        }
        DType::U64 => {
            let (s, e) = checked_elem_range(idx, 8, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&(v as u64).to_le_bytes());
            Ok(())
        }
        DType::I32 => {
            let (s, e) = checked_elem_range(idx, 4, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&(v as i32).to_le_bytes());
            Ok(())
        }
        DType::U32 => {
            let (s, e) = checked_elem_range(idx, 4, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&(v as u32).to_le_bytes());
            Ok(())
        }
        DType::I16 => {
            let (s, e) = checked_elem_range(idx, 2, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&(v as i16).to_le_bytes());
            Ok(())
        }
        DType::U16 => {
            let (s, e) = checked_elem_range(idx, 2, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&(v as u16).to_le_bytes());
            Ok(())
        }
        DType::I8 => {
            let (s, _) = checked_elem_range(idx, 1, bytes.len(), "cast")?;
            bytes[s] = (v as i8) as u8;
            Ok(())
        }
        DType::U8 => {
            let (s, _) = checked_elem_range(idx, 1, bytes.len(), "cast")?;
            bytes[s] = v as u8;
            Ok(())
        }
        DType::Bool => {
            let (s, _) = checked_elem_range(idx, 1, bytes.len(), "cast")?;
            bytes[s] = u8::from(v != 0.0);
            Ok(())
        }
        DType::Complex64 => {
            let (s, _) = checked_elem_range(idx, 8, bytes.len(), "cast")?;
            bytes[s..s + 4].copy_from_slice(&(v as f32).to_le_bytes());
            bytes[s + 4..s + 8].copy_from_slice(&0.0f32.to_le_bytes());
            Ok(())
        }
        DType::Complex128 => {
            let (s, _) = checked_elem_range(idx, 16, bytes.len(), "cast")?;
            bytes[s..s + 8].copy_from_slice(&v.to_le_bytes());
            bytes[s + 8..s + 16].copy_from_slice(&0.0f64.to_le_bytes());
            Ok(())
        }
    }
}

#[inline]
fn write_cast_from_i64(bytes: &mut [u8], dtype: DType, idx: usize, v: i64) -> FireResult<()> {
    match dtype {
        DType::F64 => write_f64_at(bytes, DType::F64, idx, v as f64),
        DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2 => {
            write_float_at(bytes, dtype, idx, v as f32)
        }
        DType::I64 => {
            let (s, e) = checked_elem_range(idx, 8, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        DType::U64 => {
            let (s, e) = checked_elem_range(idx, 8, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&(v as u64).to_le_bytes());
            Ok(())
        }
        DType::I32 => {
            let (s, e) = checked_elem_range(idx, 4, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&(v as i32).to_le_bytes());
            Ok(())
        }
        DType::U32 => {
            let (s, e) = checked_elem_range(idx, 4, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&(v as u32).to_le_bytes());
            Ok(())
        }
        DType::I16 => {
            let (s, e) = checked_elem_range(idx, 2, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&(v as i16).to_le_bytes());
            Ok(())
        }
        DType::U16 => {
            let (s, e) = checked_elem_range(idx, 2, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&(v as u16).to_le_bytes());
            Ok(())
        }
        DType::I8 => {
            let (s, _) = checked_elem_range(idx, 1, bytes.len(), "cast")?;
            bytes[s] = (v as i8) as u8;
            Ok(())
        }
        DType::U8 => {
            let (s, _) = checked_elem_range(idx, 1, bytes.len(), "cast")?;
            bytes[s] = v as u8;
            Ok(())
        }
        DType::Bool => {
            let (s, _) = checked_elem_range(idx, 1, bytes.len(), "cast")?;
            bytes[s] = u8::from(v != 0);
            Ok(())
        }
        DType::Complex64 => {
            let (s, _) = checked_elem_range(idx, 8, bytes.len(), "cast")?;
            bytes[s..s + 4].copy_from_slice(&(v as f32).to_le_bytes());
            bytes[s + 4..s + 8].copy_from_slice(&0.0f32.to_le_bytes());
            Ok(())
        }
        DType::Complex128 => {
            let (s, _) = checked_elem_range(idx, 16, bytes.len(), "cast")?;
            bytes[s..s + 8].copy_from_slice(&(v as f64).to_le_bytes());
            bytes[s + 8..s + 16].copy_from_slice(&0.0f64.to_le_bytes());
            Ok(())
        }
    }
}

#[inline]
fn write_cast_from_u64(bytes: &mut [u8], dtype: DType, idx: usize, v: u64) -> FireResult<()> {
    match dtype {
        DType::F64 => write_f64_at(bytes, DType::F64, idx, v as f64),
        DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2 => {
            write_float_at(bytes, dtype, idx, v as f32)
        }
        DType::U64 => {
            let (s, e) = checked_elem_range(idx, 8, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        DType::I64 => {
            let (s, e) = checked_elem_range(idx, 8, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&(v as i64).to_le_bytes());
            Ok(())
        }
        DType::U32 => {
            let (s, e) = checked_elem_range(idx, 4, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&(v as u32).to_le_bytes());
            Ok(())
        }
        DType::I32 => {
            let (s, e) = checked_elem_range(idx, 4, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&(v as i32).to_le_bytes());
            Ok(())
        }
        DType::U16 => {
            let (s, e) = checked_elem_range(idx, 2, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&(v as u16).to_le_bytes());
            Ok(())
        }
        DType::I16 => {
            let (s, e) = checked_elem_range(idx, 2, bytes.len(), "cast")?;
            bytes[s..e].copy_from_slice(&(v as i16).to_le_bytes());
            Ok(())
        }
        DType::U8 => {
            let (s, _) = checked_elem_range(idx, 1, bytes.len(), "cast")?;
            bytes[s] = v as u8;
            Ok(())
        }
        DType::I8 => {
            let (s, _) = checked_elem_range(idx, 1, bytes.len(), "cast")?;
            bytes[s] = (v as i8) as u8;
            Ok(())
        }
        DType::Bool => {
            let (s, _) = checked_elem_range(idx, 1, bytes.len(), "cast")?;
            bytes[s] = u8::from(v != 0);
            Ok(())
        }
        DType::Complex64 => {
            let (s, _) = checked_elem_range(idx, 8, bytes.len(), "cast")?;
            bytes[s..s + 4].copy_from_slice(&(v as f32).to_le_bytes());
            bytes[s + 4..s + 8].copy_from_slice(&0.0f32.to_le_bytes());
            Ok(())
        }
        DType::Complex128 => {
            let (s, _) = checked_elem_range(idx, 16, bytes.len(), "cast")?;
            bytes[s..s + 8].copy_from_slice(&(v as f64).to_le_bytes());
            bytes[s + 8..s + 16].copy_from_slice(&0.0f64.to_le_bytes());
            Ok(())
        }
    }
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

#[inline]
fn remainder_f32(a: f32, b: f32) -> f32 {
    let mut r = a % b;
    if r != 0.0 && ((r < 0.0) != (b < 0.0)) {
        r += b;
    }
    r
}

#[inline]
fn remainder_f64(a: f64, b: f64) -> f64 {
    let mut r = a % b;
    if r != 0.0 && ((r < 0.0) != (b < 0.0)) {
        r += b;
    }
    r
}

#[inline]
fn lerp_f32(start: f32, end: f32, weight: f32) -> f32 {
    if weight.abs() < 0.5 {
        start + weight * (end - start)
    } else {
        end - (end - start) * (1.0 - weight)
    }
}

#[inline]
fn lerp_f64(start: f64, end: f64, weight: f64) -> f64 {
    if weight.abs() < 0.5 {
        start + weight * (end - start)
    } else {
        end - (end - start) * (1.0 - weight)
    }
}

/// Computes elementwise `atan2(y, x)` with PyTorch broadcasting on CPU.
pub fn run_atan2(
    pool: &Arc<CpuSlabPool>,
    y: TensorView<'_>,
    x: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    if y.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "atan2 dtype mismatch: {} vs {}",
            y.dtype, x.dtype
        )));
    }
    ensure_float_dtype(y.dtype, "atan2")?;
    let y_buf = require_cpu_buf(&y)?;
    let x_buf = require_cpu_buf(&x)?;
    let out_shape = Shape::broadcast(y.shape, x.shape)?;
    let y_strides = y.strides.expand(y.shape, &out_shape)?;
    let x_strides = x.strides.expand(x.shape, &out_shape)?;

    let numel = out_shape.numel();
    let out_bytes = numel
        .checked_mul(y.dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("atan2 output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    if y.dtype == DType::F32 && is_aligned_4(y_buf) && is_aligned_4(x_buf) {
        let y_s = y_buf.as_f32_slice();
        let x_s = x_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        for (flat, o) in dst.iter_mut().enumerate() {
            let iy = y_strides.offset_for_flat(&out_shape, y.offset, flat);
            let ix = x_strides.offset_for_flat(&out_shape, x.offset, flat);
            let yv = *y_s.get(iy).ok_or_else(|| {
                FireError::OutOfBounds(format!("atan2 y index {iy} out of bounds"))
            })?;
            let xv = *x_s.get(ix).ok_or_else(|| {
                FireError::OutOfBounds(format!("atan2 x index {ix} out of bounds"))
            })?;
            *o = f64::from(yv).atan2(f64::from(xv)) as f32;
        }
        return Ok(out);
    }

    let y_bytes = y_buf.as_slice();
    let x_bytes = x_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    for flat in 0..numel {
        let iy = y_strides.offset_for_flat(&out_shape, y.offset, flat);
        let ix = x_strides.offset_for_flat(&out_shape, x.offset, flat);
        let yv = read_f64_at(y_bytes, y.dtype, iy)?;
        let xv = read_f64_at(x_bytes, x.dtype, ix)?;
        write_f64_at(dst_bytes, y.dtype, flat, yv.atan2(xv))?;
    }
    Ok(out)
}

/// Computes `atan2(y, x)` backward (`dy = g * x / (x^2 + y^2)`, `dx = -g * y / (x^2 + y^2)`),
/// reducing gradients back to `y.shape` and `x.shape` when inputs were broadcast.
pub fn run_atan2_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    y: TensorView<'_>,
    x: TensorView<'_>,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)> {
    if y.dtype != x.dtype || grad_out.dtype != y.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "atan2_backward dtype mismatch: grad_out={}, y={}, x={}",
            grad_out.dtype, y.dtype, x.dtype
        )));
    }
    ensure_float_dtype(y.dtype, "atan2_backward")?;
    let out_shape = Shape::broadcast(y.shape, x.shape)?;
    if grad_out.shape != &out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "atan2_backward grad_out shape {} does not match broadcast shape {out_shape}",
            grad_out.shape
        )));
    }

    let go_buf = require_cpu_buf(&grad_out)?;
    let y_buf = require_cpu_buf(&y)?;
    let x_buf = require_cpu_buf(&x)?;

    let y_numel = y.shape.numel();
    let x_numel = x.shape.numel();
    let elem_size = y.dtype.byte_size();
    let y_out_bytes = y_numel
        .checked_mul(elem_size)
        .ok_or_else(|| FireError::OutOfBounds("atan2_backward grad_y byte size overflow".into()))?;
    let x_out_bytes = x_numel
        .checked_mul(elem_size)
        .ok_or_else(|| FireError::OutOfBounds("atan2_backward grad_x byte size overflow".into()))?;
    let mut grad_y = pool.alloc_zeroed(y_out_bytes)?;
    let mut grad_x = pool.alloc_zeroed(x_out_bytes)?;

    let out_numel = out_shape.numel();
    if out_numel == 0 {
        return Ok((grad_y, grad_x));
    }

    let y_read_strides = y.strides.expand(y.shape, &out_shape)?;
    let x_read_strides = x.strides.expand(x.shape, &out_shape)?;
    let y_dst_strides = Strides::contiguous(y.shape).expand(y.shape, &out_shape)?;
    let x_dst_strides = Strides::contiguous(x.shape).expand(x.shape, &out_shape)?;

    let go_bytes = go_buf.as_slice();
    let y_bytes = y_buf.as_slice();
    let x_bytes = x_buf.as_slice();

    let mut acc_y = vec![0.0f64; y_numel];
    let mut acc_x = vec![0.0f64; x_numel];

    for flat in 0..out_numel {
        let ig = if grad_out.is_contiguous() {
            grad_out.offset + flat
        } else {
            grad_out
                .strides
                .offset_for_flat(grad_out.shape, grad_out.offset, flat)
        };
        let iy = y_read_strides.offset_for_flat(&out_shape, y.offset, flat);
        let ix = x_read_strides.offset_for_flat(&out_shape, x.offset, flat);
        let gv = read_f64_at(go_bytes, grad_out.dtype, ig)?;
        let yv = read_f64_at(y_bytes, y.dtype, iy)?;
        let xv = read_f64_at(x_bytes, x.dtype, ix)?;
        let denom = xv * xv + yv * yv;
        let dy = gv * (xv / denom);
        let dx = gv * (-yv / denom);

        let dy_idx = y_dst_strides.offset_for_flat(&out_shape, 0, flat);
        let dx_idx = x_dst_strides.offset_for_flat(&out_shape, 0, flat);
        acc_y[dy_idx] += dy;
        acc_x[dx_idx] += dx;
    }

    let gy_bytes = grad_y.as_mut_slice();
    for (idx, &v) in acc_y.iter().enumerate() {
        write_f64_at(gy_bytes, y.dtype, idx, v)?;
    }
    let gx_bytes = grad_x.as_mut_slice();
    for (idx, &v) in acc_x.iter().enumerate() {
        write_f64_at(gx_bytes, x.dtype, idx, v)?;
    }
    Ok((grad_y, grad_x))
}

/// Computes elementwise truncated remainder `fmod(a, b)` matching PyTorch `torch.fmod` with broadcasting.
pub fn run_fmod(
    pool: &Arc<CpuSlabPool>,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "fmod dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    if a.dtype == DType::Bool || a.dtype.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "fmod does not support {} dtype",
            a.dtype
        )));
    }
    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;
    let out_shape = Shape::broadcast(a.shape, b.shape)?;
    let a_strides = a.strides.expand(a.shape, &out_shape)?;
    let b_strides = b.strides.expand(b.shape, &out_shape)?;

    let numel = out_shape.numel();
    let out_bytes = numel
        .checked_mul(a.dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("fmod output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    if a.dtype == DType::F32 && is_aligned_4(a_buf) && is_aligned_4(b_buf) {
        let a_s = a_buf.as_f32_slice();
        let b_s = b_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        for (flat, o) in dst.iter_mut().enumerate() {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = *a_s.get(ia).ok_or_else(|| {
                FireError::OutOfBounds(format!("fmod a index {ia} out of bounds"))
            })?;
            let bv = *b_s.get(ib).ok_or_else(|| {
                FireError::OutOfBounds(format!("fmod b index {ib} out of bounds"))
            })?;
            *o = av % bv;
        }
        return Ok(out);
    }

    let a_bytes = a_buf.as_slice();
    let b_bytes = b_buf.as_slice();
    let dst_bytes = out.as_mut_slice();

    if a.dtype == DType::F64 {
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = read_f64_at(a_bytes, DType::F64, ia)?;
            let bv = read_f64_at(b_bytes, DType::F64, ib)?;
            write_f64_at(dst_bytes, DType::F64, flat, av % bv)?;
        }
    } else if a.dtype.is_floating_point() {
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = read_float_at(a_bytes, a.dtype, ia)?;
            let bv = read_float_at(b_bytes, b.dtype, ib)?;
            write_float_at(dst_bytes, a.dtype, flat, av % bv)?;
        }
    } else if a.dtype == DType::U64 {
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = read_u64_at(a_bytes, ia, "fmod")?;
            let bv = read_u64_at(b_bytes, ib, "fmod")?;
            if bv == 0 {
                return Err(FireError::InvalidArgument(
                    "fmod: integer division or modulo by zero".into(),
                ));
            }
            write_cast_from_u64(dst_bytes, DType::U64, flat, av % bv)?;
        }
    } else {
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = read_int_or_bool_at(a_bytes, a.dtype, ia)?;
            let bv = read_int_or_bool_at(b_bytes, b.dtype, ib)?;
            if bv == 0 {
                return Err(FireError::InvalidArgument(
                    "fmod: integer division or modulo by zero".into(),
                ));
            }
            let r = if av == i64::MIN && bv == -1 {
                0
            } else {
                av % bv
            };
            write_cast_from_i64(dst_bytes, a.dtype, flat, r)?;
        }
    }
    Ok(out)
}

/// Computes elementwise floored remainder `remainder(a, b)` matching PyTorch `torch.remainder` with broadcasting.
pub fn run_remainder(
    pool: &Arc<CpuSlabPool>,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "remainder dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    if a.dtype == DType::Bool || a.dtype.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "remainder does not support {} dtype",
            a.dtype
        )));
    }
    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;
    let out_shape = Shape::broadcast(a.shape, b.shape)?;
    let a_strides = a.strides.expand(a.shape, &out_shape)?;
    let b_strides = b.strides.expand(b.shape, &out_shape)?;

    let numel = out_shape.numel();
    let out_bytes = numel
        .checked_mul(a.dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("remainder output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    if a.dtype == DType::F32 && is_aligned_4(a_buf) && is_aligned_4(b_buf) {
        let a_s = a_buf.as_f32_slice();
        let b_s = b_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        for (flat, o) in dst.iter_mut().enumerate() {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = *a_s.get(ia).ok_or_else(|| {
                FireError::OutOfBounds(format!("remainder a index {ia} out of bounds"))
            })?;
            let bv = *b_s.get(ib).ok_or_else(|| {
                FireError::OutOfBounds(format!("remainder b index {ib} out of bounds"))
            })?;
            *o = remainder_f32(av, bv);
        }
        return Ok(out);
    }

    let a_bytes = a_buf.as_slice();
    let b_bytes = b_buf.as_slice();
    let dst_bytes = out.as_mut_slice();

    if a.dtype == DType::F64 {
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = read_f64_at(a_bytes, DType::F64, ia)?;
            let bv = read_f64_at(b_bytes, DType::F64, ib)?;
            write_f64_at(dst_bytes, DType::F64, flat, remainder_f64(av, bv))?;
        }
    } else if a.dtype.is_floating_point() {
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = read_float_at(a_bytes, a.dtype, ia)?;
            let bv = read_float_at(b_bytes, b.dtype, ib)?;
            write_float_at(dst_bytes, a.dtype, flat, remainder_f32(av, bv))?;
        }
    } else if a.dtype == DType::U64 {
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = read_u64_at(a_bytes, ia, "remainder")?;
            let bv = read_u64_at(b_bytes, ib, "remainder")?;
            if bv == 0 {
                return Err(FireError::InvalidArgument(
                    "remainder: integer division or modulo by zero".into(),
                ));
            }
            write_cast_from_u64(dst_bytes, DType::U64, flat, av % bv)?;
        }
    } else {
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = read_int_or_bool_at(a_bytes, a.dtype, ia)?;
            let bv = read_int_or_bool_at(b_bytes, b.dtype, ib)?;
            if bv == 0 {
                return Err(FireError::InvalidArgument(
                    "remainder: integer division or modulo by zero".into(),
                ));
            }
            let mut r = if av == i64::MIN && bv == -1 {
                0
            } else {
                av % bv
            };
            if r != 0 && ((r < 0) != (bv < 0)) {
                r = r.wrapping_add(bv);
            }
            write_cast_from_i64(dst_bytes, a.dtype, flat, r)?;
        }
    }
    Ok(out)
}

/// Computes elementwise linear interpolation `lerp(start, end, weight)` for a scalar `weight`
/// with PyTorch broadcasting and endpoint-exact branch selection.
pub fn run_lerp_scalar(
    pool: &Arc<CpuSlabPool>,
    start: TensorView<'_>,
    end: TensorView<'_>,
    weight: f64,
) -> FireResult<PooledCpuBuffer> {
    if start.dtype != end.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "lerp dtype mismatch: {} vs {}",
            start.dtype, end.dtype
        )));
    }
    ensure_float_dtype(start.dtype, "lerp")?;
    let s_buf = require_cpu_buf(&start)?;
    let e_buf = require_cpu_buf(&end)?;
    let out_shape = Shape::broadcast(start.shape, end.shape)?;
    let s_strides = start.strides.expand(start.shape, &out_shape)?;
    let e_strides = end.strides.expand(end.shape, &out_shape)?;

    let numel = out_shape.numel();
    let out_bytes = numel
        .checked_mul(start.dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("lerp output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    if start.dtype == DType::F32 && is_aligned_4(s_buf) && is_aligned_4(e_buf) {
        let w = weight as f32;
        let s_s = s_buf.as_f32_slice();
        let e_s = e_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        for (flat, o) in dst.iter_mut().enumerate() {
            let is = s_strides.offset_for_flat(&out_shape, start.offset, flat);
            let ie = e_strides.offset_for_flat(&out_shape, end.offset, flat);
            let sv = *s_s.get(is).ok_or_else(|| {
                FireError::OutOfBounds(format!("lerp start index {is} out of bounds"))
            })?;
            let ev = *e_s.get(ie).ok_or_else(|| {
                FireError::OutOfBounds(format!("lerp end index {ie} out of bounds"))
            })?;
            *o = lerp_f32(sv, ev, w);
        }
        return Ok(out);
    }

    let s_bytes = s_buf.as_slice();
    let e_bytes = e_buf.as_slice();
    let dst_bytes = out.as_mut_slice();

    if start.dtype == DType::F64 {
        for flat in 0..numel {
            let is = s_strides.offset_for_flat(&out_shape, start.offset, flat);
            let ie = e_strides.offset_for_flat(&out_shape, end.offset, flat);
            let sv = read_f64_at(s_bytes, DType::F64, is)?;
            let ev = read_f64_at(e_bytes, DType::F64, ie)?;
            write_f64_at(dst_bytes, DType::F64, flat, lerp_f64(sv, ev, weight))?;
        }
    } else {
        let w = weight as f32;
        for flat in 0..numel {
            let is = s_strides.offset_for_flat(&out_shape, start.offset, flat);
            let ie = e_strides.offset_for_flat(&out_shape, end.offset, flat);
            let sv = read_float_at(s_bytes, start.dtype, is)?;
            let ev = read_float_at(e_bytes, end.dtype, ie)?;
            write_float_at(dst_bytes, start.dtype, flat, lerp_f32(sv, ev, w))?;
        }
    }
    Ok(out)
}

/// Computes elementwise linear interpolation `lerp(start, end, weight)` with 3-way broadcasting.
pub fn run_lerp_tensor(
    pool: &Arc<CpuSlabPool>,
    start: TensorView<'_>,
    end: TensorView<'_>,
    weight: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    if start.dtype != end.dtype || start.dtype != weight.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "lerp dtype mismatch: start={}, end={}, weight={}",
            start.dtype, end.dtype, weight.dtype
        )));
    }
    ensure_float_dtype(start.dtype, "lerp")?;
    let s_buf = require_cpu_buf(&start)?;
    let e_buf = require_cpu_buf(&end)?;
    let w_buf = require_cpu_buf(&weight)?;
    let se_shape = Shape::broadcast(start.shape, end.shape)?;
    let out_shape = Shape::broadcast(&se_shape, weight.shape)?;
    let s_strides = start.strides.expand(start.shape, &out_shape)?;
    let e_strides = end.strides.expand(end.shape, &out_shape)?;
    let w_strides = weight.strides.expand(weight.shape, &out_shape)?;

    let numel = out_shape.numel();
    let out_bytes = numel
        .checked_mul(start.dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("lerp output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    if start.dtype == DType::F32
        && is_aligned_4(s_buf)
        && is_aligned_4(e_buf)
        && is_aligned_4(w_buf)
    {
        let s_s = s_buf.as_f32_slice();
        let e_s = e_buf.as_f32_slice();
        let w_s = w_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        for (flat, o) in dst.iter_mut().enumerate() {
            let is = s_strides.offset_for_flat(&out_shape, start.offset, flat);
            let ie = e_strides.offset_for_flat(&out_shape, end.offset, flat);
            let iw = w_strides.offset_for_flat(&out_shape, weight.offset, flat);
            let sv = *s_s.get(is).ok_or_else(|| {
                FireError::OutOfBounds(format!("lerp start index {is} out of bounds"))
            })?;
            let ev = *e_s.get(ie).ok_or_else(|| {
                FireError::OutOfBounds(format!("lerp end index {ie} out of bounds"))
            })?;
            let wv = *w_s.get(iw).ok_or_else(|| {
                FireError::OutOfBounds(format!("lerp weight index {iw} out of bounds"))
            })?;
            *o = lerp_f32(sv, ev, wv);
        }
        return Ok(out);
    }

    let s_bytes = s_buf.as_slice();
    let e_bytes = e_buf.as_slice();
    let w_bytes = w_buf.as_slice();
    let dst_bytes = out.as_mut_slice();

    if start.dtype == DType::F64 {
        for flat in 0..numel {
            let is = s_strides.offset_for_flat(&out_shape, start.offset, flat);
            let ie = e_strides.offset_for_flat(&out_shape, end.offset, flat);
            let iw = w_strides.offset_for_flat(&out_shape, weight.offset, flat);
            let sv = read_f64_at(s_bytes, DType::F64, is)?;
            let ev = read_f64_at(e_bytes, DType::F64, ie)?;
            let wv = read_f64_at(w_bytes, DType::F64, iw)?;
            write_f64_at(dst_bytes, DType::F64, flat, lerp_f64(sv, ev, wv))?;
        }
    } else {
        for flat in 0..numel {
            let is = s_strides.offset_for_flat(&out_shape, start.offset, flat);
            let ie = e_strides.offset_for_flat(&out_shape, end.offset, flat);
            let iw = w_strides.offset_for_flat(&out_shape, weight.offset, flat);
            let sv = read_float_at(s_bytes, start.dtype, is)?;
            let ev = read_float_at(e_bytes, end.dtype, ie)?;
            let wv = read_float_at(w_bytes, weight.dtype, iw)?;
            write_float_at(dst_bytes, start.dtype, flat, lerp_f32(sv, ev, wv))?;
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
