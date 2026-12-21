//! Scalar elementwise math primitives and safe dtype/byte codec helpers.

use fire_types::{DType, FireError, FireResult};

use crate::cpu::{write_f64_at, write_float_at};
use crate::{BinaryOp, UnaryOp};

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

/// Applies PyTorch-compatible scalar `clamp` in `f32` (NaN propagates; `min > max` yields `max`).
#[inline]
pub(super) fn apply_clamp_f32(x: f32, min: Option<f32>, max: Option<f32>) -> f32 {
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
pub(super) fn apply_clamp_f64(x: f64, min: Option<f64>, max: Option<f64>) -> f64 {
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

#[inline]
pub(super) fn checked_elem_range(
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
pub(super) fn read_i16_at(bytes: &[u8], elem_idx: usize, op: &str) -> FireResult<i16> {
    let (s, _) = checked_elem_range(elem_idx, 2, bytes.len(), op)?;
    Ok(i16::from_le_bytes([bytes[s], bytes[s + 1]]))
}

#[inline]
pub(super) fn write_i16_at(
    bytes: &mut [u8],
    elem_idx: usize,
    val: i16,
    op: &str,
) -> FireResult<()> {
    let (s, e) = checked_elem_range(elem_idx, 2, bytes.len(), op)?;
    bytes[s..e].copy_from_slice(&val.to_le_bytes());
    Ok(())
}

#[inline]
pub(super) fn read_u64_at(bytes: &[u8], elem_idx: usize, op: &str) -> FireResult<u64> {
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
pub(super) fn read_complex_at(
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
pub(super) fn read_int_or_bool_at(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<i64> {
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
pub(super) fn write_cast_from_f64(
    bytes: &mut [u8],
    dtype: DType,
    idx: usize,
    v: f64,
) -> FireResult<()> {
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
pub(super) fn write_cast_from_i64(
    bytes: &mut [u8],
    dtype: DType,
    idx: usize,
    v: i64,
) -> FireResult<()> {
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
pub(super) fn write_cast_from_u64(
    bytes: &mut [u8],
    dtype: DType,
    idx: usize,
    v: u64,
) -> FireResult<()> {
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

#[inline]
pub(super) fn remainder_f32(a: f32, b: f32) -> f32 {
    let mut r = a % b;
    if r != 0.0 && ((r < 0.0) != (b < 0.0)) {
        r += b;
    }
    r
}

#[inline]
pub(super) fn remainder_f64(a: f64, b: f64) -> f64 {
    let mut r = a % b;
    if r != 0.0 && ((r < 0.0) != (b < 0.0)) {
        r += b;
    }
    r
}

#[inline]
pub(super) fn lerp_f32(start: f32, end: f32, weight: f32) -> f32 {
    if weight.abs() < 0.5 {
        start + weight * (end - start)
    } else {
        end - (end - start) * (1.0 - weight)
    }
}

#[inline]
pub(super) fn lerp_f64(start: f64, end: f64, weight: f64) -> f64 {
    if weight.abs() < 0.5 {
        start + weight * (end - start)
    } else {
        end - (end - start) * (1.0 - weight)
    }
}
