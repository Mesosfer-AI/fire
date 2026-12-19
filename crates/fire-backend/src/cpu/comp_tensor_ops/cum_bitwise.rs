use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::{
    ensure_float_dtype, materialize_contiguous, read_f64_at, require_cpu_buf, write_f64_at,
};
use crate::dispatch_comp_tensor::{CompFloatBinaryOp, CompIntBinaryOp};
use crate::TensorView;

use super::{
    checked_out_bytes, ensure_comp_int_dtype, ensure_int_dtype, ensure_int_or_bool_dtype,
    ensure_real_scalar_dtype, read_i128_any, read_u16_at, read_u32_at, read_u64_at, read_u8_at,
    slice_base_offset, validate_dim_or_scalar, view_elem_offset, write_i128_any, write_u16_at,
    write_u32_at, write_u64_at, write_u8_at,
};

// Cumulative Extrema: `cummax`, `cummin`, and `cumextremum_backward`

/// Computes cumulative maximum (`is_max=true`) or minimum (`is_max=false`) along `dim`,
/// returning `(values [input.dtype], indices [DType::I64])` with PyTorch 2.14.1 tie & NaN parity.
pub fn run_cummax_or_cummin(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    dim: usize,
    is_max: bool,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)> {
    let op = if is_max { "cummax" } else { "cummin" };
    ensure_real_scalar_dtype(input.dtype, op)?;
    validate_dim_or_scalar(input.shape, dim, op)?;

    let numel = input.shape.checked_numel()?;
    let mut vals_buf = pool.alloc_zeroed(checked_out_bytes(numel, input.dtype, op)?)?;
    let mut idx_buf = pool.alloc_zeroed(checked_out_bytes(numel, DType::I64, op)?)?;
    if numel == 0 {
        return Ok((vals_buf, idx_buf));
    }
    if input.shape.rank() == 0 {
        let mat = materialize_contiguous(pool, input)?;
        vals_buf.as_mut_slice().copy_from_slice(mat.as_slice());
        write_i128_any(idx_buf.as_mut_slice(), DType::I64, 0, 0, op)?;
        return Ok((vals_buf, idx_buf));
    }

    let src_buf = require_cpu_buf(&input)?;
    let src_bytes = src_buf.as_slice();
    let v_dst = vals_buf.as_mut_slice();
    let i_dst = idx_buf.as_mut_slice();

    let dims = input.shape.dims();
    let outer: usize = dims[..dim].iter().copied().product();
    let axis_len = dims[dim];
    let inner: usize = dims[dim + 1..].iter().copied().product();
    let dim_stride = input.strides.as_slice()[dim];

    if input.dtype.is_floating_point() {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(input.shape, input.strides, input.offset, dim, o, i);
                let mut best = read_f64_at(src_bytes, input.dtype, base)?;
                let mut best_idx: i128 = 0;
                let out0 = (o * axis_len) * inner + i;
                write_f64_at(v_dst, input.dtype, out0, best)?;
                write_i128_any(i_dst, DType::I64, out0, 0, op)?;

                for k in 1..axis_len {
                    let v = read_f64_at(src_bytes, input.dtype, base + k * dim_stride)?;
                    if !best.is_nan()
                        && (v.is_nan() || (is_max && v >= best) || (!is_max && v <= best))
                    {
                        best = v;
                        best_idx = k as i128;
                    }
                    let out_pos = (o * axis_len + k) * inner + i;
                    write_f64_at(v_dst, input.dtype, out_pos, best)?;
                    write_i128_any(i_dst, DType::I64, out_pos, best_idx, op)?;
                }
            }
        }
    } else {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(input.shape, input.strides, input.offset, dim, o, i);
                let mut best = read_i128_any(src_bytes, input.dtype, base, op)?;
                let mut best_idx: i128 = 0;
                let out0 = (o * axis_len) * inner + i;
                write_i128_any(v_dst, input.dtype, out0, best, op)?;
                write_i128_any(i_dst, DType::I64, out0, 0, op)?;

                for k in 1..axis_len {
                    let v = read_i128_any(src_bytes, input.dtype, base + k * dim_stride, op)?;
                    if (is_max && v >= best) || (!is_max && v <= best) {
                        best = v;
                        best_idx = k as i128;
                    }
                    let out_pos = (o * axis_len + k) * inner + i;
                    write_i128_any(v_dst, input.dtype, out_pos, best, op)?;
                    write_i128_any(i_dst, DType::I64, out_pos, best_idx, op)?;
                }
            }
        }
    }
    Ok((vals_buf, idx_buf))
}

pub(crate) fn validate_cumextremum_backward(
    grad_values: &TensorView<'_>,
    indices: &TensorView<'_>,
    dim: usize,
) -> FireResult<()> {
    ensure_float_dtype(grad_values.dtype, "cumextremum_backward")?;
    if !matches!(indices.dtype, DType::I64 | DType::I32) {
        return Err(FireError::DTypeMismatch(format!(
            "cumextremum_backward: indices must be I64 or I32, got {}",
            indices.dtype
        )));
    }
    if grad_values.shape != indices.shape {
        return Err(FireError::ShapeMismatch(format!(
            "cumextremum_backward: grad_values shape {} does not match indices shape {}",
            grad_values.shape, indices.shape
        )));
    }
    validate_dim_or_scalar(grad_values.shape, dim, "cumextremum_backward")
}

/// Backward pass of `cummax`/`cummin`: scatters `grad_values` by `indices` along `dim` (summing duplicates).
pub fn run_cumextremum_backward(
    pool: &Arc<CpuSlabPool>,
    grad_values: TensorView<'_>,
    indices: TensorView<'_>,
    dim: usize,
) -> FireResult<PooledCpuBuffer> {
    validate_cumextremum_backward(&grad_values, &indices, dim)?;
    let numel = grad_values.shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(
        numel,
        grad_values.dtype,
        "cumextremum_backward",
    )?)?;
    if numel == 0 {
        return Ok(out);
    }

    let g_buf = require_cpu_buf(&grad_values)?;
    let idx_buf = require_cpu_buf(&indices)?;
    let g_bytes = g_buf.as_slice();
    let idx_bytes = idx_buf.as_slice();

    if grad_values.shape.rank() == 0 {
        let raw_idx = read_i128_any(
            idx_bytes,
            indices.dtype,
            indices.offset,
            "cumextremum_backward",
        )?;
        if raw_idx != 0 {
            return Err(FireError::OutOfBounds(format!(
                "cumextremum_backward: index {raw_idx} out of bounds for 0-D scalar"
            )));
        }
        let g = read_f64_at(g_bytes, grad_values.dtype, grad_values.offset)?;
        write_f64_at(out.as_mut_slice(), grad_values.dtype, 0, g)?;
        return Ok(out);
    }

    let dims = grad_values.shape.dims();
    let outer: usize = dims[..dim].iter().copied().product();
    let axis_len = dims[dim];
    let inner: usize = dims[dim + 1..].iter().copied().product();
    let g_dim_stride = grad_values.strides.as_slice()[dim];
    let i_dim_stride = indices.strides.as_slice()[dim];

    let mut acc = vec![0.0f64; numel];
    for o in 0..outer {
        for i in 0..inner {
            let g_base = slice_base_offset(
                grad_values.shape,
                grad_values.strides,
                grad_values.offset,
                dim,
                o,
                i,
            );
            let i_base =
                slice_base_offset(indices.shape, indices.strides, indices.offset, dim, o, i);
            for k in 0..axis_len {
                let raw_idx = read_i128_any(
                    idx_bytes,
                    indices.dtype,
                    i_base + k * i_dim_stride,
                    "cumextremum_backward",
                )?;
                if raw_idx < 0 || (raw_idx as usize) >= axis_len {
                    return Err(FireError::OutOfBounds(format!(
                        "cumextremum_backward: index {raw_idx} out of bounds for dim {dim} of size {axis_len}"
                    )));
                }
                let g = read_f64_at(g_bytes, grad_values.dtype, g_base + k * g_dim_stride)?;
                let dst_pos = (o * axis_len + (raw_idx as usize)) * inner + i;
                acc[dst_pos] += g;
            }
        }
    }

    let dst = out.as_mut_slice();
    for (pos, &v) in acc.iter().enumerate() {
        write_f64_at(dst, grad_values.dtype, pos, v)?;
    }
    Ok(out)
}

// Numerically Stable Cumulative LogSumExp: `logcumsumexp` & Backward

/// Computes `logcumsumexp(input, dim)` via a stable online running `(m, s_minus_1)` scan on CPU.
pub fn run_logcumsumexp(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    dim: usize,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(input.dtype, "logcumsumexp")?;
    validate_dim_or_scalar(input.shape, dim, "logcumsumexp")?;

    let numel = input.shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(numel, input.dtype, "logcumsumexp")?)?;
    if numel == 0 {
        return Ok(out);
    }
    if input.shape.rank() == 0 {
        let mat = materialize_contiguous(pool, input)?;
        out.as_mut_slice().copy_from_slice(mat.as_slice());
        return Ok(out);
    }

    let src_buf = require_cpu_buf(&input)?;
    let src_bytes = src_buf.as_slice();
    let dst = out.as_mut_slice();

    let dims = input.shape.dims();
    let outer: usize = dims[..dim].iter().copied().product();
    let axis_len = dims[dim];
    let inner: usize = dims[dim + 1..].iter().copied().product();
    let dim_stride = input.strides.as_slice()[dim];

    for o in 0..outer {
        for i in 0..inner {
            let base = slice_base_offset(input.shape, input.strides, input.offset, dim, o, i);
            let x0 = read_f64_at(src_bytes, input.dtype, base)?;
            let mut m = x0;
            let mut s_m1 = 0.0f64;
            write_f64_at(dst, input.dtype, (o * axis_len) * inner + i, x0)?;

            for k in 1..axis_len {
                let v = read_f64_at(src_bytes, input.dtype, base + k * dim_stride)?;
                let y = if m.is_nan() || v.is_nan() {
                    m = f64::NAN;
                    f64::NAN
                } else if m == f64::INFINITY || v == f64::INFINITY {
                    m = f64::INFINITY;
                    f64::INFINITY
                } else if v == f64::NEG_INFINITY {
                    if m == f64::NEG_INFINITY {
                        f64::NEG_INFINITY
                    } else {
                        m + s_m1.ln_1p()
                    }
                } else if m == f64::NEG_INFINITY {
                    m = v;
                    s_m1 = 0.0;
                    v
                } else if v > m {
                    s_m1 = (1.0 + s_m1) * (m - v).exp();
                    m = v;
                    m + s_m1.ln_1p()
                } else {
                    s_m1 += (v - m).exp();
                    m + s_m1.ln_1p()
                };
                write_f64_at(dst, input.dtype, (o * axis_len + k) * inner + i, y)?;
            }
        }
    }
    Ok(out)
}

pub(crate) fn validate_logcumsumexp_backward(
    grad_out: &TensorView<'_>,
    input: &TensorView<'_>,
    out: &TensorView<'_>,
    dim: usize,
) -> FireResult<()> {
    ensure_float_dtype(input.dtype, "logcumsumexp_backward")?;
    if grad_out.dtype != input.dtype || out.dtype != input.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "logcumsumexp_backward: dtype mismatch (grad_out={}, input={}, out={})",
            grad_out.dtype, input.dtype, out.dtype
        )));
    }
    if grad_out.shape != input.shape || out.shape != input.shape {
        return Err(FireError::ShapeMismatch(format!(
            "logcumsumexp_backward: shapes must match (grad_out={}, input={}, out={})",
            grad_out.shape, input.shape, out.shape
        )));
    }
    validate_dim_or_scalar(input.shape, dim, "logcumsumexp_backward")
}

/// Computes `logcumsumexp` backward `exp(x_i) * sum_{j >= i} grad_j * exp(-out_j)`
/// using a log-safe shifted reverse-cumsum `(m, s)` accumulator that never overflows or underflows.
pub fn run_logcumsumexp_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    input: TensorView<'_>,
    out: TensorView<'_>,
    dim: usize,
) -> FireResult<PooledCpuBuffer> {
    validate_logcumsumexp_backward(&grad_out, &input, &out, dim)?;
    let numel = input.shape.checked_numel()?;
    let mut grad_in = pool.alloc_zeroed(checked_out_bytes(
        numel,
        input.dtype,
        "logcumsumexp_backward",
    )?)?;
    if numel == 0 {
        return Ok(grad_in);
    }

    let g_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&input)?;
    let o_buf = require_cpu_buf(&out)?;
    let g_bytes = g_buf.as_slice();
    let x_bytes = x_buf.as_slice();
    let o_bytes = o_buf.as_slice();
    let dst = grad_in.as_mut_slice();

    if input.shape.rank() == 0 {
        let g = read_f64_at(g_bytes, input.dtype, grad_out.offset)?;
        let x = read_f64_at(x_bytes, input.dtype, input.offset)?;
        let y = read_f64_at(o_bytes, input.dtype, out.offset)?;
        let val = if (g == 0.0 && !x.is_nan() && !y.is_nan())
            || (x == f64::NEG_INFINITY && y > f64::NEG_INFINITY)
        {
            0.0
        } else {
            g * (x - y).exp()
        };
        write_f64_at(dst, input.dtype, 0, val)?;
        return Ok(grad_in);
    }

    let dims = input.shape.dims();
    let outer: usize = dims[..dim].iter().copied().product();
    let axis_len = dims[dim];
    let inner: usize = dims[dim + 1..].iter().copied().product();
    let g_stride = grad_out.strides.as_slice()[dim];
    let x_stride = input.strides.as_slice()[dim];
    let o_stride = out.strides.as_slice()[dim];

    for o in 0..outer {
        for i in 0..inner {
            let g_base =
                slice_base_offset(grad_out.shape, grad_out.strides, grad_out.offset, dim, o, i);
            let x_base = slice_base_offset(input.shape, input.strides, input.offset, dim, o, i);
            let o_base = slice_base_offset(out.shape, out.strides, out.offset, dim, o, i);

            // Maintains `sum_{j >= k} g_j * exp(-y_j) == acc_s * exp(acc_m)`.
            let mut acc_m = f64::NEG_INFINITY;
            let mut acc_s = 0.0f64;
            let mut saw_pos_inf_nz = false;
            let mut saw_neg_inf_nz = false;

            for k in (0..axis_len).rev() {
                let g = read_f64_at(g_bytes, input.dtype, g_base + k * g_stride)?;
                let x = read_f64_at(x_bytes, input.dtype, x_base + k * x_stride)?;
                let y = read_f64_at(o_bytes, input.dtype, o_base + k * o_stride)?;

                if g.is_nan() || y.is_nan() {
                    acc_m = f64::NAN;
                    acc_s = f64::NAN;
                } else if !acc_m.is_nan() {
                    let e = -y;
                    if e == f64::NEG_INFINITY {
                        // y == +inf -> exp(-y) == 0 for finite x, but exp(+inf - +inf) == NaN for x == +inf.
                        if g.is_infinite() {
                            acc_m = f64::NAN;
                            acc_s = f64::NAN;
                        }
                        if g != 0.0 {
                            saw_pos_inf_nz = true;
                        }
                    } else if g != 0.0 {
                        if e == f64::INFINITY {
                            saw_neg_inf_nz = true;
                        }
                        if acc_s == 0.0 || acc_m == f64::NEG_INFINITY {
                            acc_m = e;
                            acc_s = g;
                        } else if e == f64::INFINITY {
                            if acc_m == f64::INFINITY {
                                acc_s += g;
                            } else {
                                acc_m = f64::INFINITY;
                                acc_s = g;
                            }
                        } else if acc_m == f64::INFINITY {
                            // Finite e is negligible next to +inf shift.
                        } else if e > acc_m {
                            acc_s = acc_s * (acc_m - e).exp() + g;
                            acc_m = e;
                        } else {
                            acc_s += g * (e - acc_m).exp();
                        }
                    }
                }

                let gi = if acc_m.is_nan()
                    || acc_s.is_nan()
                    || x.is_nan()
                    || (x == f64::INFINITY && saw_pos_inf_nz)
                    || (x == f64::NEG_INFINITY && saw_neg_inf_nz)
                {
                    f64::NAN
                } else if acc_s == 0.0 || (x == f64::NEG_INFINITY && acc_m < f64::INFINITY) {
                    0.0
                } else {
                    acc_s * (x + acc_m).exp()
                };
                write_f64_at(dst, input.dtype, (o * axis_len + k) * inner + i, gi)?;
            }
        }
    }
    Ok(grad_in)
}

// Complementary Float Binary Ops, `frexp`, and `ldexp`

/// Exact IEEE-754 `nextafter` on raw `u64` (`f64`) bits.
#[inline]
pub(crate) fn nextafter_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == b {
        return b;
    }
    let ab = a.to_bits();
    if a == 0.0 {
        return if b > 0.0 {
            f64::from_bits(1)
        } else {
            f64::from_bits(0x8000_0000_0000_0001)
        };
    }
    let away_from_zero = (a > 0.0 && b > a) || (a < 0.0 && b < a);
    if away_from_zero {
        f64::from_bits(ab + 1)
    } else {
        f64::from_bits(ab - 1)
    }
}

/// Exact IEEE-754 `nextafter` on raw `u32` (`f32`) bits.
#[inline]
pub(crate) fn nextafter_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::NAN;
    }
    if a == b {
        return b;
    }
    let ab = a.to_bits();
    if a == 0.0 {
        return if b > 0.0 {
            f32::from_bits(1)
        } else {
            f32::from_bits(0x8000_0001)
        };
    }
    let away_from_zero = (a > 0.0 && b > a) || (a < 0.0 && b < a);
    if away_from_zero {
        f32::from_bits(ab + 1)
    } else {
        f32::from_bits(ab - 1)
    }
}

/// Exact IEEE-754 `nextafter` on raw 16-bit float encodings (`F16` with `exp_inf=0x7C00`,
/// `BF16` with `exp_inf=0x7F80`).
#[inline]
fn nextafter_u16_bits(a_bits: u16, b_bits: u16, exp_inf: u16, qnan: u16) -> u16 {
    let a_abs = a_bits & 0x7FFF;
    let b_abs = b_bits & 0x7FFF;
    if a_abs > exp_inf || b_abs > exp_inf {
        return qnan;
    }
    if a_bits == b_bits || (a_abs == 0 && b_abs == 0) {
        return b_bits;
    }
    if a_abs == 0 {
        return if (b_bits & 0x8000) != 0 {
            0x8001
        } else {
            0x0001
        };
    }
    let a_neg = (a_bits & 0x8000) != 0;
    let b_neg = (b_bits & 0x8000) != 0;
    let a_gt_b = if a_neg != b_neg {
        !a_neg
    } else if a_neg {
        a_abs < b_abs
    } else {
        a_abs > b_abs
    };
    let away_from_zero = (!a_neg && !a_gt_b) || (a_neg && a_gt_b);
    if away_from_zero {
        a_bits + 1
    } else {
        a_bits - 1
    }
}

/// Exact 8-bit `nextafter` over OCP/IEEE FP8 encodings (`F8E4M3Fn`: `max_abs_non_nan=0x7E`,
/// `F8E5M2`: `max_abs_non_nan=0x7C`), handling `±0.0`, subnormals, saturation/Inf, and NaN.
#[inline]
fn nextafter_u8_bits(a_bits: u8, b_bits: u8, max_abs_non_nan: u8, qnan: u8) -> u8 {
    let a_abs = a_bits & 0x7F;
    let b_abs = b_bits & 0x7F;
    if a_abs > max_abs_non_nan || b_abs > max_abs_non_nan {
        return qnan;
    }
    if a_bits == b_bits || (a_abs == 0 && b_abs == 0) {
        return b_bits;
    }
    if a_abs == 0 {
        return if (b_bits & 0x80) != 0 { 0x81 } else { 0x01 };
    }
    let a_neg = (a_bits & 0x80) != 0;
    let b_neg = (b_bits & 0x80) != 0;
    let a_gt_b = if a_neg != b_neg {
        !a_neg
    } else if a_neg {
        a_abs < b_abs
    } else {
        a_abs > b_abs
    };
    let away_from_zero = (!a_neg && !a_gt_b) || (a_neg && a_gt_b);
    if away_from_zero {
        if a_abs < max_abs_non_nan {
            a_bits + 1
        } else {
            a_bits
        }
    } else {
        a_bits - 1
    }
}

/// Exact `nextafter` on raw `float8_e4m3fn` (`F8E4M3Fn`) bits (no Inf; max finite `0x7E`, NaN `0x7F`/`0xFF`).
#[inline]
pub(crate) fn nextafter_f8e4m3fn(a_bits: u8, b_bits: u8) -> u8 {
    nextafter_u8_bits(a_bits, b_bits, 0x7E, 0x7F)
}

/// Exact `nextafter` on raw `float8_e5m2` (`F8E5M2`) bits (`±Inf` `0x7C`/`0xFC`, NaN `0x7D..=0x7F`).
#[inline]
pub(crate) fn nextafter_f8e5m2(a_bits: u8, b_bits: u8) -> u8 {
    nextafter_u8_bits(a_bits, b_bits, 0x7C, 0x7F)
}

/// Exact IEEE-754 `frexp` in `f64`, returning `(mantissa, exponent)` with `0.5 <= |m| < 1.0`.
#[inline]
pub(crate) fn frexp_f64(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000_0000_0000;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let frac = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp == 0x7FF || (exp == 0 && frac == 0) {
        return (x, 0);
    }
    if exp == 0 {
        // Subnormal: multiply by 2^54 to normalize into IEEE normal range.
        let scaled = x * f64::from_bits(0x4350_0000_0000_0000);
        let sbits = scaled.to_bits();
        let sexp = ((sbits >> 52) & 0x7FF) as i32;
        let sfrac = sbits & 0x000F_FFFF_FFFF_FFFF;
        let mant = f64::from_bits(sign | (1022u64 << 52) | sfrac);
        return (mant, sexp - 1022 - 54);
    }
    let mant = f64::from_bits(sign | (1022u64 << 52) | frac);
    (mant, exp - 1022)
}

/// Exact single-rounded IEEE-754 `ldexp(x, exp) = x * 2^exp` in `f64`, preserving sign of zero
/// and avoiding subnormal double-rounding by adjusting the biased exponent directly.
#[inline]
pub(crate) fn ldexp_f64(x: f64, exp: i64) -> f64 {
    if x.is_nan() || x.is_infinite() || x == 0.0 || exp == 0 {
        return x;
    }
    let mut bits = x.to_bits();
    let sign = bits & 0x8000_0000_0000_0000;
    let mut k = ((bits >> 52) & 0x7FF) as i64;
    if k == 0 {
        // Normalize subnormal losslessly by multiplying by 2^54.
        let scaled = x * f64::from_bits(0x4350_0000_0000_0000);
        bits = scaled.to_bits();
        k = ((bits >> 52) & 0x7FF) as i64 - 54;
    }
    let frac = bits & 0x000F_FFFF_FFFF_FFFF;
    let e = exp.clamp(-4096, 4096);
    let new_k = k + e;
    if new_k >= 0x7FF {
        return f64::from_bits(sign | 0x7FF0_0000_0000_0000);
    }
    if new_k >= 1 {
        return f64::from_bits(sign | ((new_k as u64) << 52) | frac);
    }
    if new_k < -54 {
        return f64::from_bits(sign);
    }
    // Single subnormal rounding: place in guaranteed normal range `new_k + 55 in 1..=55`,
    // then perform exactly one multiply by 2^-55.
    let norm = f64::from_bits(sign | (((new_k + 55) as u64) << 52) | frac);
    norm * f64::from_bits(((1023 - 55) as u64) << 52)
}

#[inline]
fn heaviside_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        f64::NAN
    } else if a < 0.0 {
        0.0
    } else if a > 0.0 {
        1.0
    } else {
        b
    }
}

/// Executes broadcasted `CompFloatBinaryOp` (`Hypot`, `Copysign`, `Nextafter`, `Heaviside`) on CPU.
pub fn run_comp_float_binary(
    pool: &Arc<CpuSlabPool>,
    op: CompFloatBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op:?}: dtype mismatch ({} vs {})",
            a.dtype, b.dtype
        )));
    }
    ensure_float_dtype(a.dtype, "comp_float_binary")?;
    let out_shape = Shape::broadcast(a.shape, b.shape)?;
    let a_strides = a.strides.expand(a.shape, &out_shape)?;
    let b_strides = b.strides.expand(b.shape, &out_shape)?;
    let numel = out_shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(numel, a.dtype, "comp_float_binary")?)?;
    if numel == 0 {
        return Ok((out_shape, out));
    }

    let a_bytes = require_cpu_buf(&a)?.as_slice();
    let b_bytes = require_cpu_buf(&b)?.as_slice();
    let dst = out.as_mut_slice();
    let dtype = a.dtype;

    if op == CompFloatBinaryOp::Nextafter {
        for flat in 0..numel {
            let a_off = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let b_off = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            match dtype {
                DType::F64 => {
                    let av = f64::from_bits(read_u64_at(a_bytes, a_off, "nextafter")?);
                    let bv = f64::from_bits(read_u64_at(b_bytes, b_off, "nextafter")?);
                    write_u64_at(dst, flat, nextafter_f64(av, bv).to_bits(), "nextafter")?;
                }
                DType::F32 => {
                    let av = f32::from_bits(read_u32_at(a_bytes, a_off, "nextafter")?);
                    let bv = f32::from_bits(read_u32_at(b_bytes, b_off, "nextafter")?);
                    write_u32_at(dst, flat, nextafter_f32(av, bv).to_bits(), "nextafter")?;
                }
                DType::F16 => {
                    let ab = read_u16_at(a_bytes, a_off, "nextafter")?;
                    let bb = read_u16_at(b_bytes, b_off, "nextafter")?;
                    write_u16_at(
                        dst,
                        flat,
                        nextafter_u16_bits(ab, bb, 0x7C00, 0x7E00),
                        "nextafter",
                    )?;
                }
                DType::BF16 => {
                    let ab = read_u16_at(a_bytes, a_off, "nextafter")?;
                    let bb = read_u16_at(b_bytes, b_off, "nextafter")?;
                    write_u16_at(
                        dst,
                        flat,
                        nextafter_u16_bits(ab, bb, 0x7F80, 0x7FC0),
                        "nextafter",
                    )?;
                }
                DType::F8E4M3Fn => {
                    let ab = read_u8_at(a_bytes, a_off, "nextafter")?;
                    let bb = read_u8_at(b_bytes, b_off, "nextafter")?;
                    write_u8_at(dst, flat, nextafter_f8e4m3fn(ab, bb), "nextafter")?;
                }
                DType::F8E5M2 => {
                    let ab = read_u8_at(a_bytes, a_off, "nextafter")?;
                    let bb = read_u8_at(b_bytes, b_off, "nextafter")?;
                    write_u8_at(dst, flat, nextafter_f8e5m2(ab, bb), "nextafter")?;
                }
                _ => {
                    let av = read_f64_at(a_bytes, dtype, a_off)? as f32;
                    let bv = read_f64_at(b_bytes, dtype, b_off)? as f32;
                    write_f64_at(dst, dtype, flat, f64::from(nextafter_f32(av, bv)))?;
                }
            }
        }
        return Ok((out_shape, out));
    }

    for flat in 0..numel {
        let a_off = a_strides.offset_for_flat(&out_shape, a.offset, flat);
        let b_off = b_strides.offset_for_flat(&out_shape, b.offset, flat);
        let av = read_f64_at(a_bytes, dtype, a_off)?;
        let bv = read_f64_at(b_bytes, dtype, b_off)?;
        let res = match op {
            CompFloatBinaryOp::Hypot => av.hypot(bv),
            CompFloatBinaryOp::Copysign => av.copysign(bv),
            CompFloatBinaryOp::Heaviside => heaviside_f64(av, bv),
            CompFloatBinaryOp::Nextafter => nextafter_f64(av, bv),
        };
        write_f64_at(dst, dtype, flat, res)?;
    }
    Ok((out_shape, out))
}

/// Decomposes floating-point tensor `x` into `(mantissa [x.dtype], exponent [DType::I32])` on CPU.
pub fn run_frexp(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)> {
    ensure_float_dtype(x.dtype, "frexp")?;
    let numel = x.shape.checked_numel()?;
    let mut mant_buf = pool.alloc_zeroed(checked_out_bytes(numel, x.dtype, "frexp")?)?;
    let mut exp_buf = pool.alloc_zeroed(checked_out_bytes(numel, DType::I32, "frexp")?)?;
    if numel == 0 {
        return Ok((mant_buf, exp_buf));
    }

    let x_bytes = require_cpu_buf(&x)?.as_slice();
    let m_dst = mant_buf.as_mut_slice();
    let e_dst = exp_buf.as_mut_slice();
    for flat in 0..numel {
        let off = view_elem_offset(&x, flat);
        let v = read_f64_at(x_bytes, x.dtype, off)?;
        let (m, e) = frexp_f64(v);
        write_f64_at(m_dst, x.dtype, flat, m)?;
        write_i128_any(e_dst, DType::I32, flat, i128::from(e), "frexp")?;
    }
    Ok((mant_buf, exp_buf))
}

/// Computes broadcasted `ldexp(x, exp) = x * 2^exp` on CPU (`x` float, `exp` integer/bool).
pub fn run_ldexp(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    exp: TensorView<'_>,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    ensure_float_dtype(x.dtype, "ldexp")?;
    ensure_int_or_bool_dtype(exp.dtype, "ldexp")?;
    let out_shape = Shape::broadcast(x.shape, exp.shape)?;
    let x_strides = x.strides.expand(x.shape, &out_shape)?;
    let e_strides = exp.strides.expand(exp.shape, &out_shape)?;
    let numel = out_shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(numel, x.dtype, "ldexp")?)?;
    if numel == 0 {
        return Ok((out_shape, out));
    }

    let x_bytes = require_cpu_buf(&x)?.as_slice();
    let e_bytes = require_cpu_buf(&exp)?.as_slice();
    let dst = out.as_mut_slice();
    for flat in 0..numel {
        let x_off = x_strides.offset_for_flat(&out_shape, x.offset, flat);
        let e_off = e_strides.offset_for_flat(&out_shape, exp.offset, flat);
        let xv = read_f64_at(x_bytes, x.dtype, x_off)?;
        let ev = read_i128_any(e_bytes, exp.dtype, e_off, "ldexp")?.clamp(-4096, 4096) as i64;
        write_f64_at(dst, x.dtype, flat, ldexp_f64(xv, ev))?;
    }
    Ok((out_shape, out))
}

// Complementary Integer & Bitwise Ops: `gcd`, `lcm`, `bitwise_*`

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[inline]
fn lcm_u64(a: u64, b: u64) -> u64 {
    if a == 0 || b == 0 {
        return 0;
    }
    let g = gcd_u64(a, b);
    (a / g).wrapping_mul(b)
}

#[inline]
fn eval_comp_int_binary(op: CompIntBinaryOp, dtype: DType, a: i128, b: i128) -> i128 {
    match op {
        CompIntBinaryOp::Gcd => {
            let ua = a.unsigned_abs() as u64;
            let ub = b.unsigned_abs() as u64;
            i128::from(gcd_u64(ua, ub))
        }
        CompIntBinaryOp::Lcm => {
            let ua = a.unsigned_abs() as u64;
            let ub = b.unsigned_abs() as u64;
            i128::from(lcm_u64(ua, ub))
        }
        CompIntBinaryOp::BitwiseAnd => {
            if dtype == DType::Bool {
                i128::from((a != 0) & (b != 0))
            } else {
                a & b
            }
        }
        CompIntBinaryOp::BitwiseOr => {
            if dtype == DType::Bool {
                i128::from((a != 0) | (b != 0))
            } else {
                a | b
            }
        }
        CompIntBinaryOp::BitwiseXor => {
            if dtype == DType::Bool {
                i128::from((a != 0) ^ (b != 0))
            } else {
                a ^ b
            }
        }
        CompIntBinaryOp::BitwiseLeftShift => match dtype {
            DType::I8 => {
                if !(0..8).contains(&b) {
                    0
                } else {
                    i128::from((((a as i8) as u8) << (b as u32)) as i8)
                }
            }
            DType::U8 => {
                if !(0..8).contains(&b) {
                    0
                } else {
                    i128::from((a as u8) << (b as u32))
                }
            }
            DType::I16 => {
                if !(0..16).contains(&b) {
                    0
                } else {
                    i128::from((((a as i16) as u16) << (b as u32)) as i16)
                }
            }
            DType::U16 => {
                if !(0..16).contains(&b) {
                    0
                } else {
                    i128::from((a as u16) << (b as u32))
                }
            }
            DType::I32 => {
                if !(0..32).contains(&b) {
                    0
                } else {
                    i128::from((((a as i32) as u32) << (b as u32)) as i32)
                }
            }
            DType::U32 => {
                if !(0..32).contains(&b) {
                    0
                } else {
                    i128::from((a as u32) << (b as u32))
                }
            }
            DType::U64 => {
                if !(0..64).contains(&b) {
                    0
                } else {
                    i128::from((a as u64) << (b as u32))
                }
            }
            _ => {
                if !(0..64).contains(&b) {
                    0
                } else {
                    i128::from(((a as u64) << (b as u32)) as i64)
                }
            }
        },
        CompIntBinaryOp::BitwiseRightShift => match dtype {
            DType::I8 => {
                let x = a as i8;
                if !(0..8).contains(&b) {
                    if x < 0 {
                        -1
                    } else {
                        0
                    }
                } else {
                    i128::from(x >> (b as u32))
                }
            }
            DType::U8 => {
                if !(0..8).contains(&b) {
                    0
                } else {
                    i128::from((a as u8) >> (b as u32))
                }
            }
            DType::I16 => {
                let x = a as i16;
                if !(0..16).contains(&b) {
                    if x < 0 {
                        -1
                    } else {
                        0
                    }
                } else {
                    i128::from(x >> (b as u32))
                }
            }
            DType::U16 => {
                if !(0..16).contains(&b) {
                    0
                } else {
                    i128::from((a as u16) >> (b as u32))
                }
            }
            DType::I32 => {
                let x = a as i32;
                if !(0..32).contains(&b) {
                    if x < 0 {
                        -1
                    } else {
                        0
                    }
                } else {
                    i128::from(x >> (b as u32))
                }
            }
            DType::U32 => {
                if !(0..32).contains(&b) {
                    0
                } else {
                    i128::from((a as u32) >> (b as u32))
                }
            }
            DType::U64 => {
                if !(0..64).contains(&b) {
                    0
                } else {
                    i128::from((a as u64) >> (b as u32))
                }
            }
            _ => {
                let x = a as i64;
                if !(0..64).contains(&b) {
                    if x < 0 {
                        -1
                    } else {
                        0
                    }
                } else {
                    i128::from(x >> (b as u32))
                }
            }
        },
    }
}

/// Executes broadcasted `CompIntBinaryOp` (`Gcd`, `Lcm`, `BitwiseAnd`/`Or`/`Xor`/`LeftShift`/`RightShift`) on CPU.
pub fn run_comp_int_binary(
    pool: &Arc<CpuSlabPool>,
    op: CompIntBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op:?}: dtype mismatch ({} vs {})",
            a.dtype, b.dtype
        )));
    }
    ensure_comp_int_dtype(op, a.dtype)?;
    let out_shape = Shape::broadcast(a.shape, b.shape)?;
    let a_strides = a.strides.expand(a.shape, &out_shape)?;
    let b_strides = b.strides.expand(b.shape, &out_shape)?;
    let numel = out_shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(numel, a.dtype, "comp_int_binary")?)?;
    if numel == 0 {
        return Ok((out_shape, out));
    }

    let a_bytes = require_cpu_buf(&a)?.as_slice();
    let b_bytes = require_cpu_buf(&b)?.as_slice();
    let dst = out.as_mut_slice();
    let dtype = a.dtype;

    for flat in 0..numel {
        let a_off = a_strides.offset_for_flat(&out_shape, a.offset, flat);
        let b_off = b_strides.offset_for_flat(&out_shape, b.offset, flat);
        let av = read_i128_any(a_bytes, dtype, a_off, "comp_int_binary")?;
        let bv = read_i128_any(b_bytes, dtype, b_off, "comp_int_binary")?;
        let res = eval_comp_int_binary(op, dtype, av, bv);
        write_i128_any(dst, dtype, flat, res, "comp_int_binary")?;
    }
    Ok((out_shape, out))
}

/// Computes `bitwise_not` on CPU (`!b` on `Bool`, bitwise complement `!x` on all integer dtypes).
pub fn run_bitwise_not(pool: &Arc<CpuSlabPool>, a: TensorView<'_>) -> FireResult<PooledCpuBuffer> {
    ensure_int_or_bool_dtype(a.dtype, "bitwise_not")?;
    let numel = a.shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(numel, a.dtype, "bitwise_not")?)?;
    if numel == 0 {
        return Ok(out);
    }

    let a_bytes = require_cpu_buf(&a)?.as_slice();
    let dst = out.as_mut_slice();
    let dtype = a.dtype;

    for flat in 0..numel {
        let off = view_elem_offset(&a, flat);
        let v = read_i128_any(a_bytes, dtype, off, "bitwise_not")?;
        let res = if dtype == DType::Bool {
            i128::from(v == 0)
        } else {
            !v
        };
        write_i128_any(dst, dtype, flat, res, "bitwise_not")?;
    }
    Ok(out)
}

/// Computes broadcasted exact two's-complement wrapping integer subtraction (`a.wrapping_sub(b)`)
/// on CPU across all integer dtypes (`I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`) without floating-point casting.
pub fn run_int_sub_wrap(
    pool: &Arc<CpuSlabPool>,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "int_sub_wrap: dtype mismatch ({} vs {})",
            a.dtype, b.dtype
        )));
    }
    ensure_int_dtype(a.dtype, "int_sub_wrap")?;
    let out_shape = Shape::broadcast(a.shape, b.shape)?;
    let a_strides = a.strides.expand(a.shape, &out_shape)?;
    let b_strides = b.strides.expand(b.shape, &out_shape)?;
    let numel = out_shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(numel, a.dtype, "int_sub_wrap")?)?;
    if numel == 0 {
        return Ok((out_shape, out));
    }

    let a_bytes = require_cpu_buf(&a)?.as_slice();
    let b_bytes = require_cpu_buf(&b)?.as_slice();
    let dst = out.as_mut_slice();
    let dtype = a.dtype;

    for flat in 0..numel {
        let a_off = a_strides.offset_for_flat(&out_shape, a.offset, flat);
        let b_off = b_strides.offset_for_flat(&out_shape, b.offset, flat);
        let av = read_i128_any(a_bytes, dtype, a_off, "int_sub_wrap")?;
        let bv = read_i128_any(b_bytes, dtype, b_off, "int_sub_wrap")?;
        let res = match dtype {
            DType::I8 => i128::from((av as i8).wrapping_sub(bv as i8)),
            DType::U8 => i128::from((av as u8).wrapping_sub(bv as u8)),
            DType::I16 => i128::from((av as i16).wrapping_sub(bv as i16)),
            DType::U16 => i128::from((av as u16).wrapping_sub(bv as u16)),
            DType::I32 => i128::from((av as i32).wrapping_sub(bv as i32)),
            DType::U32 => i128::from((av as u32).wrapping_sub(bv as u32)),
            DType::U64 => i128::from((av as u64).wrapping_sub(bv as u64)),
            _ => i128::from((av as i64).wrapping_sub(bv as i64)),
        };
        write_i128_any(dst, dtype, flat, res, "int_sub_wrap")?;
    }
    Ok((out_shape, out))
}
