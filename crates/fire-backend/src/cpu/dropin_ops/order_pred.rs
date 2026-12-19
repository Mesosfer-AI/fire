use std::cmp::Ordering;
use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::{ensure_float_dtype, read_f64_at, require_cpu_buf, write_f64_at};
use crate::dispatch_dropin::{DropinPredOp, QuantileInterp};
use crate::TensorView;

use super::{
    axis_layout, checked_elem_range, checked_out_bytes, ensure_pred_dtype,
    ensure_real_scalar_dtype, read_complex_parts, read_i128_any, read_real_as_f64,
    reduce_shape_or_scalar, slice_base_offset, total_cmp_nan_last, view_elem_offset,
    write_i128_any,
};

// Predicates: `isfinite`, `isposinf`, `isneginf`, `signbit`

/// Evaluates elementwise floating/integer/bool predicates returning `DType::Bool`.
pub fn run_dropin_pred(
    pool: &Arc<CpuSlabPool>,
    op: DropinPredOp,
    x: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    ensure_pred_dtype(op, x.dtype)?;
    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(numel)?;
    if numel == 0 {
        return Ok(out);
    }

    let src_bytes = src_buf.as_slice();
    let dst = out.as_mut_slice();
    let elem_size = x.dtype.byte_size();

    if x.dtype.is_complex() {
        for (flat, slot) in dst.iter_mut().enumerate() {
            let idx = view_elem_offset(&x, flat);
            let (re, im) = read_complex_parts(src_bytes, x.dtype, idx, "dropin_pred")?;
            *slot = u8::from(re.is_finite() && im.is_finite());
        }
        return Ok(out);
    }

    if x.dtype.is_floating_point() {
        for (flat, slot) in dst.iter_mut().enumerate() {
            let idx = view_elem_offset(&x, flat);
            let pred = match op {
                DropinPredOp::SignBit => {
                    let (s, _) = checked_elem_range(idx, elem_size, src_bytes.len(), "signbit")?;
                    // In little-endian IEEE-754 F64/F32/F16/BF16/FP8, the sign bit is bit 7 of the last byte.
                    (src_bytes[s + elem_size - 1] & 0x80) != 0
                }
                DropinPredOp::IsFinite => read_f64_at(src_bytes, x.dtype, idx)?.is_finite(),
                DropinPredOp::IsPosInf => read_f64_at(src_bytes, x.dtype, idx)? == f64::INFINITY,
                DropinPredOp::IsNegInf => {
                    read_f64_at(src_bytes, x.dtype, idx)? == f64::NEG_INFINITY
                }
            };
            *slot = u8::from(pred);
        }
        return Ok(out);
    }

    match op {
        DropinPredOp::IsFinite => {
            dst.fill(1u8);
        }
        DropinPredOp::IsPosInf | DropinPredOp::IsNegInf => {
            // Already zeroed.
        }
        DropinPredOp::SignBit => {
            if !x.dtype.is_signed() {
                // Unsigned and bool values are never negative.
            } else {
                for (flat, slot) in dst.iter_mut().enumerate() {
                    let idx = view_elem_offset(&x, flat);
                    let v = read_i128_any(src_bytes, x.dtype, idx, "signbit")?;
                    *slot = u8::from(v < 0);
                }
            }
        }
    }
    Ok(out)
}

// Broadcasted Logical XOR

#[inline]
fn read_truthy(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<bool> {
    if dtype.is_floating_point() {
        Ok(read_f64_at(bytes, dtype, elem_idx)? != 0.0)
    } else if dtype.is_complex() {
        let (re, im) = read_complex_parts(bytes, dtype, elem_idx, "logical_xor")?;
        Ok(re != 0.0 || im != 0.0)
    } else {
        Ok(read_i128_any(bytes, dtype, elem_idx, "logical_xor")? != 0)
    }
}

/// Evaluates broadcasted `(a != 0) ^ (b != 0)` across any numeric/bool dtypes returning `DType::Bool`.
pub fn run_logical_xor(
    pool: &Arc<CpuSlabPool>,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    let a_strides = a.strides.expand(a.shape, out_shape)?;
    let b_strides = b.strides.expand(b.shape, out_shape)?;
    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;
    let numel = out_shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(numel)?;
    if numel == 0 {
        return Ok(out);
    }

    let a_bytes = a_buf.as_slice();
    let b_bytes = b_buf.as_slice();
    let dst = out.as_mut_slice();
    let dense =
        a.shape == out_shape && b.shape == out_shape && a.is_contiguous() && b.is_contiguous();

    for (flat, slot) in dst.iter_mut().enumerate() {
        let ia = if dense {
            a.offset + flat
        } else {
            a_strides.offset_for_flat(out_shape, a.offset, flat)
        };
        let ib = if dense {
            b.offset + flat
        } else {
            b_strides.offset_for_flat(out_shape, b.offset, flat)
        };
        let ta = read_truthy(a_bytes, a.dtype, ia)?;
        let tb = read_truthy(b_bytes, b.dtype, ib)?;
        *slot = u8::from(ta ^ tb);
    }
    Ok(out)
}

// Broadcasted `isclose`

/// Validates `isclose` tolerances (`rtol >= 0`, `atol >= 0`, neither `NaN`).
#[inline]
pub(crate) fn validate_isclose_tolerances(rtol: f64, atol: f64) -> FireResult<()> {
    if rtol.is_nan() || rtol < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "isclose: rtol must be non-negative and non-NaN, got {rtol}"
        )));
    }
    if atol.is_nan() || atol < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "isclose: atol must be non-negative and non-NaN, got {atol}"
        )));
    }
    Ok(())
}

/// Evaluates broadcasted PyTorch-exact `isclose(a, b, rtol, atol, equal_nan)` returning `DType::Bool`.
pub fn run_isclose(
    pool: &Arc<CpuSlabPool>,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
) -> FireResult<PooledCpuBuffer> {
    validate_isclose_tolerances(rtol, atol)?;
    ensure_real_scalar_dtype(a.dtype, "isclose")?;
    ensure_real_scalar_dtype(b.dtype, "isclose")?;
    let a_strides = a.strides.expand(a.shape, out_shape)?;
    let b_strides = b.strides.expand(b.shape, out_shape)?;
    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;
    let numel = out_shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(numel)?;
    if numel == 0 {
        return Ok(out);
    }

    let a_bytes = a_buf.as_slice();
    let b_bytes = b_buf.as_slice();
    let dst = out.as_mut_slice();
    let dense =
        a.shape == out_shape && b.shape == out_shape && a.is_contiguous() && b.is_contiguous();
    let both_int = a.dtype.is_integer() && b.dtype.is_integer();

    for (flat, slot) in dst.iter_mut().enumerate() {
        let ia = if dense {
            a.offset + flat
        } else {
            a_strides.offset_for_flat(out_shape, a.offset, flat)
        };
        let ib = if dense {
            b.offset + flat
        } else {
            b_strides.offset_for_flat(out_shape, b.offset, flat)
        };
        let close = if both_int {
            let ai = read_i128_any(a_bytes, a.dtype, ia, "isclose")?;
            let bi = read_i128_any(b_bytes, b.dtype, ib, "isclose")?;
            if ai == bi {
                true
            } else if rtol == 0.0 {
                let diff_u = (ai - bi).unsigned_abs();
                if atol >= 36_893_488_147_419_103_232.0 {
                    true
                } else {
                    diff_u <= (atol.floor() as u128)
                }
            } else {
                let diff = (ai - bi).unsigned_abs() as f64;
                let rhs = atol + rtol * (bi.unsigned_abs() as f64);
                diff <= rhs
            }
        } else {
            let av = read_real_as_f64(a_bytes, a.dtype, ia, "isclose")?;
            let bv = read_real_as_f64(b_bytes, b.dtype, ib, "isclose")?;
            if (equal_nan && av.is_nan() && bv.is_nan()) || av == bv {
                true
            } else if av.is_finite() && bv.is_finite() {
                (av - bv).abs() <= atol + rtol * bv.abs()
            } else {
                false
            }
        };
        *slot = u8::from(close);
    }
    Ok(out)
}

// Order Statistics: `median_dim`, `nanmedian_dim`, `kthvalue_dim`, `mode_dim`

pub(crate) fn validate_order_stat_dim(
    x: &TensorView<'_>,
    dim: usize,
    keepdim: bool,
    op: &str,
) -> FireResult<(Shape, usize)> {
    ensure_real_scalar_dtype(x.dtype, op)?;
    let out_shape = reduce_shape_or_scalar(x.shape, dim, keepdim, op)?;
    let (_, axis_len, _) = axis_layout(x.shape, dim);
    if axis_len == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: cannot compute over an empty dimension {dim} for shape {}",
            x.shape
        )));
    }
    Ok((out_shape, axis_len))
}

pub(crate) fn validate_kthvalue_dim(
    x: &TensorView<'_>,
    k: usize,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, usize)> {
    let (out_shape, axis_len) = validate_order_stat_dim(x, dim, keepdim, "kthvalue")?;
    if k == 0 || k > axis_len {
        return Err(FireError::InvalidArgument(format!(
            "kthvalue: selected index k ({k}) out of range [1, {axis_len}]"
        )));
    }
    Ok((out_shape, axis_len))
}

/// Computes `median` (`ignore_nan = false`) or `nanmedian` (`ignore_nan = true`) along `dim`,
/// returning `(out_shape, values [x.dtype], indices [DType::I64])`.
pub fn run_median_dim(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
    ignore_nan: bool,
) -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)> {
    let op = if ignore_nan { "nanmedian" } else { "median" };
    let (out_shape, axis_len) = validate_order_stat_dim(&x, dim, keepdim, op)?;
    let src_buf = require_cpu_buf(&x)?;
    let out_numel = out_shape.checked_numel()?;
    let mut vals_out = pool.alloc_zeroed(checked_out_bytes(out_numel, x.dtype, op)?)?;
    let mut idxs_out = pool.alloc_zeroed(checked_out_bytes(out_numel, DType::I64, op)?)?;
    if out_numel == 0 {
        return Ok((out_shape, vals_out, idxs_out));
    }

    let (outer, _, inner) = axis_layout(x.shape, dim);
    let dim_stride = if x.shape.rank() == 0 {
        0
    } else {
        x.strides.as_slice()[dim]
    };
    let src_bytes = src_buf.as_slice();
    let v_dst = vals_out.as_mut_slice();
    let i_dst = idxs_out.as_mut_slice();

    if x.dtype.is_floating_point() {
        let mut pairs: Vec<(f64, usize)> = Vec::with_capacity(axis_len);
        for o in 0..outer {
            for i in 0..inner {
                let base = if x.shape.rank() == 0 {
                    x.offset
                } else {
                    slice_base_offset(x.shape, x.strides, x.offset, dim, o, i)
                };
                pairs.clear();
                let mut first_nan: Option<usize> = None;
                for k in 0..axis_len {
                    let v = read_f64_at(src_bytes, x.dtype, base + k * dim_stride)?;
                    if v.is_nan() {
                        if first_nan.is_none() {
                            first_nan = Some(k);
                        }
                        if !ignore_nan {
                            break;
                        }
                    } else {
                        pairs.push((v, k));
                    }
                }
                let out_idx = o * inner + i;
                if !ignore_nan {
                    if let Some(nan_idx) = first_nan {
                        write_f64_at(v_dst, x.dtype, out_idx, f64::NAN)?;
                        write_i128_any(i_dst, DType::I64, out_idx, nan_idx as i128, op)?;
                        continue;
                    }
                }
                if pairs.is_empty() {
                    write_f64_at(v_dst, x.dtype, out_idx, f64::NAN)?;
                    write_i128_any(i_dst, DType::I64, out_idx, 0, op)?;
                    continue;
                }
                pairs.sort_by(|a, b| total_cmp_nan_last(a.0, b.0).then_with(|| a.1.cmp(&b.1)));
                let mid = (pairs.len() - 1) / 2;
                let (mv, mi) = pairs[mid];
                write_f64_at(v_dst, x.dtype, out_idx, mv)?;
                write_i128_any(i_dst, DType::I64, out_idx, mi as i128, op)?;
            }
        }
    } else {
        let mut pairs: Vec<(i128, usize)> = Vec::with_capacity(axis_len);
        for o in 0..outer {
            for i in 0..inner {
                let base = if x.shape.rank() == 0 {
                    x.offset
                } else {
                    slice_base_offset(x.shape, x.strides, x.offset, dim, o, i)
                };
                pairs.clear();
                for k in 0..axis_len {
                    let v = read_i128_any(src_bytes, x.dtype, base + k * dim_stride, op)?;
                    pairs.push((v, k));
                }
                pairs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let mid = (pairs.len() - 1) / 2;
                let (mv, mi) = pairs[mid];
                let out_idx = o * inner + i;
                write_i128_any(v_dst, x.dtype, out_idx, mv, op)?;
                write_i128_any(i_dst, DType::I64, out_idx, mi as i128, op)?;
            }
        }
    }
    Ok((out_shape, vals_out, idxs_out))
}

/// Computes 1-indexed `kthvalue` along `dim` (NaNs sort greater than `+inf`),
/// returning `(out_shape, values [x.dtype], indices [DType::I64])`.
pub fn run_kthvalue_dim(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    k: usize,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)> {
    let (out_shape, axis_len) = validate_kthvalue_dim(&x, k, dim, keepdim)?;
    let src_buf = require_cpu_buf(&x)?;
    let out_numel = out_shape.checked_numel()?;
    let mut vals_out = pool.alloc_zeroed(checked_out_bytes(out_numel, x.dtype, "kthvalue")?)?;
    let mut idxs_out = pool.alloc_zeroed(checked_out_bytes(out_numel, DType::I64, "kthvalue")?)?;
    if out_numel == 0 {
        return Ok((out_shape, vals_out, idxs_out));
    }

    let (outer, _, inner) = axis_layout(x.shape, dim);
    let dim_stride = if x.shape.rank() == 0 {
        0
    } else {
        x.strides.as_slice()[dim]
    };
    let src_bytes = src_buf.as_slice();
    let v_dst = vals_out.as_mut_slice();
    let i_dst = idxs_out.as_mut_slice();
    let target = k - 1;

    if x.dtype.is_floating_point() {
        let mut pairs: Vec<(f64, usize)> = Vec::with_capacity(axis_len);
        for o in 0..outer {
            for i in 0..inner {
                let base = if x.shape.rank() == 0 {
                    x.offset
                } else {
                    slice_base_offset(x.shape, x.strides, x.offset, dim, o, i)
                };
                pairs.clear();
                for j in 0..axis_len {
                    let v = read_f64_at(src_bytes, x.dtype, base + j * dim_stride)?;
                    pairs.push((v, j));
                }
                pairs.sort_by(|a, b| total_cmp_nan_last(a.0, b.0).then_with(|| a.1.cmp(&b.1)));
                let (kv, ki) = pairs[target];
                let out_idx = o * inner + i;
                write_f64_at(v_dst, x.dtype, out_idx, kv)?;
                write_i128_any(i_dst, DType::I64, out_idx, ki as i128, "kthvalue")?;
            }
        }
    } else {
        let mut pairs: Vec<(i128, usize)> = Vec::with_capacity(axis_len);
        for o in 0..outer {
            for i in 0..inner {
                let base = if x.shape.rank() == 0 {
                    x.offset
                } else {
                    slice_base_offset(x.shape, x.strides, x.offset, dim, o, i)
                };
                pairs.clear();
                for j in 0..axis_len {
                    let v = read_i128_any(src_bytes, x.dtype, base + j * dim_stride, "kthvalue")?;
                    pairs.push((v, j));
                }
                pairs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let (kv, ki) = pairs[target];
                let out_idx = o * inner + i;
                write_i128_any(v_dst, x.dtype, out_idx, kv, "kthvalue")?;
                write_i128_any(i_dst, DType::I64, out_idx, ki as i128, "kthvalue")?;
            }
        }
    }
    Ok((out_shape, vals_out, idxs_out))
}

/// Computes `mode` along `dim` (smallest value wins frequency ties; returns its **last** index
/// along `dim`; NaNs are isolated with frequency 1).
pub fn run_mode_dim(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)> {
    let (out_shape, axis_len) = validate_order_stat_dim(&x, dim, keepdim, "mode")?;
    let src_buf = require_cpu_buf(&x)?;
    let out_numel = out_shape.checked_numel()?;
    let mut vals_out = pool.alloc_zeroed(checked_out_bytes(out_numel, x.dtype, "mode")?)?;
    let mut idxs_out = pool.alloc_zeroed(checked_out_bytes(out_numel, DType::I64, "mode")?)?;
    if out_numel == 0 {
        return Ok((out_shape, vals_out, idxs_out));
    }

    let (outer, _, inner) = axis_layout(x.shape, dim);
    let dim_stride = if x.shape.rank() == 0 {
        0
    } else {
        x.strides.as_slice()[dim]
    };
    let src_bytes = src_buf.as_slice();
    let v_dst = vals_out.as_mut_slice();
    let i_dst = idxs_out.as_mut_slice();

    if x.dtype.is_floating_point() {
        let mut pairs: Vec<(f64, usize)> = Vec::with_capacity(axis_len);
        for o in 0..outer {
            for i in 0..inner {
                let base = if x.shape.rank() == 0 {
                    x.offset
                } else {
                    slice_base_offset(x.shape, x.strides, x.offset, dim, o, i)
                };
                pairs.clear();
                for j in 0..axis_len {
                    let v = read_f64_at(src_bytes, x.dtype, base + j * dim_stride)?;
                    pairs.push((v, j));
                }
                pairs.sort_by(|a, b| total_cmp_nan_last(a.0, b.0).then_with(|| a.1.cmp(&b.1)));

                let mut best_count = 0usize;
                let mut best_val = pairs[0].0;
                let mut best_idx = pairs[0].1;
                let mut pos = 0usize;
                while pos < pairs.len() {
                    let cur_v = pairs[pos].0;
                    let mut last_idx = pairs[pos].1;
                    let mut cnt = 1usize;
                    if !cur_v.is_nan() {
                        while pos + cnt < pairs.len() && pairs[pos + cnt].0 == cur_v {
                            last_idx = pairs[pos + cnt].1;
                            cnt += 1;
                        }
                    }
                    if cnt > best_count {
                        best_count = cnt;
                        best_val = cur_v;
                        best_idx = last_idx;
                    }
                    pos += cnt;
                }
                let out_idx = o * inner + i;
                write_f64_at(v_dst, x.dtype, out_idx, best_val)?;
                write_i128_any(i_dst, DType::I64, out_idx, best_idx as i128, "mode")?;
            }
        }
    } else {
        let mut pairs: Vec<(i128, usize)> = Vec::with_capacity(axis_len);
        for o in 0..outer {
            for i in 0..inner {
                let base = if x.shape.rank() == 0 {
                    x.offset
                } else {
                    slice_base_offset(x.shape, x.strides, x.offset, dim, o, i)
                };
                pairs.clear();
                for j in 0..axis_len {
                    let v = read_i128_any(src_bytes, x.dtype, base + j * dim_stride, "mode")?;
                    pairs.push((v, j));
                }
                pairs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

                let mut best_count = 0usize;
                let mut best_val = pairs[0].0;
                let mut best_idx = pairs[0].1;
                let mut pos = 0usize;
                while pos < pairs.len() {
                    let cur_v = pairs[pos].0;
                    let mut last_idx = pairs[pos].1;
                    let mut cnt = 1usize;
                    while pos + cnt < pairs.len() && pairs[pos + cnt].0 == cur_v {
                        last_idx = pairs[pos + cnt].1;
                        cnt += 1;
                    }
                    if cnt > best_count {
                        best_count = cnt;
                        best_val = cur_v;
                        best_idx = last_idx;
                    }
                    pos += cnt;
                }
                let out_idx = o * inner + i;
                write_i128_any(v_dst, x.dtype, out_idx, best_val, "mode")?;
                write_i128_any(i_dst, DType::I64, out_idx, best_idx as i128, "mode")?;
            }
        }
    }
    Ok((out_shape, vals_out, idxs_out))
}

// Quantile / NanQuantile Along Dimension

pub(crate) fn validate_quantile_dim(
    x: &TensorView<'_>,
    qs: &[f64],
    dim: usize,
    keepdim: bool,
    ignore_nan: bool,
) -> FireResult<(Shape, usize)> {
    let op = if ignore_nan {
        "nanquantile"
    } else {
        "quantile"
    };
    ensure_float_dtype(x.dtype, op)?;
    for &q in qs {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return Err(FireError::InvalidArgument(format!(
                "{op}: q must be in [0.0, 1.0], got {q}"
            )));
        }
    }
    let reduced = reduce_shape_or_scalar(x.shape, dim, keepdim, op)?;
    let (_, axis_len, _) = axis_layout(x.shape, dim);
    if axis_len == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: cannot compute over an empty dimension {dim} for shape {}",
            x.shape
        )));
    }
    let mut out_dims = Vec::with_capacity(1 + reduced.rank());
    out_dims.push(qs.len());
    out_dims.extend_from_slice(reduced.dims());
    let out_shape = Shape::try_new(&out_dims)?;
    Ok((out_shape, axis_len))
}

#[inline]
fn interpolate_quantile_f64(sorted: &[f64], q: f64, interp: QuantileInterp) -> f64 {
    let m = sorted.len();
    if m == 0 {
        return f64::NAN;
    }
    let pos = q * ((m - 1) as f64);
    let lo = (pos.floor() as usize).min(m - 1);
    let hi = (pos.ceil() as usize).min(m - 1);
    let frac = pos - (lo as f64);
    match interp {
        QuantileInterp::Linear => {
            if lo == hi || frac == 0.0 || sorted[lo] == sorted[hi] {
                sorted[lo]
            } else if frac == 1.0 {
                sorted[hi]
            } else {
                let diff = sorted[hi] - sorted[lo];
                if diff.is_infinite() {
                    (1.0 - frac) * sorted[lo] + frac * sorted[hi]
                } else {
                    sorted[lo] + frac * diff
                }
            }
        }
        QuantileInterp::Lower => sorted[lo],
        QuantileInterp::Higher => sorted[hi],
        QuantileInterp::Midpoint => {
            if lo == hi {
                sorted[lo]
            } else {
                0.5 * sorted[lo] + 0.5 * sorted[hi]
            }
        }
        QuantileInterp::Nearest => {
            let idx = (pos.round_ties_even() as usize).min(m - 1);
            sorted[idx]
        }
    }
}

/// Computes `quantile` / `nanquantile` along `dim`, always returning shape `[qs.len(), ...reduced_shape]`.
pub fn run_quantile_dim(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    qs: &[f64],
    dim: usize,
    keepdim: bool,
    interp: QuantileInterp,
    ignore_nan: bool,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let op = if ignore_nan {
        "nanquantile"
    } else {
        "quantile"
    };
    let (out_shape, axis_len) = validate_quantile_dim(&x, qs, dim, keepdim, ignore_nan)?;
    let src_buf = require_cpu_buf(&x)?;
    let out_numel = out_shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(out_numel, x.dtype, op)?)?;
    if out_numel == 0 {
        return Ok((out_shape, out));
    }

    let (outer, _, inner) = axis_layout(x.shape, dim);
    let slices = outer * inner;
    let dim_stride = if x.shape.rank() == 0 {
        0
    } else {
        x.strides.as_slice()[dim]
    };
    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();

    let mut vals: Vec<f64> = Vec::with_capacity(axis_len);
    for o in 0..outer {
        for i in 0..inner {
            let base = if x.shape.rank() == 0 {
                x.offset
            } else {
                slice_base_offset(x.shape, x.strides, x.offset, dim, o, i)
            };
            vals.clear();
            let mut saw_nan = false;
            for j in 0..axis_len {
                let v = read_f64_at(src_bytes, x.dtype, base + j * dim_stride)?;
                if v.is_nan() {
                    saw_nan = true;
                    if !ignore_nan {
                        break;
                    }
                } else {
                    vals.push(v);
                }
            }
            let sid = o * inner + i;
            if (!ignore_nan && saw_nan) || vals.is_empty() {
                for qi in 0..qs.len() {
                    write_f64_at(dst_bytes, x.dtype, qi * slices + sid, f64::NAN)?;
                }
                continue;
            }
            vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
            for (qi, &q) in qs.iter().enumerate() {
                let qv = interpolate_quantile_f64(&vals, q, interp);
                write_f64_at(dst_bytes, x.dtype, qi * slices + sid, qv)?;
            }
        }
    }
    Ok((out_shape, out))
}

// NaN-Ignoring Reductions: `nansum` & `nanmean`

pub(crate) fn validate_nan_reduce_dim(
    x: &TensorView<'_>,
    dim: usize,
    keepdim: bool,
    is_mean: bool,
) -> FireResult<Shape> {
    if is_mean {
        ensure_float_dtype(x.dtype, "nanmean")?;
    } else {
        ensure_real_scalar_dtype(x.dtype, "nansum")?;
    }
    reduce_shape_or_scalar(
        x.shape,
        dim,
        keepdim,
        if is_mean { "nanmean" } else { "nansum" },
    )
}

/// Computes `nansum` (`is_mean = false`) or `nanmean` (`is_mean = true`) along `dim`.
pub fn run_nan_reduce_dim(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
    is_mean: bool,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let op = if is_mean { "nanmean" } else { "nansum" };
    let out_shape = validate_nan_reduce_dim(&x, dim, keepdim, is_mean)?;
    let src_buf = require_cpu_buf(&x)?;
    let out_numel = out_shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(out_numel, x.dtype, op)?)?;
    if out_numel == 0 {
        return Ok((out_shape, out));
    }

    let (outer, axis_len, inner) = axis_layout(x.shape, dim);
    let dst_bytes = out.as_mut_slice();
    if axis_len == 0 {
        if is_mean {
            for idx in 0..out_numel {
                write_f64_at(dst_bytes, x.dtype, idx, f64::NAN)?;
            }
        }
        return Ok((out_shape, out));
    }

    let dim_stride = if x.shape.rank() == 0 {
        0
    } else {
        x.strides.as_slice()[dim]
    };
    let src_bytes = src_buf.as_slice();

    if x.dtype.is_floating_point() {
        for o in 0..outer {
            for i in 0..inner {
                let base = if x.shape.rank() == 0 {
                    x.offset
                } else {
                    slice_base_offset(x.shape, x.strides, x.offset, dim, o, i)
                };
                let mut sum = 0.0f64;
                let mut count = 0usize;
                for j in 0..axis_len {
                    let v = read_f64_at(src_bytes, x.dtype, base + j * dim_stride)?;
                    if !v.is_nan() {
                        sum += v;
                        count += 1;
                    }
                }
                let res = if is_mean {
                    if count == 0 {
                        f64::NAN
                    } else {
                        sum / (count as f64)
                    }
                } else {
                    sum
                };
                write_f64_at(dst_bytes, x.dtype, o * inner + i, res)?;
            }
        }
    } else {
        for o in 0..outer {
            for i in 0..inner {
                let base = if x.shape.rank() == 0 {
                    x.offset
                } else {
                    slice_base_offset(x.shape, x.strides, x.offset, dim, o, i)
                };
                let mut sum = 0i128;
                for j in 0..axis_len {
                    let v = read_i128_any(src_bytes, x.dtype, base + j * dim_stride, op)?;
                    sum = sum.wrapping_add(v);
                }
                write_i128_any(dst_bytes, x.dtype, o * inner + i, sum, op)?;
            }
        }
    }
    Ok((out_shape, out))
}
