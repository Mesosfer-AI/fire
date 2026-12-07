//! Wave 11 CPU compute kernels for predicates, order statistics, NaN reductions,
//! scatter/segment reductions (forward + analytical backward), and special math tails.
//!
//! Zero `unsafe` code and zero panics in production paths.

use std::cmp::Ordering;
use std::f64::consts::{FRAC_PI_4, PI};
use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::special_ops::{i0_f64, i1_f64};
use crate::cpu::{
    ensure_float_dtype, materialize_contiguous, read_f64_at, require_cpu_buf, write_f64_at,
};
use crate::dispatch_dropin::{
    DropinChebKind, DropinPredOp, DropinSpecialUnaryOp, QuantileInterp, ScatterReduceMode,
    SegmentReduceMode,
};
use crate::TensorView;

const EULER_GAMMA: f64 = std::f64::consts::EULER_GAMMA;
const AIRY_C1: f64 = 0.355_028_053_887_817_2;
const AIRY_C2: f64 = 0.258_819_403_792_806_8;
const SQRT_PI: f64 = 1.772_453_850_905_516;

// ============================================================================
// Shared Validation & Safe Byte-Level Indexing Helpers
// ============================================================================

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

// ============================================================================
// 1. Predicates: `isfinite`, `isposinf`, `isneginf`, `signbit`
// ============================================================================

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

// ============================================================================
// 2. Broadcasted Logical XOR
// ============================================================================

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

// ============================================================================
// 3. Broadcasted `isclose`
// ============================================================================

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

// ============================================================================
// 4. Order Statistics: `median_dim`, `nanmedian_dim`, `kthvalue_dim`, `mode_dim`
// ============================================================================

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

// ============================================================================
// 5. Quantile / NanQuantile Along Dimension
// ============================================================================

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

// ============================================================================
// 6. NaN-Ignoring Reductions: `nansum` & `nanmean`
// ============================================================================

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

// ============================================================================
// 7. `scatter_reduce` & Exact Analytical `scatter_reduce_backward`
// ============================================================================

pub(crate) fn validate_scatter_reduce(
    input: &TensorView<'_>,
    dim: usize,
    index: &TensorView<'_>,
    src: &TensorView<'_>,
    op: &str,
) -> FireResult<()> {
    ensure_real_scalar_dtype(input.dtype, op)?;
    if input.dtype != src.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: input dtype ({}) must match src dtype ({})",
            input.dtype, src.dtype
        )));
    }
    ensure_index_dtype(index.dtype, op)?;
    validate_dim_or_scalar(input.shape, dim, op)?;

    let rank = input.shape.rank();
    if index.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: index rank {} must match input rank {rank}",
            index.shape.rank()
        )));
    }
    if src.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: src rank {} must match input rank {rank}",
            src.shape.rank()
        )));
    }
    let idx_numel = index.shape.checked_numel()?;
    if idx_numel == 0 {
        return Ok(());
    }
    let in_dims = input.shape.dims();
    let idx_dims = index.shape.dims();
    let src_dims = src.shape.dims();
    for d in 0..rank {
        if d != dim && idx_dims[d] > in_dims[d] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index shape {} exceeds input shape {} at dim {d}",
                index.shape, input.shape
            )));
        }
        if idx_dims[d] > src_dims[d] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index shape {} exceeds src shape {} at dim {d}",
                index.shape, src.shape
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_scatter_reduce_backward(
    grad_out: &TensorView<'_>,
    input: &TensorView<'_>,
    output: &TensorView<'_>,
    dim: usize,
    index: &TensorView<'_>,
    src: &TensorView<'_>,
) -> FireResult<()> {
    ensure_float_dtype(input.dtype, "scatter_reduce_backward")?;
    validate_scatter_reduce(input, dim, index, src, "scatter_reduce_backward")?;
    if grad_out.dtype != input.dtype || output.dtype != input.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "scatter_reduce_backward: dtype mismatch (grad_out={}, output={}, input={})",
            grad_out.dtype, output.dtype, input.dtype
        )));
    }
    if grad_out.shape != input.shape {
        return Err(FireError::ShapeMismatch(format!(
            "scatter_reduce_backward: grad_out shape {} must match input shape {}",
            grad_out.shape, input.shape
        )));
    }
    if output.shape != input.shape {
        return Err(FireError::ShapeMismatch(format!(
            "scatter_reduce_backward: output shape {} must match input shape {}",
            output.shape, input.shape
        )));
    }
    Ok(())
}

#[inline]
fn check_scatter_index(raw: i128, dim_size: usize, dim: usize, op: &str) -> FireResult<usize> {
    if raw < 0 || raw >= (dim_size as i128) {
        return Err(FireError::OutOfBounds(format!(
            "{op}: index {raw} is out of bounds for dim {dim} with size {dim_size}"
        )));
    }
    Ok(raw as usize)
}

#[inline]
fn combine_amax_f64(acc: f64, v: f64) -> f64 {
    if acc.is_nan() || v.is_nan() {
        f64::NAN
    } else if v > acc {
        v
    } else {
        acc
    }
}

#[inline]
fn combine_amin_f64(acc: f64, v: f64) -> f64 {
    if acc.is_nan() || v.is_nan() {
        f64::NAN
    } else if v < acc {
        v
    } else {
        acc
    }
}

/// Computes out-of-place `scatter_reduce(input, dim, index, src, mode, include_self)` on CPU.
pub fn run_scatter_reduce(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    src: TensorView<'_>,
    mode: ScatterReduceMode,
    include_self: bool,
) -> FireResult<PooledCpuBuffer> {
    validate_scatter_reduce(&input, dim, &index, &src, "scatter_reduce")?;
    let idx_buf = require_cpu_buf(&index)?;
    let src_buf = require_cpu_buf(&src)?;
    let mut out = materialize_contiguous(pool, input)?;

    let idx_numel = index.shape.checked_numel()?;
    if idx_numel == 0 {
        return Ok(out);
    }

    let rank = input.shape.rank();
    let in_dim_size = if rank == 0 {
        1
    } else {
        input.shape.dims()[dim]
    };
    if in_dim_size == 0 {
        return Err(FireError::OutOfBounds(format!(
            "scatter_reduce: non-empty index cannot scatter into dim {dim} of size 0"
        )));
    }

    let idx_bytes = idx_buf.as_slice();
    let src_bytes = src_buf.as_slice();
    let in_numel = input.shape.checked_numel()?;
    let dst_bytes = out.as_mut_slice();

    let out_strides = Strides::contiguous(input.shape);
    let out_s = out_strides.as_slice();
    let idx_dims = index.shape.dims();
    let src_s = src.strides.as_slice();

    if input.dtype.is_floating_point() {
        let mut acc = Vec::with_capacity(in_numel);
        for flat in 0..in_numel {
            acc.push(read_f64_at(dst_bytes, input.dtype, flat)?);
        }
        let mut counts = vec![0usize; in_numel];

        for flat in 0..idx_numel {
            let idx_pos = view_elem_offset(&index, flat);
            let raw = read_i128_any(idx_bytes, index.dtype, idx_pos, "scatter_reduce")?;
            let dst_d = check_scatter_index(raw, in_dim_size, dim, "scatter_reduce")?;

            let (dst_elem, src_elem) = if rank == 0 {
                (0usize, src.offset)
            } else {
                let mut rem = flat;
                let mut de = 0usize;
                let mut se = src.offset;
                for d in (0..rank).rev() {
                    let c = rem % idx_dims[d];
                    rem /= idx_dims[d];
                    se += c * src_s[d];
                    de += if d == dim { dst_d } else { c } * out_s[d];
                }
                (de, se)
            };

            let sv = read_f64_at(src_bytes, src.dtype, src_elem)?;
            let c = counts[dst_elem];
            if c == 0 && !include_self {
                acc[dst_elem] = sv;
            } else {
                acc[dst_elem] = match mode {
                    ScatterReduceMode::Sum | ScatterReduceMode::Mean => acc[dst_elem] + sv,
                    ScatterReduceMode::Prod => acc[dst_elem] * sv,
                    ScatterReduceMode::Amax => combine_amax_f64(acc[dst_elem], sv),
                    ScatterReduceMode::Amin => combine_amin_f64(acc[dst_elem], sv),
                };
            }
            counts[dst_elem] = c + 1;
        }

        if mode == ScatterReduceMode::Mean {
            for (slot, &c) in acc.iter_mut().zip(counts.iter()) {
                if c > 0 {
                    let denom = c + usize::from(include_self);
                    *slot /= denom as f64;
                }
            }
        }
        for (flat, &v) in acc.iter().enumerate() {
            write_f64_at(dst_bytes, input.dtype, flat, v)?;
        }
    } else {
        let mut acc = Vec::with_capacity(in_numel);
        for flat in 0..in_numel {
            acc.push(read_i128_any(
                dst_bytes,
                input.dtype,
                flat,
                "scatter_reduce",
            )?);
        }
        let mut counts = vec![0usize; in_numel];

        for flat in 0..idx_numel {
            let idx_pos = view_elem_offset(&index, flat);
            let raw = read_i128_any(idx_bytes, index.dtype, idx_pos, "scatter_reduce")?;
            let dst_d = check_scatter_index(raw, in_dim_size, dim, "scatter_reduce")?;

            let (dst_elem, src_elem) = if rank == 0 {
                (0usize, src.offset)
            } else {
                let mut rem = flat;
                let mut de = 0usize;
                let mut se = src.offset;
                for d in (0..rank).rev() {
                    let c = rem % idx_dims[d];
                    rem /= idx_dims[d];
                    se += c * src_s[d];
                    de += if d == dim { dst_d } else { c } * out_s[d];
                }
                (de, se)
            };

            let sv = read_i128_any(src_bytes, src.dtype, src_elem, "scatter_reduce")?;
            let c = counts[dst_elem];
            if c == 0 && !include_self {
                acc[dst_elem] = sv;
            } else {
                acc[dst_elem] = match mode {
                    ScatterReduceMode::Sum | ScatterReduceMode::Mean => {
                        acc[dst_elem].wrapping_add(sv)
                    }
                    ScatterReduceMode::Prod => acc[dst_elem].wrapping_mul(sv),
                    ScatterReduceMode::Amax => acc[dst_elem].max(sv),
                    ScatterReduceMode::Amin => acc[dst_elem].min(sv),
                };
            }
            counts[dst_elem] = c + 1;
        }

        if mode == ScatterReduceMode::Mean {
            for (slot, &c) in acc.iter_mut().zip(counts.iter()) {
                if c > 0 {
                    let denom = (c + usize::from(include_self)) as i128;
                    *slot /= denom;
                }
            }
        }
        for (flat, &v) in acc.iter().enumerate() {
            write_i128_any(dst_bytes, input.dtype, flat, v, "scatter_reduce")?;
        }
    }
    Ok(out)
}

/// Computes exact analytical `(grad_input, grad_src)` for `scatter_reduce` on CPU,
/// handling `include_self`, zero factors in `Prod` without division-by-zero, and equal tie-splitting
/// in `Amax`/`Amin`.
#[allow(clippy::too_many_arguments)]
pub fn run_scatter_reduce_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    input: TensorView<'_>,
    output: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    src: TensorView<'_>,
    mode: ScatterReduceMode,
    include_self: bool,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)> {
    validate_scatter_reduce_backward(&grad_out, &input, &output, dim, &index, &src)?;
    let dtype = input.dtype;
    let in_numel = input.shape.checked_numel()?;
    let src_numel = src.shape.checked_numel()?;
    let idx_numel = index.shape.checked_numel()?;

    let mut grad_in_buf = materialize_contiguous(pool, grad_out)?;
    let mut grad_src_buf = pool.alloc_zeroed(checked_out_bytes(
        src_numel,
        dtype,
        "scatter_reduce_backward",
    )?)?;

    let is_extrema = matches!(mode, ScatterReduceMode::Amax | ScatterReduceMode::Amin);
    if idx_numel == 0 {
        if is_extrema && in_numel > 0 {
            let out_mat = materialize_contiguous(pool, output)?;
            let out_bytes = out_mat.as_slice();
            let gi_dst = grad_in_buf.as_mut_slice();
            for flat in 0..in_numel {
                if read_f64_at(out_bytes, dtype, flat)?.is_nan() {
                    write_f64_at(gi_dst, dtype, flat, f64::NAN)?;
                }
            }
        }
        return Ok((grad_in_buf, grad_src_buf));
    }

    let rank = input.shape.rank();
    let in_dim_size = if rank == 0 {
        1
    } else {
        input.shape.dims()[dim]
    };
    if in_dim_size == 0 {
        return Err(FireError::OutOfBounds(format!(
            "scatter_reduce_backward: non-empty index cannot scatter into dim {dim} of size 0"
        )));
    }

    let g_mat = materialize_contiguous(pool, grad_out)?;
    let in_mat = materialize_contiguous(pool, input)?;
    let out_mat = materialize_contiguous(pool, output)?;
    let idx_mat = materialize_contiguous(pool, index)?;
    let src_mat = materialize_contiguous(pool, src)?;

    let g_bytes = g_mat.as_slice();
    let in_bytes = in_mat.as_slice();
    let out_bytes = out_mat.as_slice();
    let idx_bytes = idx_mat.as_slice();
    let src_bytes = src_mat.as_slice();

    let in_strides = Strides::contiguous(input.shape);
    let idx_strides = Strides::contiguous(index.shape);
    let src_strides = Strides::contiguous(src.shape);
    let in_s = in_strides.as_slice();
    let idx_s = idx_strides.as_slice();
    let src_s = src_strides.as_slice();
    let idx_dims = index.shape.dims();

    let mut grad_in_f64 = Vec::with_capacity(in_numel);
    for flat in 0..in_numel {
        let g = read_f64_at(g_bytes, dtype, flat)?;
        if is_extrema && read_f64_at(out_bytes, dtype, flat)?.is_nan() {
            grad_in_f64.push(f64::NAN);
        } else {
            grad_in_f64.push(g);
        }
    }
    let mut grad_src_f64 = vec![0.0f64; src_numel];

    let slices_idx: usize = if rank == 0 {
        1
    } else {
        idx_dims
            .iter()
            .enumerate()
            .filter(|&(d, _)| d != dim)
            .map(|(_, &sz)| sz)
            .product()
    };
    let idx_dim_len = if rank == 0 { 1 } else { idx_dims[dim] };
    let in_dim_stride = if rank == 0 { 1 } else { in_s[dim] };
    let idx_dim_stride = if rank == 0 { 1 } else { idx_s[dim] };
    let src_dim_stride = if rank == 0 { 1 } else { src_s[dim] };

    let mut slice_counts = vec![0usize; in_dim_size];
    let mut slice_ties = vec![0usize; in_dim_size];
    let mut slice_zeros = vec![0usize; in_dim_size];
    let mut slice_nz_prod = vec![1.0f64; in_dim_size];
    let mut slice_dst_d = vec![0usize; idx_dim_len];
    let mut slice_src_v = vec![0.0f64; idx_dim_len];

    for sid in 0..slices_idx {
        let (in_base, idx_base, src_base) = if rank == 0 {
            (0usize, 0usize, 0usize)
        } else {
            let mut rem = sid;
            let mut ib = 0usize;
            let mut kb = 0usize;
            let mut sb = 0usize;
            for d in (0..rank).rev() {
                if d == dim {
                    continue;
                }
                let sz = idx_dims[d];
                let c = rem % sz;
                rem /= sz;
                ib += c * in_s[d];
                kb += c * idx_s[d];
                sb += c * src_s[d];
            }
            (ib, kb, sb)
        };

        slice_counts.fill(0);
        if matches!(mode, ScatterReduceMode::Amax | ScatterReduceMode::Amin) {
            slice_ties.fill(0);
        } else if mode == ScatterReduceMode::Prod {
            slice_zeros.fill(0);
            slice_nz_prod.fill(1.0);
        }

        // Pass A: validate indices and collect per-slot statistics for this independent slice.
        for k in 0..idx_dim_len {
            let raw = read_i128_any(
                idx_bytes,
                index.dtype,
                idx_base + k * idx_dim_stride,
                "scatter_reduce_backward",
            )?;
            let dst_d = check_scatter_index(raw, in_dim_size, dim, "scatter_reduce_backward")?;
            slice_dst_d[k] = dst_d;
            slice_counts[dst_d] += 1;

            let sv = read_f64_at(src_bytes, dtype, src_base + k * src_dim_stride)?;
            slice_src_v[k] = sv;
            match mode {
                ScatterReduceMode::Amax | ScatterReduceMode::Amin => {
                    let ov = read_f64_at(out_bytes, dtype, in_base + dst_d * in_dim_stride)?;
                    if sv == ov {
                        slice_ties[dst_d] += 1;
                    }
                }
                ScatterReduceMode::Prod => {
                    if sv == 0.0 {
                        slice_zeros[dst_d] += 1;
                    } else {
                        slice_nz_prod[dst_d] *= sv;
                    }
                }
                ScatterReduceMode::Sum | ScatterReduceMode::Mean => {}
            }
        }

        // Pass B: finalize `grad_input` for every touched slot in this slice.
        for dst_d in 0..in_dim_size {
            let c = slice_counts[dst_d];
            if c == 0 {
                continue;
            }
            let dst_pos = in_base + dst_d * in_dim_stride;
            let g = read_f64_at(g_bytes, dtype, dst_pos)?;
            match mode {
                ScatterReduceMode::Sum => {
                    if !include_self {
                        grad_in_f64[dst_pos] = 0.0;
                    }
                }
                ScatterReduceMode::Mean => {
                    if include_self {
                        grad_in_f64[dst_pos] = g / ((c + 1) as f64);
                    } else {
                        grad_in_f64[dst_pos] = 0.0;
                    }
                }
                ScatterReduceMode::Amax | ScatterReduceMode::Amin => {
                    if include_self {
                        let iv = read_f64_at(in_bytes, dtype, dst_pos)?;
                        let ov = read_f64_at(out_bytes, dtype, dst_pos)?;
                        if ov.is_nan() {
                            grad_in_f64[dst_pos] = f64::NAN;
                        } else {
                            if iv == ov {
                                slice_ties[dst_d] += 1;
                            }
                            let tc = slice_ties[dst_d];
                            grad_in_f64[dst_pos] = if iv == ov && tc > 0 {
                                g / (tc as f64)
                            } else {
                                0.0
                            };
                        }
                    } else {
                        grad_in_f64[dst_pos] = 0.0;
                    }
                }
                ScatterReduceMode::Prod => {
                    if include_self {
                        let iv = read_f64_at(in_bytes, dtype, dst_pos)?;
                        if iv == 0.0 {
                            slice_zeros[dst_d] += 1;
                        } else {
                            slice_nz_prod[dst_d] *= iv;
                        }
                        let nzp = slice_nz_prod[dst_d];
                        let zc = slice_zeros[dst_d];
                        let prod_other = if nzp.is_finite() && iv.is_finite() {
                            if iv == 0.0 {
                                if zc == 1 {
                                    nzp
                                } else {
                                    0.0
                                }
                            } else if zc > 0 {
                                0.0
                            } else {
                                nzp / iv
                            }
                        } else {
                            let mut p = 1.0f64;
                            for k in 0..idx_dim_len {
                                if slice_dst_d[k] == dst_d {
                                    p *= slice_src_v[k];
                                }
                            }
                            p
                        };
                        grad_in_f64[dst_pos] = g * prod_other;
                    } else {
                        grad_in_f64[dst_pos] = 0.0;
                    }
                }
            }
        }

        // Pass C: compute `grad_src` for every scattered element in this slice.
        for k in 0..idx_dim_len {
            let dst_d = slice_dst_d[k];
            let dst_pos = in_base + dst_d * in_dim_stride;
            let src_pos = src_base + k * src_dim_stride;
            let g = read_f64_at(g_bytes, dtype, dst_pos)?;
            grad_src_f64[src_pos] = match mode {
                ScatterReduceMode::Sum => g,
                ScatterReduceMode::Mean => {
                    let denom = slice_counts[dst_d] + usize::from(include_self);
                    g / (denom as f64)
                }
                ScatterReduceMode::Amax | ScatterReduceMode::Amin => {
                    let sv = slice_src_v[k];
                    let ov = read_f64_at(out_bytes, dtype, dst_pos)?;
                    if ov.is_nan() {
                        f64::NAN
                    } else {
                        let tc = slice_ties[dst_d];
                        if sv == ov && tc > 0 {
                            g / (tc as f64)
                        } else {
                            0.0
                        }
                    }
                }
                ScatterReduceMode::Prod => {
                    let sv = slice_src_v[k];
                    let nzp = slice_nz_prod[dst_d];
                    let zc = slice_zeros[dst_d];
                    let prod_other = if nzp.is_finite() && sv.is_finite() {
                        if sv == 0.0 {
                            if zc == 1 {
                                nzp
                            } else {
                                0.0
                            }
                        } else if zc > 0 {
                            0.0
                        } else {
                            nzp / sv
                        }
                    } else {
                        let mut p = if include_self {
                            read_f64_at(in_bytes, dtype, dst_pos)?
                        } else {
                            1.0
                        };
                        for j in 0..idx_dim_len {
                            if j != k && slice_dst_d[j] == dst_d {
                                p *= slice_src_v[j];
                            }
                        }
                        p
                    };
                    g * prod_other
                }
            };
        }
    }

    let gi_dst = grad_in_buf.as_mut_slice();
    for (flat, &v) in grad_in_f64.iter().enumerate() {
        write_f64_at(gi_dst, dtype, flat, v)?;
    }
    let gs_dst = grad_src_buf.as_mut_slice();
    for (flat, &v) in grad_src_f64.iter().enumerate() {
        write_f64_at(gs_dst, dtype, flat, v)?;
    }
    Ok((grad_in_buf, grad_src_buf))
}

// ============================================================================
// 8. `segment_reduce` & Exact Analytical `segment_reduce_backward`
// ============================================================================

pub(crate) fn validate_segment_reduce(
    data: &TensorView<'_>,
    lengths: &[usize],
    axis: usize,
    mode: SegmentReduceMode,
    op: &str,
) -> FireResult<Shape> {
    if mode == SegmentReduceMode::Mean {
        ensure_float_dtype(data.dtype, op)?;
    } else {
        ensure_real_scalar_dtype(data.dtype, op)?;
    }
    let rank = data.shape.rank();
    if rank == 0 || axis >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: axis {axis} out of range for shape {}",
            data.shape
        )));
    }
    let total_len = lengths
        .iter()
        .try_fold(0usize, |acc, &l| acc.checked_add(l))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("{op}: sum of lengths overflows usize"))
        })?;
    let axis_len = data.shape.dims()[axis];
    if total_len != axis_len {
        return Err(FireError::InvalidArgument(format!(
            "{op}: sum of lengths ({total_len}) must equal data.shape[{axis}] ({axis_len})"
        )));
    }
    let mut out_dims = data.shape.dims().to_vec();
    out_dims[axis] = lengths.len();
    Shape::try_new(&out_dims)
}

pub(crate) fn validate_segment_reduce_backward(
    grad_out: &TensorView<'_>,
    data: &TensorView<'_>,
    output: &TensorView<'_>,
    lengths: &[usize],
    axis: usize,
    mode: SegmentReduceMode,
) -> FireResult<Shape> {
    ensure_float_dtype(data.dtype, "segment_reduce_backward")?;
    let out_shape = validate_segment_reduce(data, lengths, axis, mode, "segment_reduce_backward")?;
    if grad_out.dtype != data.dtype || output.dtype != data.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "segment_reduce_backward: dtype mismatch (grad_out={}, output={}, data={})",
            grad_out.dtype, output.dtype, data.dtype
        )));
    }
    if grad_out.shape != &out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "segment_reduce_backward: grad_out shape {} must match expected {out_shape}",
            grad_out.shape
        )));
    }
    if output.shape != &out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "segment_reduce_backward: output shape {} must match expected {out_shape}",
            output.shape
        )));
    }
    Ok(out_shape)
}

#[inline]
pub(crate) fn empty_segment_value_f64(mode: SegmentReduceMode, initial: Option<f64>) -> f64 {
    if let Some(v) = initial {
        return v;
    }
    match mode {
        SegmentReduceMode::Sum => 0.0,
        SegmentReduceMode::Prod => 1.0,
        SegmentReduceMode::Mean => f64::NAN,
        SegmentReduceMode::Max => f64::NEG_INFINITY,
        SegmentReduceMode::Min => f64::INFINITY,
    }
}

#[inline]
pub(crate) fn empty_segment_value_i64(
    mode: SegmentReduceMode,
    dtype: DType,
    initial: Option<f64>,
) -> i64 {
    if let Some(v) = initial {
        return v as i64;
    }
    match mode {
        SegmentReduceMode::Sum => 0,
        SegmentReduceMode::Prod => 1,
        SegmentReduceMode::Mean => 0,
        SegmentReduceMode::Max => match dtype {
            DType::I8 => i64::from(i8::MIN),
            DType::I16 => i64::from(i16::MIN),
            DType::U8 | DType::U16 | DType::U32 | DType::U64 | DType::Bool => 0,
            DType::I32 => i64::from(i32::MIN),
            DType::I64 => i64::MIN,
            _ => i64::MIN,
        },
        SegmentReduceMode::Min => match dtype {
            DType::I8 => i64::from(i8::MAX),
            DType::I16 => i64::from(i16::MAX),
            DType::U8 => i64::from(u8::MAX),
            DType::U16 => i64::from(u16::MAX),
            DType::U32 => i64::from(u32::MAX),
            DType::U64 => u64::MAX as i64,
            DType::I32 => i64::from(i32::MAX),
            DType::I64 => i64::MAX,
            DType::Bool => 1,
            _ => i64::MAX,
        },
    }
}

#[inline]
fn empty_segment_value_i128(mode: SegmentReduceMode, dtype: DType, initial: Option<f64>) -> i128 {
    if let Some(v) = initial {
        return if dtype == DType::U64 && v >= 0.0 {
            i128::from(v as u64)
        } else {
            v as i128
        };
    }
    match mode {
        SegmentReduceMode::Sum => 0,
        SegmentReduceMode::Prod => 1,
        SegmentReduceMode::Mean => 0,
        SegmentReduceMode::Max => match dtype {
            DType::I8 => i128::from(i8::MIN),
            DType::I16 => i128::from(i16::MIN),
            DType::I32 => i128::from(i32::MIN),
            DType::I64 => i128::from(i64::MIN),
            DType::U8 | DType::U16 | DType::U32 | DType::U64 | DType::Bool => 0,
            _ => i128::from(i64::MIN),
        },
        SegmentReduceMode::Min => match dtype {
            DType::I8 => i128::from(i8::MAX),
            DType::I16 => i128::from(i16::MAX),
            DType::I32 => i128::from(i32::MAX),
            DType::I64 => i128::from(i64::MAX),
            DType::U8 => i128::from(u8::MAX),
            DType::U16 => i128::from(u16::MAX),
            DType::U32 => i128::from(u32::MAX),
            DType::U64 => i128::from(u64::MAX),
            DType::Bool => 1,
            _ => i128::from(i64::MAX),
        },
    }
}

/// Computes ragged `segment_reduce(data, lengths, axis, mode, initial)` on CPU.
pub fn run_segment_reduce(
    pool: &Arc<CpuSlabPool>,
    data: TensorView<'_>,
    lengths: &[usize],
    axis: usize,
    mode: SegmentReduceMode,
    initial: Option<f64>,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_segment_reduce(&data, lengths, axis, mode, "segment_reduce")?;
    let src_buf = require_cpu_buf(&data)?;
    let out_numel = out_shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(out_numel, data.dtype, "segment_reduce")?)?;
    if out_numel == 0 {
        return Ok((out_shape, out));
    }

    let (outer, _, inner) = axis_layout(data.shape, axis);
    let num_segs = lengths.len();
    let dim_stride = data.strides.as_slice()[axis];
    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();

    let mut offsets = Vec::with_capacity(num_segs);
    let mut running = 0usize;
    for &len in lengths {
        offsets.push(running);
        running += len;
    }

    if data.dtype.is_floating_point() {
        let init_q = initial.map(|v| quantize_to_dtype_f64(v, data.dtype));
        let empty_val = empty_segment_value_f64(mode, init_q);
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(data.shape, data.strides, data.offset, axis, o, i);
                for s in 0..num_segs {
                    let len = lengths[s];
                    let off = offsets[s];
                    let res = if len == 0 {
                        empty_val
                    } else {
                        match mode {
                            SegmentReduceMode::Sum => {
                                let mut acc = init_q.unwrap_or(0.0);
                                for k in 0..len {
                                    acc += read_f64_at(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                    )?;
                                }
                                acc
                            }
                            SegmentReduceMode::Prod => {
                                let mut acc = init_q.unwrap_or(1.0);
                                for k in 0..len {
                                    acc *= read_f64_at(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                    )?;
                                }
                                acc
                            }
                            SegmentReduceMode::Mean => {
                                let mut acc = init_q.unwrap_or(0.0);
                                for k in 0..len {
                                    acc += read_f64_at(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                    )?;
                                }
                                acc / (len as f64)
                            }
                            SegmentReduceMode::Max => {
                                let mut acc = init_q.unwrap_or(f64::NEG_INFINITY);
                                for k in 0..len {
                                    let v = read_f64_at(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                    )?;
                                    acc = combine_amax_f64(acc, v);
                                }
                                acc
                            }
                            SegmentReduceMode::Min => {
                                let mut acc = init_q.unwrap_or(f64::INFINITY);
                                for k in 0..len {
                                    let v = read_f64_at(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                    )?;
                                    acc = combine_amin_f64(acc, v);
                                }
                                acc
                            }
                        }
                    };
                    write_f64_at(dst_bytes, data.dtype, (o * num_segs + s) * inner + i, res)?;
                }
            }
        }
    } else {
        let empty_val = empty_segment_value_i128(mode, data.dtype, initial);
        let init_i = initial.map(|v| {
            if data.dtype == DType::U64 && v >= 0.0 {
                i128::from(v as u64)
            } else {
                v as i128
            }
        });
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(data.shape, data.strides, data.offset, axis, o, i);
                for s in 0..num_segs {
                    let len = lengths[s];
                    let off = offsets[s];
                    let res = if len == 0 {
                        empty_val
                    } else {
                        match mode {
                            SegmentReduceMode::Sum => {
                                let mut acc = init_i.unwrap_or(0);
                                for k in 0..len {
                                    let v = read_i128_any(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                        "segment_reduce",
                                    )?;
                                    acc = acc.wrapping_add(v);
                                }
                                acc
                            }
                            SegmentReduceMode::Prod => {
                                let mut acc = init_i.unwrap_or(1);
                                for k in 0..len {
                                    let v = read_i128_any(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                        "segment_reduce",
                                    )?;
                                    acc = acc.wrapping_mul(v);
                                }
                                acc
                            }
                            SegmentReduceMode::Mean => 0,
                            SegmentReduceMode::Max => {
                                let mut acc = init_i.unwrap_or(i128::MIN);
                                for k in 0..len {
                                    let v = read_i128_any(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                        "segment_reduce",
                                    )?;
                                    if v > acc {
                                        acc = v;
                                    }
                                }
                                acc
                            }
                            SegmentReduceMode::Min => {
                                let mut acc = init_i.unwrap_or(i128::MAX);
                                for k in 0..len {
                                    let v = read_i128_any(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                        "segment_reduce",
                                    )?;
                                    if v < acc {
                                        acc = v;
                                    }
                                }
                                acc
                            }
                        }
                    };
                    write_i128_any(
                        dst_bytes,
                        data.dtype,
                        (o * num_segs + s) * inner + i,
                        res,
                        "segment_reduce",
                    )?;
                }
            }
        }
    }
    Ok((out_shape, out))
}

/// Computes exact analytical `grad_data` for `segment_reduce` on CPU.
#[allow(clippy::too_many_arguments)]
pub fn run_segment_reduce_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    data: TensorView<'_>,
    output: TensorView<'_>,
    lengths: &[usize],
    axis: usize,
    mode: SegmentReduceMode,
    initial: Option<f64>,
) -> FireResult<PooledCpuBuffer> {
    let _out_shape =
        validate_segment_reduce_backward(&grad_out, &data, &output, lengths, axis, mode)?;
    let dtype = data.dtype;
    let data_numel = data.shape.checked_numel()?;
    let mut grad_data = pool.alloc_zeroed(checked_out_bytes(
        data_numel,
        dtype,
        "segment_reduce_backward",
    )?)?;
    if data_numel == 0 {
        return Ok(grad_data);
    }

    let g_mat = materialize_contiguous(pool, grad_out)?;
    let d_mat = materialize_contiguous(pool, data)?;
    let o_mat = materialize_contiguous(pool, output)?;
    let g_bytes = g_mat.as_slice();
    let d_bytes = d_mat.as_slice();
    let o_bytes = o_mat.as_slice();
    let gd_bytes = grad_data.as_mut_slice();

    let (outer, axis_len, inner) = axis_layout(data.shape, axis);
    let num_segs = lengths.len();
    let init_q = initial.map(|v| quantize_to_dtype_f64(v, dtype));

    let mut offsets = Vec::with_capacity(num_segs);
    let mut running = 0usize;
    for &len in lengths {
        offsets.push(running);
        running += len;
    }

    let mut seg_vals = Vec::new();
    for o in 0..outer {
        for i in 0..inner {
            for s in 0..num_segs {
                let len = lengths[s];
                if len == 0 {
                    continue;
                }
                let off = offsets[s];
                let out_pos = (o * num_segs + s) * inner + i;
                let g = read_f64_at(g_bytes, dtype, out_pos)?;
                let ov = read_f64_at(o_bytes, dtype, out_pos)?;

                match mode {
                    SegmentReduceMode::Sum => {
                        for k in 0..len {
                            let d_pos = (o * axis_len + off + k) * inner + i;
                            write_f64_at(gd_bytes, dtype, d_pos, g)?;
                        }
                    }
                    SegmentReduceMode::Mean => {
                        let g_scaled = g / (len as f64);
                        for k in 0..len {
                            let d_pos = (o * axis_len + off + k) * inner + i;
                            write_f64_at(gd_bytes, dtype, d_pos, g_scaled)?;
                        }
                    }
                    SegmentReduceMode::Max | SegmentReduceMode::Min => {
                        seg_vals.clear();
                        let matches_out = |v: f64| (v.is_nan() && ov.is_nan()) || (v == ov);
                        let mut ties = usize::from(init_q.is_some_and(matches_out));
                        for k in 0..len {
                            let d_pos = (o * axis_len + off + k) * inner + i;
                            let v = read_f64_at(d_bytes, dtype, d_pos)?;
                            seg_vals.push(v);
                            if matches_out(v) {
                                ties += 1;
                            }
                        }
                        let share = if ties > 0 { g / (ties as f64) } else { 0.0 };
                        for (k, &v) in seg_vals.iter().enumerate() {
                            let d_pos = (o * axis_len + off + k) * inner + i;
                            let grad_val = if matches_out(v) && ties > 0 {
                                share
                            } else {
                                0.0
                            };
                            write_f64_at(gd_bytes, dtype, d_pos, grad_val)?;
                        }
                    }
                    SegmentReduceMode::Prod => {
                        seg_vals.clear();
                        let init_val = init_q.unwrap_or(1.0);
                        let mut zero_cnt = usize::from(init_val == 0.0);
                        let mut nz_prod = if init_val == 0.0 { 1.0 } else { init_val };
                        for k in 0..len {
                            let d_pos = (o * axis_len + off + k) * inner + i;
                            let v = read_f64_at(d_bytes, dtype, d_pos)?;
                            seg_vals.push(v);
                            if v == 0.0 {
                                zero_cnt += 1;
                            } else {
                                nz_prod *= v;
                            }
                        }
                        for (k, &v) in seg_vals.iter().enumerate() {
                            let prod_other = if nz_prod.is_finite() && v.is_finite() {
                                if v == 0.0 {
                                    if zero_cnt == 1 {
                                        nz_prod
                                    } else {
                                        0.0
                                    }
                                } else if zero_cnt > 0 {
                                    0.0
                                } else {
                                    nz_prod / v
                                }
                            } else {
                                let mut p = init_val;
                                for (j, &vj) in seg_vals.iter().enumerate() {
                                    if j != k {
                                        p *= vj;
                                    }
                                }
                                p
                            };
                            let d_pos = (o * axis_len + off + k) * inner + i;
                            write_f64_at(gd_bytes, dtype, d_pos, g * prod_other)?;
                        }
                    }
                }
            }
        }
    }
    Ok(grad_data)
}

// ============================================================================
// 9. Special Math Tails: Modified Bessel I0/I1/K0/K1/K0e/K1e, Spherical J0, Airy Ai
// ============================================================================

/// Exact double-precision `K_0(x)` for `0 < x <= 2.0` via Maclaurin-harmonic series.
#[inline]
fn k0_small_f64(x: f64) -> f64 {
    let t = 0.25 * x * x;
    let mut term = 1.0;
    let mut h_k = 0.0;
    let mut sum = 0.0;
    for k in 1..=30usize {
        let kf = k as f64;
        term *= t / (kf * kf);
        h_k += 1.0 / kf;
        let contrib = h_k * term;
        let next = sum + contrib;
        if next == sum {
            break;
        }
        sum = next;
    }
    -((0.5 * x).ln() + EULER_GAMMA) * i0_f64(x) + sum
}

/// Exact double-precision `K_1(x)` for `0 < x <= 2.0` via Maclaurin-harmonic series.
#[inline]
fn k1_small_f64(x: f64) -> f64 {
    let t = 0.25 * x * x;
    let mut term = 1.0;
    let mut h_k = 0.0;
    let mut sum = 1.0; // k = 0: (H_0 + H_1) * 1 / (0! 1!) = 1.0
    for k in 1..=30usize {
        let kf = k as f64;
        h_k += 1.0 / kf;
        let h_kp1 = h_k + 1.0 / (kf + 1.0);
        term *= t / (kf * (kf + 1.0));
        let contrib = (h_k + h_kp1) * term;
        let next = sum + contrib;
        if next == sum {
            break;
        }
        sum = next;
    }
    (1.0 / x) + ((0.5 * x).ln() + EULER_GAMMA) * i1_f64(x) - 0.25 * x * sum
}

/// Exact double-precision `e^x * K_0(x)` for `x >= 2.0` via exponentially convergent
/// trapezoidal quadrature of the Gaussian-damped integral representation (`< 1e-15` rel error).
#[inline]
fn k0e_large_f64(x: f64) -> f64 {
    const H: f64 = 0.25;
    let mut sum = 0.5f64;
    for k in 1..=26usize {
        let u = (k as f64) * H;
        let u2 = u * u;
        let w = (-u2).exp();
        sum += w / (1.0 + (0.5 * u2) / x).sqrt();
    }
    (2.0f64.sqrt() / x.sqrt()) * H * sum
}

/// Exact double-precision `e^x * K_1(x)` for `x >= 2.0` via exponentially convergent
/// trapezoidal quadrature of the Gaussian-damped integral representation (`< 1e-15` rel error).
#[inline]
fn k1e_large_f64(x: f64) -> f64 {
    const H: f64 = 0.25;
    let mut sum = 0.5f64;
    for k in 1..=26usize {
        let u = (k as f64) * H;
        let u2 = u * u;
        let w = (-u2).exp();
        sum += w * (1.0 + u2 / x) / (1.0 + (0.5 * u2) / x).sqrt();
    }
    (2.0f64.sqrt() / x.sqrt()) * H * sum
}

/// Modified Bessel function of the second kind, order 0: `K_0(x)`.
#[inline]
pub fn modified_bessel_k0_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x <= 2.0 {
        k0_small_f64(x)
    } else if x > 745.0 {
        0.0
    } else {
        (-x).exp() * k0e_large_f64(x)
    }
}

/// Modified Bessel function of the second kind, order 1: `K_1(x)`.
#[inline]
pub fn modified_bessel_k1_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x <= 2.0 {
        k1_small_f64(x)
    } else if x > 745.0 {
        0.0
    } else {
        (-x).exp() * k1e_large_f64(x)
    }
}

/// Exponentially scaled modified Bessel function of the second kind, order 0: `e^x K_0(x)`.
#[inline]
pub fn scaled_modified_bessel_k0_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x <= 2.0 {
        x.exp() * k0_small_f64(x)
    } else {
        k0e_large_f64(x)
    }
}

/// Exponentially scaled modified Bessel function of the second kind, order 1: `e^x K_1(x)`.
#[inline]
pub fn scaled_modified_bessel_k1_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x <= 2.0 {
        x.exp() * k1_small_f64(x)
    } else {
        k1e_large_f64(x)
    }
}

/// Spherical Bessel function of the first kind, order 0: `j_0(x) = sin(x) / x` (`j_0(0) = 1`).
#[inline]
pub fn spherical_bessel_j0_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x == 0.0 {
        return 1.0;
    }
    let ax = x.abs();
    if ax < 1.0e-4 {
        let x2 = x * x;
        1.0 - x2 / 6.0 + (x2 * x2) / 120.0
    } else {
        x.sin() / x
    }
}

/// Airy function of the first kind `Ai(x)` accurate to `< 1e-10` across all `f64`.
#[inline]
pub fn airy_ai_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    if x >= 2.0 {
        // Exact all-positive integral from Ai(x) = (1/pi)*sqrt(x/3)*K_{1/3}(zeta), zero cancellation.
        let sqrt_x = x.sqrt();
        let zeta = (2.0 / 3.0) * x * sqrt_x;
        if zeta > 745.0 {
            return 0.0;
        }
        const H: f64 = 0.25;
        let inv_sqrt_2z = 1.0 / (2.0 * zeta).sqrt();
        let mut sum = 0.5f64;
        for k in 1..=26usize {
            let u = (k as f64) * H;
            let u2 = u * u;
            let s = u * inv_sqrt_2z;
            let root = (1.0 + s * s).sqrt();
            let r = (s + root).cbrt();
            let r2 = r * r;
            let cosh_23 = 0.5 * (r2 + 1.0 / r2);
            sum += (-u2).exp() * cosh_23 / root;
        }
        return ((-zeta).exp() / (PI * sqrt_x.sqrt())) * H * sum;
    }
    if x >= -6.8 {
        // Exact Maclaurin series Ai(x) = c1 * f(x) - c2 * g(x) (safe in f64 on [-6.8, 2.0)).
        let x3 = x * x * x;
        let mut f_term = 1.0;
        let mut g_term = x;
        let mut sum = AIRY_C1 * f_term - AIRY_C2 * g_term;
        for k in 1..=80usize {
            let k3 = (3 * k) as f64;
            f_term *= x3 / ((k3 - 1.0) * k3);
            g_term *= x3 / (k3 * (k3 + 1.0));
            let delta = AIRY_C1 * f_term - AIRY_C2 * g_term;
            let next = sum + delta;
            if next == sum && f_term.abs() < 1e-18 && g_term.abs() < 1e-18 {
                break;
            }
            sum = next;
        }
        return sum;
    }
    // Oscillatory asymptotic expansion for x < -5.5 (DLMF 9.7.9).
    let z = -x;
    let sqrt_z = z.sqrt();
    let zeta = (2.0 / 3.0) * z * sqrt_z;
    let inv_zeta = 1.0 / zeta;
    let mut p_sum = 1.0f64;
    let mut q_sum = 0.0f64;
    let mut term = 1.0f64;
    let mut prev_abs = f64::INFINITY;
    for k in 1..=40usize {
        let kf = k as f64;
        let next_term = term * ((6.0 * kf - 5.0) * (6.0 * kf - 1.0)) / (72.0 * kf) * inv_zeta;
        let abs_nt = next_term.abs();
        if abs_nt > prev_abs {
            break;
        }
        prev_abs = abs_nt;
        term = next_term;
        let m = k / 2;
        let sign = if (m & 1) == 0 { 1.0 } else { -1.0 };
        if (k & 1) == 0 {
            p_sum += sign * term;
        } else {
            q_sum += sign * term;
        }
        if abs_nt <= 1e-16 {
            break;
        }
    }
    let phase = zeta + FRAC_PI_4;
    (phase.sin() * p_sum - phase.cos() * q_sum) / (SQRT_PI * sqrt_z.sqrt())
}

/// Derivative of the Airy function of the first kind `Ai'(x)` accurate to `< 2e-12` across `f64`.
#[inline]
pub fn airy_ai_prime_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    if x >= 2.0 {
        // Exact all-positive integral from Ai'(x) = -(x / (pi * sqrt(3))) * K_{2/3}(zeta).
        let sqrt_x = x.sqrt();
        let zeta = (2.0 / 3.0) * x * sqrt_x;
        if zeta > 745.0 {
            return 0.0;
        }
        const H: f64 = 0.25;
        let inv_sqrt_2z = 1.0 / (2.0 * zeta).sqrt();
        let mut sum = 0.5f64;
        for k in 1..=26usize {
            let u = (k as f64) * H;
            let u2 = u * u;
            let s = u * inv_sqrt_2z;
            let root = (1.0 + s * s).sqrt();
            let r = (s + root).cbrt();
            let r2 = r * r;
            let r4 = r2 * r2;
            let cosh_43 = 0.5 * (r4 + 1.0 / r4);
            sum += (-u2).exp() * cosh_43 / root;
        }
        return -(sqrt_x.sqrt() * (-zeta).exp() / PI) * H * sum;
    }
    if x >= -6.8 {
        // Term-by-term derivative of the Maclaurin series Ai'(x) = c1 * f'(x) - c2 * g'(x).
        let x3 = x * x * x;
        let mut fp_term = 0.5 * x * x;
        let mut gp_term = 1.0;
        let mut sum = AIRY_C1 * fp_term - AIRY_C2 * gp_term;
        for k in 1..=90usize {
            let k3 = (3 * k) as f64;
            fp_term *= x3 / (k3 * (k3 + 2.0));
            gp_term *= x3 / ((k3 - 2.0) * k3);
            let delta = AIRY_C1 * fp_term - AIRY_C2 * gp_term;
            let next = sum + delta;
            if next == sum && fp_term.abs() < 1e-18 && gp_term.abs() < 1e-18 {
                break;
            }
            sum = next;
        }
        return sum;
    }
    // Oscillatory asymptotic expansion for x < -6.8 (DLMF 9.7.10).
    let z = -x;
    let sqrt_z = z.sqrt();
    let zeta = (2.0 / 3.0) * z * sqrt_z;
    let inv_zeta = 1.0 / zeta;
    let mut p_sum = 1.0f64;
    let mut q_sum = 0.0f64;
    let mut u_term = 1.0f64;
    let mut prev_abs = f64::INFINITY;
    for k in 1..=50usize {
        let kf = k as f64;
        let u_next = u_term * ((6.0 * kf - 5.0) * (6.0 * kf - 1.0)) / (72.0 * kf) * inv_zeta;
        let v_term = -((6.0 * kf + 1.0) / (6.0 * kf - 1.0)) * u_next;
        let abs_vt = v_term.abs();
        if abs_vt > prev_abs {
            break;
        }
        prev_abs = abs_vt;
        u_term = u_next;
        let m = k / 2;
        let sign = if (m & 1) == 0 { 1.0 } else { -1.0 };
        if (k & 1) == 0 {
            p_sum += sign * v_term;
        } else {
            q_sum += sign * v_term;
        }
        if abs_vt <= 1e-16 {
            break;
        }
    }
    let phase = zeta + FRAC_PI_4;
    -(sqrt_z.sqrt() / SQRT_PI) * (phase.cos() * p_sum + phase.sin() * q_sum)
}

/// Applies a [`DropinSpecialUnaryOp`] to a double-precision scalar.
#[inline]
pub fn apply_dropin_special_unary_f64(op: DropinSpecialUnaryOp, x: f64) -> f64 {
    match op {
        DropinSpecialUnaryOp::ModifiedBesselI0 => i0_f64(x),
        DropinSpecialUnaryOp::ModifiedBesselI1 => i1_f64(x),
        DropinSpecialUnaryOp::ModifiedBesselK0 => modified_bessel_k0_f64(x),
        DropinSpecialUnaryOp::ModifiedBesselK1 => modified_bessel_k1_f64(x),
        DropinSpecialUnaryOp::ScaledModifiedBesselK0 => scaled_modified_bessel_k0_f64(x),
        DropinSpecialUnaryOp::ScaledModifiedBesselK1 => scaled_modified_bessel_k1_f64(x),
        DropinSpecialUnaryOp::SphericalBesselJ0 => spherical_bessel_j0_f64(x),
        DropinSpecialUnaryOp::AiryAi => airy_ai_f64(x),
        DropinSpecialUnaryOp::AiryAiPrime => airy_ai_prime_f64(x),
    }
}

/// Evaluates [`DropinSpecialUnaryOp`] elementwise on CPU across all floating-point dtypes.
pub fn run_dropin_special_unary(
    pool: &Arc<CpuSlabPool>,
    op: DropinSpecialUnaryOp,
    x: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "dropin_special_unary")?;
    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(numel, x.dtype, "dropin_special_unary")?)?;
    if numel == 0 {
        return Ok(out);
    }

    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    for flat in 0..numel {
        let idx = view_elem_offset(&x, flat);
        let v = read_f64_at(src_bytes, x.dtype, idx)?;
        write_f64_at(
            dst_bytes,
            x.dtype,
            flat,
            apply_dropin_special_unary_f64(op, v),
        )?;
    }
    Ok(out)
}

// ============================================================================
// 10. Chebyshev V / W & Shifted T / U / V / W Polynomials
// ============================================================================

/// Evaluates a Chebyshev polynomial family (`V`, `W`, `ShiftedT`, `ShiftedU`, `ShiftedV`,
/// `ShiftedW`) in double precision (`n < 0 => 0.0`).
pub fn eval_dropin_chebyshev_f64(kind: DropinChebKind, x: f64, n: i64) -> f64 {
    if n < 0 {
        return 0.0;
    }
    if x.is_nan() {
        return f64::NAN;
    }
    if n == 0 {
        return 1.0;
    }

    let u = match kind {
        DropinChebKind::V | DropinChebKind::W => x,
        DropinChebKind::ShiftedT
        | DropinChebKind::ShiftedU
        | DropinChebKind::ShiftedV
        | DropinChebKind::ShiftedW => 2.0 * x - 1.0,
    };

    if u.is_infinite() {
        return if u > 0.0 || (n & 1) == 0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }

    let nf = n as f64;
    let odd_neg = if (n & 1) == 0 { 1.0 } else { -1.0 };

    // Fast analytic closed form for large degrees n > 256.
    if n > 256 {
        let au = u.abs();
        match kind {
            DropinChebKind::ShiftedT => {
                if au <= 1.0 {
                    return (nf * u.acos()).cos();
                }
                let arg = nf * au.acosh();
                let mag = if arg > 709.0 {
                    f64::INFINITY
                } else {
                    arg.cosh()
                };
                return if u > 0.0 { mag } else { odd_neg * mag };
            }
            DropinChebKind::ShiftedU => {
                if au < 1.0 {
                    let theta = u.acos();
                    let s = theta.sin();
                    if s.abs() > 1.0e-7 {
                        return ((nf + 1.0) * theta).sin() / s;
                    }
                    return if u >= 0.0 {
                        nf + 1.0
                    } else {
                        odd_neg * (nf + 1.0)
                    };
                }
                if au == 1.0 {
                    return if u > 0.0 {
                        nf + 1.0
                    } else {
                        odd_neg * (nf + 1.0)
                    };
                }
                let t = au.acosh();
                let arg = (nf + 1.0) * t;
                let mag = if arg > 709.0 {
                    f64::INFINITY
                } else {
                    arg.sinh() / t.sinh()
                };
                return if u > 0.0 { mag } else { odd_neg * mag };
            }
            DropinChebKind::V | DropinChebKind::ShiftedV => {
                if u == 1.0 {
                    return 1.0;
                }
                if u == -1.0 {
                    return odd_neg * (2.0 * nf + 1.0);
                }
                if au < 1.0 {
                    let theta = u.acos();
                    let c = (0.5 * theta).cos();
                    if c.abs() > 1.0e-7 {
                        return ((nf + 0.5) * theta).cos() / c;
                    }
                    return odd_neg * (2.0 * nf + 1.0);
                }
                let t = au.acosh();
                let arg = (nf + 0.5) * t;
                if arg > 709.0 {
                    return if u > 0.0 {
                        f64::INFINITY
                    } else {
                        odd_neg * f64::INFINITY
                    };
                }
                return if u > 0.0 {
                    arg.cosh() / (0.5 * t).cosh()
                } else {
                    odd_neg * arg.sinh() / (0.5 * t).sinh()
                };
            }
            DropinChebKind::W | DropinChebKind::ShiftedW => {
                if u == 1.0 {
                    return 2.0 * nf + 1.0;
                }
                if u == -1.0 {
                    return odd_neg;
                }
                if au < 1.0 {
                    let theta = u.acos();
                    let s = (0.5 * theta).sin();
                    if s.abs() > 1.0e-7 {
                        return ((nf + 0.5) * theta).sin() / s;
                    }
                    return 2.0 * nf + 1.0;
                }
                let t = au.acosh();
                let arg = (nf + 0.5) * t;
                if arg > 709.0 {
                    return if u > 0.0 {
                        f64::INFINITY
                    } else {
                        odd_neg * f64::INFINITY
                    };
                }
                return if u > 0.0 {
                    arg.sinh() / (0.5 * t).sinh()
                } else {
                    odd_neg * arg.cosh() / (0.5 * t).cosh()
                };
            }
        }
    }

    let mut prev2 = 1.0f64;
    let mut prev1 = match kind {
        DropinChebKind::ShiftedT => u,
        DropinChebKind::ShiftedU => 2.0 * u,
        DropinChebKind::V | DropinChebKind::ShiftedV => 2.0 * u - 1.0,
        DropinChebKind::W | DropinChebKind::ShiftedW => 2.0 * u + 1.0,
    };
    if n == 1 {
        return prev1;
    }
    let two_u = 2.0 * u;
    for _ in 2..=(n as usize) {
        let curr = two_u * prev1 - prev2;
        prev2 = prev1;
        prev1 = curr;
    }
    prev1
}

/// Evaluates broadcasted Chebyshev polynomial families (`V`, `W`, `ShiftedT`/`U`/`V`/`W`) on CPU.
pub fn run_dropin_chebyshev(
    pool: &Arc<CpuSlabPool>,
    kind: DropinChebKind,
    x: TensorView<'_>,
    n: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "dropin_chebyshev")?;
    ensure_chebyshev_degree_dtype(n.dtype)?;
    let x_strides = x.strides.expand(x.shape, out_shape)?;
    let n_strides = n.strides.expand(n.shape, out_shape)?;
    let x_buf = require_cpu_buf(&x)?;
    let n_buf = require_cpu_buf(&n)?;
    let numel = out_shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(numel, x.dtype, "dropin_chebyshev")?)?;
    if numel == 0 {
        return Ok(out);
    }

    let x_bytes = x_buf.as_slice();
    let n_bytes = n_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let dense =
        x.shape == out_shape && n.shape == out_shape && x.is_contiguous() && n.is_contiguous();

    for flat in 0..numel {
        let ix = if dense {
            x.offset + flat
        } else {
            x_strides.offset_for_flat(out_shape, x.offset, flat)
        };
        let in_idx = if dense {
            n.offset + flat
        } else {
            n_strides.offset_for_flat(out_shape, n.offset, flat)
        };
        let res = if n.dtype.is_floating_point() {
            let nf = read_f64_at(n_bytes, n.dtype, in_idx)?;
            if nf.is_nan() || nf.is_infinite() {
                f64::NAN
            } else if nf < 0.0 {
                0.0
            } else {
                let xv = read_f64_at(x_bytes, x.dtype, ix)?;
                eval_dropin_chebyshev_f64(kind, xv, nf as i64)
            }
        } else {
            let nv = read_i128_any(n_bytes, n.dtype, in_idx, "dropin_chebyshev")?;
            if nv < 0 {
                0.0
            } else {
                let xv = read_f64_at(x_bytes, x.dtype, ix)?;
                let n_clamped = nv.min(i128::from(i64::MAX)) as i64;
                eval_dropin_chebyshev_f64(kind, xv, n_clamped)
            }
        };
        write_f64_at(dst_bytes, x.dtype, flat, res)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cpu_pool, StorageBuffer};
    use fire_types::Device;

    fn cpu_f64_buf(vals: &[f64]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(Device::Cpu, &bytes).expect("alloc f64")
    }

    fn cpu_f32_buf(vals: &[f32]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(Device::Cpu, &bytes).expect("alloc f32")
    }

    fn cpu_i64_buf(vals: &[i64]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(Device::Cpu, &bytes).expect("alloc i64")
    }

    fn cpu_i32_buf(vals: &[i32]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(Device::Cpu, &bytes).expect("alloc i32")
    }

    fn cpu_raw_buf(bytes: &[u8]) -> StorageBuffer {
        StorageBuffer::from_bytes(Device::Cpu, bytes).expect("alloc raw")
    }

    fn view<'a>(
        buf: &'a StorageBuffer,
        shape: &'a Shape,
        strides: &'a Strides,
        dtype: DType,
    ) -> TensorView<'a> {
        TensorView {
            buf,
            shape,
            strides,
            offset: 0,
            dtype,
        }
    }

    #[test]
    fn segment_reduce_mean_respects_initial_value() {
        let s = Shape::new(&[3]);
        let st = Strides::contiguous(&s);
        let data = cpu_f64_buf(&[1.0, 3.0, 5.0]);
        let (out_sh, out) = run_segment_reduce(
            cpu_pool(),
            view(&data, &s, &st, DType::F64),
            &[2, 0, 1],
            0,
            SegmentReduceMode::Mean,
            Some(10.0),
        )
        .expect("segment_reduce mean with initial");
        assert_eq!(out_sh.dims(), &[3]);
        let got: Vec<f64> = out
            .as_slice()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect();
        assert_eq!(got, vec![7.0, 10.0, 15.0]);
    }

    #[test]
    fn segment_reduce_empty_int_and_bool_identities() {
        let s = Shape::new(&[2]);
        let st = Strides::contiguous(&s);
        let lengths = [2usize, 0];

        // I32
        let bi32 = cpu_i32_buf(&[10, 20]);
        let (_, max32) = run_segment_reduce(
            cpu_pool(),
            view(&bi32, &s, &st, DType::I32),
            &lengths,
            0,
            SegmentReduceMode::Max,
            None,
        )
        .expect("i32 max");
        let (_, min32) = run_segment_reduce(
            cpu_pool(),
            view(&bi32, &s, &st, DType::I32),
            &lengths,
            0,
            SegmentReduceMode::Min,
            None,
        )
        .expect("i32 min");
        let got_max32: Vec<i32> = max32
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        let got_min32: Vec<i32> = min32
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        assert_eq!(got_max32, vec![20, i32::MIN]);
        assert_eq!(got_min32, vec![10, i32::MAX]);

        // I8
        let bi8 = cpu_raw_buf(&[(-5i8) as u8, 7u8]);
        let (_, max8) = run_segment_reduce(
            cpu_pool(),
            view(&bi8, &s, &st, DType::I8),
            &lengths,
            0,
            SegmentReduceMode::Max,
            None,
        )
        .expect("i8 max");
        let (_, min8) = run_segment_reduce(
            cpu_pool(),
            view(&bi8, &s, &st, DType::I8),
            &lengths,
            0,
            SegmentReduceMode::Min,
            None,
        )
        .expect("i8 min");
        let got_max8: Vec<i8> = max8.as_slice().iter().map(|&b| b as i8).collect();
        let got_min8: Vec<i8> = min8.as_slice().iter().map(|&b| b as i8).collect();
        assert_eq!(got_max8, vec![7, i8::MIN]);
        assert_eq!(got_min8, vec![-5, i8::MAX]);

        // U8
        let bu8 = cpu_raw_buf(&[4u8, 9u8]);
        let (_, maxu8) = run_segment_reduce(
            cpu_pool(),
            view(&bu8, &s, &st, DType::U8),
            &lengths,
            0,
            SegmentReduceMode::Max,
            None,
        )
        .expect("u8 max");
        let (_, minu8) = run_segment_reduce(
            cpu_pool(),
            view(&bu8, &s, &st, DType::U8),
            &lengths,
            0,
            SegmentReduceMode::Min,
            None,
        )
        .expect("u8 min");
        assert_eq!(maxu8.as_slice(), &[9u8, 0u8]);
        assert_eq!(minu8.as_slice(), &[4u8, 255u8]);

        // Bool
        let bbool = cpu_raw_buf(&[1u8, 0u8]);
        let (_, maxb) = run_segment_reduce(
            cpu_pool(),
            view(&bbool, &s, &st, DType::Bool),
            &lengths,
            0,
            SegmentReduceMode::Max,
            None,
        )
        .expect("bool max");
        let (_, minb) = run_segment_reduce(
            cpu_pool(),
            view(&bbool, &s, &st, DType::Bool),
            &lengths,
            0,
            SegmentReduceMode::Min,
            None,
        )
        .expect("bool min");
        assert_eq!(maxb.as_slice(), &[1u8, 0u8]);
        assert_eq!(minb.as_slice(), &[0u8, 1u8]);
    }

    #[test]
    fn segment_and_scatter_reduce_backward_nan_semantics() {
        // segment_reduce_backward: NaN tie-splitting matches PyTorch 2.14.1
        let s3 = Shape::new(&[3]);
        let st3 = Strides::contiguous(&s3);
        let s1 = Shape::new(&[1]);
        let st1 = Strides::contiguous(&s1);
        let d_one_nan = cpu_f32_buf(&[1.0, f32::NAN, 3.0]);
        let d_two_nan = cpu_f32_buf(&[f32::NAN, f32::NAN, 3.0]);
        let g1 = cpu_f32_buf(&[6.0]);

        for &mode in &[SegmentReduceMode::Max, SegmentReduceMode::Min] {
            let (_, o1) = run_segment_reduce(
                cpu_pool(),
                view(&d_one_nan, &s3, &st3, DType::F32),
                &[3],
                0,
                mode,
                None,
            )
            .expect("seg fwd 1 nan");
            let o1_buf = StorageBuffer::Cpu(o1);
            let gd1 = run_segment_reduce_backward(
                cpu_pool(),
                view(&g1, &s1, &st1, DType::F32),
                view(&d_one_nan, &s3, &st3, DType::F32),
                view(&o1_buf, &s1, &st1, DType::F32),
                &[3],
                0,
                mode,
                None,
            )
            .expect("seg bwd 1 nan");
            let g1v: Vec<f32> = gd1
                .as_slice()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            assert_eq!(g1v, vec![0.0, 6.0, 0.0]);

            let (_, o2) = run_segment_reduce(
                cpu_pool(),
                view(&d_two_nan, &s3, &st3, DType::F32),
                &[3],
                0,
                mode,
                None,
            )
            .expect("seg fwd 2 nan");
            let o2_buf = StorageBuffer::Cpu(o2);
            let gd2 = run_segment_reduce_backward(
                cpu_pool(),
                view(&g1, &s1, &st1, DType::F32),
                view(&d_two_nan, &s3, &st3, DType::F32),
                view(&o2_buf, &s1, &st1, DType::F32),
                &[3],
                0,
                mode,
                None,
            )
            .expect("seg bwd 2 nan");
            let g2v: Vec<f32> = gd2
                .as_slice()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            assert_eq!(g2v, vec![3.0, 3.0, 0.0]);
        }

        // scatter_reduce_backward: NaN output yields NaN grad to every contributor at that slot
        let s2 = Shape::new(&[2]);
        let st2 = Strides::contiguous(&s2);
        let a_inc = cpu_f32_buf(&[1.0, f32::NAN]);
        let src_inc = cpu_f32_buf(&[2.0, 3.0]);
        let idx_inc = cpu_i64_buf(&[0, 1]);
        let gout2 = cpu_f32_buf(&[1.0, 1.0]);
        let out_inc = StorageBuffer::Cpu(
            run_scatter_reduce(
                cpu_pool(),
                view(&a_inc, &s2, &st2, DType::F32),
                0,
                view(&idx_inc, &s2, &st2, DType::I64),
                view(&src_inc, &s2, &st2, DType::F32),
                ScatterReduceMode::Amax,
                true,
            )
            .expect("scatter fwd inc=true"),
        );
        let (gi_inc, gs_inc) = run_scatter_reduce_backward(
            cpu_pool(),
            view(&gout2, &s2, &st2, DType::F32),
            view(&a_inc, &s2, &st2, DType::F32),
            view(&out_inc, &s2, &st2, DType::F32),
            0,
            view(&idx_inc, &s2, &st2, DType::I64),
            view(&src_inc, &s2, &st2, DType::F32),
            ScatterReduceMode::Amax,
            true,
        )
        .expect("scatter bwd inc=true");
        let gi_v: Vec<f32> = gi_inc
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let gs_v: Vec<f32> = gs_inc
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(gi_v[0], 0.0);
        assert!(gi_v[1].is_nan());
        assert_eq!(gs_v[0], 1.0);
        assert!(gs_v[1].is_nan());

        // include_self=False: a=[1, 2], s=[nan, 3], idx=[0, 0] -> ga=[0, 1], gs=[nan, nan]
        let a_exc = cpu_f32_buf(&[1.0, 2.0]);
        let src_exc = cpu_f32_buf(&[f32::NAN, 3.0]);
        let idx_exc = cpu_i64_buf(&[0, 0]);
        let out_exc = StorageBuffer::Cpu(
            run_scatter_reduce(
                cpu_pool(),
                view(&a_exc, &s2, &st2, DType::F32),
                0,
                view(&idx_exc, &s2, &st2, DType::I64),
                view(&src_exc, &s2, &st2, DType::F32),
                ScatterReduceMode::Amax,
                false,
            )
            .expect("scatter fwd inc=false"),
        );
        let (gi_exc, gs_exc) = run_scatter_reduce_backward(
            cpu_pool(),
            view(&gout2, &s2, &st2, DType::F32),
            view(&a_exc, &s2, &st2, DType::F32),
            view(&out_exc, &s2, &st2, DType::F32),
            0,
            view(&idx_exc, &s2, &st2, DType::I64),
            view(&src_exc, &s2, &st2, DType::F32),
            ScatterReduceMode::Amax,
            false,
        )
        .expect("scatter bwd inc=false");
        let gie_v: Vec<f32> = gi_exc
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let gse_v: Vec<f32> = gs_exc
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(gie_v, vec![0.0, 1.0]);
        assert!(gse_v[0].is_nan() && gse_v[1].is_nan());
    }

    #[test]
    fn special_math_inf_parity_and_airy_ai_prime_accuracy() {
        // spherical_bessel_j0(±inf) == 0.0, NaN -> NaN
        assert_eq!(spherical_bessel_j0_f64(f64::INFINITY), 0.0);
        assert_eq!(spherical_bessel_j0_f64(f64::NEG_INFINITY), 0.0);
        assert!(spherical_bessel_j0_f64(f64::NAN).is_nan());

        // airy_ai(±inf) == NaN, airy_ai_prime(±inf) == NaN
        assert!(airy_ai_f64(f64::INFINITY).is_nan());
        assert!(airy_ai_f64(f64::NEG_INFINITY).is_nan());
        assert!(airy_ai_f64(f64::NAN).is_nan());
        assert!(airy_ai_prime_f64(f64::INFINITY).is_nan());
        assert!(airy_ai_prime_f64(f64::NEG_INFINITY).is_nan());
        assert!(airy_ai_prime_f64(f64::NAN).is_nan());

        // Verify airy_ai_prime_f64 against high-precision references and central finite-difference
        let refs: &[(f64, f64)] = &[
            (-12.0, 1.023_110_453_367_970_7),
            (-6.0, 0.345_935_487_281_342_9),
            (-5.5, 0.864_197_217_771_398_4),
            (-2.0, 0.618_259_020_741_691),
            (0.0, -0.258_819_403_792_806_8),
            (1.5, -0.097_382_012_842_301_32),
            (2.0, -0.053_090_384_433_653_63),
            (4.0, -0.001_958_640_950_204_179),
            (8.0, -1.341_439_297_906_786_5e-7),
            (15.0, -8.420_567_954_017_772e-18),
        ];
        for &(x, expected) in refs {
            let got = airy_ai_prime_f64(x);
            let rel = (got - expected).abs() / expected.abs();
            assert!(
                rel < 1e-11,
                "airy_ai_prime_f64({x}): got {got}, expected {expected}, rel={rel}"
            );
            // Cross-check against central finite difference of airy_ai_f64 where |Ai'(x)| > 1e-8
            if expected.abs() > 1e-8 {
                let h = 1e-6;
                let fd = (airy_ai_f64(x + h) - airy_ai_f64(x - h)) / (2.0 * h);
                let fd_rel = (got - fd).abs() / expected.abs();
                assert!(
                    fd_rel < 1e-7,
                    "airy_ai_prime_f64({x}) vs FD: got {got}, fd={fd}, fd_rel={fd_rel}"
                );
            }
        }
    }

    #[test]
    fn isclose_rejects_negative_and_nan_tolerances() {
        let s = Shape::new(&[2]);
        let st = Strides::contiguous(&s);
        let a = cpu_f32_buf(&[1.0, 2.0]);
        let b = cpu_f32_buf(&[1.0, 2.0]);
        let va = view(&a, &s, &st, DType::F32);
        let vb = view(&b, &s, &st, DType::F32);

        for &(rtol, atol) in &[
            (-1e-5, 1e-8),
            (1e-5, -1e-8),
            (f64::NAN, 1e-8),
            (1e-5, f64::NAN),
            (f64::NEG_INFINITY, 0.0),
        ] {
            let err = run_isclose(cpu_pool(), va, vb, &s, rtol, atol, false)
                .expect_err("invalid tolerance must fail");
            assert_eq!(err.error_code(), "INVALID_ARGUMENT");
        }
    }
}
