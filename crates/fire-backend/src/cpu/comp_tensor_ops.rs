//! Wave 10 Group 20 CPU complementary tensor, distance, search, histogram, scan,
//! float-manipulation, and integer/bitwise kernels with full PyTorch 2.14.1 edge-case parity.

use std::cmp::Ordering;
use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::{
    ensure_float_dtype, materialize_contiguous, read_f64_at, require_cpu_buf, write_f64_at,
};
use crate::dispatch_comp_tensor::{CompFloatBinaryOp, CompIntBinaryOp};
use crate::TensorView;

// ============================================================================
// Shared Low-Level Indexing & Scalar Codec Helpers (Zero-Panic, Bounds-Checked)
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
pub(crate) fn ensure_int_or_bool_dtype(dtype: DType, op: &str) -> FireResult<()> {
    if is_int_or_bool_dtype(dtype) {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op} requires an integer or Bool dtype, got {dtype}"
        )))
    }
}

#[inline]
pub(crate) fn ensure_int_dtype(dtype: DType, op: &str) -> FireResult<()> {
    if dtype.is_integer() {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op} requires an integer dtype (I8/U8/I16/U16/I32/U32/I64/U64), got {dtype}"
        )))
    }
}

#[inline]
pub(crate) fn ensure_comp_int_dtype(op: CompIntBinaryOp, dtype: DType) -> FireResult<()> {
    let ok = match op {
        CompIntBinaryOp::BitwiseAnd | CompIntBinaryOp::BitwiseOr | CompIntBinaryOp::BitwiseXor => {
            is_int_or_bool_dtype(dtype)
        }
        CompIntBinaryOp::Gcd
        | CompIntBinaryOp::Lcm
        | CompIntBinaryOp::BitwiseLeftShift
        | CompIntBinaryOp::BitwiseRightShift => dtype.is_integer(),
    };
    if ok {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op:?} does not support dtype {dtype}"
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
fn read_u8_at(bytes: &[u8], elem_idx: usize, op: &str) -> FireResult<u8> {
    let (s, _) = checked_elem_range(elem_idx, 1, bytes.len(), op)?;
    Ok(bytes[s])
}

#[inline]
fn write_u8_at(bytes: &mut [u8], elem_idx: usize, val: u8, op: &str) -> FireResult<()> {
    let (s, _) = checked_elem_range(elem_idx, 1, bytes.len(), op)?;
    bytes[s] = val;
    Ok(())
}

/// Converts a finite `f64` to an exact `i64` iff it represents an exact signed 64-bit integer.
#[inline]
pub(crate) fn f64_to_exact_i64(f: f64) -> Option<i64> {
    const TWO_63: f64 = 9_223_372_036_854_775_808.0;
    const NEG_TWO_63: f64 = -9_223_372_036_854_775_808.0;
    if !f.is_finite() || !(NEG_TWO_63..TWO_63).contains(&f) {
        return None;
    }
    if f == NEG_TWO_63 {
        return Some(i64::MIN);
    }
    if f.floor() == f {
        Some(f as i64)
    } else {
        None
    }
}

/// Converts a finite `f64` to an exact `i128` in `[i64::MIN, u64::MAX]` iff it is an exact integer.
#[inline]
fn f64_to_exact_i128(f: f64) -> Option<i128> {
    const TWO_64: f64 = 18_446_744_073_709_551_616.0;
    const NEG_TWO_63: f64 = -9_223_372_036_854_775_808.0;
    if !f.is_finite() || !(NEG_TWO_63..TWO_64).contains(&f) {
        return None;
    }
    if f.floor() == f {
        Some(f as i128)
    } else {
        None
    }
}

/// Exact mathematical ordering between an integer `i` (in `[i64::MIN, u64::MAX]`) and a non-NaN `f64` `f`.
#[inline]
fn cmp_i128_f64(i: i128, f: f64) -> Ordering {
    const TWO_64: f64 = 18_446_744_073_709_551_616.0;
    const NEG_TWO_63: f64 = -9_223_372_036_854_775_808.0;
    if f >= TWO_64 {
        return Ordering::Less;
    }
    if f < NEG_TWO_63 {
        return Ordering::Greater;
    }
    let fl = f.floor();
    let fl_i = fl as i128;
    if fl == f {
        i.cmp(&fl_i)
    } else if i <= fl_i {
        Ordering::Less
    } else {
        Ordering::Greater
    }
}

#[inline]
fn read_u16_at(bytes: &[u8], elem_idx: usize, op: &str) -> FireResult<u16> {
    let (s, _) = checked_elem_range(elem_idx, 2, bytes.len(), op)?;
    Ok(u16::from_le_bytes([bytes[s], bytes[s + 1]]))
}

#[inline]
fn write_u16_at(bytes: &mut [u8], elem_idx: usize, val: u16, op: &str) -> FireResult<()> {
    let (s, e) = checked_elem_range(elem_idx, 2, bytes.len(), op)?;
    bytes[s..e].copy_from_slice(&val.to_le_bytes());
    Ok(())
}

#[inline]
fn read_u32_at(bytes: &[u8], elem_idx: usize, op: &str) -> FireResult<u32> {
    let (s, _) = checked_elem_range(elem_idx, 4, bytes.len(), op)?;
    Ok(u32::from_le_bytes([
        bytes[s],
        bytes[s + 1],
        bytes[s + 2],
        bytes[s + 3],
    ]))
}

#[inline]
fn write_u32_at(bytes: &mut [u8], elem_idx: usize, val: u32, op: &str) -> FireResult<()> {
    let (s, e) = checked_elem_range(elem_idx, 4, bytes.len(), op)?;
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
fn write_u64_at(bytes: &mut [u8], elem_idx: usize, val: u64, op: &str) -> FireResult<()> {
    let (s, e) = checked_elem_range(elem_idx, 8, bytes.len(), op)?;
    bytes[s..e].copy_from_slice(&val.to_le_bytes());
    Ok(())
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

// ============================================================================
// 1. Pairwise p-Norm Distance: `cdist` and `cdist_backward`
// ============================================================================

/// Validated geometry for `cdist` (`[..., P, M] x [..., R, M] -> [..., P, R]`).
#[derive(Debug, Clone)]
pub(crate) struct CdistSpec {
    pub out_batch: Shape,
    pub b1_shape: Shape,
    pub b2_shape: Shape,
    pub b1_strides: Strides,
    pub b2_strides: Strides,
    pub out_shape: Shape,
    pub batch_numel: usize,
    pub p_rows: usize,
    pub r_rows: usize,
    pub m_cols: usize,
}

pub(crate) fn validate_cdist(
    x1: &TensorView<'_>,
    x2: &TensorView<'_>,
    p: f64,
    op: &str,
) -> FireResult<CdistSpec> {
    if p.is_nan() || p < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: p must be non-negative (got {p})"
        )));
    }
    if x1.dtype != x2.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: dtype mismatch between x1 ({}) and x2 ({})",
            x1.dtype, x2.dtype
        )));
    }
    ensure_float_dtype(x1.dtype, op)?;
    let r1 = x1.shape.rank();
    let r2 = x2.shape.rank();
    if r1 < 2 || r2 < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: inputs must have rank >= 2, got {} and {}",
            x1.shape, x2.shape
        )));
    }
    let d1 = x1.shape.dims();
    let d2 = x2.shape.dims();
    let p_rows = d1[r1 - 2];
    let m1 = d1[r1 - 1];
    let r_rows = d2[r2 - 2];
    let m2 = d2[r2 - 1];
    if m1 != m2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: trailing feature dimensions must match, got {m1} and {m2} ({} vs {})",
            x1.shape, x2.shape
        )));
    }
    let b1_shape = Shape::new(&d1[..r1 - 2]);
    let b2_shape = Shape::new(&d2[..r2 - 2]);
    let out_batch = Shape::broadcast(&b1_shape, &b2_shape)?;
    let b1_strides = Strides::contiguous(&b1_shape).expand(&b1_shape, &out_batch)?;
    let b2_strides = Strides::contiguous(&b2_shape).expand(&b2_shape, &out_batch)?;

    let mut out_dims = Vec::with_capacity(out_batch.rank() + 2);
    out_dims.extend_from_slice(out_batch.dims());
    out_dims.push(p_rows);
    out_dims.push(r_rows);
    let out_shape = Shape::try_new(&out_dims)?;
    let batch_numel = out_batch.checked_numel()?;

    Ok(CdistSpec {
        out_batch,
        b1_shape,
        b2_shape,
        b1_strides,
        b2_strides,
        out_shape,
        batch_numel,
        p_rows,
        r_rows,
        m_cols: m1,
    })
}

pub(crate) fn validate_cdist_backward(
    grad_out: &TensorView<'_>,
    x1: &TensorView<'_>,
    x2: &TensorView<'_>,
    dist: &TensorView<'_>,
    p: f64,
) -> FireResult<CdistSpec> {
    let spec = validate_cdist(x1, x2, p, "cdist_backward")?;
    if grad_out.dtype != x1.dtype || dist.dtype != x1.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "cdist_backward: dtype mismatch (grad_out={}, dist={}, x1={})",
            grad_out.dtype, dist.dtype, x1.dtype
        )));
    }
    if grad_out.shape != &spec.out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "cdist_backward: grad_out shape {} does not match expected {}",
            grad_out.shape, spec.out_shape
        )));
    }
    if dist.shape != &spec.out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "cdist_backward: dist shape {} does not match expected {}",
            dist.shape, spec.out_shape
        )));
    }
    Ok(spec)
}

#[inline]
fn cdist_pair_distance(a: &[f64], b: &[f64], p: f64) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    if p == 0.0 {
        let mut count = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let diff = av - bv;
            if diff.is_nan() {
                return f64::NAN;
            }
            if diff != 0.0 {
                count += 1.0;
            }
        }
        return count;
    }
    if p == 1.0 {
        let mut sum = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            sum += (av - bv).abs();
        }
        return sum;
    }
    if p.is_infinite() {
        let mut max_v = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let d = (av - bv).abs();
            if d.is_nan() {
                return f64::NAN;
            }
            if d > max_v {
                max_v = d;
            }
        }
        return max_v;
    }
    // Scale-stabilized L2 and general Lp (prevents overflow/underflow for extreme magnitudes).
    let mut max_abs = 0.0f64;
    for (&av, &bv) in a.iter().zip(b.iter()) {
        let d = (av - bv).abs();
        if d.is_nan() {
            return f64::NAN;
        }
        if d > max_abs {
            max_abs = d;
        }
    }
    if max_abs.is_infinite() {
        return f64::INFINITY;
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    if p == 2.0 {
        let mut s = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let r = (av - bv).abs() / max_abs;
            s += r * r;
        }
        max_abs * s.sqrt()
    } else {
        let mut s = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let r = (av - bv).abs() / max_abs;
            if r > 0.0 {
                s += r.powf(p);
            }
        }
        max_abs * s.powf(1.0 / p)
    }
}

/// Computes batched pairwise p-norm distances `[..., P, M] x [..., R, M] -> [..., P, R]` on CPU.
pub fn run_cdist(
    pool: &Arc<CpuSlabPool>,
    x1: TensorView<'_>,
    x2: TensorView<'_>,
    p: f64,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let spec = validate_cdist(&x1, &x2, p, "cdist")?;
    let out_numel = spec.out_shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(out_numel, x1.dtype, "cdist")?)?;
    if out_numel == 0 || spec.m_cols == 0 {
        return Ok((spec.out_shape, out));
    }

    let x1_mat = materialize_contiguous(pool, x1)?;
    let x2_mat = materialize_contiguous(pool, x2)?;
    let x1_bytes = x1_mat.as_slice();
    let x2_bytes = x2_mat.as_slice();
    let dtype = x1.dtype;

    let x1_numel = x1.shape.checked_numel()?;
    let x2_numel = x2.shape.checked_numel()?;
    let mut x1_f64 = Vec::with_capacity(x1_numel);
    for idx in 0..x1_numel {
        x1_f64.push(read_f64_at(x1_bytes, dtype, idx)?);
    }
    let mut x2_f64 = Vec::with_capacity(x2_numel);
    for idx in 0..x2_numel {
        x2_f64.push(read_f64_at(x2_bytes, dtype, idx)?);
    }

    let p_rows = spec.p_rows;
    let r_rows = spec.r_rows;
    let m_cols = spec.m_cols;
    let dst = out.as_mut_slice();

    for b in 0..spec.batch_numel {
        let b1 = spec.b1_strides.offset_for_flat(&spec.out_batch, 0, b);
        let b2 = spec.b2_strides.offset_for_flat(&spec.out_batch, 0, b);
        let x1_b_base = b1 * p_rows * m_cols;
        let x2_b_base = b2 * r_rows * m_cols;
        let out_b_base = b * p_rows * r_rows;
        for i in 0..p_rows {
            let row1 = &x1_f64[x1_b_base + i * m_cols..x1_b_base + (i + 1) * m_cols];
            for j in 0..r_rows {
                let row2 = &x2_f64[x2_b_base + j * m_cols..x2_b_base + (j + 1) * m_cols];
                let d = cdist_pair_distance(row1, row2, p);
                write_f64_at(dst, dtype, out_b_base + i * r_rows + j, d)?;
            }
        }
    }
    Ok((spec.out_shape, out))
}

#[inline]
fn sign_f64(v: f64) -> f64 {
    if v.is_nan() {
        f64::NAN
    } else if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Computes analytical gradients `(grad_x1, grad_x2)` for `cdist` on CPU,
/// properly reducing over broadcasted leading batch dimensions and guarding `dist == 0.0`.
pub fn run_cdist_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x1: TensorView<'_>,
    x2: TensorView<'_>,
    dist: TensorView<'_>,
    p: f64,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)> {
    let spec = validate_cdist_backward(&grad_out, &x1, &x2, &dist, p)?;
    let dtype = x1.dtype;
    let x1_numel = x1.shape.checked_numel()?;
    let x2_numel = x2.shape.checked_numel()?;
    let mut gx1_buf = pool.alloc_zeroed(checked_out_bytes(x1_numel, dtype, "cdist_backward")?)?;
    let mut gx2_buf = pool.alloc_zeroed(checked_out_bytes(x2_numel, dtype, "cdist_backward")?)?;

    let out_numel = spec.out_shape.checked_numel()?;
    if out_numel == 0 || spec.m_cols == 0 || p == 0.0 {
        return Ok((gx1_buf, gx2_buf));
    }

    let g_mat = materialize_contiguous(pool, grad_out)?;
    let x1_mat = materialize_contiguous(pool, x1)?;
    let x2_mat = materialize_contiguous(pool, x2)?;
    let d_mat = materialize_contiguous(pool, dist)?;

    let mut x1_f64 = Vec::with_capacity(x1_numel);
    for idx in 0..x1_numel {
        x1_f64.push(read_f64_at(x1_mat.as_slice(), dtype, idx)?);
    }
    let mut x2_f64 = Vec::with_capacity(x2_numel);
    for idx in 0..x2_numel {
        x2_f64.push(read_f64_at(x2_mat.as_slice(), dtype, idx)?);
    }
    let mut gx1_acc = vec![0.0f64; x1_numel];
    let mut gx2_acc = vec![0.0f64; x2_numel];

    let p_rows = spec.p_rows;
    let r_rows = spec.r_rows;
    let m_cols = spec.m_cols;
    let g_bytes = g_mat.as_slice();
    let d_bytes = d_mat.as_slice();

    for b in 0..spec.batch_numel {
        let b1 = spec.b1_strides.offset_for_flat(&spec.out_batch, 0, b);
        let b2 = spec.b2_strides.offset_for_flat(&spec.out_batch, 0, b);
        let x1_b_base = b1 * p_rows * m_cols;
        let x2_b_base = b2 * r_rows * m_cols;
        let out_b_base = b * p_rows * r_rows;

        for i in 0..p_rows {
            let i_base = x1_b_base + i * m_cols;
            for j in 0..r_rows {
                let out_idx = out_b_base + i * r_rows + j;
                let g = read_f64_at(g_bytes, dtype, out_idx)?;
                let d = read_f64_at(d_bytes, dtype, out_idx)?;
                if d == 0.0 {
                    continue;
                }
                let j_base = x2_b_base + j * m_cols;
                for k in 0..m_cols {
                    let diff = x1_f64[i_base + k] - x2_f64[j_base + k];
                    let contrib = if p == 1.0 {
                        g * sign_f64(diff)
                    } else if p == 2.0 {
                        g * diff / d
                    } else if p.is_infinite() {
                        let abs_q = quantize_to_dtype_f64(diff.abs(), dtype);
                        if abs_q == d && diff != 0.0 {
                            g * sign_f64(diff)
                        } else if diff.is_nan() || d.is_nan() {
                            f64::NAN
                        } else {
                            0.0
                        }
                    } else if diff == 0.0 {
                        0.0
                    } else {
                        let ratio = diff.abs() / d;
                        g * sign_f64(diff) * ratio.powf(p - 1.0)
                    };
                    gx1_acc[i_base + k] += contrib;
                    gx2_acc[j_base + k] -= contrib;
                }
            }
        }
    }

    let gx1_dst = gx1_buf.as_mut_slice();
    for (idx, &v) in gx1_acc.iter().enumerate() {
        write_f64_at(gx1_dst, dtype, idx, v)?;
    }
    let gx2_dst = gx2_buf.as_mut_slice();
    for (idx, &v) in gx2_acc.iter().enumerate() {
        write_f64_at(gx2_dst, dtype, idx, v)?;
    }
    Ok((gx1_buf, gx2_buf))
}

// ============================================================================
// 2. Binary Search: `searchsorted`
// ============================================================================

/// Validated geometry for `searchsorted`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SearchsortedSpec {
    pub seq_len: usize,
    pub num_rows: usize,
    pub vals_per_row: usize,
    pub boundaries_is_1d: bool,
    pub out_dtype: DType,
}

pub(crate) fn validate_searchsorted(
    boundaries: &TensorView<'_>,
    values: &TensorView<'_>,
    out_int32: bool,
) -> FireResult<SearchsortedSpec> {
    ensure_real_scalar_dtype(boundaries.dtype, "searchsorted")?;
    ensure_real_scalar_dtype(values.dtype, "searchsorted")?;
    let rb = boundaries.shape.rank();
    if rb == 0 {
        return Err(FireError::ShapeMismatch(
            "searchsorted: boundaries must be at least 1-D".into(),
        ));
    }
    let b_dims = boundaries.shape.dims();
    let seq_len = b_dims[rb - 1];
    let out_dtype = if out_int32 { DType::I32 } else { DType::I64 };

    if rb == 1 {
        let v_numel = values.shape.checked_numel()?;
        return Ok(SearchsortedSpec {
            seq_len,
            num_rows: 1,
            vals_per_row: v_numel,
            boundaries_is_1d: true,
            out_dtype,
        });
    }

    let rv = values.shape.rank();
    if rv != rb {
        return Err(FireError::ShapeMismatch(format!(
            "searchsorted: N-D boundaries ({}) and values ({}) must have the same rank",
            boundaries.shape, values.shape
        )));
    }
    let v_dims = values.shape.dims();
    if b_dims[..rb - 1] != v_dims[..rv - 1] {
        return Err(FireError::ShapeMismatch(format!(
            "searchsorted: leading dimensions of boundaries ({}) and values ({}) must match",
            boundaries.shape, values.shape
        )));
    }
    let num_rows: usize = b_dims[..rb - 1].iter().copied().product();
    let vals_per_row = v_dims[rv - 1];
    Ok(SearchsortedSpec {
        seq_len,
        num_rows,
        vals_per_row,
        boundaries_is_1d: false,
        out_dtype,
    })
}

#[inline]
fn searchsorted_one_f64(row: &[f64], val: f64, right: bool) -> usize {
    let s = row.len();
    if val.is_nan() {
        return s;
    }
    let mut lo = 0usize;
    let mut hi = s;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let b = row[mid];
        if b.is_nan() {
            hi = mid;
        } else if right {
            if b <= val {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        } else if b < val {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

#[inline]
fn searchsorted_one_i128(row: &[i128], val: i128, right: bool) -> usize {
    let mut lo = 0usize;
    let mut hi = row.len();
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let b = row[mid];
        if right {
            if b <= val {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        } else if b < val {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

#[inline]
fn searchsorted_one_i128_vs_f64(row: &[i128], val: f64, right: bool) -> usize {
    let s = row.len();
    if val.is_nan() {
        return s;
    }
    let mut lo = 0usize;
    let mut hi = s;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let ord = cmp_i128_f64(row[mid], val);
        let go_right = if right {
            ord != Ordering::Greater
        } else {
            ord == Ordering::Less
        };
        if go_right {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

#[inline]
fn searchsorted_one_f64_vs_i128(row: &[f64], val: i128, right: bool) -> usize {
    let mut lo = 0usize;
    let mut hi = row.len();
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let b = row[mid];
        if b.is_nan() {
            hi = mid;
        } else {
            let ord = cmp_i128_f64(val, b).reverse();
            let go_right = if right {
                ord != Ordering::Greater
            } else {
                ord == Ordering::Less
            };
            if go_right {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
    }
    lo
}

/// Performs lower-bound (`right=false`) or upper-bound (`right=true`) binary search on CPU.
pub fn run_searchsorted(
    pool: &Arc<CpuSlabPool>,
    boundaries: TensorView<'_>,
    values: TensorView<'_>,
    right: bool,
    out_int32: bool,
) -> FireResult<PooledCpuBuffer> {
    let spec = validate_searchsorted(&boundaries, &values, out_int32)?;
    let out_numel = values.shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(
        out_numel,
        spec.out_dtype,
        "searchsorted",
    )?)?;
    if out_numel == 0 || spec.seq_len == 0 {
        return Ok(out);
    }

    let b_mat = materialize_contiguous(pool, boundaries)?;
    let v_mat = materialize_contiguous(pool, values)?;
    let b_bytes = b_mat.as_slice();
    let v_bytes = v_mat.as_slice();
    let dst = out.as_mut_slice();

    let b_is_int = is_int_or_bool_dtype(boundaries.dtype);
    let v_is_int = is_int_or_bool_dtype(values.dtype);
    let seq_len = spec.seq_len;

    match (b_is_int, v_is_int) {
        (true, true) => {
            let mut b_vals = Vec::with_capacity(spec.num_rows * seq_len);
            for idx in 0..(spec.num_rows * seq_len) {
                b_vals.push(read_i128_any(
                    b_bytes,
                    boundaries.dtype,
                    idx,
                    "searchsorted",
                )?);
            }
            for row_idx in 0..spec.num_rows {
                let row = &b_vals[row_idx * seq_len..(row_idx + 1) * seq_len];
                let v_base = row_idx * spec.vals_per_row;
                for j in 0..spec.vals_per_row {
                    let v = read_i128_any(v_bytes, values.dtype, v_base + j, "searchsorted")?;
                    let pos = searchsorted_one_i128(row, v, right) as i128;
                    write_i128_any(dst, spec.out_dtype, v_base + j, pos, "searchsorted")?;
                }
            }
        }
        (true, false) => {
            let mut b_vals = Vec::with_capacity(spec.num_rows * seq_len);
            for idx in 0..(spec.num_rows * seq_len) {
                b_vals.push(read_i128_any(
                    b_bytes,
                    boundaries.dtype,
                    idx,
                    "searchsorted",
                )?);
            }
            for row_idx in 0..spec.num_rows {
                let row = &b_vals[row_idx * seq_len..(row_idx + 1) * seq_len];
                let v_base = row_idx * spec.vals_per_row;
                for j in 0..spec.vals_per_row {
                    let v = read_f64_at(v_bytes, values.dtype, v_base + j)?;
                    let pos = searchsorted_one_i128_vs_f64(row, v, right) as i128;
                    write_i128_any(dst, spec.out_dtype, v_base + j, pos, "searchsorted")?;
                }
            }
        }
        (false, true) => {
            let mut b_vals = Vec::with_capacity(spec.num_rows * seq_len);
            for idx in 0..(spec.num_rows * seq_len) {
                b_vals.push(read_f64_at(b_bytes, boundaries.dtype, idx)?);
            }
            for row_idx in 0..spec.num_rows {
                let row = &b_vals[row_idx * seq_len..(row_idx + 1) * seq_len];
                let v_base = row_idx * spec.vals_per_row;
                for j in 0..spec.vals_per_row {
                    let v = read_i128_any(v_bytes, values.dtype, v_base + j, "searchsorted")?;
                    let pos = searchsorted_one_f64_vs_i128(row, v, right) as i128;
                    write_i128_any(dst, spec.out_dtype, v_base + j, pos, "searchsorted")?;
                }
            }
        }
        (false, false) => {
            let mut b_vals = Vec::with_capacity(spec.num_rows * seq_len);
            for idx in 0..(spec.num_rows * seq_len) {
                b_vals.push(read_f64_at(b_bytes, boundaries.dtype, idx)?);
            }
            for row_idx in 0..spec.num_rows {
                let row = &b_vals[row_idx * seq_len..(row_idx + 1) * seq_len];
                let v_base = row_idx * spec.vals_per_row;
                for j in 0..spec.vals_per_row {
                    let v = read_f64_at(v_bytes, values.dtype, v_base + j)?;
                    let pos = searchsorted_one_f64(row, v, right) as i128;
                    write_i128_any(dst, spec.out_dtype, v_base + j, pos, "searchsorted")?;
                }
            }
        }
    }
    Ok(out)
}

// ============================================================================
// 3. Histograms: `histc` and `histogram`
// ============================================================================

pub(crate) fn validate_histc(
    input: &TensorView<'_>,
    bins: usize,
    min: f64,
    max: f64,
) -> FireResult<()> {
    if !(input.dtype.is_floating_point() || input.dtype.is_integer()) {
        return Err(FireError::DTypeMismatch(format!(
            "histc requires a floating-point or integer dtype, got {}",
            input.dtype
        )));
    }
    if bins == 0 {
        return Err(FireError::InvalidArgument("histc: bins must be > 0".into()));
    }
    if !min.is_finite() || !max.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "histc: range [{min}, {max}] must be finite"
        )));
    }
    if min > max {
        return Err(FireError::InvalidArgument(format!(
            "histc: min ({min}) must be <= max ({max})"
        )));
    }
    Ok(())
}

pub(crate) fn validate_histogram(
    input: &TensorView<'_>,
    bin_edges: Option<&TensorView<'_>>,
    num_bins: usize,
    range: Option<(f64, f64)>,
    weight: Option<&TensorView<'_>>,
) -> FireResult<usize> {
    ensure_float_dtype(input.dtype, "histogram")?;
    if let Some(w) = weight {
        if w.dtype != input.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "histogram: weight dtype ({}) must match input dtype ({})",
                w.dtype, input.dtype
            )));
        }
        if w.shape != input.shape {
            return Err(FireError::ShapeMismatch(format!(
                "histogram: weight shape ({}) must match input shape ({})",
                w.shape, input.shape
            )));
        }
    }
    if let Some(edges) = bin_edges {
        if range.is_some() {
            return Err(FireError::InvalidArgument(
                "histogram: range cannot be specified when explicit bin_edges are provided".into(),
            ));
        }
        if edges.dtype != input.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "histogram: bin_edges dtype ({}) must match input dtype ({})",
                edges.dtype, input.dtype
            )));
        }
        if edges.shape.rank() != 1 || edges.shape.numel() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "histogram: bin_edges must be 1-D with at least 2 elements, got {}",
                edges.shape
            )));
        }
        Ok(edges.shape.numel() - 1)
    } else {
        if num_bins == 0 {
            return Err(FireError::InvalidArgument(
                "histogram: bins must be > 0".into(),
            ));
        }
        if let Some((rmin, rmax)) = range {
            if !rmin.is_finite() || !rmax.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "histogram: range [{rmin}, {rmax}] must be finite"
                )));
            }
            if rmin > rmax {
                return Err(FireError::InvalidArgument(format!(
                    "histogram: range min ({rmin}) must be <= max ({rmax})"
                )));
            }
        }
        Ok(num_bins)
    }
}

/// Computes `[lo, hi]` auto-range from finite input values (PyTorch 2.14.1 parity):
/// - Empty input returns `(0.0, 1.0)`.
/// - Non-empty all-NaN or infinite input returns `Err(InvalidArgument)`.
/// - Non-empty constant input expands by `±degenerate_pad` (`±1.0` for `histc`, `±0.5` for `histogram`).
fn resolve_auto_range_cpu(
    bytes: &[u8],
    view: &TensorView<'_>,
    op: &str,
    degenerate_pad: f64,
) -> FireResult<(f64, f64)> {
    let numel = view.shape.checked_numel()?;
    if numel == 0 {
        return Ok((0.0, 1.0));
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut saw_finite = false;
    for flat in 0..numel {
        let off = view_elem_offset(view, flat);
        let v = read_real_as_f64(bytes, view.dtype, off, op)?;
        if v.is_nan() {
            continue;
        }
        if v.is_infinite() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: input contains non-finite value {v}, cannot infer finite histogram range"
            )));
        }
        saw_finite = true;
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    if !saw_finite {
        return Err(FireError::InvalidArgument(format!(
            "{op}: input contains only NaN values, cannot infer finite histogram range"
        )));
    }
    if lo == hi {
        Ok((lo - degenerate_pad, hi + degenerate_pad))
    } else {
        Ok((lo, hi))
    }
}

/// Computes a 1-D histogram of `input` into `bins` uniform bins over `[min, max]` on CPU.
pub fn run_histc(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    bins: usize,
    min: f64,
    max: f64,
) -> FireResult<PooledCpuBuffer> {
    validate_histc(&input, bins, min, max)?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(bins, input.dtype, "histc")?)?;
    let numel = input.shape.checked_numel()?;
    if numel == 0 {
        return Ok(out);
    }

    let src_buf = require_cpu_buf(&input)?;
    let src_bytes = src_buf.as_slice();
    let mut counts = vec![0u64; bins];

    if input.dtype.is_integer() {
        if min == max {
            let mut min_i = i128::MAX;
            let mut max_i = i128::MIN;
            for flat in 0..numel {
                let off = view_elem_offset(&input, flat);
                let v = read_i128_any(src_bytes, input.dtype, off, "histc")?;
                if v < min_i {
                    min_i = v;
                }
                if v > max_i {
                    max_i = v;
                }
            }
            if min_i == max_i {
                // Constant range expanded by ±1.0 places every element at the exact midpoint.
                counts[bins / 2] = numel as u64;
            } else {
                let span_u = (max_i - min_i) as u128;
                let bins_u = bins as u128;
                for flat in 0..numel {
                    let off = view_elem_offset(&input, flat);
                    let v = read_i128_any(src_bytes, input.dtype, off, "histc")?;
                    let bin = if v == max_i {
                        bins - 1
                    } else {
                        let off_u = (v - min_i) as u128;
                        (off_u.saturating_mul(bins_u) / span_u).min((bins - 1) as u128) as usize
                    };
                    counts[bin] += 1;
                }
            }
        } else if let (Some(lo_i), Some(hi_i)) = (f64_to_exact_i128(min), f64_to_exact_i128(max)) {
            let span_u = (hi_i - lo_i) as u128;
            let bins_u = bins as u128;
            for flat in 0..numel {
                let off = view_elem_offset(&input, flat);
                let v = read_i128_any(src_bytes, input.dtype, off, "histc")?;
                if v < lo_i || v > hi_i {
                    continue;
                }
                let bin = if v == hi_i {
                    bins - 1
                } else {
                    let off_u = (v - lo_i) as u128;
                    (off_u.saturating_mul(bins_u) / span_u).min((bins - 1) as u128) as usize
                };
                counts[bin] += 1;
            }
        } else {
            let span = max - min;
            let bins_f64 = bins as f64;
            for flat in 0..numel {
                let off = view_elem_offset(&input, flat);
                let v_i = read_i128_any(src_bytes, input.dtype, off, "histc")?;
                if cmp_i128_f64(v_i, min) == Ordering::Less
                    || cmp_i128_f64(v_i, max) == Ordering::Greater
                {
                    continue;
                }
                let bin = if cmp_i128_f64(v_i, max) == Ordering::Equal {
                    bins - 1
                } else {
                    let v = v_i as f64;
                    let raw = if span.is_finite() {
                        (((v - min) * bins_f64) / span).floor()
                    } else {
                        let half_span = max * 0.5 - min * 0.5;
                        (((v * 0.5 - min * 0.5) * bins_f64) / half_span).floor()
                    };
                    if raw < 0.0 {
                        0
                    } else {
                        (raw as usize).min(bins - 1)
                    }
                };
                counts[bin] += 1;
            }
        }
    } else {
        let (lo, hi) = if min == max {
            resolve_auto_range_cpu(src_bytes, &input, "histc", 1.0)?
        } else {
            (min, max)
        };
        let span = hi - lo;
        let bins_f64 = bins as f64;
        for flat in 0..numel {
            let off = view_elem_offset(&input, flat);
            let v = read_f64_at(src_bytes, input.dtype, off)?;
            if v.is_nan() || v < lo || v > hi {
                continue;
            }
            let bin = if v == hi {
                bins - 1
            } else {
                let raw = if span.is_finite() {
                    (((v - lo) * bins_f64) / span).floor()
                } else {
                    let half_span = hi * 0.5 - lo * 0.5;
                    (((v * 0.5 - lo * 0.5) * bins_f64) / half_span).floor()
                };
                if raw < 0.0 {
                    0
                } else {
                    (raw as usize).min(bins - 1)
                }
            };
            counts[bin] += 1;
        }
    }

    let dst = out.as_mut_slice();
    if input.dtype.is_floating_point() {
        for (b, &cnt) in counts.iter().enumerate() {
            write_f64_at(dst, input.dtype, b, cnt as f64)?;
        }
    } else {
        for (b, &cnt) in counts.iter().enumerate() {
            write_i128_any(dst, input.dtype, b, i128::from(cnt), "histc")?;
        }
    }
    Ok(out)
}

/// Computes `(hist, bin_edges)` on CPU supporting uniform `num_bins` (+ optional `range`)
/// or explicit monotonically non-decreasing `bin_edges`, optional `weight`, and `density`.
pub fn run_histogram(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    bin_edges: Option<TensorView<'_>>,
    num_bins: usize,
    range: Option<(f64, f64)>,
    weight: Option<TensorView<'_>>,
    density: bool,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)> {
    let b_count = validate_histogram(&input, bin_edges.as_ref(), num_bins, range, weight.as_ref())?;
    let dtype = input.dtype;
    let src_buf = require_cpu_buf(&input)?;
    let src_bytes = src_buf.as_slice();

    let edges_f64: Vec<f64> = if let Some(edges_view) = bin_edges {
        let e_buf = require_cpu_buf(&edges_view)?;
        let e_bytes = e_buf.as_slice();
        let mut vals = Vec::with_capacity(b_count + 1);
        for k in 0..=b_count {
            let off = view_elem_offset(&edges_view, k);
            let e = read_f64_at(e_bytes, dtype, off)?;
            if !e.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "histogram: bin_edges must be finite, got {e} at index {k}"
                )));
            }
            if let Some(&prev) = vals.last() {
                if e < prev {
                    return Err(FireError::InvalidArgument(format!(
                        "histogram: bin_edges must be monotonically increasing ({prev} > {e} at index {k})"
                    )));
                }
            }
            vals.push(e);
        }
        vals
    } else {
        let (lo, hi) = match range {
            Some((rmin, rmax)) => {
                if rmin == rmax {
                    (rmin - 0.5, rmax + 0.5)
                } else {
                    (rmin, rmax)
                }
            }
            None => resolve_auto_range_cpu(src_bytes, &input, "histogram", 0.5)?,
        };
        let span = hi - lo;
        let mut vals = Vec::with_capacity(b_count + 1);
        for k in 0..=b_count {
            let e = if k == 0 {
                lo
            } else if k == b_count {
                hi
            } else if span.is_finite() {
                lo + span * (k as f64) / (b_count as f64)
            } else {
                let t = (k as f64) / (b_count as f64);
                lo * (1.0 - t) + hi * t
            };
            vals.push(quantize_to_dtype_f64(e, dtype));
        }
        vals
    };

    let mut hist_buf = pool.alloc_zeroed(checked_out_bytes(b_count, dtype, "histogram")?)?;
    let mut edges_buf = pool.alloc_zeroed(checked_out_bytes(b_count + 1, dtype, "histogram")?)?;
    for (k, &e) in edges_f64.iter().enumerate() {
        write_f64_at(edges_buf.as_mut_slice(), dtype, k, e)?;
    }

    let mut acc = vec![0.0f64; b_count];
    let numel = input.shape.checked_numel()?;
    let w_bytes = match weight {
        Some(ref wv) => Some(require_cpu_buf(wv)?.as_slice()),
        None => None,
    };

    let lo = edges_f64[0];
    let hi = edges_f64[b_count];
    for flat in 0..numel {
        let off = view_elem_offset(&input, flat);
        let v = read_f64_at(src_bytes, dtype, off)?;
        if v.is_nan() || v < lo || v > hi {
            continue;
        }
        let bin = if v == hi {
            b_count - 1
        } else {
            // Upper-bound search in `edges_f64`: first index `u` with `edges_f64[u] > v`, then `u - 1`.
            let u = searchsorted_one_f64(&edges_f64, v, true);
            u.saturating_sub(1).min(b_count - 1)
        };
        let w = match (weight.as_ref(), w_bytes) {
            (Some(wv), Some(wb)) => {
                let w_off = view_elem_offset(wv, flat);
                read_f64_at(wb, dtype, w_off)?
            }
            _ => 1.0,
        };
        acc[bin] += w;
    }

    if density {
        let total: f64 = acc.iter().sum();
        for b in 0..b_count {
            let width = edges_f64[b + 1] - edges_f64[b];
            acc[b] /= total * width;
        }
    }

    let h_dst = hist_buf.as_mut_slice();
    for (b, &val) in acc.iter().enumerate() {
        write_f64_at(h_dst, dtype, b, val)?;
    }
    Ok((hist_buf, edges_buf))
}

// ============================================================================
// 4. Set Membership: `isin`
// ============================================================================

/// Tests elementwise membership `elements in test_elements` (or inverted), returning `DType::Bool`.
pub fn run_isin(
    pool: &Arc<CpuSlabPool>,
    elements: TensorView<'_>,
    test_elements: TensorView<'_>,
    invert: bool,
) -> FireResult<PooledCpuBuffer> {
    ensure_real_scalar_dtype(elements.dtype, "isin")?;
    ensure_real_scalar_dtype(test_elements.dtype, "isin")?;
    let n = elements.shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(n, DType::Bool, "isin")?)?;
    if n == 0 {
        return Ok(out);
    }

    let m = test_elements.shape.checked_numel()?;
    if m == 0 {
        if invert {
            out.as_mut_slice().fill(1u8);
        }
        return Ok(out);
    }

    let e_buf = require_cpu_buf(&elements)?;
    let t_buf = require_cpu_buf(&test_elements)?;
    let e_bytes = e_buf.as_slice();
    let t_bytes = t_buf.as_slice();
    let dst = out.as_mut_slice();

    let e_is_int = is_int_or_bool_dtype(elements.dtype);
    let t_is_int = is_int_or_bool_dtype(test_elements.dtype);
    match (e_is_int, t_is_int) {
        (true, true) => {
            let mut set = Vec::with_capacity(m);
            for flat in 0..m {
                let off = view_elem_offset(&test_elements, flat);
                set.push(read_i128_any(t_bytes, test_elements.dtype, off, "isin")?);
            }
            set.sort_unstable();
            set.dedup();
            for (flat, slot) in dst.iter_mut().enumerate().take(n) {
                let off = view_elem_offset(&elements, flat);
                let v = read_i128_any(e_bytes, elements.dtype, off, "isin")?;
                let found = set.binary_search(&v).is_ok();
                *slot = u8::from(found ^ invert);
            }
        }
        (true, false) => {
            let mut set = Vec::with_capacity(m);
            for flat in 0..m {
                let off = view_elem_offset(&test_elements, flat);
                let v = read_f64_at(t_bytes, test_elements.dtype, off)?;
                if let Some(iv) = f64_to_exact_i128(v) {
                    set.push(iv);
                }
            }
            set.sort_unstable();
            set.dedup();
            for (flat, slot) in dst.iter_mut().enumerate().take(n) {
                let off = view_elem_offset(&elements, flat);
                let v = read_i128_any(e_bytes, elements.dtype, off, "isin")?;
                let found = set.binary_search(&v).is_ok();
                *slot = u8::from(found ^ invert);
            }
        }
        (false, true) => {
            let mut set = Vec::with_capacity(m);
            for flat in 0..m {
                let off = view_elem_offset(&test_elements, flat);
                set.push(read_i128_any(t_bytes, test_elements.dtype, off, "isin")?);
            }
            set.sort_unstable();
            set.dedup();
            for (flat, slot) in dst.iter_mut().enumerate().take(n) {
                let off = view_elem_offset(&elements, flat);
                let v = read_f64_at(e_bytes, elements.dtype, off)?;
                let found = f64_to_exact_i128(v).is_some_and(|iv| set.binary_search(&iv).is_ok());
                *slot = u8::from(found ^ invert);
            }
        }
        (false, false) => {
            let mut set = Vec::with_capacity(m);
            for flat in 0..m {
                let off = view_elem_offset(&test_elements, flat);
                let v = read_f64_at(t_bytes, test_elements.dtype, off)?;
                if !v.is_nan() {
                    set.push(if v == 0.0 { 0.0 } else { v });
                }
            }
            set.sort_by(f64::total_cmp);
            set.dedup_by(|a, b| a.total_cmp(b) == Ordering::Equal);
            for (flat, slot) in dst.iter_mut().enumerate().take(n) {
                let off = view_elem_offset(&elements, flat);
                let v = read_f64_at(e_bytes, elements.dtype, off)?;
                let found = if v.is_nan() {
                    false
                } else {
                    let key = if v == 0.0 { 0.0 } else { v };
                    set.binary_search_by(|x| x.total_cmp(&key)).is_ok()
                };
                *slot = u8::from(found ^ invert);
            }
        }
    }
    Ok(out)
}

// ============================================================================
// 5. Cumulative Extrema: `cummax`, `cummin`, and `cumextremum_backward`
// ============================================================================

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

// ============================================================================
// 6. Numerically Stable Cumulative LogSumExp: `logcumsumexp` & Backward
// ============================================================================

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

// ============================================================================
// 7. Complementary Float Binary Ops, `frexp`, and `ldexp`
// ============================================================================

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

// ============================================================================
// 8. Complementary Integer & Bitwise Ops: `gcd`, `lcm`, `bitwise_*`
// ============================================================================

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
