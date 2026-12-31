//! CPU scans (`cumsum`, `cumprod` + backwards), transforms (`roll`, `flip`, `repeat`),
//! set/encoding ops (`one_hot`), and scatter/gather/index ops (`scatter`, `scatter_scalar`,
//! `scatter_add`, `take_along_dim`, `index_add`, `index_copy`, `index_fill`).

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::{
    ensure_float_dtype, materialize_contiguous, read_f64_at, require_cpu_buf, write_f64_at,
};
use crate::TensorView;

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
fn copy_elem(
    src: &[u8],
    dst: &mut [u8],
    src_elem: usize,
    dst_elem: usize,
    elem_size: usize,
    op: &str,
) -> FireResult<()> {
    let (s0, s1) = checked_elem_range(src_elem, elem_size, src.len(), op)?;
    let (d0, d1) = checked_elem_range(dst_elem, elem_size, dst.len(), op)?;
    dst[d0..d1].copy_from_slice(&src[s0..s1]);
    Ok(())
}

#[inline]
fn read_i64_any(bytes: &[u8], dtype: DType, elem_idx: usize, op: &str) -> FireResult<i64> {
    let (s, _) = checked_elem_range(elem_idx, dtype.byte_size(), bytes.len(), op)?;
    match dtype {
        DType::I64 => Ok(i64::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
            bytes[s + 4],
            bytes[s + 5],
            bytes[s + 6],
            bytes[s + 7],
        ])),
        DType::U64 => Ok(u64::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
            bytes[s + 4],
            bytes[s + 5],
            bytes[s + 6],
            bytes[s + 7],
        ]) as i64),
        DType::I32 => Ok(i64::from(i32::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
        ]))),
        DType::U32 => Ok(i64::from(u32::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
        ]))),
        DType::I16 => Ok(i64::from(i16::from_le_bytes([bytes[s], bytes[s + 1]]))),
        DType::U16 => Ok(i64::from(u16::from_le_bytes([bytes[s], bytes[s + 1]]))),
        DType::I8 => Ok(i64::from(bytes[s] as i8)),
        DType::U8 => Ok(i64::from(bytes[s])),
        DType::Bool => Ok(i64::from(bytes[s] != 0)),
        _ => Err(FireError::DTypeMismatch(format!(
            "{op}: expected integer or Bool dtype, got {dtype}"
        ))),
    }
}

#[inline]
fn write_i64_any(
    bytes: &mut [u8],
    dtype: DType,
    elem_idx: usize,
    val: i64,
    op: &str,
) -> FireResult<()> {
    let (s, e) = checked_elem_range(elem_idx, dtype.byte_size(), bytes.len(), op)?;
    match dtype {
        DType::I64 => bytes[s..e].copy_from_slice(&val.to_le_bytes()),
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
fn validate_index_dtype(dtype: DType, op: &str) -> FireResult<()> {
    if matches!(dtype, DType::I32 | DType::I64) {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}: expected I32 or I64 index tensor, got {dtype}"
        )))
    }
}

#[inline]
fn read_index_i64(bytes: &[u8], dtype: DType, elem_idx: usize, op: &str) -> FireResult<i64> {
    validate_index_dtype(dtype, op)?;
    read_i64_any(bytes, dtype, elem_idx, op)
}

#[inline]
fn check_index_bounds(
    raw: i64,
    dim_size: usize,
    dim: usize,
    allow_negative: bool,
    op: &str,
) -> FireResult<usize> {
    let limit = dim_size as i64;
    let norm = if allow_negative && raw < 0 {
        raw.saturating_add(limit)
    } else {
        raw
    };
    if norm < 0 || norm >= limit {
        return Err(FireError::OutOfBounds(format!(
            "{op}: index {raw} is out of bounds for dimension {dim} with size {dim_size}"
        )));
    }
    Ok(norm as usize)
}

#[inline]
pub(crate) fn encode_scalar_f64(val: f64, dtype: DType) -> ([u8; 16], usize) {
    let mut buf = [0u8; 16];
    match dtype {
        DType::F64 => buf[..8].copy_from_slice(&val.to_le_bytes()),
        DType::F32 => buf[..4].copy_from_slice(&(val as f32).to_le_bytes()),
        DType::F16 => buf[..2].copy_from_slice(&DType::f32_to_f16_bits(val as f32).to_le_bytes()),
        DType::BF16 => buf[..2].copy_from_slice(&DType::f32_to_bf16_bits(val as f32).to_le_bytes()),
        DType::F8E4M3Fn => buf[0] = DType::f32_to_f8e4m3fn_bits(val as f32),
        DType::F8E5M2 => buf[0] = DType::f32_to_f8e5m2_bits(val as f32),
        DType::I64 => buf[..8].copy_from_slice(&(val as i64).to_le_bytes()),
        DType::U64 => buf[..8].copy_from_slice(&(val as u64).to_le_bytes()),
        DType::I32 => buf[..4].copy_from_slice(&(val as i32).to_le_bytes()),
        DType::U32 => buf[..4].copy_from_slice(&(val as u32).to_le_bytes()),
        DType::I16 => buf[..2].copy_from_slice(&(val as i16).to_le_bytes()),
        DType::U16 => buf[..2].copy_from_slice(&(val as u16).to_le_bytes()),
        DType::I8 => buf[0] = (val as i8) as u8,
        DType::U8 => buf[0] = val as u8,
        DType::Bool => buf[0] = u8::from(val != 0.0),
        DType::Complex64 => buf[..4].copy_from_slice(&(val as f32).to_le_bytes()),
        DType::Complex128 => buf[..8].copy_from_slice(&val.to_le_bytes()),
    }
    (buf, dtype.byte_size())
}

fn checked_out_bytes(numel: usize, dtype: DType, op: &str) -> FireResult<usize> {
    numel
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: output byte size overflow")))
}

/// Computes cumulative sum along `dim` (supports floating-point, integer, bool, and strided views).
pub fn run_cumsum(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
) -> FireResult<PooledCpuBuffer> {
    let rank = x.shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "cumsum: dimension {dim} out of range for 0-D scalar"
            )));
        }
        return materialize_contiguous(pool, x);
    }
    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "cumsum: dimension {dim} out of range for shape {}",
            x.shape
        )));
    }

    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(checked_out_bytes(numel, x.dtype, "cumsum")?)?;
    if numel == 0 {
        return Ok(out);
    }

    let dims = x.shape.dims();
    let outer: usize = dims[..dim].iter().product();
    let axis_len = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product();
    let dim_stride = x.strides.as_slice()[dim];
    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();

    if x.dtype.is_floating_point() {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
                let mut acc = 0.0f64;
                for k in 0..axis_len {
                    let v = read_f64_at(src_bytes, x.dtype, base + k * dim_stride)?;
                    acc += v;
                    let out_idx = (o * axis_len + k) * inner + i;
                    write_f64_at(dst_bytes, x.dtype, out_idx, acc)?;
                }
            }
        }
    } else {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
                let mut acc = 0i64;
                for k in 0..axis_len {
                    let v = read_i64_any(src_bytes, x.dtype, base + k * dim_stride, "cumsum")?;
                    acc = acc.wrapping_add(v);
                    let out_idx = (o * axis_len + k) * inner + i;
                    write_i64_any(dst_bytes, x.dtype, out_idx, acc, "cumsum")?;
                }
            }
        }
    }
    Ok(out)
}

/// Computes `cumsum` backward (reverse cumulative sum along `dim`).
pub fn run_cumsum_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    dim: usize,
) -> FireResult<PooledCpuBuffer> {
    let rank = grad_out.shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "cumsum_backward: dimension {dim} out of range for 0-D scalar"
            )));
        }
        return materialize_contiguous(pool, grad_out);
    }
    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "cumsum_backward: dimension {dim} out of range for shape {}",
            grad_out.shape
        )));
    }

    let src_buf = require_cpu_buf(&grad_out)?;
    let numel = grad_out.shape.numel();
    let mut out =
        pool.alloc_zeroed(checked_out_bytes(numel, grad_out.dtype, "cumsum_backward")?)?;
    if numel == 0 {
        return Ok(out);
    }

    let dims = grad_out.shape.dims();
    let outer: usize = dims[..dim].iter().product();
    let axis_len = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product();
    let dim_stride = grad_out.strides.as_slice()[dim];
    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();

    if grad_out.dtype.is_floating_point() {
        for o in 0..outer {
            for i in 0..inner {
                let base =
                    slice_base_offset(grad_out.shape, grad_out.strides, grad_out.offset, dim, o, i);
                let mut acc = 0.0f64;
                for k in (0..axis_len).rev() {
                    let v = read_f64_at(src_bytes, grad_out.dtype, base + k * dim_stride)?;
                    acc += v;
                    let out_idx = (o * axis_len + k) * inner + i;
                    write_f64_at(dst_bytes, grad_out.dtype, out_idx, acc)?;
                }
            }
        }
    } else {
        for o in 0..outer {
            for i in 0..inner {
                let base =
                    slice_base_offset(grad_out.shape, grad_out.strides, grad_out.offset, dim, o, i);
                let mut acc = 0i64;
                for k in (0..axis_len).rev() {
                    let v = read_i64_any(
                        src_bytes,
                        grad_out.dtype,
                        base + k * dim_stride,
                        "cumsum_backward",
                    )?;
                    acc = acc.wrapping_add(v);
                    let out_idx = (o * axis_len + k) * inner + i;
                    write_i64_any(dst_bytes, grad_out.dtype, out_idx, acc, "cumsum_backward")?;
                }
            }
        }
    }
    Ok(out)
}

/// Computes cumulative product along `dim` (supports floating-point, integer, bool, and strided views).
pub fn run_cumprod(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
) -> FireResult<PooledCpuBuffer> {
    let rank = x.shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "cumprod: dimension {dim} out of range for 0-D scalar"
            )));
        }
        return materialize_contiguous(pool, x);
    }
    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "cumprod: dimension {dim} out of range for shape {}",
            x.shape
        )));
    }

    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(checked_out_bytes(numel, x.dtype, "cumprod")?)?;
    if numel == 0 {
        return Ok(out);
    }

    let dims = x.shape.dims();
    let outer: usize = dims[..dim].iter().product();
    let axis_len = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product();
    let dim_stride = x.strides.as_slice()[dim];
    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();

    if x.dtype.is_floating_point() {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
                let mut acc = 1.0f64;
                for k in 0..axis_len {
                    let v = read_f64_at(src_bytes, x.dtype, base + k * dim_stride)?;
                    acc *= v;
                    let out_idx = (o * axis_len + k) * inner + i;
                    write_f64_at(dst_bytes, x.dtype, out_idx, acc)?;
                }
            }
        }
    } else {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
                let mut acc = 1i64;
                for k in 0..axis_len {
                    let v = read_i64_any(src_bytes, x.dtype, base + k * dim_stride, "cumprod")?;
                    acc = acc.wrapping_mul(v);
                    let out_idx = (o * axis_len + k) * inner + i;
                    write_i64_any(dst_bytes, x.dtype, out_idx, acc, "cumprod")?;
                }
            }
        }
    }
    Ok(out)
}

/// Computes zero-safe `cumprod` backward along `dim`, handling 0, 1, or multiple zeros without NaN/Inf.
pub fn run_cumprod_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    y: TensorView<'_>,
    dim: usize,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "cumprod_backward")?;
    if grad_out.dtype != x.dtype || y.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "cumprod_backward dtype mismatch: grad_out={}, x={}, y={}",
            grad_out.dtype, x.dtype, y.dtype
        )));
    }
    if grad_out.shape != x.shape || y.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "cumprod_backward shape mismatch: grad_out={}, x={}, y={}",
            grad_out.shape, x.shape, y.shape
        )));
    }

    let rank = x.shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "cumprod_backward: dimension {dim} out of range for 0-D scalar"
            )));
        }
        return materialize_contiguous(pool, grad_out);
    }
    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "cumprod_backward: dimension {dim} out of range for shape {}",
            x.shape
        )));
    }

    let go_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let y_buf = require_cpu_buf(&y)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(checked_out_bytes(numel, x.dtype, "cumprod_backward")?)?;
    if numel == 0 {
        return Ok(out);
    }

    let dims = x.shape.dims();
    let outer: usize = dims[..dim].iter().product();
    let axis_len = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product();

    let go_stride = grad_out.strides.as_slice()[dim];
    let x_stride = x.strides.as_slice()[dim];
    let y_stride = y.strides.as_slice()[dim];

    let go_bytes = go_buf.as_slice();
    let x_bytes = x_buf.as_slice();
    let y_bytes = y_buf.as_slice();
    let dst_bytes = out.as_mut_slice();

    let mut g_lane = vec![0.0f64; axis_len];
    let mut x_lane = vec![0.0f64; axis_len];
    let mut y_lane = vec![0.0f64; axis_len];
    let mut dx_lane = vec![0.0f64; axis_len];

    for o in 0..outer {
        for i in 0..inner {
            let go_base =
                slice_base_offset(grad_out.shape, grad_out.strides, grad_out.offset, dim, o, i);
            let x_base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
            let y_base = slice_base_offset(y.shape, y.strides, y.offset, dim, o, i);

            let mut z0: Option<usize> = None;
            let mut z1: Option<usize> = None;
            for k in 0..axis_len {
                let xv = read_f64_at(x_bytes, x.dtype, x_base + k * x_stride)?;
                x_lane[k] = xv;
                g_lane[k] = read_f64_at(go_bytes, grad_out.dtype, go_base + k * go_stride)?;
                y_lane[k] = read_f64_at(y_bytes, y.dtype, y_base + k * y_stride)?;
                if xv == 0.0 {
                    if z0.is_none() {
                        z0 = Some(k);
                    } else if z1.is_none() {
                        z1 = Some(k);
                    }
                }
            }

            let prefix_end = z0.unwrap_or(axis_len);
            let mut suffix = 0.0f64;
            for idx in (0..prefix_end).rev() {
                suffix += g_lane[idx] * y_lane[idx];
                dx_lane[idx] = suffix / x_lane[idx];
            }

            if let Some(z0_idx) = z0 {
                let mut prod = 1.0f64;
                for &xv in &x_lane[..z0_idx] {
                    prod *= xv;
                }
                let upper = z1.unwrap_or(axis_len);
                let mut acc = g_lane[z0_idx] * prod;
                for j in (z0_idx + 1)..upper {
                    prod *= x_lane[j];
                    acc += g_lane[j] * prod;
                }
                dx_lane[z0_idx] = acc;
                for slot in &mut dx_lane[(z0_idx + 1)..axis_len] {
                    *slot = 0.0;
                }
            }

            for (k, &dx_val) in dx_lane.iter().enumerate() {
                let out_idx = (o * axis_len + k) * inner + i;
                write_f64_at(dst_bytes, x.dtype, out_idx, dx_val)?;
            }
        }
    }
    Ok(out)
}

/// Circularly shifts elements along `dims` (or over the flattened tensor when `dims` is `None`).
pub fn run_roll(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    shifts: &[isize],
    dims: Option<&[usize]>,
) -> FireResult<PooledCpuBuffer> {
    if shifts.is_empty() {
        return Err(FireError::InvalidArgument(
            "roll: shifts cannot be empty".into(),
        ));
    }

    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let elem_size = x.dtype.byte_size();
    let src_bytes = src_buf.as_slice();

    let Some(dim_list) = dims else {
        if shifts.len() != 1 {
            return Err(FireError::InvalidArgument(format!(
                "roll: dims must be specified when {} shifts are given",
                shifts.len()
            )));
        }
        let mut out = pool.alloc_zeroed(checked_out_bytes(numel, x.dtype, "roll")?)?;
        if numel == 0 {
            return Ok(out);
        }
        let n = numel as i128;
        let shift = (shifts[0] as i128).rem_euclid(n) as usize;
        let dst_bytes = out.as_mut_slice();
        for dst_flat in 0..numel {
            let src_flat = (dst_flat + numel - shift) % numel;
            let src_elem = view_elem_offset(&x, src_flat);
            copy_elem(src_bytes, dst_bytes, src_elem, dst_flat, elem_size, "roll")?;
        }
        return Ok(out);
    };

    if shifts.len() != dim_list.len() {
        return Err(FireError::InvalidArgument(format!(
            "roll: shifts length ({}) must match dims length ({})",
            shifts.len(),
            dim_list.len()
        )));
    }

    let rank = x.shape.rank();
    if rank == 0 {
        for &d in dim_list {
            if d != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "roll: dimension {d} out of range for 0-D scalar"
                )));
            }
        }
        return materialize_contiguous(pool, x);
    }

    let shape_dims = x.shape.dims();
    let mut net_shifts = vec![0i128; rank];
    for (&sh, &d) in shifts.iter().zip(dim_list) {
        if d >= rank {
            return Err(FireError::InvalidArgument(format!(
                "roll: dimension {d} out of range for shape {}",
                x.shape
            )));
        }
        net_shifts[d] += sh as i128;
    }

    let mut out = pool.alloc_zeroed(checked_out_bytes(numel, x.dtype, "roll")?)?;
    if numel == 0 {
        return Ok(out);
    }

    let pos_shifts: Vec<usize> = shape_dims
        .iter()
        .zip(&net_shifts)
        .map(|(&sz, &sh)| {
            if sz == 0 {
                0
            } else {
                sh.rem_euclid(sz as i128) as usize
            }
        })
        .collect();

    let x_strides = x.strides.as_slice();
    let dst_bytes = out.as_mut_slice();
    for flat in 0..numel {
        let mut rem = flat;
        let mut src_elem = x.offset;
        for d in (0..rank).rev() {
            let sz = shape_dims[d];
            let coord = rem % sz;
            rem /= sz;
            let src_coord = (coord + sz - pos_shifts[d]) % sz;
            src_elem += src_coord * x_strides[d];
        }
        copy_elem(src_bytes, dst_bytes, src_elem, flat, elem_size, "roll")?;
    }
    Ok(out)
}

/// Reverses the order of elements along each unique dimension in `dims`.
pub fn run_flip(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dims: &[usize],
) -> FireResult<PooledCpuBuffer> {
    let rank = x.shape.rank();
    let mut flipped = vec![false; rank];
    for &d in dims {
        if d >= rank {
            return Err(FireError::InvalidArgument(format!(
                "flip: dimension {d} out of range for shape {}",
                x.shape
            )));
        }
        if flipped[d] {
            return Err(FireError::InvalidArgument(format!(
                "flip: duplicate dimension {d}"
            )));
        }
        flipped[d] = true;
    }

    let numel = x.shape.numel();
    if dims.is_empty() || numel == 0 {
        return materialize_contiguous(pool, x);
    }

    let src_buf = require_cpu_buf(&x)?;
    let elem_size = x.dtype.byte_size();
    let mut out = pool.alloc_zeroed(checked_out_bytes(numel, x.dtype, "flip")?)?;
    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let shape_dims = x.shape.dims();
    let x_strides = x.strides.as_slice();

    for flat in 0..numel {
        let mut rem = flat;
        let mut src_elem = x.offset;
        for d in (0..rank).rev() {
            let sz = shape_dims[d];
            let coord = rem % sz;
            rem /= sz;
            let src_coord = if flipped[d] { sz - 1 - coord } else { coord };
            src_elem += src_coord * x_strides[d];
        }
        copy_elem(src_bytes, dst_bytes, src_elem, flat, elem_size, "flip")?;
    }
    Ok(out)
}

/// Tiles `x` along each dimension according to `repeats` (`repeats.len() >= x.shape.rank()`).
pub fn run_repeat(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    repeats: &[usize],
) -> FireResult<PooledCpuBuffer> {
    let in_rank = x.shape.rank();
    let out_rank = repeats.len();
    if out_rank < in_rank {
        return Err(FireError::InvalidArgument(format!(
            "repeat: number of repeat dimensions ({out_rank}) cannot be smaller than tensor rank ({in_rank})"
        )));
    }

    let pad = out_rank - in_rank;
    let in_dims = x.shape.dims();
    let mut out_dims = Vec::with_capacity(out_rank);
    let mut out_numel = 1usize;
    for d in 0..out_rank {
        let sz = if d < pad {
            repeats[d]
        } else {
            repeats[d].checked_mul(in_dims[d - pad]).ok_or_else(|| {
                FireError::InvalidArgument(format!("repeat: output dimension {d} overflows usize"))
            })?
        };
        out_dims.push(sz);
        out_numel = out_numel.checked_mul(sz).ok_or_else(|| {
            FireError::InvalidArgument("repeat: output numel overflows usize".into())
        })?;
    }

    let src_buf = require_cpu_buf(&x)?;
    let elem_size = x.dtype.byte_size();
    let mut out = pool.alloc_zeroed(checked_out_bytes(out_numel, x.dtype, "repeat")?)?;
    if out_numel == 0 {
        return Ok(out);
    }

    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let in_strides = x.strides.as_slice();

    for flat in 0..out_numel {
        let mut rem = flat;
        let mut src_elem = x.offset;
        for d in (0..out_rank).rev() {
            let sz = out_dims[d];
            let coord = rem % sz;
            rem /= sz;
            if d >= pad {
                let in_d = d - pad;
                let src_coord = coord % in_dims[in_d];
                src_elem += src_coord * in_strides[in_d];
            }
        }
        copy_elem(src_bytes, dst_bytes, src_elem, flat, elem_size, "repeat")?;
    }
    Ok(out)
}

/// Encodes integer `indices` into an `I64` one-hot buffer of shape `[...indices.shape, num_classes]`.
///
/// Validates `0 <= idx < num_classes` for every element in `indices`.
pub fn run_one_hot(
    pool: &Arc<CpuSlabPool>,
    indices: TensorView<'_>,
    num_classes: usize,
) -> FireResult<PooledCpuBuffer> {
    validate_index_dtype(indices.dtype, "one_hot")?;
    let idx_buf = require_cpu_buf(&indices)?;
    let in_numel = indices.shape.numel();
    let out_numel = in_numel.checked_mul(num_classes).ok_or_else(|| {
        FireError::InvalidArgument("one_hot: output numel overflows usize".into())
    })?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(out_numel, DType::I64, "one_hot")?)?;
    if in_numel == 0 {
        return Ok(out);
    }

    let idx_bytes = idx_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let one_le = 1i64.to_le_bytes();

    for flat in 0..in_numel {
        let pos = view_elem_offset(&indices, flat);
        let raw = read_index_i64(idx_bytes, indices.dtype, pos, "one_hot")?;
        if raw < 0 || (raw as usize) >= num_classes {
            return Err(FireError::OutOfBounds(format!(
                "one_hot: index {raw} out of bounds for num_classes={num_classes}"
            )));
        }
        let dst_elem = flat * num_classes + (raw as usize);
        let byte_off = dst_elem * 8;
        dst_bytes[byte_off..byte_off + 8].copy_from_slice(&one_le);
    }
    Ok(out)
}

fn validate_scatter_common(
    x: &TensorView<'_>,
    dim: usize,
    index: &TensorView<'_>,
    src: Option<&TensorView<'_>>,
    op: &str,
) -> FireResult<()> {
    validate_index_dtype(index.dtype, op)?;
    if let Some(sv) = src {
        if x.dtype != sv.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: dtype mismatch between self ({}) and src ({})",
                x.dtype, sv.dtype
            )));
        }
    }

    let rank = x.shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dimension {dim} out of range for 0-D scalar"
            )));
        }
        if index.shape.rank() != 0 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index rank {} must match self rank 0",
                index.shape.rank()
            )));
        }
        if let Some(sv) = src {
            if sv.shape.rank() != 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: src rank {} must match self rank 0",
                    sv.shape.rank()
                )));
            }
        }
        return Ok(());
    }

    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {}",
            x.shape
        )));
    }
    if index.shape.numel() == 0 {
        return Ok(());
    }
    if index.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: index rank {} must match self rank {rank}",
            index.shape.rank()
        )));
    }
    let x_dims = x.shape.dims();
    let idx_dims = index.shape.dims();
    for d in 0..rank {
        if d != dim && idx_dims[d] > x_dims[d] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index shape {} exceeds self shape {} at dim {d}",
                index.shape, x.shape
            )));
        }
    }
    if let Some(sv) = src {
        if sv.shape.rank() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: src rank {} must match self rank {rank}",
                sv.shape.rank()
            )));
        }
        let s_dims = sv.shape.dims();
        for d in 0..rank {
            if idx_dims[d] > s_dims[d] {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: index shape {} exceeds src shape {} at dim {d}",
                    index.shape, sv.shape
                )));
            }
        }
    }
    Ok(())
}

/// Out-of-place `scatter(dim, index, src)` writing elements from `src` into a copy of `x`.
pub fn run_scatter(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    src: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    validate_scatter_common(&x, dim, &index, Some(&src), "scatter")?;
    let idx_buf = require_cpu_buf(&index)?;
    let src_buf = require_cpu_buf(&src)?;
    let mut out = materialize_contiguous(pool, x)?;

    let idx_numel = index.shape.numel();
    if idx_numel == 0 {
        return Ok(out);
    }

    let idx_bytes = idx_buf.as_slice();
    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let elem_size = x.dtype.byte_size();

    if x.shape.rank() == 0 {
        let raw = read_index_i64(idx_bytes, index.dtype, index.offset, "scatter")?;
        let _ = check_index_bounds(raw, 1, 0, false, "scatter")?;
        copy_elem(src_bytes, dst_bytes, src.offset, 0, elem_size, "scatter")?;
        return Ok(out);
    }

    let rank = x.shape.rank();
    let idx_dims = index.shape.dims();
    let x_dim_size = x.shape.dims()[dim];
    let out_strides = Strides::contiguous(x.shape);
    let out_s = out_strides.as_slice();
    let src_s = src.strides.as_slice();

    for flat in 0..idx_numel {
        let idx_pos = view_elem_offset(&index, flat);
        let raw = read_index_i64(idx_bytes, index.dtype, idx_pos, "scatter")?;
        let dst_d = check_index_bounds(raw, x_dim_size, dim, false, "scatter")?;

        let mut rem = flat;
        let mut dst_elem = 0usize;
        let mut src_elem = src.offset;
        for d in (0..rank).rev() {
            let c = rem % idx_dims[d];
            rem /= idx_dims[d];
            src_elem += c * src_s[d];
            dst_elem += if d == dim { dst_d } else { c } * out_s[d];
        }
        copy_elem(
            src_bytes, dst_bytes, src_elem, dst_elem, elem_size, "scatter",
        )?;
    }
    Ok(out)
}

/// Out-of-place `scatter(dim, index, value)` writing scalar `value` into a copy of `x`.
pub fn run_scatter_scalar(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    value: f64,
) -> FireResult<PooledCpuBuffer> {
    validate_scatter_common(&x, dim, &index, None, "scatter_scalar")?;
    let idx_buf = require_cpu_buf(&index)?;
    let mut out = materialize_contiguous(pool, x)?;

    let idx_numel = index.shape.numel();
    if idx_numel == 0 {
        return Ok(out);
    }

    let idx_bytes = idx_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let (val_buf, elem_size) = encode_scalar_f64(value, x.dtype);
    let val_slice = &val_buf[..elem_size];

    if x.shape.rank() == 0 {
        let raw = read_index_i64(idx_bytes, index.dtype, index.offset, "scatter_scalar")?;
        let _ = check_index_bounds(raw, 1, 0, false, "scatter_scalar")?;
        dst_bytes[..elem_size].copy_from_slice(val_slice);
        return Ok(out);
    }

    let rank = x.shape.rank();
    let idx_dims = index.shape.dims();
    let x_dim_size = x.shape.dims()[dim];
    let out_strides = Strides::contiguous(x.shape);
    let out_s = out_strides.as_slice();

    for flat in 0..idx_numel {
        let idx_pos = view_elem_offset(&index, flat);
        let raw = read_index_i64(idx_bytes, index.dtype, idx_pos, "scatter_scalar")?;
        let dst_d = check_index_bounds(raw, x_dim_size, dim, false, "scatter_scalar")?;

        let mut rem = flat;
        let mut dst_elem = 0usize;
        for d in (0..rank).rev() {
            let c = rem % idx_dims[d];
            rem /= idx_dims[d];
            dst_elem += if d == dim { dst_d } else { c } * out_s[d];
        }
        let (d0, d1) = checked_elem_range(dst_elem, elem_size, dst_bytes.len(), "scatter_scalar")?;
        dst_bytes[d0..d1].copy_from_slice(val_slice);
    }
    Ok(out)
}

/// Out-of-place `scatter_add(dim, index, src)` accumulating `src` into a copy of `x`.
pub fn run_scatter_add_hp(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    src: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    validate_scatter_common(&x, dim, &index, Some(&src), "scatter_add")?;
    let idx_buf = require_cpu_buf(&index)?;
    let src_buf = require_cpu_buf(&src)?;
    let mut out = materialize_contiguous(pool, x)?;

    let idx_numel = index.shape.numel();
    if idx_numel == 0 {
        return Ok(out);
    }

    let idx_bytes = idx_buf.as_slice();
    let src_bytes = src_buf.as_slice();
    let x_numel = x.shape.numel();

    if x.shape.rank() == 0 {
        let raw = read_index_i64(idx_bytes, index.dtype, index.offset, "scatter_add")?;
        let _ = check_index_bounds(raw, 1, 0, false, "scatter_add")?;
        let dst_bytes = out.as_mut_slice();
        if x.dtype.is_floating_point() {
            let a = read_f64_at(dst_bytes, x.dtype, 0)?;
            let b = read_f64_at(src_bytes, src.dtype, src.offset)?;
            write_f64_at(dst_bytes, x.dtype, 0, a + b)?;
        } else if x.dtype == DType::Bool {
            let a = read_i64_any(dst_bytes, DType::Bool, 0, "scatter_add")? != 0;
            let b = read_i64_any(src_bytes, DType::Bool, src.offset, "scatter_add")? != 0;
            dst_bytes[0] = u8::from(a || b);
        } else {
            let a = read_i64_any(dst_bytes, x.dtype, 0, "scatter_add")?;
            let b = read_i64_any(src_bytes, src.dtype, src.offset, "scatter_add")?;
            write_i64_any(dst_bytes, x.dtype, 0, a.wrapping_add(b), "scatter_add")?;
        }
        return Ok(out);
    }

    let rank = x.shape.rank();
    let idx_dims = index.shape.dims();
    let x_dim_size = x.shape.dims()[dim];
    let out_strides = Strides::contiguous(x.shape);
    let out_s = out_strides.as_slice();
    let src_s = src.strides.as_slice();

    if x.dtype.is_floating_point() {
        let dst_bytes = out.as_mut_slice();
        let mut acc = Vec::with_capacity(x_numel);
        for flat in 0..x_numel {
            acc.push(read_f64_at(dst_bytes, x.dtype, flat)?);
        }
        for flat in 0..idx_numel {
            let idx_pos = view_elem_offset(&index, flat);
            let raw = read_index_i64(idx_bytes, index.dtype, idx_pos, "scatter_add")?;
            let dst_d = check_index_bounds(raw, x_dim_size, dim, false, "scatter_add")?;

            let mut rem = flat;
            let mut dst_elem = 0usize;
            let mut src_elem = src.offset;
            for d in (0..rank).rev() {
                let c = rem % idx_dims[d];
                rem /= idx_dims[d];
                src_elem += c * src_s[d];
                dst_elem += if d == dim { dst_d } else { c } * out_s[d];
            }
            let sv = read_f64_at(src_bytes, src.dtype, src_elem)?;
            acc[dst_elem] += sv;
        }
        for (flat, &v) in acc.iter().enumerate() {
            write_f64_at(dst_bytes, x.dtype, flat, v)?;
        }
    } else if x.dtype == DType::Bool {
        let dst_bytes = out.as_mut_slice();
        for flat in 0..idx_numel {
            let idx_pos = view_elem_offset(&index, flat);
            let raw = read_index_i64(idx_bytes, index.dtype, idx_pos, "scatter_add")?;
            let dst_d = check_index_bounds(raw, x_dim_size, dim, false, "scatter_add")?;

            let mut rem = flat;
            let mut dst_elem = 0usize;
            let mut src_elem = src.offset;
            for d in (0..rank).rev() {
                let c = rem % idx_dims[d];
                rem /= idx_dims[d];
                src_elem += c * src_s[d];
                dst_elem += if d == dim { dst_d } else { c } * out_s[d];
            }
            let sv = read_i64_any(src_bytes, DType::Bool, src_elem, "scatter_add")? != 0;
            dst_bytes[dst_elem] |= u8::from(sv);
        }
    } else {
        let dst_bytes = out.as_mut_slice();
        let mut acc = Vec::with_capacity(x_numel);
        for flat in 0..x_numel {
            acc.push(read_i64_any(dst_bytes, x.dtype, flat, "scatter_add")?);
        }
        for flat in 0..idx_numel {
            let idx_pos = view_elem_offset(&index, flat);
            let raw = read_index_i64(idx_bytes, index.dtype, idx_pos, "scatter_add")?;
            let dst_d = check_index_bounds(raw, x_dim_size, dim, false, "scatter_add")?;

            let mut rem = flat;
            let mut dst_elem = 0usize;
            let mut src_elem = src.offset;
            for d in (0..rank).rev() {
                let c = rem % idx_dims[d];
                rem /= idx_dims[d];
                src_elem += c * src_s[d];
                dst_elem += if d == dim { dst_d } else { c } * out_s[d];
            }
            let sv = read_i64_any(src_bytes, src.dtype, src_elem, "scatter_add")?;
            acc[dst_elem] = acc[dst_elem].wrapping_add(sv);
        }
        for (flat, &v) in acc.iter().enumerate() {
            write_i64_any(dst_bytes, x.dtype, flat, v, "scatter_add")?;
        }
    }
    Ok(out)
}

/// Gathers values along `dim` with PyTorch-compatible negative index normalization and
/// broadcasting across all non-`dim` axes.
pub fn run_take_along_dim(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    indices: TensorView<'_>,
    dim: usize,
) -> FireResult<PooledCpuBuffer> {
    validate_index_dtype(indices.dtype, "take_along_dim")?;
    let x_buf = require_cpu_buf(&x)?;
    let idx_buf = require_cpu_buf(&indices)?;

    let rank = x.shape.rank();
    if indices.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "take_along_dim: input rank {rank} must match indices rank {}",
            indices.shape.rank()
        )));
    }

    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "take_along_dim: dimension {dim} out of range for 0-D scalar"
            )));
        }
        let raw = read_index_i64(
            idx_buf.as_slice(),
            indices.dtype,
            indices.offset,
            "take_along_dim",
        )?;
        let _ = check_index_bounds(raw, 1, 0, true, "take_along_dim")?;
        return materialize_contiguous(pool, x);
    }

    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "take_along_dim: dimension {dim} out of range for shape {}",
            x.shape
        )));
    }

    let x_dims = x.shape.dims();
    let idx_dims = indices.shape.dims();
    let x_s = x.strides.as_slice();
    let idx_s = indices.strides.as_slice();

    let mut out_dims = Vec::with_capacity(rank);
    let mut x_bcast_strides = Vec::with_capacity(rank);
    let mut idx_bcast_strides = Vec::with_capacity(rank);
    let mut out_numel = 1usize;

    for d in 0..rank {
        if d == dim {
            out_dims.push(idx_dims[d]);
            x_bcast_strides.push(x_s[d]);
            idx_bcast_strides.push(idx_s[d]);
            out_numel = out_numel.checked_mul(idx_dims[d]).ok_or_else(|| {
                FireError::InvalidArgument("take_along_dim: output numel overflow".into())
            })?;
        } else {
            let xd = x_dims[d];
            let id = idx_dims[d];
            let od = if xd == id {
                xd
            } else if xd == 1 {
                id
            } else if id == 1 {
                xd
            } else {
                return Err(FireError::ShapeMismatch(format!(
                    "take_along_dim: cannot broadcast non-dim axis {d} ({xd} vs {id}) for shapes {} and {}",
                    x.shape, indices.shape
                )));
            };
            out_dims.push(od);
            x_bcast_strides.push(if xd == 1 && od != 1 { 0 } else { x_s[d] });
            idx_bcast_strides.push(if id == 1 && od != 1 { 0 } else { idx_s[d] });
            out_numel = out_numel.checked_mul(od).ok_or_else(|| {
                FireError::InvalidArgument("take_along_dim: output numel overflow".into())
            })?;
        }
    }

    let elem_size = x.dtype.byte_size();
    let mut out = pool.alloc_zeroed(checked_out_bytes(out_numel, x.dtype, "take_along_dim")?)?;
    if out_numel == 0 {
        return Ok(out);
    }

    let x_bytes = x_buf.as_slice();
    let idx_bytes = idx_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let x_dim_size = x_dims[dim];

    for flat in 0..out_numel {
        let mut rem = flat;
        let mut idx_elem = indices.offset;
        let mut x_base = x.offset;
        for d in (0..rank).rev() {
            let c = rem % out_dims[d];
            rem /= out_dims[d];
            idx_elem += c * idx_bcast_strides[d];
            if d != dim {
                x_base += c * x_bcast_strides[d];
            }
        }
        let raw = read_index_i64(idx_bytes, indices.dtype, idx_elem, "take_along_dim")?;
        let norm = check_index_bounds(raw, x_dim_size, dim, true, "take_along_dim")?;
        let x_elem = x_base + norm * x_bcast_strides[dim];
        copy_elem(
            x_bytes,
            dst_bytes,
            x_elem,
            flat,
            elem_size,
            "take_along_dim",
        )?;
    }
    Ok(out)
}

fn read_1d_indices(
    index: &TensorView<'_>,
    dim_size: usize,
    dim: usize,
    allow_negative: bool,
    op: &str,
) -> FireResult<Vec<usize>> {
    validate_index_dtype(index.dtype, op)?;
    if index.shape.rank() > 1 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: index must be 0-D or 1-D, got {}",
            index.shape
        )));
    }
    let idx_buf = require_cpu_buf(index)?;
    let idx_bytes = idx_buf.as_slice();
    let idx_len = index.shape.numel();
    let mut out = Vec::with_capacity(idx_len);
    for k in 0..idx_len {
        let pos = view_elem_offset(index, k);
        let raw = read_index_i64(idx_bytes, index.dtype, pos, op)?;
        out.push(check_index_bounds(raw, dim_size, dim, allow_negative, op)?);
    }
    Ok(out)
}

fn validate_index_source_shapes(
    x: &TensorView<'_>,
    dim: usize,
    idx_len: usize,
    source: &TensorView<'_>,
    op: &str,
) -> FireResult<()> {
    if x.dtype != source.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: dtype mismatch between self ({}) and source ({})",
            x.dtype, source.dtype
        )));
    }
    let rank = x.shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dimension {dim} out of range for 0-D scalar"
            )));
        }
        if source.shape.rank() > 1 || source.shape.numel() != idx_len {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: source shape {} incompatible with 0-D self and index length {idx_len}",
                source.shape
            )));
        }
        return Ok(());
    }
    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {}",
            x.shape
        )));
    }
    if source.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: source rank {} must match self rank {rank}",
            source.shape.rank()
        )));
    }
    let x_dims = x.shape.dims();
    let s_dims = source.shape.dims();
    for d in 0..rank {
        let expected = if d == dim { idx_len } else { x_dims[d] };
        if s_dims[d] != expected {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: source shape {} must match expected size {expected} at dim {d} (self {})",
                source.shape, x.shape
            )));
        }
    }
    Ok(())
}

/// Out-of-place `index_add(dim, index, source, alpha)` accumulating `alpha * source` along `dim`.
pub fn run_index_add(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    source: TensorView<'_>,
    alpha: f64,
) -> FireResult<PooledCpuBuffer> {
    if index.shape.rank() > 1 {
        return Err(FireError::ShapeMismatch(format!(
            "index_add: index must be 0-D or 1-D, got {}",
            index.shape
        )));
    }
    let idx_len = index.shape.numel();
    validate_index_source_shapes(&x, dim, idx_len, &source, "index_add")?;
    let src_buf = require_cpu_buf(&source)?;
    let mut out = materialize_contiguous(pool, x)?;

    let dim_size = if x.shape.rank() == 0 {
        1
    } else {
        x.shape.dims()[dim]
    };
    let indices = read_1d_indices(&index, dim_size, dim, false, "index_add")?;
    if indices.is_empty() || x.shape.numel() == 0 {
        return Ok(out);
    }

    let src_bytes = src_buf.as_slice();
    if x.shape.rank() == 0 {
        let dst_bytes = out.as_mut_slice();
        if x.dtype.is_floating_point() {
            let mut acc = read_f64_at(dst_bytes, x.dtype, 0)?;
            for k in 0..indices.len() {
                let sv = read_f64_at(src_bytes, source.dtype, view_elem_offset(&source, k))?;
                acc += alpha * sv;
            }
            write_f64_at(dst_bytes, x.dtype, 0, acc)?;
        } else if x.dtype == DType::Bool {
            let mut acc = read_i64_any(dst_bytes, DType::Bool, 0, "index_add")? != 0;
            let a_nonzero = alpha != 0.0;
            for k in 0..indices.len() {
                let sv = read_i64_any(
                    src_bytes,
                    DType::Bool,
                    view_elem_offset(&source, k),
                    "index_add",
                )? != 0;
                acc |= a_nonzero && sv;
            }
            dst_bytes[0] = u8::from(acc);
        } else {
            let mut acc = read_i64_any(dst_bytes, x.dtype, 0, "index_add")?;
            let alpha_i = if x.dtype == DType::U64 {
                (alpha as u64) as i64
            } else {
                alpha as i64
            };
            for k in 0..indices.len() {
                let sv = read_i64_any(
                    src_bytes,
                    source.dtype,
                    view_elem_offset(&source, k),
                    "index_add",
                )?;
                acc = acc.wrapping_add(sv.wrapping_mul(alpha_i));
            }
            write_i64_any(dst_bytes, x.dtype, 0, acc, "index_add")?;
        }
        return Ok(out);
    }

    let x_dims = x.shape.dims();
    let outer: usize = x_dims[..dim].iter().product();
    let axis_len = x_dims[dim];
    let inner: usize = x_dims[dim + 1..].iter().product();
    let src_dim_stride = source.strides.as_slice()[dim];
    let x_numel = x.shape.numel();
    let dst_bytes = out.as_mut_slice();

    if x.dtype.is_floating_point() {
        let mut acc = Vec::with_capacity(x_numel);
        for flat in 0..x_numel {
            acc.push(read_f64_at(dst_bytes, x.dtype, flat)?);
        }
        for o in 0..outer {
            for i in 0..inner {
                let src_base =
                    slice_base_offset(source.shape, source.strides, source.offset, dim, o, i);
                for (k, &dst_d) in indices.iter().enumerate() {
                    let sv = read_f64_at(src_bytes, source.dtype, src_base + k * src_dim_stride)?;
                    let dst_idx = (o * axis_len + dst_d) * inner + i;
                    acc[dst_idx] += alpha * sv;
                }
            }
        }
        for (flat, &v) in acc.iter().enumerate() {
            write_f64_at(dst_bytes, x.dtype, flat, v)?;
        }
    } else if x.dtype == DType::Bool {
        let a_nonzero = alpha != 0.0;
        for o in 0..outer {
            for i in 0..inner {
                let src_base =
                    slice_base_offset(source.shape, source.strides, source.offset, dim, o, i);
                for (k, &dst_d) in indices.iter().enumerate() {
                    let sv = read_i64_any(
                        src_bytes,
                        DType::Bool,
                        src_base + k * src_dim_stride,
                        "index_add",
                    )? != 0;
                    let dst_idx = (o * axis_len + dst_d) * inner + i;
                    dst_bytes[dst_idx] |= u8::from(a_nonzero && sv);
                }
            }
        }
    } else {
        let alpha_i = if x.dtype == DType::U64 {
            (alpha as u64) as i64
        } else {
            alpha as i64
        };
        let mut acc = Vec::with_capacity(x_numel);
        for flat in 0..x_numel {
            acc.push(read_i64_any(dst_bytes, x.dtype, flat, "index_add")?);
        }
        for o in 0..outer {
            for i in 0..inner {
                let src_base =
                    slice_base_offset(source.shape, source.strides, source.offset, dim, o, i);
                for (k, &dst_d) in indices.iter().enumerate() {
                    let sv = read_i64_any(
                        src_bytes,
                        source.dtype,
                        src_base + k * src_dim_stride,
                        "index_add",
                    )?;
                    let dst_idx = (o * axis_len + dst_d) * inner + i;
                    acc[dst_idx] = acc[dst_idx].wrapping_add(sv.wrapping_mul(alpha_i));
                }
            }
        }
        for (flat, &v) in acc.iter().enumerate() {
            write_i64_any(dst_bytes, x.dtype, flat, v, "index_add")?;
        }
    }
    Ok(out)
}

/// Out-of-place `index_copy(dim, index, source)` copying slices of `source` into `x` along `dim`.
pub fn run_index_copy(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    source: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    if index.shape.rank() > 1 {
        return Err(FireError::ShapeMismatch(format!(
            "index_copy: index must be 0-D or 1-D, got {}",
            index.shape
        )));
    }
    let idx_len = index.shape.numel();
    validate_index_source_shapes(&x, dim, idx_len, &source, "index_copy")?;
    let src_buf = require_cpu_buf(&source)?;
    let mut out = materialize_contiguous(pool, x)?;

    let dim_size = if x.shape.rank() == 0 {
        1
    } else {
        x.shape.dims()[dim]
    };
    let indices = read_1d_indices(&index, dim_size, dim, false, "index_copy")?;
    if indices.is_empty() || x.shape.numel() == 0 {
        return Ok(out);
    }

    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let elem_size = x.dtype.byte_size();

    if x.shape.rank() == 0 {
        let last_k = indices.len() - 1;
        let src_elem = view_elem_offset(&source, last_k);
        copy_elem(src_bytes, dst_bytes, src_elem, 0, elem_size, "index_copy")?;
        return Ok(out);
    }

    let x_dims = x.shape.dims();
    let outer: usize = x_dims[..dim].iter().product();
    let axis_len = x_dims[dim];
    let inner: usize = x_dims[dim + 1..].iter().product();
    let src_dim_stride = source.strides.as_slice()[dim];

    for o in 0..outer {
        for i in 0..inner {
            let src_base =
                slice_base_offset(source.shape, source.strides, source.offset, dim, o, i);
            for (k, &dst_d) in indices.iter().enumerate() {
                let dst_idx = (o * axis_len + dst_d) * inner + i;
                copy_elem(
                    src_bytes,
                    dst_bytes,
                    src_base + k * src_dim_stride,
                    dst_idx,
                    elem_size,
                    "index_copy",
                )?;
            }
        }
    }
    Ok(out)
}

/// Out-of-place `index_fill(dim, index, value)` filling slices along `dim` (supports negative indices).
pub fn run_index_fill(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    value: f64,
) -> FireResult<PooledCpuBuffer> {
    let rank = x.shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "index_fill: dimension {dim} out of range for 0-D scalar"
            )));
        }
    } else if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "index_fill: dimension {dim} out of range for shape {}",
            x.shape
        )));
    }

    let mut out = materialize_contiguous(pool, x)?;
    let dim_size = if rank == 0 { 1 } else { x.shape.dims()[dim] };
    let indices = read_1d_indices(&index, dim_size, dim, true, "index_fill")?;
    if indices.is_empty() || x.shape.numel() == 0 {
        return Ok(out);
    }

    let (val_buf, elem_size) = encode_scalar_f64(value, x.dtype);
    let val_slice = &val_buf[..elem_size];
    let dst_bytes = out.as_mut_slice();

    if rank == 0 {
        dst_bytes[..elem_size].copy_from_slice(val_slice);
        return Ok(out);
    }

    let x_dims = x.shape.dims();
    let outer: usize = x_dims[..dim].iter().product();
    let axis_len = x_dims[dim];
    let inner: usize = x_dims[dim + 1..].iter().product();

    for o in 0..outer {
        for &dst_d in &indices {
            for i in 0..inner {
                let dst_idx = (o * axis_len + dst_d) * inner + i;
                let (d0, d1) =
                    checked_elem_range(dst_idx, elem_size, dst_bytes.len(), "index_fill")?;
                dst_bytes[d0..d1].copy_from_slice(val_slice);
            }
        }
    }
    Ok(out)
}
