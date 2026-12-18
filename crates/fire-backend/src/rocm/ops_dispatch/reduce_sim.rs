//! Host-RAM mock ROCm mathematical simulator for reductions, predicates, fused binary,
//! scatter-reduce, segment-reduce, and order statistics (active only for `Mock ROCm GPU`).

use std::cmp::Ordering;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::{read_float_at, write_float_at};
use crate::rocm::pool::RocmBuffer;
use crate::TensorView;

#[inline]
pub(super) fn read_i64_at(bytes: &[u8], dtype: DType, idx: usize) -> FireResult<i64> {
    let es = dtype.byte_size();
    let s = idx
        .checked_mul(es)
        .ok_or_else(|| FireError::OutOfBounds("mock read_i64_at overflow".into()))?;
    let e = s
        .checked_add(es)
        .ok_or_else(|| FireError::OutOfBounds("mock read_i64_at end overflow".into()))?;
    if e > bytes.len() {
        return Err(FireError::OutOfBounds("mock read_i64_at OOB".into()));
    }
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
        DType::I32 => Ok(i64::from(i32::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
        ]))),
        DType::I8 => Ok(i64::from(bytes[s] as i8)),
        DType::U8 => Ok(i64::from(bytes[s])),
        DType::I16 => Ok(i64::from(i16::from_le_bytes([bytes[s], bytes[s + 1]]))),
        DType::U16 => Ok(i64::from(u16::from_le_bytes([bytes[s], bytes[s + 1]]))),
        DType::U32 => Ok(i64::from(u32::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
        ]))),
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
        DType::Bool => Ok(i64::from(bytes[s] != 0)),
        other => Err(FireError::DTypeMismatch(format!(
            "mock read_i64_at unsupported dtype {other}"
        ))),
    }
}

#[inline]
fn write_i64_at(bytes: &mut [u8], dtype: DType, idx: usize, val: i64) -> FireResult<()> {
    let es = dtype.byte_size();
    let s = idx
        .checked_mul(es)
        .ok_or_else(|| FireError::OutOfBounds("mock write_i64_at overflow".into()))?;
    let e = s
        .checked_add(es)
        .ok_or_else(|| FireError::OutOfBounds("mock write_i64_at end overflow".into()))?;
    if e > bytes.len() {
        return Err(FireError::OutOfBounds("mock write_i64_at OOB".into()));
    }
    match dtype {
        DType::I64 => bytes[s..e].copy_from_slice(&val.to_le_bytes()),
        DType::I32 => bytes[s..e].copy_from_slice(&(val as i32).to_le_bytes()),
        DType::I8 => bytes[s] = (val as i8) as u8,
        DType::U8 => bytes[s] = val as u8,
        DType::I16 => bytes[s..e].copy_from_slice(&(val as i16).to_le_bytes()),
        DType::U16 => bytes[s..e].copy_from_slice(&(val as u16).to_le_bytes()),
        DType::U32 => bytes[s..e].copy_from_slice(&(val as u32).to_le_bytes()),
        DType::U64 => bytes[s..e].copy_from_slice(&(val as u64).to_le_bytes()),
        DType::Bool => bytes[s] = u8::from(val != 0),
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "mock write_i64_at unsupported dtype {other}"
            )));
        }
    }
    Ok(())
}

#[inline]
fn quantize_f32(v: f32, dtype: DType) -> f32 {
    match dtype {
        DType::F16 => DType::f16_bits_to_f32(DType::f32_to_f16_bits(v)),
        DType::BF16 => DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(v)),
        DType::F8E4M3Fn => DType::f8e4m3fn_bits_to_f32(DType::f32_to_f8e4m3fn_bits(v)),
        DType::F8E5M2 => DType::f8e5m2_bits_to_f32(DType::f32_to_f8e5m2_bits(v)),
        _ => v,
    }
}

pub(super) fn sim_logsumexp_fwd(
    x_buf: &RocmBuffer,
    out_buf: &RocmBuffer,
    x_off: usize,
    outer: usize,
    axis: usize,
    inner: usize,
    dtype: DType,
) -> FireResult<()> {
    let xb = x_buf.read_to_host_bytes()?;
    let slices = outer * inner;
    let mut ob = vec![0u8; slices * dtype.byte_size()];
    for s in 0..slices {
        if axis == 0 {
            write_float_at(&mut ob, dtype, s, f32::NEG_INFINITY)?;
            continue;
        }
        let o = s / inner;
        let i = s % inner;
        let base = x_off + o * axis * inner + i;
        let mut m = read_float_at(&xb, dtype, base)?;
        let mut has_nan = m.is_nan();
        for a in 1..axis {
            let v = read_float_at(&xb, dtype, base + a * inner)?;
            if v.is_nan() {
                has_nan = true;
                break;
            }
            if v > m {
                m = v;
            }
        }
        let res = if has_nan {
            f32::NAN
        } else if m.is_infinite() {
            m
        } else {
            let mut sum = 0.0f32;
            for a in 0..axis {
                let v = read_float_at(&xb, dtype, base + a * inner)?;
                sum += (v - m).exp();
            }
            m + sum.ln()
        };
        write_float_at(&mut ob, dtype, s, res)?;
    }
    out_buf.write_from_host_bytes(&ob)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_logsumexp_bwd(
    g_buf: &RocmBuffer,
    x_buf: &RocmBuffer,
    lse_buf: &RocmBuffer,
    gx_buf: &RocmBuffer,
    g_off: usize,
    x_off: usize,
    lse_off: usize,
    outer: usize,
    axis: usize,
    inner: usize,
    dtype: DType,
) -> FireResult<()> {
    let gb = g_buf.read_to_host_bytes()?;
    let xb = x_buf.read_to_host_bytes()?;
    let lb = lse_buf.read_to_host_bytes()?;
    let total = outer * axis * inner;
    let mut gxb = vec![0u8; total * dtype.byte_size()];
    for flat in 0..total {
        let i = flat % inner;
        let o = (flat / inner) / axis;
        let slice = o * inner + i;
        let g = read_float_at(&gb, dtype, g_off + slice)?;
        let xv = read_float_at(&xb, dtype, x_off + flat)?;
        let lv = read_float_at(&lb, dtype, lse_off + slice)?;
        let res = if g.is_nan() || xv.is_nan() || lv.is_nan() {
            f32::NAN
        } else if lv.is_infinite() && lv < 0.0 {
            0.0
        } else {
            g * (xv - lv).exp()
        };
        write_float_at(&mut gxb, dtype, flat, res)?;
    }
    gx_buf.write_from_host_bytes(&gxb)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_amax_amin_fwd(
    x_buf: &RocmBuffer,
    out_buf: &RocmBuffer,
    x_off: usize,
    outer: usize,
    axis: usize,
    inner: usize,
    is_max: bool,
    dtype: DType,
) -> FireResult<()> {
    let xb = x_buf.read_to_host_bytes()?;
    let slices = outer * inner;
    let mut ob = vec![0u8; slices * dtype.byte_size()];
    for s in 0..slices {
        let o = s / inner;
        let i = s % inner;
        let base = x_off + o * axis * inner + i;
        if dtype.is_floating_point() {
            let mut best = read_float_at(&xb, dtype, base)?;
            for a in 1..axis {
                let v = read_float_at(&xb, dtype, base + a * inner)?;
                if v.is_nan() {
                    best = v;
                    break;
                }
                if !best.is_nan() && ((is_max && v > best) || (!is_max && v < best)) {
                    best = v;
                }
            }
            write_float_at(&mut ob, dtype, s, best)?;
        } else {
            let mut best = read_i64_at(&xb, dtype, base)?;
            for a in 1..axis {
                let v = read_i64_at(&xb, dtype, base + a * inner)?;
                if (is_max && v > best) || (!is_max && v < best) {
                    best = v;
                }
            }
            write_i64_at(&mut ob, dtype, s, best)?;
        }
    }
    out_buf.write_from_host_bytes(&ob)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_amax_amin_bwd(
    g_buf: &RocmBuffer,
    x_buf: &RocmBuffer,
    y_buf: &RocmBuffer,
    gx_buf: &RocmBuffer,
    g_off: usize,
    x_off: usize,
    y_off: usize,
    outer: usize,
    axis: usize,
    inner: usize,
    dtype: DType,
) -> FireResult<()> {
    let gb = g_buf.read_to_host_bytes()?;
    let xb = x_buf.read_to_host_bytes()?;
    let yb = y_buf.read_to_host_bytes()?;
    let total = outer * axis * inner;
    let mut gxb = vec![0u8; total * dtype.byte_size()];
    for s in 0..(outer * inner) {
        let o = s / inner;
        let i = s % inner;
        let base_out = o * axis * inner + i;
        let base_x = x_off + base_out;
        let g = read_float_at(&gb, dtype, g_off + s)?;
        let yv = read_float_at(&yb, dtype, y_off + s)?;
        if yv.is_nan() {
            for a in 0..axis {
                write_float_at(&mut gxb, dtype, base_out + a * inner, f32::NAN)?;
            }
            continue;
        }
        let mut ties = 0usize;
        for a in 0..axis {
            let xv = read_float_at(&xb, dtype, base_x + a * inner)?;
            if xv == yv {
                ties += 1;
            }
        }
        if ties == 0 {
            for a in 0..axis {
                write_float_at(&mut gxb, dtype, base_out + a * inner, f32::NAN)?;
            }
            continue;
        }
        let share = g / (ties as f32);
        let zero_share = 0.0f32 * share;
        for a in 0..axis {
            let xv = read_float_at(&xb, dtype, base_x + a * inner)?;
            write_float_at(
                &mut gxb,
                dtype,
                base_out + a * inner,
                if xv == yv { share } else { zero_share },
            )?;
        }
    }
    gx_buf.write_from_host_bytes(&gxb)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_nan_reduce(
    x_buf: &RocmBuffer,
    out_buf: &RocmBuffer,
    x_off: usize,
    outer: usize,
    axis: usize,
    inner: usize,
    is_mean: bool,
    dtype: DType,
) -> FireResult<()> {
    let xb = x_buf.read_to_host_bytes()?;
    let slices = outer * inner;
    let mut ob = vec![0u8; slices * dtype.byte_size()];
    for s in 0..slices {
        let o = s / inner;
        let i = s % inner;
        let base = x_off + o * axis * inner + i;
        if dtype.is_floating_point() {
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for a in 0..axis {
                let v = read_float_at(&xb, dtype, base + a * inner)?;
                if !v.is_nan() {
                    sum += v;
                    cnt += 1;
                }
            }
            let res = if is_mean {
                if cnt == 0 {
                    f32::NAN
                } else {
                    sum / (cnt as f32)
                }
            } else {
                sum
            };
            write_float_at(&mut ob, dtype, s, res)?;
        } else {
            let mut sum = 0i64;
            for a in 0..axis {
                sum = sum.wrapping_add(read_i64_at(&xb, dtype, base + a * inner)?);
            }
            write_i64_at(&mut ob, dtype, s, sum)?;
        }
    }
    out_buf.write_from_host_bytes(&ob)
}

pub(super) fn sim_prod_fwd(
    x_buf: &RocmBuffer,
    out_buf: &RocmBuffer,
    x_off: usize,
    outer: usize,
    axis: usize,
    inner: usize,
    dtype: DType,
) -> FireResult<()> {
    let xb = x_buf.read_to_host_bytes()?;
    let slices = outer * inner;
    let mut ob = vec![0u8; slices * dtype.byte_size()];
    for s in 0..slices {
        let o = s / inner;
        let i = s % inner;
        let base = x_off + o * axis * inner + i;
        if dtype.is_floating_point() {
            let mut acc = 1.0f32;
            for a in 0..axis {
                acc *= read_float_at(&xb, dtype, base + a * inner)?;
            }
            write_float_at(&mut ob, dtype, s, acc)?;
        } else {
            let mut acc = 1i64;
            for a in 0..axis {
                acc = acc.wrapping_mul(read_i64_at(&xb, dtype, base + a * inner)?);
            }
            write_i64_at(&mut ob, dtype, s, acc)?;
        }
    }
    out_buf.write_from_host_bytes(&ob)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_prod_bwd(
    g_buf: &RocmBuffer,
    x_buf: &RocmBuffer,
    gx_buf: &RocmBuffer,
    g_off: usize,
    x_off: usize,
    outer: usize,
    axis: usize,
    inner: usize,
    dtype: DType,
) -> FireResult<()> {
    let gb = g_buf.read_to_host_bytes()?;
    let xb = x_buf.read_to_host_bytes()?;
    let total = outer * axis * inner;
    let mut gxb = vec![0u8; total * dtype.byte_size()];
    for s in 0..(outer * inner) {
        let o = s / inner;
        let i = s % inner;
        let base_out = o * axis * inner + i;
        let base_x = x_off + base_out;
        let g = read_float_at(&gb, dtype, g_off + s)?;
        let mut zc = 0usize;
        let mut nzp = 1.0f32;
        for a in 0..axis {
            let v = read_float_at(&xb, dtype, base_x + a * inner)?;
            if v == 0.0 {
                zc += 1;
            } else {
                nzp *= v;
            }
        }
        for a in 0..axis {
            let v = read_float_at(&xb, dtype, base_x + a * inner)?;
            let prod_other = if nzp.is_finite() && nzp != 0.0 && v.is_finite() {
                if v == 0.0 {
                    if zc == 1 {
                        nzp
                    } else {
                        0.0
                    }
                } else if zc > 0 {
                    0.0
                } else {
                    nzp / v
                }
            } else {
                let mut p = 1.0f32;
                for j in 0..axis {
                    if j != a {
                        p *= read_float_at(&xb, dtype, base_x + j * inner)?;
                    }
                }
                p
            };
            write_float_at(&mut gxb, dtype, base_out + a * inner, g * prod_other)?;
        }
    }
    gx_buf.write_from_host_bytes(&gxb)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_addcmul_addcdiv(
    in_buf: &RocmBuffer,
    t1_buf: &RocmBuffer,
    t2_buf: &RocmBuffer,
    out_buf: &RocmBuffer,
    out_shape: &Shape,
    in_strides: &Strides,
    t1_strides: &Strides,
    t2_strides: &Strides,
    in_off: usize,
    t1_off: usize,
    t2_off: usize,
    value: f32,
    is_div: bool,
    dtype: DType,
) -> FireResult<()> {
    let ib = in_buf.read_to_host_bytes()?;
    let b1 = t1_buf.read_to_host_bytes()?;
    let b2 = t2_buf.read_to_host_bytes()?;
    let n = out_shape.numel();
    let mut ob = vec![0u8; n * dtype.byte_size()];
    for flat in 0..n {
        let pi = in_strides.offset_for_flat(out_shape, in_off, flat);
        let p1 = t1_strides.offset_for_flat(out_shape, t1_off, flat);
        let p2 = t2_strides.offset_for_flat(out_shape, t2_off, flat);
        let vi = read_float_at(&ib, dtype, pi)?;
        let v1 = read_float_at(&b1, dtype, p1)?;
        let v2 = read_float_at(&b2, dtype, p2)?;
        let term = if is_div { v1 / v2 } else { v1 * v2 };
        write_float_at(&mut ob, dtype, flat, vi + value * term)?;
    }
    out_buf.write_from_host_bytes(&ob)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_predicates(
    x_buf: &RocmBuffer,
    out_buf: &RocmBuffer,
    x_off: usize,
    n: usize,
    op_code: u32,
    nan_v: f32,
    posinf_v: f32,
    neginf_v: f32,
    dtype: DType,
) -> FireResult<()> {
    let xb = x_buf.read_to_host_bytes()?;
    if op_code == 5 {
        let mut ob = vec![0u8; n * dtype.byte_size()];
        for i in 0..n {
            if dtype.is_floating_point() {
                let v = read_float_at(&xb, dtype, x_off + i)?;
                let r = if v.is_nan() {
                    nan_v
                } else if v.is_infinite() {
                    if v.is_sign_positive() {
                        posinf_v
                    } else {
                        neginf_v
                    }
                } else {
                    v
                };
                write_float_at(&mut ob, dtype, i, r)?;
            } else {
                let iv = read_i64_at(&xb, dtype, x_off + i)?;
                write_i64_at(&mut ob, dtype, i, iv)?;
            }
        }
        return out_buf.write_from_host_bytes(&ob);
    }

    let mut ob = vec![0u8; n];
    for (i, slot) in ob.iter_mut().enumerate() {
        let res = if dtype.is_floating_point() {
            let v = read_float_at(&xb, dtype, x_off + i)?;
            match op_code {
                0 => v.is_nan(),
                1 => v.is_infinite(),
                2 => v.is_finite(),
                3 => v.is_infinite() && v > 0.0,
                4 => v.is_infinite() && v < 0.0,
                6 => v == 0.0 || (v.is_finite() && v.abs() <= posinf_v),
                7 => (v.to_bits() & 0x8000_0000) != 0,
                _ => false,
            }
        } else {
            match op_code {
                2 => true,
                6 => (read_i64_at(&xb, dtype, x_off + i)? as f32).abs() <= posinf_v,
                7 => {
                    if matches!(dtype, DType::U8 | DType::Bool) {
                        false
                    } else {
                        read_i64_at(&xb, dtype, x_off + i)? < 0
                    }
                }
                _ => false,
            }
        };
        *slot = u8::from(res);
    }
    out_buf.write_from_host_bytes(&ob)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_scatter_reduce_fwd(
    dst_buf: &RocmBuffer,
    idx_buf: &RocmBuffer,
    src_buf: &RocmBuffer,
    out_buf: &RocmBuffer,
    dst: &TensorView<'_>,
    dst_off: usize,
    dim: usize,
    index: &TensorView<'_>,
    idx_off: usize,
    src: &TensorView<'_>,
    src_off: usize,
    mode: u32,
    include_self: bool,
    unsigned_u64_div: bool,
) -> FireResult<()> {
    let db = dst_buf.read_to_host_bytes()?;
    let kb = idx_buf.read_to_host_bytes()?;
    let sb = src_buf.read_to_host_bytes()?;
    let dst_numel = dst.shape.numel();
    let rank = dst.shape.rank();
    let dst_dims = dst.shape.dims();
    let idx_dims = index.shape.dims();
    let dst_s = Strides::contiguous(dst.shape);
    let idx_s = Strides::contiguous(index.shape);
    let src_s = Strides::contiguous(src.shape);
    let dst_dim_len = if rank == 0 { 1 } else { dst_dims[dim] };
    let inc = usize::from(include_self);

    let mut counts = vec![0usize; dst_numel];
    if dst.dtype.is_floating_point() {
        let mut acc = vec![0.0f32; dst_numel];
        for (p, slot) in acc.iter_mut().enumerate() {
            *slot = read_float_at(&db, dst.dtype, dst_off + p)?;
        }
        for flat in 0..index.shape.numel() {
            let mut rem = flat;
            let mut dst_pos = 0usize;
            let mut src_pos = 0usize;
            let raw = read_i64_at(&kb, index.dtype, idx_off + flat)?;
            if raw < 0 || (raw as usize) >= dst_dim_len {
                return Err(FireError::OutOfBounds(format!(
                    "scatter_reduce_fwd: index {raw} out of bounds for dim len {dst_dim_len}"
                )));
            }
            if rank > 0 {
                for d in (0..rank).rev() {
                    let sz = idx_dims[d];
                    let c = rem % sz;
                    rem /= sz;
                    src_pos += c * src_s.as_slice()[d];
                    let dc = if d == dim { raw as usize } else { c };
                    dst_pos += dc * dst_s.as_slice()[d];
                }
            }
            let sv = read_float_at(&sb, src.dtype, src_off + src_pos)?;
            let c = counts[dst_pos];
            if c == 0 && !include_self {
                acc[dst_pos] = sv;
            } else {
                let cur = acc[dst_pos];
                acc[dst_pos] = match mode {
                    0 | 2 => cur + sv,
                    1 => cur * sv,
                    3 => {
                        if cur.is_nan() || sv.is_nan() {
                            f32::NAN
                        } else {
                            cur.max(sv)
                        }
                    }
                    _ => {
                        if cur.is_nan() || sv.is_nan() {
                            f32::NAN
                        } else {
                            cur.min(sv)
                        }
                    }
                };
            }
            counts[dst_pos] = c + 1;
        }
        let mut ob = vec![0u8; dst_numel * dst.dtype.byte_size()];
        for p in 0..dst_numel {
            let mut v = acc[p];
            if mode == 2 && counts[p] > 0 {
                v /= (counts[p] + inc) as f32;
            }
            write_float_at(&mut ob, dst.dtype, p, v)?;
        }
        out_buf.write_from_host_bytes(&ob)
    } else {
        let mut acc = vec![0i64; dst_numel];
        for (p, slot) in acc.iter_mut().enumerate() {
            *slot = read_i64_at(&db, dst.dtype, dst_off + p)?;
        }
        for flat in 0..index.shape.numel() {
            let mut rem = flat;
            let mut dst_pos = 0usize;
            let mut src_pos = 0usize;
            let raw = read_i64_at(&kb, index.dtype, idx_off + flat)?;
            if raw < 0 || (raw as usize) >= dst_dim_len {
                return Err(FireError::OutOfBounds(format!(
                    "scatter_reduce_fwd: index {raw} out of bounds for dim len {dst_dim_len}"
                )));
            }
            if rank > 0 {
                for d in (0..rank).rev() {
                    let sz = idx_dims[d];
                    let c = rem % sz;
                    rem /= sz;
                    src_pos += c * src_s.as_slice()[d];
                    let dc = if d == dim { raw as usize } else { c };
                    dst_pos += dc * dst_s.as_slice()[d];
                }
            }
            let sv = read_i64_at(&sb, src.dtype, src_off + src_pos)?;
            let c = counts[dst_pos];
            if c == 0 && !include_self {
                acc[dst_pos] = sv;
            } else {
                let cur = acc[dst_pos];
                acc[dst_pos] = match mode {
                    0 | 2 => cur.wrapping_add(sv),
                    1 => cur.wrapping_mul(sv),
                    3 => cur.max(sv),
                    _ => cur.min(sv),
                };
            }
            counts[dst_pos] = c + 1;
        }
        let mut ob = vec![0u8; dst_numel * dst.dtype.byte_size()];
        for p in 0..dst_numel {
            let mut v = acc[p];
            if mode == 2 && counts[p] > 0 {
                let denom = (counts[p] + inc) as u64;
                if unsigned_u64_div {
                    v = ((v as u64) / denom) as i64;
                } else {
                    v /= denom as i64;
                }
            }
            write_i64_at(&mut ob, dst.dtype, p, v)?;
        }
        let _ = idx_s;
        out_buf.write_from_host_bytes(&ob)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_scatter_reduce_bwd(
    g_buf: &RocmBuffer,
    o_buf: &RocmBuffer,
    dst_buf: &RocmBuffer,
    idx_buf: &RocmBuffer,
    src_buf: &RocmBuffer,
    grad_dst_buf: &RocmBuffer,
    grad_src_buf: &RocmBuffer,
    grad_out: &TensorView<'_>,
    g_off: usize,
    out: &TensorView<'_>,
    o_off: usize,
    dst: &TensorView<'_>,
    dst_off: usize,
    dim: usize,
    index: &TensorView<'_>,
    idx_off: usize,
    src: &TensorView<'_>,
    src_off: usize,
    mode: u32,
    include_self: bool,
) -> FireResult<()> {
    let gb = g_buf.read_to_host_bytes()?;
    let ob = o_buf.read_to_host_bytes()?;
    let db = dst_buf.read_to_host_bytes()?;
    let kb = idx_buf.read_to_host_bytes()?;
    let sb = src_buf.read_to_host_bytes()?;

    let dst_numel = dst.shape.numel();
    let src_numel = src.shape.numel();
    let rank = dst.shape.rank();
    let dst_dims = dst.shape.dims();
    let idx_dims = index.shape.dims();
    let dst_s = Strides::contiguous(dst.shape);
    let src_s = Strides::contiguous(src.shape);
    let dst_dim_len = if rank == 0 { 1 } else { dst_dims[dim] };
    let inc = usize::from(include_self);

    let mut counts = vec![0usize; dst_numel];
    let mut aux_cnt = vec![0usize; dst_numel];
    let mut nz_prod = vec![1.0f32; dst_numel];
    let mut mapped: Vec<(usize, usize)> = Vec::with_capacity(index.shape.numel());

    for flat in 0..index.shape.numel() {
        let raw = read_i64_at(&kb, index.dtype, idx_off + flat)?;
        if raw < 0 || (raw as usize) >= dst_dim_len {
            return Err(FireError::OutOfBounds(format!(
                "scatter_reduce_bwd: index {raw} out of bounds for dim len {dst_dim_len}"
            )));
        }
        let mut rem = flat;
        let mut dst_pos = 0usize;
        let mut src_pos = 0usize;
        if rank > 0 {
            for d in (0..rank).rev() {
                let sz = idx_dims[d];
                let c = rem % sz;
                rem /= sz;
                src_pos += c * src_s.as_slice()[d];
                let dc = if d == dim { raw as usize } else { c };
                dst_pos += dc * dst_s.as_slice()[d];
            }
        }
        mapped.push((dst_pos, src_pos));
        counts[dst_pos] += 1;
        let sv = read_float_at(&sb, src.dtype, src_off + src_pos)?;
        if mode == 3 || mode == 4 {
            let ov = read_float_at(&ob, out.dtype, o_off + dst_pos)?;
            if sv == ov {
                aux_cnt[dst_pos] += 1;
            }
        } else if mode == 1 {
            if sv == 0.0 {
                aux_cnt[dst_pos] += 1;
            } else {
                nz_prod[dst_pos] *= sv;
            }
        }
    }

    let mut gd_bytes = vec![0u8; dst_numel * dst.dtype.byte_size()];
    for dst_pos in 0..dst_numel {
        let g = read_float_at(&gb, grad_out.dtype, g_off + dst_pos)?;
        let ov = read_float_at(&ob, out.dtype, o_off + dst_pos)?;
        let c = counts[dst_pos];
        let gd = if c == 0 {
            if (mode == 3 || mode == 4) && ov.is_nan() {
                f32::NAN
            } else {
                g
            }
        } else {
            match mode {
                0 => {
                    if include_self {
                        g
                    } else {
                        0.0
                    }
                }
                2 => {
                    if include_self {
                        g / ((c + 1) as f32)
                    } else {
                        0.0
                    }
                }
                3 | 4 => {
                    if include_self {
                        if ov.is_nan() {
                            f32::NAN
                        } else {
                            let iv = read_float_at(&db, dst.dtype, dst_off + dst_pos)?;
                            if iv == ov {
                                aux_cnt[dst_pos] += 1;
                            }
                            let tc = aux_cnt[dst_pos];
                            if iv == ov && tc > 0 {
                                g / (tc as f32)
                            } else {
                                0.0
                            }
                        }
                    } else {
                        0.0
                    }
                }
                _ => {
                    if include_self {
                        let iv = read_float_at(&db, dst.dtype, dst_off + dst_pos)?;
                        if iv == 0.0 {
                            aux_cnt[dst_pos] += 1;
                        } else {
                            nz_prod[dst_pos] *= iv;
                        }
                        let nzp = nz_prod[dst_pos];
                        let zc = aux_cnt[dst_pos];
                        let prod_other = if nzp.is_finite() && nzp != 0.0 && iv.is_finite() {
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
                            let mut p = 1.0f32;
                            for &(dp, sp) in &mapped {
                                if dp == dst_pos {
                                    p *= read_float_at(&sb, src.dtype, src_off + sp)?;
                                }
                            }
                            p
                        };
                        g * prod_other
                    } else {
                        0.0
                    }
                }
            }
        };
        write_float_at(&mut gd_bytes, dst.dtype, dst_pos, gd)?;
    }

    let mut gs_bytes = vec![0u8; src_numel * src.dtype.byte_size()];
    for (idx_i, &(dst_pos, src_pos)) in mapped.iter().enumerate() {
        let g = read_float_at(&gb, grad_out.dtype, g_off + dst_pos)?;
        let gs = match mode {
            0 => g,
            2 => g / ((counts[dst_pos] + inc) as f32),
            3 | 4 => {
                let sv = read_float_at(&sb, src.dtype, src_off + src_pos)?;
                let ov = read_float_at(&ob, out.dtype, o_off + dst_pos)?;
                if ov.is_nan() {
                    f32::NAN
                } else {
                    let tc = aux_cnt[dst_pos];
                    if sv == ov && tc > 0 {
                        g / (tc as f32)
                    } else {
                        0.0
                    }
                }
            }
            _ => {
                let sv = read_float_at(&sb, src.dtype, src_off + src_pos)?;
                let nzp = nz_prod[dst_pos];
                let zc = aux_cnt[dst_pos];
                let prod_other = if nzp.is_finite() && nzp != 0.0 && sv.is_finite() {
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
                        read_float_at(&db, dst.dtype, dst_off + dst_pos)?
                    } else {
                        1.0
                    };
                    for (j, &(dp, sp)) in mapped.iter().enumerate() {
                        if j != idx_i && dp == dst_pos {
                            p *= read_float_at(&sb, src.dtype, src_off + sp)?;
                        }
                    }
                    p
                };
                g * prod_other
            }
        };
        write_float_at(&mut gs_bytes, src.dtype, src_pos, gs)?;
    }

    grad_dst_buf.write_from_host_bytes(&gd_bytes)?;
    grad_src_buf.write_from_host_bytes(&gs_bytes)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_segment_reduce_fwd(
    d_buf: &RocmBuffer,
    l_buf: &RocmBuffer,
    out_buf: &RocmBuffer,
    d_off: usize,
    l_off: usize,
    axis_len: usize,
    num_segs: usize,
    inner: usize,
    mode: u32,
    initial: Option<f64>,
    init_i64_override: Option<i64>,
    len_dtype: DType,
    dtype: DType,
) -> FireResult<()> {
    let db = d_buf.read_to_host_bytes()?;
    let lb = l_buf.read_to_host_bytes()?;
    let mut lens = Vec::with_capacity(num_segs);
    let mut offs = Vec::with_capacity(num_segs);
    let mut cur = 0usize;
    for s in 0..num_segs {
        let raw = read_i64_at(&lb, len_dtype, l_off + s)?;
        if raw < 0 {
            return Err(FireError::InvalidArgument(format!(
                "segment_reduce_fwd: negative segment length {raw}"
            )));
        }
        let len = usize::try_from(raw).map_err(|_| {
            FireError::InvalidArgument(format!(
                "segment_reduce_fwd: segment length {raw} overflows usize"
            ))
        })?;
        if cur.checked_add(len).is_none_or(|end| end > axis_len) {
            return Err(FireError::InvalidArgument(format!(
                "segment_reduce_fwd: segment {s} exceeds axis_len {axis_len}"
            )));
        }
        offs.push(cur);
        lens.push(len);
        cur += len;
    }
    if cur != axis_len {
        return Err(FireError::InvalidArgument(format!(
            "segment_reduce_fwd: sum of lengths ({cur}) must equal axis_len ({axis_len})"
        )));
    }

    let total = num_segs * inner;
    let mut ob = vec![0u8; total * dtype.byte_size()];
    for s in 0..num_segs {
        let off = offs[s];
        let len = lens[s];
        for i in 0..inner {
            let gid = s * inner + i;
            if dtype.is_floating_point() {
                let init_q = initial.map(|v| quantize_f32(v as f32, dtype));
                let res = if len == 0 {
                    if let Some(iv) = init_q {
                        iv
                    } else {
                        match mode {
                            0 => 0.0,
                            1 => f32::NAN,
                            2 => f32::NEG_INFINITY,
                            3 => f32::INFINITY,
                            _ => 1.0,
                        }
                    }
                } else {
                    match mode {
                        0 => {
                            let mut acc = init_q.unwrap_or(0.0);
                            for k in 0..len {
                                acc += read_float_at(&db, dtype, d_off + (off + k) * inner + i)?;
                            }
                            acc
                        }
                        1 => {
                            let mut acc = init_q.unwrap_or(0.0);
                            for k in 0..len {
                                acc += read_float_at(&db, dtype, d_off + (off + k) * inner + i)?;
                            }
                            acc / (len as f32)
                        }
                        2 => {
                            let mut acc = init_q.unwrap_or(f32::NEG_INFINITY);
                            for k in 0..len {
                                let v = read_float_at(&db, dtype, d_off + (off + k) * inner + i)?;
                                if acc.is_nan() || v.is_nan() {
                                    acc = f32::NAN;
                                } else if v > acc {
                                    acc = v;
                                }
                            }
                            acc
                        }
                        3 => {
                            let mut acc = init_q.unwrap_or(f32::INFINITY);
                            for k in 0..len {
                                let v = read_float_at(&db, dtype, d_off + (off + k) * inner + i)?;
                                if acc.is_nan() || v.is_nan() {
                                    acc = f32::NAN;
                                } else if v < acc {
                                    acc = v;
                                }
                            }
                            acc
                        }
                        _ => {
                            let mut acc = init_q.unwrap_or(1.0);
                            for k in 0..len {
                                acc *= read_float_at(&db, dtype, d_off + (off + k) * inner + i)?;
                            }
                            acc
                        }
                    }
                };
                write_float_at(&mut ob, dtype, gid, res)?;
            } else {
                let init_i = init_i64_override.or_else(|| initial.map(|v| v as i64));
                let dmin = match dtype {
                    DType::I64 => i64::MIN,
                    DType::I32 => i64::from(i32::MIN),
                    DType::I8 => i64::from(i8::MIN),
                    _ => 0,
                };
                let dmax = match dtype {
                    DType::I64 => i64::MAX,
                    DType::I32 => i64::from(i32::MAX),
                    DType::I8 => i64::from(i8::MAX),
                    DType::U8 => i64::from(u8::MAX),
                    _ => 1,
                };
                let res = if len == 0 {
                    init_i.unwrap_or(match mode {
                        0 => 0,
                        2 => dmin,
                        3 => dmax,
                        4 => 1,
                        _ => 0,
                    })
                } else {
                    match mode {
                        0 => {
                            let mut acc = init_i.unwrap_or(0);
                            for k in 0..len {
                                acc = acc.wrapping_add(read_i64_at(
                                    &db,
                                    dtype,
                                    d_off + (off + k) * inner + i,
                                )?);
                            }
                            acc
                        }
                        2 => {
                            let mut acc = init_i.unwrap_or(dmin);
                            for k in 0..len {
                                let v = read_i64_at(&db, dtype, d_off + (off + k) * inner + i)?;
                                if v > acc {
                                    acc = v;
                                }
                            }
                            acc
                        }
                        3 => {
                            let mut acc = init_i.unwrap_or(dmax);
                            for k in 0..len {
                                let v = read_i64_at(&db, dtype, d_off + (off + k) * inner + i)?;
                                if v < acc {
                                    acc = v;
                                }
                            }
                            acc
                        }
                        _ => {
                            let mut acc = init_i.unwrap_or(1);
                            for k in 0..len {
                                acc = acc.wrapping_mul(read_i64_at(
                                    &db,
                                    dtype,
                                    d_off + (off + k) * inner + i,
                                )?);
                            }
                            acc
                        }
                    }
                };
                write_i64_at(&mut ob, dtype, gid, res)?;
            }
        }
    }
    out_buf.write_from_host_bytes(&ob)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_segment_reduce_bwd(
    g_buf: &RocmBuffer,
    o_buf: &RocmBuffer,
    d_buf: &RocmBuffer,
    l_buf: &RocmBuffer,
    gd_buf: &RocmBuffer,
    g_off: usize,
    o_off: usize,
    d_off: usize,
    l_off: usize,
    axis_len: usize,
    num_segs: usize,
    inner: usize,
    mode: u32,
    len_dtype: DType,
    dtype: DType,
) -> FireResult<()> {
    let gb = g_buf.read_to_host_bytes()?;
    let ob = o_buf.read_to_host_bytes()?;
    let db = d_buf.read_to_host_bytes()?;
    let lb = l_buf.read_to_host_bytes()?;
    let mut lens = Vec::with_capacity(num_segs);
    let mut offs = Vec::with_capacity(num_segs);
    let mut cur = 0usize;
    for s in 0..num_segs {
        let raw = read_i64_at(&lb, len_dtype, l_off + s)?;
        if raw < 0 {
            return Err(FireError::InvalidArgument(format!(
                "segment_reduce_bwd: negative segment length {raw}"
            )));
        }
        let len = usize::try_from(raw).map_err(|_| {
            FireError::InvalidArgument(format!(
                "segment_reduce_bwd: segment length {raw} overflows usize"
            ))
        })?;
        if cur.checked_add(len).is_none_or(|end| end > axis_len) {
            return Err(FireError::InvalidArgument(format!(
                "segment_reduce_bwd: segment {s} exceeds axis_len {axis_len}"
            )));
        }
        offs.push(cur);
        lens.push(len);
        cur += len;
    }
    if cur != axis_len {
        return Err(FireError::InvalidArgument(format!(
            "segment_reduce_bwd: sum of lengths ({cur}) must equal axis_len ({axis_len})"
        )));
    }

    let mut gdb = vec![0u8; axis_len * inner * dtype.byte_size()];
    for s in 0..num_segs {
        let off = offs[s];
        let len = lens[s];
        if len == 0 {
            continue;
        }
        for i in 0..inner {
            let gid = s * inner + i;
            let g = read_float_at(&gb, dtype, g_off + gid)?;
            let ov = read_float_at(&ob, dtype, o_off + gid)?;
            match mode {
                0 => {
                    for k in 0..len {
                        write_float_at(&mut gdb, dtype, (off + k) * inner + i, g)?;
                    }
                }
                1 => {
                    let gs = g / (len as f32);
                    for k in 0..len {
                        write_float_at(&mut gdb, dtype, (off + k) * inner + i, gs)?;
                    }
                }
                2 | 3 => {
                    let mut ties = 0usize;
                    for k in 0..len {
                        let v = read_float_at(&db, dtype, d_off + (off + k) * inner + i)?;
                        if (ov.is_nan() && v.is_nan()) || (!ov.is_nan() && v == ov) {
                            ties += 1;
                        }
                    }
                    let share = if ties > 0 { g / (ties as f32) } else { 0.0 };
                    for k in 0..len {
                        let d_pos = (off + k) * inner + i;
                        let v = read_float_at(&db, dtype, d_off + d_pos)?;
                        let m = (ov.is_nan() && v.is_nan()) || (!ov.is_nan() && v == ov);
                        write_float_at(&mut gdb, dtype, d_pos, if m { share } else { 0.0 })?;
                    }
                }
                _ => {
                    let mut zc = 0usize;
                    let mut nzp = 1.0f32;
                    for k in 0..len {
                        let v = read_float_at(&db, dtype, d_off + (off + k) * inner + i)?;
                        if v == 0.0 {
                            zc += 1;
                        } else {
                            nzp *= v;
                        }
                    }
                    for k in 0..len {
                        let d_pos = (off + k) * inner + i;
                        let v = read_float_at(&db, dtype, d_off + d_pos)?;
                        let prod_other = if nzp.is_finite() && nzp != 0.0 && v.is_finite() {
                            if v == 0.0 {
                                if zc == 1 {
                                    nzp
                                } else {
                                    0.0
                                }
                            } else if zc > 0 {
                                0.0
                            } else {
                                nzp / v
                            }
                        } else {
                            let mut p = 1.0f32;
                            for j in 0..len {
                                if j != k {
                                    p *= read_float_at(&db, dtype, d_off + (off + j) * inner + i)?;
                                }
                            }
                            p
                        };
                        write_float_at(&mut gdb, dtype, d_pos, g * prod_other)?;
                    }
                }
            }
        }
    }
    gd_buf.write_from_host_bytes(&gdb)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_order_stats(
    x_buf: &RocmBuffer,
    ov_buf: &RocmBuffer,
    oi_buf: &RocmBuffer,
    x_off: usize,
    outer: usize,
    axis_len: usize,
    inner: usize,
    mode: u32,
    param: f32,
    dtype: DType,
) -> FireResult<()> {
    let xb = x_buf.read_to_host_bytes()?;
    let slices = outer * inner;
    let mut ovb = vec![0u8; slices * dtype.byte_size()];
    let mut oib = vec![0u8; slices * 8];
    for sid in 0..slices {
        let o = sid / inner;
        let i = sid % inner;
        if dtype.is_floating_point() {
            let mut pairs: Vec<(f32, usize)> = Vec::with_capacity(axis_len);
            let mut first_nan: Option<usize> = None;
            for k in 0..axis_len {
                let pos = x_off + (o * axis_len + k) * inner + i;
                let v = read_float_at(&xb, dtype, pos)?;
                if v.is_nan() && first_nan.is_none() {
                    first_nan = Some(k);
                }
                pairs.push((v, k));
            }
            let cmp_f32 = |a: &(f32, usize), b: &(f32, usize)| -> Ordering {
                match (a.0.is_nan(), b.0.is_nan()) {
                    (true, true) => a.1.cmp(&b.1),
                    (true, false) => Ordering::Greater,
                    (false, true) => Ordering::Less,
                    (false, false) => {
                        a.0.partial_cmp(&b.0)
                            .unwrap_or(Ordering::Equal)
                            .then_with(|| a.1.cmp(&b.1))
                    }
                }
            };
            let (val, idx): (f32, i64) = match mode {
                0 => {
                    if let Some(nk) = first_nan {
                        (f32::NAN, nk as i64)
                    } else {
                        pairs.sort_by(cmp_f32);
                        let mid = (pairs.len() - 1) / 2;
                        (pairs[mid].0, pairs[mid].1 as i64)
                    }
                }
                4 => {
                    let mut valid: Vec<(f32, usize)> =
                        pairs.into_iter().filter(|p| !p.0.is_nan()).collect();
                    if valid.is_empty() {
                        (f32::NAN, 0)
                    } else {
                        valid.sort_by(cmp_f32);
                        let mid = (valid.len() - 1) / 2;
                        (valid[mid].0, valid[mid].1 as i64)
                    }
                }
                1 | 5 => {
                    if mode == 1 && first_nan.is_some() {
                        (f32::NAN, 0)
                    } else {
                        let mut valid: Vec<(f32, usize)> =
                            pairs.into_iter().filter(|p| !p.0.is_nan()).collect();
                        if valid.is_empty() {
                            (f32::NAN, 0)
                        } else {
                            valid.sort_by(cmp_f32);
                            let pos_f = param * ((valid.len() - 1) as f32);
                            let lo = (pos_f.floor() as usize).min(valid.len() - 1);
                            let hi = (pos_f.ceil() as usize).min(valid.len() - 1);
                            let frac = pos_f - (lo as f32);
                            let vlo = valid[lo].0;
                            let vhi = valid[hi].0;
                            let res = if lo == hi || frac == 0.0 || vlo == vhi {
                                vlo
                            } else if frac == 1.0 {
                                vhi
                            } else {
                                let diff = vhi - vlo;
                                if diff.is_infinite() {
                                    (1.0 - frac) * vlo + frac * vhi
                                } else {
                                    vlo + frac * diff
                                }
                            };
                            (res, valid[lo].1 as i64)
                        }
                    }
                }
                2 => {
                    pairs.sort_by(cmp_f32);
                    let target = ((param as usize).saturating_sub(1)).min(axis_len - 1);
                    (pairs[target].0, pairs[target].1 as i64)
                }
                _ => {
                    pairs.sort_by(cmp_f32);
                    let mut best_cnt = 0usize;
                    let mut best_val = pairs[0].0;
                    let mut best_idx = pairs[0].1;
                    let mut p = 0usize;
                    while p < pairs.len() {
                        let cv = pairs[p].0;
                        let mut last_i = pairs[p].1;
                        let mut cnt = 1usize;
                        if !cv.is_nan() {
                            while p + cnt < pairs.len() && pairs[p + cnt].0 == cv {
                                last_i = pairs[p + cnt].1;
                                cnt += 1;
                            }
                        }
                        if cnt > best_cnt {
                            best_cnt = cnt;
                            best_val = cv;
                            best_idx = last_i;
                        }
                        p += cnt;
                    }
                    (best_val, best_idx as i64)
                }
            };
            write_float_at(&mut ovb, dtype, sid, val)?;
            oib[sid * 8..sid * 8 + 8].copy_from_slice(&idx.to_le_bytes());
        } else {
            let mut pairs: Vec<(i64, usize)> = Vec::with_capacity(axis_len);
            for k in 0..axis_len {
                let pos = x_off + (o * axis_len + k) * inner + i;
                pairs.push((read_i64_at(&xb, dtype, pos)?, k));
            }
            pairs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let (val, idx): (i64, i64) = match mode {
                0 | 4 => {
                    let mid = (pairs.len() - 1) / 2;
                    (pairs[mid].0, pairs[mid].1 as i64)
                }
                2 => {
                    let target = ((param as usize).saturating_sub(1)).min(axis_len - 1);
                    (pairs[target].0, pairs[target].1 as i64)
                }
                _ => {
                    let mut best_cnt = 0usize;
                    let mut best_val = pairs[0].0;
                    let mut best_idx = pairs[0].1;
                    let mut p = 0usize;
                    while p < pairs.len() {
                        let cv = pairs[p].0;
                        let mut last_i = pairs[p].1;
                        let mut cnt = 1usize;
                        while p + cnt < pairs.len() && pairs[p + cnt].0 == cv {
                            last_i = pairs[p + cnt].1;
                            cnt += 1;
                        }
                        if cnt > best_cnt {
                            best_cnt = cnt;
                            best_val = cv;
                            best_idx = last_i;
                        }
                        p += cnt;
                    }
                    (best_val, best_idx as i64)
                }
            };
            write_i64_at(&mut ovb, dtype, sid, val)?;
            oib[sid * 8..sid * 8 + 8].copy_from_slice(&idx.to_le_bytes());
        }
    }
    ov_buf.write_from_host_bytes(&ovb)?;
    oi_buf.write_from_host_bytes(&oib)
}
