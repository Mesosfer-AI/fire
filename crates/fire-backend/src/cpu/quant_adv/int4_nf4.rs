//! CPU kernels for packed INT4 and QLoRA NF4 (with optional double quantization)
//! dequantization, weight-only linear, and input-gradient backward.

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::{
    ensure_float_dtype, read_float_at, require_cpu_buf, try_as_f32_slice, write_f64_at,
    write_float_at,
};
use crate::TensorView;

use super::{read_view_f32, read_view_f64};

/// Exact 16-entry QLoRA NormalFloat (NF4) codebook.
#[allow(clippy::excessive_precision)]
pub const NF4_CODEBOOK: [f32; 16] = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
];

/// Validated metadata for packed INT4 weights `[out_features, ceil(in_features / 2)]`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Int4WeightLayout {
    pub out_features: usize,
    pub in_features: usize,
    pub group_size: usize,
    pub packed_cols: usize,
    pub num_groups: usize,
}

/// Validated metadata for packed QLoRA NF4 weights `[ceil(out_features * in_features / 2)]`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Nf4WeightLayout {
    pub out_features: usize,
    pub in_features: usize,
    pub total: usize,
    pub block_size: usize,
    pub dq_block_size: usize,
}

/// Validates packed INT4 weight, group scales, and optional asymmetric zero points.
pub(crate) fn validate_int4_weight(
    w_packed: &TensorView<'_>,
    scales: &TensorView<'_>,
    zeros: Option<&TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    group_size: usize,
    op: &str,
) -> FireResult<Int4WeightLayout> {
    if group_size == 0
        || in_features == 0
        || out_features == 0
        || !in_features.is_multiple_of(group_size)
    {
        return Err(FireError::InvalidArgument(format!(
            "{op}: invalid INT4 dimensions out_features={out_features}, in_features={in_features}, group_size={group_size}"
        )));
    }
    let _total = out_features.checked_mul(in_features).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{op}: weight element count overflow ({out_features} * {in_features})"
        ))
    })?;
    let packed_cols = in_features.div_ceil(2);
    let num_groups = in_features / group_size;

    if w_packed.dtype != DType::U8 {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: w_packed must be U8, got {}",
            w_packed.dtype
        )));
    }
    if scales.dtype != DType::F32 {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: scales must be F32, got {}",
            scales.dtype
        )));
    }
    if w_packed.shape.dims() != [out_features, packed_cols] {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: w_packed shape {} must be [{out_features}, {packed_cols}]",
            w_packed.shape
        )));
    }
    if scales.shape.dims() != [out_features, num_groups] {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: scales shape {} must be [{out_features}, {num_groups}]",
            scales.shape
        )));
    }
    if let Some(z) = zeros {
        if z.dtype != DType::U8 {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: zeros must be U8, got {}",
                z.dtype
            )));
        }
        if z.shape.dims() != [out_features, num_groups] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: zeros shape {} must be [{out_features}, {num_groups}]",
                z.shape
            )));
        }
    }

    Ok(Int4WeightLayout {
        out_features,
        in_features,
        group_size,
        packed_cols,
        num_groups,
    })
}

/// Validates packed NF4 weight, block `absmax`, and optional double-quantization `dq_scales`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_nf4_weight(
    w_packed: &TensorView<'_>,
    absmax: &TensorView<'_>,
    dq_scales: Option<&TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    block_size: usize,
    dq_block_size: usize,
    op: &str,
) -> FireResult<Nf4WeightLayout> {
    let total = out_features.checked_mul(in_features).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{op}: weight element count overflow ({out_features} * {in_features})"
        ))
    })?;
    if block_size == 0 || total == 0 || !total.is_multiple_of(block_size) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: invalid NF4 dimensions out_features={out_features}, in_features={in_features}, block_size={block_size}"
        )));
    }
    let packed_len = total.div_ceil(2);
    let num_blocks = total / block_size;

    if w_packed.dtype != DType::U8 {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: w_packed must be U8, got {}",
            w_packed.dtype
        )));
    }
    if w_packed.shape.dims() != [packed_len] {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: w_packed shape {} must be [{packed_len}]",
            w_packed.shape
        )));
    }

    if let Some(s2) = dq_scales {
        if dq_block_size == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dq_block_size must be > 0 when dq_scales is provided"
            )));
        }
        if absmax.dtype != DType::U8 {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: absmax must be U8 for double quantization, got {}",
                absmax.dtype
            )));
        }
        if absmax.shape.dims() != [num_blocks] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: absmax shape {} must be [{num_blocks}]",
                absmax.shape
            )));
        }
        if s2.dtype != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: dq_scales must be F32, got {}",
                s2.dtype
            )));
        }
        let expected_s2 = num_blocks.div_ceil(dq_block_size);
        if s2.shape.dims() != [expected_s2] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: dq_scales shape {} must be [{expected_s2}]",
                s2.shape
            )));
        }
    } else {
        if absmax.dtype != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: absmax must be F32 for single quantization, got {}",
                absmax.dtype
            )));
        }
        if absmax.shape.dims() != [num_blocks] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: absmax shape {} must be [{num_blocks}]",
                absmax.shape
            )));
        }
    }

    Ok(Nf4WeightLayout {
        out_features,
        in_features,
        total,
        block_size,
        dq_block_size,
    })
}

/// Validates linear input `x [..., in_features]` and optional `bias [out_features]`, returning `(m, out_shape)`.
pub(crate) fn validate_linear_input(
    x: &TensorView<'_>,
    bias: Option<&TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    op: &str,
) -> FireResult<(usize, Shape)> {
    ensure_float_dtype(x.dtype, op)?;
    let rank = x.shape.rank();
    if rank == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: x must have rank >= 1, got scalar shape {}",
            x.shape
        )));
    }
    let dims = x.shape.dims();
    if dims[rank - 1] != in_features {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: x last dimension {} does not match in_features={in_features}",
            dims[rank - 1]
        )));
    }
    if let Some(b) = bias {
        if b.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: bias dtype {} must match x dtype {}",
                b.dtype, x.dtype
            )));
        }
        if b.shape.dims() != [out_features] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: bias shape {} must be [{out_features}]",
                b.shape
            )));
        }
    }
    let prefix = &dims[..rank - 1];
    let m = prefix
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("{op}: batch size overflow for shape {}", x.shape))
        })?;
    let mut out_dims = prefix.to_vec();
    out_dims.push(out_features);
    let out_shape = Shape::from(out_dims);
    let _ = m.checked_mul(out_features).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{op}: output element count overflow for shape {out_shape}"
        ))
    })?;
    Ok((m, out_shape))
}

/// Validates linear backward input `grad_out [..., out_features]`, returning `(m, grad_x_shape)`.
pub(crate) fn validate_linear_backward_x(
    grad_out: &TensorView<'_>,
    out_features: usize,
    in_features: usize,
    op: &str,
) -> FireResult<(usize, Shape)> {
    ensure_float_dtype(grad_out.dtype, op)?;
    let rank = grad_out.shape.rank();
    if rank == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: grad_out must have rank >= 1, got scalar shape {}",
            grad_out.shape
        )));
    }
    let dims = grad_out.shape.dims();
    if dims[rank - 1] != out_features {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: grad_out last dimension {} does not match out_features={out_features}",
            dims[rank - 1]
        )));
    }
    let prefix = &dims[..rank - 1];
    let m = prefix
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "{op}: batch size overflow for shape {}",
                grad_out.shape
            ))
        })?;
    let mut gx_dims = prefix.to_vec();
    gx_dims.push(in_features);
    let gx_shape = Shape::from(gx_dims);
    let _ = m.checked_mul(in_features).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{op}: grad_x element count overflow for shape {gx_shape}"
        ))
    })?;
    Ok((m, gx_shape))
}

#[inline]
fn read_1d_u8(view: &TensorView<'_>, bytes: &[u8], i: usize) -> FireResult<u8> {
    let s0 = view.strides.as_slice()[0];
    let idx = i
        .checked_mul(s0)
        .and_then(|v| view.offset.checked_add(v))
        .ok_or_else(|| FireError::OutOfBounds(format!("1D U8 index {i} overflows usize")))?;
    bytes.get(idx).copied().ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "1D U8 index {idx} out of bounds for buffer of {} bytes",
            bytes.len()
        ))
    })
}

#[inline]
fn read_2d_u8(view: &TensorView<'_>, bytes: &[u8], r: usize, c: usize) -> FireResult<u8> {
    let s = view.strides.as_slice();
    let idx = r
        .checked_mul(s[0])
        .and_then(|v| view.offset.checked_add(v))
        .and_then(|v| c.checked_mul(s[1]).and_then(|w| v.checked_add(w)))
        .ok_or_else(|| FireError::OutOfBounds(format!("2D U8 index ({r}, {c}) overflows usize")))?;
    bytes.get(idx).copied().ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "2D U8 index {idx} out of bounds for buffer of {} bytes",
            bytes.len()
        ))
    })
}

#[inline]
fn read_1d_f32(
    view: &TensorView<'_>,
    bytes: &[u8],
    f32_slice: Option<&[f32]>,
    i: usize,
) -> FireResult<f32> {
    let s0 = view.strides.as_slice()[0];
    let idx = i
        .checked_mul(s0)
        .and_then(|v| view.offset.checked_add(v))
        .ok_or_else(|| FireError::OutOfBounds(format!("1D F32 index {i} overflows usize")))?;
    if let Some(s) = f32_slice {
        s.get(idx).copied().ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "1D F32 index {idx} out of bounds for length {}",
                s.len()
            ))
        })
    } else {
        read_float_at(bytes, view.dtype, idx)
    }
}

#[inline]
fn read_2d_f32(
    view: &TensorView<'_>,
    bytes: &[u8],
    f32_slice: Option<&[f32]>,
    r: usize,
    c: usize,
) -> FireResult<f32> {
    let s = view.strides.as_slice();
    let idx = r
        .checked_mul(s[0])
        .and_then(|v| view.offset.checked_add(v))
        .and_then(|v| c.checked_mul(s[1]).and_then(|w| v.checked_add(w)))
        .ok_or_else(|| {
            FireError::OutOfBounds(format!("2D F32 index ({r}, {c}) overflows usize"))
        })?;
    if let Some(sl) = f32_slice {
        sl.get(idx).copied().ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "2D F32 index {idx} out of bounds for length {}",
                sl.len()
            ))
        })
    } else {
        read_float_at(bytes, view.dtype, idx)
    }
}

#[inline]
fn extract_nibble(byte: u8, idx: usize) -> u8 {
    if (idx & 1) == 0 {
        byte & 0x0F
    } else {
        (byte >> 4) & 0x0F
    }
}

/// Unpacks one row `o` of packed INT4 weights into `dst` (`f64` precision).
#[allow(clippy::too_many_arguments)]
fn unpack_int4_row_f64(
    w_packed: &TensorView<'_>,
    w_bytes: &[u8],
    scales: &TensorView<'_>,
    s_bytes: &[u8],
    s_f32: Option<&[f32]>,
    zeros: Option<&TensorView<'_>>,
    z_bytes: Option<&[u8]>,
    o: usize,
    in_features: usize,
    group_size: usize,
    dst: &mut [f64],
) -> FireResult<()> {
    for (k, slot) in dst.iter_mut().enumerate().take(in_features) {
        let b = read_2d_u8(w_packed, w_bytes, o, k >> 1)?;
        let nibble = extract_nibble(b, k);
        let g = k / group_size;
        let s = read_2d_f32(scales, s_bytes, s_f32, o, g)?;
        let zp = match (zeros, z_bytes) {
            (Some(zv), Some(zb)) => f64::from(read_2d_u8(zv, zb, o, g)?),
            _ => 8.0f64,
        };
        *slot = (f64::from(nibble) - zp) * f64::from(s);
    }
    Ok(())
}

/// Unpacks one row `o` of packed INT4 weights into `dst` (`f32` precision).
#[allow(clippy::too_many_arguments)]
fn unpack_int4_row_f32(
    w_packed: &TensorView<'_>,
    w_bytes: &[u8],
    scales: &TensorView<'_>,
    s_bytes: &[u8],
    s_f32: Option<&[f32]>,
    zeros: Option<&TensorView<'_>>,
    z_bytes: Option<&[u8]>,
    o: usize,
    in_features: usize,
    group_size: usize,
    dst: &mut [f32],
) -> FireResult<()> {
    for (k, slot) in dst.iter_mut().enumerate().take(in_features) {
        let b = read_2d_u8(w_packed, w_bytes, o, k >> 1)?;
        let nibble = extract_nibble(b, k);
        let g = k / group_size;
        let s = read_2d_f32(scales, s_bytes, s_f32, o, g)?;
        let zp = match (zeros, z_bytes) {
            (Some(zv), Some(zb)) => f32::from(read_2d_u8(zv, zb, o, g)?),
            _ => 8.0f32,
        };
        *slot = (f32::from(nibble) - zp) * s;
    }
    Ok(())
}

/// Dequantizes packed INT4 weights `[out_features, ceil(in_features / 2)]` into `[out_features, in_features]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_int4_dequant(
    pool: &Arc<CpuSlabPool>,
    w_packed: TensorView<'_>,
    scales: TensorView<'_>,
    zeros: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    group_size: usize,
    out_dtype: DType,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    ensure_float_dtype(out_dtype, "int4_dequant")?;
    let layout = validate_int4_weight(
        &w_packed,
        &scales,
        zeros.as_ref(),
        out_features,
        in_features,
        group_size,
        "int4_dequant",
    )?;
    let w_buf = require_cpu_buf(&w_packed)?;
    let s_buf = require_cpu_buf(&scales)?;
    let z_buf = zeros.as_ref().map(require_cpu_buf).transpose()?;

    let out_shape = Shape::new(&[layout.out_features, layout.in_features]);
    let total = layout.out_features * layout.in_features;
    let out_bytes = total.checked_mul(out_dtype.byte_size()).ok_or_else(|| {
        FireError::InvalidArgument("int4_dequant: output byte size overflow".into())
    })?;
    let mut out = pool.alloc_zeroed(out_bytes)?;

    let w_bytes = w_buf.as_slice();
    let s_bytes = s_buf.as_slice();
    let s_f32 = try_as_f32_slice(s_buf, DType::F32);
    let z_bytes = z_buf.map(|b| b.as_slice());

    if out_dtype == DType::F64 {
        let mut row = vec![0.0f64; layout.in_features];
        for o in 0..layout.out_features {
            unpack_int4_row_f64(
                &w_packed,
                w_bytes,
                &scales,
                s_bytes,
                s_f32,
                zeros.as_ref(),
                z_bytes,
                o,
                layout.in_features,
                layout.group_size,
                &mut row,
            )?;
            let base = o * layout.in_features;
            let dst = out.as_mut_slice();
            for (k, &v) in row.iter().enumerate() {
                write_f64_at(dst, DType::F64, base + k, v)?;
            }
        }
    } else {
        let mut row = vec![0.0f32; layout.in_features];
        for o in 0..layout.out_features {
            unpack_int4_row_f32(
                &w_packed,
                w_bytes,
                &scales,
                s_bytes,
                s_f32,
                zeros.as_ref(),
                z_bytes,
                o,
                layout.in_features,
                layout.group_size,
                &mut row,
            )?;
            let base = o * layout.in_features;
            if out_dtype == DType::F32 {
                out.as_f32_mut_slice()[base..base + layout.in_features].copy_from_slice(&row);
            } else {
                let dst = out.as_mut_slice();
                for (k, &v) in row.iter().enumerate() {
                    write_float_at(dst, out_dtype, base + k, v)?;
                }
            }
        }
    }
    Ok((out_shape, out))
}

/// Fused packed INT4 weight-only linear `x @ dequant(w_packed)^T + bias`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_int4_linear(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    w_packed: TensorView<'_>,
    scales: TensorView<'_>,
    zeros: Option<TensorView<'_>>,
    bias: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    group_size: usize,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let layout = validate_int4_weight(
        &w_packed,
        &scales,
        zeros.as_ref(),
        out_features,
        in_features,
        group_size,
        "int4_linear",
    )?;
    let (m, out_shape) = validate_linear_input(
        &x,
        bias.as_ref(),
        layout.out_features,
        layout.in_features,
        "int4_linear",
    )?;

    let x_buf = require_cpu_buf(&x)?;
    let w_buf = require_cpu_buf(&w_packed)?;
    let s_buf = require_cpu_buf(&scales)?;
    let z_buf = zeros.as_ref().map(require_cpu_buf).transpose()?;
    let b_buf = bias.as_ref().map(require_cpu_buf).transpose()?;

    let out_numel = out_shape.numel();
    let out_bytes = out_numel.checked_mul(x.dtype.byte_size()).ok_or_else(|| {
        FireError::InvalidArgument("int4_linear: output byte size overflow".into())
    })?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if m == 0 {
        return Ok((out_shape, out));
    }

    let x_bytes = x_buf.as_slice();
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let w_bytes = w_buf.as_slice();
    let s_bytes = s_buf.as_slice();
    let s_f32 = try_as_f32_slice(s_buf, DType::F32);
    let z_bytes = z_buf.map(|b| b.as_slice());
    let b_bytes = b_buf.map(|b| b.as_slice());
    let b_f32 = b_buf.and_then(|b| try_as_f32_slice(b, x.dtype));

    if x.dtype == DType::F64 {
        let mut w_row = vec![0.0f64; layout.in_features];
        for o in 0..layout.out_features {
            unpack_int4_row_f64(
                &w_packed,
                w_bytes,
                &scales,
                s_bytes,
                s_f32,
                zeros.as_ref(),
                z_bytes,
                o,
                layout.in_features,
                layout.group_size,
                &mut w_row,
            )?;
            let bias_o = match (bias.as_ref(), b_bytes) {
                (Some(bv), Some(bb)) => read_view_f64(bv, bb, None, o)?,
                _ => 0.0f64,
            };
            let dst = out.as_mut_slice();
            for row in 0..m {
                let x_base = row * layout.in_features;
                let mut acc = 0.0f64;
                for (k, &wk) in w_row.iter().enumerate() {
                    let xv = read_view_f64(&x, x_bytes, None, x_base + k)?;
                    acc += xv * wk;
                }
                write_f64_at(dst, DType::F64, row * layout.out_features + o, acc + bias_o)?;
            }
        }
    } else {
        let mut w_row = vec![0.0f32; layout.in_features];
        for o in 0..layout.out_features {
            unpack_int4_row_f32(
                &w_packed,
                w_bytes,
                &scales,
                s_bytes,
                s_f32,
                zeros.as_ref(),
                z_bytes,
                o,
                layout.in_features,
                layout.group_size,
                &mut w_row,
            )?;
            let bias_o = match (bias.as_ref(), b_bytes) {
                (Some(bv), Some(bb)) => read_view_f32(bv, bb, b_f32, o)?,
                _ => 0.0f32,
            };
            for row in 0..m {
                let x_base = row * layout.in_features;
                let mut acc = 0.0f32;
                for (k, &wk) in w_row.iter().enumerate() {
                    let xv = read_view_f32(&x, x_bytes, x_f32, x_base + k)?;
                    acc += xv * wk;
                }
                let val = acc + bias_o;
                let out_idx = row * layout.out_features + o;
                if x.dtype == DType::F32 {
                    out.as_f32_mut_slice()[out_idx] = val;
                } else {
                    write_float_at(out.as_mut_slice(), x.dtype, out_idx, val)?;
                }
            }
        }
    }
    Ok((out_shape, out))
}

/// Backward pass with respect to `x` for packed INT4 linear: `grad_x = grad_out @ dequant(w_packed)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_int4_linear_backward_x(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    w_packed: TensorView<'_>,
    scales: TensorView<'_>,
    zeros: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    group_size: usize,
) -> FireResult<PooledCpuBuffer> {
    let layout = validate_int4_weight(
        &w_packed,
        &scales,
        zeros.as_ref(),
        out_features,
        in_features,
        group_size,
        "int4_linear_backward_x",
    )?;
    let (m, gx_shape) = validate_linear_backward_x(
        &grad_out,
        layout.out_features,
        layout.in_features,
        "int4_linear_backward_x",
    )?;

    let go_buf = require_cpu_buf(&grad_out)?;
    let w_buf = require_cpu_buf(&w_packed)?;
    let s_buf = require_cpu_buf(&scales)?;
    let z_buf = zeros.as_ref().map(require_cpu_buf).transpose()?;

    let gx_numel = gx_shape.numel();
    let gx_bytes = gx_numel
        .checked_mul(grad_out.dtype.byte_size())
        .ok_or_else(|| {
            FireError::InvalidArgument("int4_linear_backward_x: grad_x byte overflow".into())
        })?;
    let mut out = pool.alloc_zeroed(gx_bytes)?;
    if m == 0 {
        return Ok(out);
    }

    let go_bytes = go_buf.as_slice();
    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let w_bytes = w_buf.as_slice();
    let s_bytes = s_buf.as_slice();
    let s_f32 = try_as_f32_slice(s_buf, DType::F32);
    let z_bytes = z_buf.map(|b| b.as_slice());

    if grad_out.dtype == DType::F64 {
        let mut acc = vec![0.0f64; gx_numel];
        let mut w_row = vec![0.0f64; layout.in_features];
        for o in 0..layout.out_features {
            unpack_int4_row_f64(
                &w_packed,
                w_bytes,
                &scales,
                s_bytes,
                s_f32,
                zeros.as_ref(),
                z_bytes,
                o,
                layout.in_features,
                layout.group_size,
                &mut w_row,
            )?;
            for row in 0..m {
                let gv = read_view_f64(&grad_out, go_bytes, None, row * layout.out_features + o)?;
                let dst = &mut acc[row * layout.in_features..(row + 1) * layout.in_features];
                for (slot, &wk) in dst.iter_mut().zip(&w_row) {
                    *slot += gv * wk;
                }
            }
        }
        let dst_bytes = out.as_mut_slice();
        for (idx, &v) in acc.iter().enumerate() {
            write_f64_at(dst_bytes, DType::F64, idx, v)?;
        }
    } else if grad_out.dtype == DType::F32 {
        let mut w_row = vec![0.0f32; layout.in_features];
        for o in 0..layout.out_features {
            unpack_int4_row_f32(
                &w_packed,
                w_bytes,
                &scales,
                s_bytes,
                s_f32,
                zeros.as_ref(),
                z_bytes,
                o,
                layout.in_features,
                layout.group_size,
                &mut w_row,
            )?;
            let out_f32 = out.as_f32_mut_slice();
            for row in 0..m {
                let gv = read_view_f32(&grad_out, go_bytes, go_f32, row * layout.out_features + o)?;
                let dst = &mut out_f32[row * layout.in_features..(row + 1) * layout.in_features];
                for (slot, &wk) in dst.iter_mut().zip(&w_row) {
                    *slot += gv * wk;
                }
            }
        }
    } else {
        let mut acc = vec![0.0f32; gx_numel];
        let mut w_row = vec![0.0f32; layout.in_features];
        for o in 0..layout.out_features {
            unpack_int4_row_f32(
                &w_packed,
                w_bytes,
                &scales,
                s_bytes,
                s_f32,
                zeros.as_ref(),
                z_bytes,
                o,
                layout.in_features,
                layout.group_size,
                &mut w_row,
            )?;
            for row in 0..m {
                let gv = read_view_f32(&grad_out, go_bytes, go_f32, row * layout.out_features + o)?;
                let dst = &mut acc[row * layout.in_features..(row + 1) * layout.in_features];
                for (slot, &wk) in dst.iter_mut().zip(&w_row) {
                    *slot += gv * wk;
                }
            }
        }
        let dst_bytes = out.as_mut_slice();
        for (idx, &v) in acc.iter().enumerate() {
            write_float_at(dst_bytes, grad_out.dtype, idx, v)?;
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn unpack_nf4_row_f64(
    w_packed: &TensorView<'_>,
    w_bytes: &[u8],
    absmax: &TensorView<'_>,
    abs_bytes: &[u8],
    abs_f32: Option<&[f32]>,
    dq_scales: Option<&TensorView<'_>>,
    dq_bytes: Option<&[u8]>,
    dq_f32: Option<&[f32]>,
    o: usize,
    in_features: usize,
    block_size: usize,
    dq_block_size: usize,
    dst: &mut [f64],
) -> FireResult<()> {
    let row_flat = o * in_features;
    for (k, slot) in dst.iter_mut().enumerate().take(in_features) {
        let flat = row_flat + k;
        let b = read_1d_u8(w_packed, w_bytes, flat >> 1)?;
        let nibble = extract_nibble(b, flat) as usize;
        let blk = flat / block_size;
        let s = match (dq_scales, dq_bytes) {
            (Some(s2v), Some(s2b)) => {
                let q_abs = read_1d_u8(absmax, abs_bytes, blk)?;
                let s2 = read_1d_f32(s2v, s2b, dq_f32, blk / dq_block_size)?;
                f64::from(q_abs) * f64::from(s2)
            }
            _ => f64::from(read_1d_f32(absmax, abs_bytes, abs_f32, blk)?),
        };
        *slot = f64::from(NF4_CODEBOOK[nibble]) * s;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn unpack_nf4_row_f32(
    w_packed: &TensorView<'_>,
    w_bytes: &[u8],
    absmax: &TensorView<'_>,
    abs_bytes: &[u8],
    abs_f32: Option<&[f32]>,
    dq_scales: Option<&TensorView<'_>>,
    dq_bytes: Option<&[u8]>,
    dq_f32: Option<&[f32]>,
    o: usize,
    in_features: usize,
    block_size: usize,
    dq_block_size: usize,
    dst: &mut [f32],
) -> FireResult<()> {
    let row_flat = o * in_features;
    for (k, slot) in dst.iter_mut().enumerate().take(in_features) {
        let flat = row_flat + k;
        let b = read_1d_u8(w_packed, w_bytes, flat >> 1)?;
        let nibble = extract_nibble(b, flat) as usize;
        let blk = flat / block_size;
        let s = match (dq_scales, dq_bytes) {
            (Some(s2v), Some(s2b)) => {
                let q_abs = read_1d_u8(absmax, abs_bytes, blk)?;
                let s2 = read_1d_f32(s2v, s2b, dq_f32, blk / dq_block_size)?;
                f32::from(q_abs) * s2
            }
            _ => read_1d_f32(absmax, abs_bytes, abs_f32, blk)?,
        };
        *slot = NF4_CODEBOOK[nibble] * s;
    }
    Ok(())
}

/// Dequantizes packed NF4 weights (with optional double quantization) into `[out_features, in_features]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_nf4_dequant(
    pool: &Arc<CpuSlabPool>,
    w_packed: TensorView<'_>,
    absmax: TensorView<'_>,
    dq_scales: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    block_size: usize,
    dq_block_size: usize,
    out_dtype: DType,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    ensure_float_dtype(out_dtype, "nf4_dequant")?;
    let layout = validate_nf4_weight(
        &w_packed,
        &absmax,
        dq_scales.as_ref(),
        out_features,
        in_features,
        block_size,
        dq_block_size,
        "nf4_dequant",
    )?;
    let w_buf = require_cpu_buf(&w_packed)?;
    let abs_buf = require_cpu_buf(&absmax)?;
    let dq_buf = dq_scales.as_ref().map(require_cpu_buf).transpose()?;

    let out_shape = Shape::new(&[layout.out_features, layout.in_features]);
    let out_bytes = layout
        .total
        .checked_mul(out_dtype.byte_size())
        .ok_or_else(|| FireError::InvalidArgument("nf4_dequant: output byte overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;

    let w_bytes = w_buf.as_slice();
    let abs_bytes = abs_buf.as_slice();
    let abs_f32 = try_as_f32_slice(abs_buf, absmax.dtype);
    let dq_bytes = dq_buf.map(|b| b.as_slice());
    let dq_f32 = dq_buf.and_then(|b| try_as_f32_slice(b, DType::F32));

    if out_dtype == DType::F64 {
        let mut row = vec![0.0f64; layout.in_features];
        for o in 0..layout.out_features {
            unpack_nf4_row_f64(
                &w_packed,
                w_bytes,
                &absmax,
                abs_bytes,
                abs_f32,
                dq_scales.as_ref(),
                dq_bytes,
                dq_f32,
                o,
                layout.in_features,
                layout.block_size,
                layout.dq_block_size,
                &mut row,
            )?;
            let base = o * layout.in_features;
            let dst = out.as_mut_slice();
            for (k, &v) in row.iter().enumerate() {
                write_f64_at(dst, DType::F64, base + k, v)?;
            }
        }
    } else {
        let mut row = vec![0.0f32; layout.in_features];
        for o in 0..layout.out_features {
            unpack_nf4_row_f32(
                &w_packed,
                w_bytes,
                &absmax,
                abs_bytes,
                abs_f32,
                dq_scales.as_ref(),
                dq_bytes,
                dq_f32,
                o,
                layout.in_features,
                layout.block_size,
                layout.dq_block_size,
                &mut row,
            )?;
            let base = o * layout.in_features;
            if out_dtype == DType::F32 {
                out.as_f32_mut_slice()[base..base + layout.in_features].copy_from_slice(&row);
            } else {
                let dst = out.as_mut_slice();
                for (k, &v) in row.iter().enumerate() {
                    write_float_at(dst, out_dtype, base + k, v)?;
                }
            }
        }
    }
    Ok((out_shape, out))
}

/// Fused packed NF4 weight-only linear `x @ dequant(w_packed)^T + bias`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_nf4_linear(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    w_packed: TensorView<'_>,
    absmax: TensorView<'_>,
    dq_scales: Option<TensorView<'_>>,
    bias: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    block_size: usize,
    dq_block_size: usize,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let layout = validate_nf4_weight(
        &w_packed,
        &absmax,
        dq_scales.as_ref(),
        out_features,
        in_features,
        block_size,
        dq_block_size,
        "nf4_linear",
    )?;
    let (m, out_shape) = validate_linear_input(
        &x,
        bias.as_ref(),
        layout.out_features,
        layout.in_features,
        "nf4_linear",
    )?;

    let x_buf = require_cpu_buf(&x)?;
    let w_buf = require_cpu_buf(&w_packed)?;
    let abs_buf = require_cpu_buf(&absmax)?;
    let dq_buf = dq_scales.as_ref().map(require_cpu_buf).transpose()?;
    let b_buf = bias.as_ref().map(require_cpu_buf).transpose()?;

    let out_numel = out_shape.numel();
    let out_bytes = out_numel
        .checked_mul(x.dtype.byte_size())
        .ok_or_else(|| FireError::InvalidArgument("nf4_linear: output byte overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if m == 0 {
        return Ok((out_shape, out));
    }

    let x_bytes = x_buf.as_slice();
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let w_bytes = w_buf.as_slice();
    let abs_bytes = abs_buf.as_slice();
    let abs_f32 = try_as_f32_slice(abs_buf, absmax.dtype);
    let dq_bytes = dq_buf.map(|b| b.as_slice());
    let dq_f32 = dq_buf.and_then(|b| try_as_f32_slice(b, DType::F32));
    let b_bytes = b_buf.map(|b| b.as_slice());
    let b_f32 = b_buf.and_then(|b| try_as_f32_slice(b, x.dtype));

    if x.dtype == DType::F64 {
        let mut w_row = vec![0.0f64; layout.in_features];
        for o in 0..layout.out_features {
            unpack_nf4_row_f64(
                &w_packed,
                w_bytes,
                &absmax,
                abs_bytes,
                abs_f32,
                dq_scales.as_ref(),
                dq_bytes,
                dq_f32,
                o,
                layout.in_features,
                layout.block_size,
                layout.dq_block_size,
                &mut w_row,
            )?;
            let bias_o = match (bias.as_ref(), b_bytes) {
                (Some(bv), Some(bb)) => read_view_f64(bv, bb, None, o)?,
                _ => 0.0f64,
            };
            let dst = out.as_mut_slice();
            for row in 0..m {
                let x_base = row * layout.in_features;
                let mut acc = 0.0f64;
                for (k, &wk) in w_row.iter().enumerate() {
                    let xv = read_view_f64(&x, x_bytes, None, x_base + k)?;
                    acc += xv * wk;
                }
                write_f64_at(dst, DType::F64, row * layout.out_features + o, acc + bias_o)?;
            }
        }
    } else {
        let mut w_row = vec![0.0f32; layout.in_features];
        for o in 0..layout.out_features {
            unpack_nf4_row_f32(
                &w_packed,
                w_bytes,
                &absmax,
                abs_bytes,
                abs_f32,
                dq_scales.as_ref(),
                dq_bytes,
                dq_f32,
                o,
                layout.in_features,
                layout.block_size,
                layout.dq_block_size,
                &mut w_row,
            )?;
            let bias_o = match (bias.as_ref(), b_bytes) {
                (Some(bv), Some(bb)) => read_view_f32(bv, bb, b_f32, o)?,
                _ => 0.0f32,
            };
            for row in 0..m {
                let x_base = row * layout.in_features;
                let mut acc = 0.0f32;
                for (k, &wk) in w_row.iter().enumerate() {
                    let xv = read_view_f32(&x, x_bytes, x_f32, x_base + k)?;
                    acc += xv * wk;
                }
                let val = acc + bias_o;
                let out_idx = row * layout.out_features + o;
                if x.dtype == DType::F32 {
                    out.as_f32_mut_slice()[out_idx] = val;
                } else {
                    write_float_at(out.as_mut_slice(), x.dtype, out_idx, val)?;
                }
            }
        }
    }
    Ok((out_shape, out))
}

/// Backward pass with respect to `x` for packed NF4 linear: `grad_x = grad_out @ dequant(w_packed)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_nf4_linear_backward_x(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    w_packed: TensorView<'_>,
    absmax: TensorView<'_>,
    dq_scales: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    block_size: usize,
    dq_block_size: usize,
) -> FireResult<PooledCpuBuffer> {
    let layout = validate_nf4_weight(
        &w_packed,
        &absmax,
        dq_scales.as_ref(),
        out_features,
        in_features,
        block_size,
        dq_block_size,
        "nf4_linear_backward_x",
    )?;
    let (m, gx_shape) = validate_linear_backward_x(
        &grad_out,
        layout.out_features,
        layout.in_features,
        "nf4_linear_backward_x",
    )?;

    let go_buf = require_cpu_buf(&grad_out)?;
    let w_buf = require_cpu_buf(&w_packed)?;
    let abs_buf = require_cpu_buf(&absmax)?;
    let dq_buf = dq_scales.as_ref().map(require_cpu_buf).transpose()?;

    let gx_numel = gx_shape.numel();
    let gx_bytes = gx_numel
        .checked_mul(grad_out.dtype.byte_size())
        .ok_or_else(|| {
            FireError::InvalidArgument("nf4_linear_backward_x: grad_x byte overflow".into())
        })?;
    let mut out = pool.alloc_zeroed(gx_bytes)?;
    if m == 0 {
        return Ok(out);
    }

    let go_bytes = go_buf.as_slice();
    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let w_bytes = w_buf.as_slice();
    let abs_bytes = abs_buf.as_slice();
    let abs_f32 = try_as_f32_slice(abs_buf, absmax.dtype);
    let dq_bytes = dq_buf.map(|b| b.as_slice());
    let dq_f32 = dq_buf.and_then(|b| try_as_f32_slice(b, DType::F32));

    if grad_out.dtype == DType::F64 {
        let mut acc = vec![0.0f64; gx_numel];
        let mut w_row = vec![0.0f64; layout.in_features];
        for o in 0..layout.out_features {
            unpack_nf4_row_f64(
                &w_packed,
                w_bytes,
                &absmax,
                abs_bytes,
                abs_f32,
                dq_scales.as_ref(),
                dq_bytes,
                dq_f32,
                o,
                layout.in_features,
                layout.block_size,
                layout.dq_block_size,
                &mut w_row,
            )?;
            for row in 0..m {
                let gv = read_view_f64(&grad_out, go_bytes, None, row * layout.out_features + o)?;
                let dst = &mut acc[row * layout.in_features..(row + 1) * layout.in_features];
                for (slot, &wk) in dst.iter_mut().zip(&w_row) {
                    *slot += gv * wk;
                }
            }
        }
        let dst_bytes = out.as_mut_slice();
        for (idx, &v) in acc.iter().enumerate() {
            write_f64_at(dst_bytes, DType::F64, idx, v)?;
        }
    } else if grad_out.dtype == DType::F32 {
        let mut w_row = vec![0.0f32; layout.in_features];
        for o in 0..layout.out_features {
            unpack_nf4_row_f32(
                &w_packed,
                w_bytes,
                &absmax,
                abs_bytes,
                abs_f32,
                dq_scales.as_ref(),
                dq_bytes,
                dq_f32,
                o,
                layout.in_features,
                layout.block_size,
                layout.dq_block_size,
                &mut w_row,
            )?;
            let out_f32 = out.as_f32_mut_slice();
            for row in 0..m {
                let gv = read_view_f32(&grad_out, go_bytes, go_f32, row * layout.out_features + o)?;
                let dst = &mut out_f32[row * layout.in_features..(row + 1) * layout.in_features];
                for (slot, &wk) in dst.iter_mut().zip(&w_row) {
                    *slot += gv * wk;
                }
            }
        }
    } else {
        let mut acc = vec![0.0f32; gx_numel];
        let mut w_row = vec![0.0f32; layout.in_features];
        for o in 0..layout.out_features {
            unpack_nf4_row_f32(
                &w_packed,
                w_bytes,
                &absmax,
                abs_bytes,
                abs_f32,
                dq_scales.as_ref(),
                dq_bytes,
                dq_f32,
                o,
                layout.in_features,
                layout.block_size,
                layout.dq_block_size,
                &mut w_row,
            )?;
            for row in 0..m {
                let gv = read_view_f32(&grad_out, go_bytes, go_f32, row * layout.out_features + o)?;
                let dst = &mut acc[row * layout.in_features..(row + 1) * layout.in_features];
                for (slot, &wk) in dst.iter_mut().zip(&w_row) {
                    *slot += gv * wk;
                }
            }
        }
        let dst_bytes = out.as_mut_slice();
        for (idx, &v) in acc.iter().enumerate() {
            write_float_at(dst_bytes, grad_out.dtype, idx, v)?;
        }
    }
    Ok(out)
}
