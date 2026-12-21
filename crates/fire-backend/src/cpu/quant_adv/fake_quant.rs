//! CPU kernels for per-tensor and per-channel fake quantization (forward and STE backward).

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult};

use crate::cpu::{
    ensure_float_dtype, read_f64_at, read_i32_at, require_cpu_buf, try_as_f32_slice, write_f64_at,
    write_float_at,
};
use crate::TensorView;

use super::{read_view_f32, read_view_f64};

/// Validated shape decomposition for per-channel fake quantization along `axis`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PerChannelLayout {
    pub numel: usize,
    pub channels: usize,
    pub inner: usize,
}

/// Validates scalar per-tensor fake-quantization arguments (`x`, `scale`, `quant_min <= quant_max`).
pub(crate) fn validate_fake_quantize_per_tensor(
    x: &TensorView<'_>,
    scale: f64,
    quant_min: i32,
    quant_max: i32,
    op: &str,
) -> FireResult<()> {
    ensure_float_dtype(x.dtype, op)?;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: scale must be finite and > 0.0, got {scale}"
        )));
    }
    if quant_min > quant_max {
        return Err(FireError::InvalidArgument(format!(
            "{op}: quant_min ({quant_min}) must be <= quant_max ({quant_max})"
        )));
    }
    Ok(())
}

/// Validates that scalar integer `zero_point` lies within `[quant_min, quant_max]`.
pub(crate) fn validate_fake_quantize_per_tensor_zp(
    zero_point: i32,
    quant_min: i32,
    quant_max: i32,
    op: &str,
) -> FireResult<()> {
    if zero_point < quant_min || zero_point > quant_max {
        return Err(FireError::InvalidArgument(format!(
            "{op}: zero_point ({zero_point}) must be within [quant_min={quant_min}, quant_max={quant_max}]"
        )));
    }
    Ok(())
}

/// Validates per-channel fake-quantization metadata (shape, dtype, axis, quant range).
pub(crate) fn validate_fake_quantize_per_channel(
    x: &TensorView<'_>,
    scale: &TensorView<'_>,
    zero_point: &TensorView<'_>,
    axis: usize,
    quant_min: i32,
    quant_max: i32,
    op: &str,
) -> FireResult<PerChannelLayout> {
    ensure_float_dtype(x.dtype, op)?;
    if quant_min > quant_max {
        return Err(FireError::InvalidArgument(format!(
            "{op}: quant_min ({quant_min}) must be <= quant_max ({quant_max})"
        )));
    }
    let rank = x.shape.rank();
    if axis >= rank {
        return Err(FireError::OutOfBounds(format!(
            "{op}: axis {axis} out of range for shape {} (rank {rank})",
            x.shape
        )));
    }
    let channels = x.shape.dims()[axis];
    if !scale.dtype.is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: scale must be a floating-point tensor, got {}",
            scale.dtype
        )));
    }
    if scale.shape.rank() != 1 || scale.shape.dims()[0] != channels {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: scale shape {} must be 1D [{channels}] matching axis {axis} of {}",
            scale.shape, x.shape
        )));
    }
    if !(matches!(zero_point.dtype, DType::I32 | DType::I64)
        || zero_point.dtype.is_floating_point())
    {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: zero_point must be I32, I64, or floating-point, got {}",
            zero_point.dtype
        )));
    }
    if zero_point.shape.rank() != 1 || zero_point.shape.dims()[0] != channels {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: zero_point shape {} must be 1D [{channels}] matching axis {axis} of {}",
            zero_point.shape, x.shape
        )));
    }
    let inner: usize = x.shape.dims()[axis + 1..].iter().product();
    let numel = x.shape.numel();
    Ok(PerChannelLayout {
        numel,
        channels,
        inner,
    })
}

#[inline]
fn read_i64_at(bytes: &[u8], elem_idx: usize) -> FireResult<i64> {
    let start = elem_idx.checked_mul(8).ok_or_else(|| {
        FireError::OutOfBounds(format!("i64 index {elem_idx} overflows byte offset"))
    })?;
    let end = start.checked_add(8).ok_or_else(|| {
        FireError::OutOfBounds(format!("i64 index {elem_idx} overflows byte end"))
    })?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "i64 element index {elem_idx} out of bounds for buffer of {} bytes",
            bytes.len()
        )));
    }
    Ok(i64::from_le_bytes([
        bytes[start],
        bytes[start + 1],
        bytes[start + 2],
        bytes[start + 3],
        bytes[start + 4],
        bytes[start + 5],
        bytes[start + 6],
        bytes[start + 7],
    ]))
}

#[inline]
fn read_1d_zp_checked(
    view: &TensorView<'_>,
    bytes: &[u8],
    i: usize,
    quant_min: i32,
    quant_max: i32,
    op: &str,
) -> FireResult<f64> {
    let s0 = view.strides.as_slice()[0];
    let idx = i
        .checked_mul(s0)
        .and_then(|v| view.offset.checked_add(v))
        .ok_or_else(|| FireError::OutOfBounds(format!("zero_point index {i} overflows usize")))?;
    match view.dtype {
        DType::I32 => {
            let v = i64::from(read_i32_at(bytes, idx)?);
            if v < i64::from(quant_min) || v > i64::from(quant_max) {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: zero_point[{i}] ({v}) must be within [quant_min={quant_min}, quant_max={quant_max}]"
                )));
            }
            Ok(v as f64)
        }
        DType::I64 => {
            let v = read_i64_at(bytes, idx)?;
            if v < i64::from(quant_min) || v > i64::from(quant_max) {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: zero_point[{i}] ({v}) must be within [quant_min={quant_min}, quant_max={quant_max}]"
                )));
            }
            Ok(v as f64)
        }
        dt if dt.is_floating_point() => read_f64_at(bytes, dt, idx),
        other => Err(FireError::DTypeMismatch(format!(
            "zero_point must be I32, I64, or float, got {other}"
        ))),
    }
}

#[inline]
fn fake_quant_unclamped_f64(x: f64, scale: f64, zp: f64, zp_is_float: bool) -> f64 {
    if zp_is_float {
        (x / scale + zp).round_ties_even()
    } else {
        (x / scale).round_ties_even() + zp
    }
}

#[inline]
fn fake_quant_unclamped_f32(x: f32, scale: f32, zp: f32, zp_is_float: bool) -> f32 {
    if zp_is_float {
        (x / scale + zp).round_ties_even()
    } else {
        (x / scale).round_ties_even() + zp
    }
}

#[inline]
fn fake_quant_scalar_f64(
    x: f64,
    scale: f64,
    zp: f64,
    qmin: f64,
    qmax: f64,
    zp_is_float: bool,
) -> f64 {
    let q_unclamped = fake_quant_unclamped_f64(x, scale, zp, zp_is_float);
    let q = q_unclamped.clamp(qmin, qmax);
    (q - zp) * scale
}

#[inline]
fn fake_quant_scalar_f32(
    x: f32,
    scale: f32,
    zp: f32,
    qmin: f32,
    qmax: f32,
    zp_is_float: bool,
) -> f32 {
    let q_unclamped = fake_quant_unclamped_f32(x, scale, zp, zp_is_float);
    let q = q_unclamped.clamp(qmin, qmax);
    (q - zp) * scale
}

/// PyTorch-compatible `fake_quantize_per_tensor_affine` forward on CPU.
pub(crate) fn run_fake_quantize_per_tensor(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    scale: f64,
    zero_point: i32,
    quant_min: i32,
    quant_max: i32,
) -> FireResult<PooledCpuBuffer> {
    validate_fake_quantize_per_tensor(&x, scale, quant_min, quant_max, "fake_quantize_per_tensor")?;
    validate_fake_quantize_per_tensor_zp(
        zero_point,
        quant_min,
        quant_max,
        "fake_quantize_per_tensor",
    )?;
    let x_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let out_bytes = numel.checked_mul(x.dtype.byte_size()).ok_or_else(|| {
        FireError::InvalidArgument("fake_quantize_per_tensor: output byte overflow".into())
    })?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    let x_bytes = x_buf.as_slice();
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let zp_f64 = f64::from(zero_point);
    let qmin_f64 = f64::from(quant_min);
    let qmax_f64 = f64::from(quant_max);

    if x.dtype == DType::F64 {
        let dst = out.as_mut_slice();
        for flat in 0..numel {
            let xv = read_view_f64(&x, x_bytes, None, flat)?;
            let y = fake_quant_scalar_f64(xv, scale, zp_f64, qmin_f64, qmax_f64, false);
            write_f64_at(dst, DType::F64, flat, y)?;
        }
    } else {
        let s32 = scale as f32;
        let use_f32 = s32.is_finite() && s32 > 0.0;
        let zp32 = zero_point as f32;
        let qmin32 = quant_min as f32;
        let qmax32 = quant_max as f32;
        for flat in 0..numel {
            let y = if use_f32 {
                let xv = read_view_f32(&x, x_bytes, x_f32, flat)?;
                fake_quant_scalar_f32(xv, s32, zp32, qmin32, qmax32, false)
            } else {
                let xv = read_view_f64(&x, x_bytes, x_f32, flat)?;
                fake_quant_scalar_f64(xv, scale, zp_f64, qmin_f64, qmax_f64, false) as f32
            };
            if x.dtype == DType::F32 {
                out.as_f32_mut_slice()[flat] = y;
            } else {
                write_float_at(out.as_mut_slice(), x.dtype, flat, y)?;
            }
        }
    }
    Ok(out)
}

/// PyTorch-compatible `fake_quantize_per_tensor_affine` STE backward on CPU.
pub(crate) fn run_fake_quantize_per_tensor_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    scale: f64,
    zero_point: i32,
    quant_min: i32,
    quant_max: i32,
) -> FireResult<PooledCpuBuffer> {
    validate_fake_quantize_per_tensor(
        &x,
        scale,
        quant_min,
        quant_max,
        "fake_quantize_per_tensor_backward",
    )?;
    validate_fake_quantize_per_tensor_zp(
        zero_point,
        quant_min,
        quant_max,
        "fake_quantize_per_tensor_backward",
    )?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "fake_quantize_per_tensor_backward: grad_out dtype {} != x dtype {}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "fake_quantize_per_tensor_backward: grad_out shape {} != x shape {}",
            grad_out.shape, x.shape
        )));
    }
    let go_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let out_bytes = numel.checked_mul(x.dtype.byte_size()).ok_or_else(|| {
        FireError::InvalidArgument("fake_quantize_per_tensor_backward: output byte overflow".into())
    })?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    let go_bytes = go_buf.as_slice();
    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let x_bytes = x_buf.as_slice();
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let zp_f64 = f64::from(zero_point);
    let qmin_f64 = f64::from(quant_min);
    let qmax_f64 = f64::from(quant_max);

    if x.dtype == DType::F64 {
        let dst = out.as_mut_slice();
        for flat in 0..numel {
            let xv = read_view_f64(&x, x_bytes, None, flat)?;
            let gv = read_view_f64(&grad_out, go_bytes, None, flat)?;
            let q_unclamped = (xv / scale).round_ties_even() + zp_f64;
            let gx = if q_unclamped >= qmin_f64 && q_unclamped <= qmax_f64 {
                gv
            } else {
                0.0
            };
            write_f64_at(dst, DType::F64, flat, gx)?;
        }
    } else {
        let s32 = scale as f32;
        let use_f32 = s32.is_finite() && s32 > 0.0;
        let zp32 = zero_point as f32;
        let qmin32 = quant_min as f32;
        let qmax32 = quant_max as f32;
        for flat in 0..numel {
            let gv = read_view_f32(&grad_out, go_bytes, go_f32, flat)?;
            let in_bounds = if use_f32 {
                let xv = read_view_f32(&x, x_bytes, x_f32, flat)?;
                let q_unclamped = (xv / s32).round_ties_even() + zp32;
                q_unclamped >= qmin32 && q_unclamped <= qmax32
            } else {
                let xv = read_view_f64(&x, x_bytes, x_f32, flat)?;
                let q_unclamped = (xv / scale).round_ties_even() + zp_f64;
                q_unclamped >= qmin_f64 && q_unclamped <= qmax_f64
            };
            let gx = if in_bounds { gv } else { 0.0 };
            if x.dtype == DType::F32 {
                out.as_f32_mut_slice()[flat] = gx;
            } else {
                write_float_at(out.as_mut_slice(), x.dtype, flat, gx)?;
            }
        }
    }
    Ok(out)
}

/// Loads and validates per-channel `(scales, zero_points)` vectors on CPU.
fn load_per_channel_params_cpu(
    scale: &TensorView<'_>,
    zero_point: &TensorView<'_>,
    channels: usize,
    quant_min: i32,
    quant_max: i32,
    op: &str,
) -> FireResult<(Vec<f64>, Vec<f64>)> {
    let s_buf = require_cpu_buf(scale)?;
    let z_buf = require_cpu_buf(zero_point)?;
    let s_bytes = s_buf.as_slice();
    let s_f32 = try_as_f32_slice(s_buf, scale.dtype);
    let z_bytes = z_buf.as_slice();

    let mut scales = Vec::with_capacity(channels);
    let mut zps = Vec::with_capacity(channels);
    for ch in 0..channels {
        let s = read_view_f64(scale, s_bytes, s_f32, ch)?;
        if !s.is_finite() || s <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: scale[{ch}] must be finite and > 0.0, got {s}"
            )));
        }
        let zp = read_1d_zp_checked(zero_point, z_bytes, ch, quant_min, quant_max, op)?;
        scales.push(s);
        zps.push(zp);
    }
    Ok((scales, zps))
}

/// PyTorch-compatible `fake_quantize_per_channel_affine` forward on CPU.
pub(crate) fn run_fake_quantize_per_channel(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    scale: TensorView<'_>,
    zero_point: TensorView<'_>,
    axis: usize,
    quant_min: i32,
    quant_max: i32,
) -> FireResult<PooledCpuBuffer> {
    let layout = validate_fake_quantize_per_channel(
        &x,
        &scale,
        &zero_point,
        axis,
        quant_min,
        quant_max,
        "fake_quantize_per_channel",
    )?;
    let x_buf = require_cpu_buf(&x)?;
    let (scales, zps) = load_per_channel_params_cpu(
        &scale,
        &zero_point,
        layout.channels,
        quant_min,
        quant_max,
        "fake_quantize_per_channel",
    )?;

    let out_bytes = layout
        .numel
        .checked_mul(x.dtype.byte_size())
        .ok_or_else(|| {
            FireError::InvalidArgument("fake_quantize_per_channel: output byte overflow".into())
        })?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if layout.numel == 0 {
        return Ok(out);
    }

    let x_bytes = x_buf.as_slice();
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let qmin_f64 = f64::from(quant_min);
    let qmax_f64 = f64::from(quant_max);
    let zp_is_float = zero_point.dtype.is_floating_point();

    if x.dtype == DType::F64 {
        let dst = out.as_mut_slice();
        for flat in 0..layout.numel {
            let ch = (flat / layout.inner) % layout.channels;
            let xv = read_view_f64(&x, x_bytes, None, flat)?;
            let y = fake_quant_scalar_f64(xv, scales[ch], zps[ch], qmin_f64, qmax_f64, zp_is_float);
            write_f64_at(dst, DType::F64, flat, y)?;
        }
    } else {
        let qmin32 = quant_min as f32;
        let qmax32 = quant_max as f32;
        for flat in 0..layout.numel {
            let ch = (flat / layout.inner) % layout.channels;
            let s64 = scales[ch];
            let s32 = s64 as f32;
            let y = if s32.is_finite() && s32 > 0.0 {
                let xv = read_view_f32(&x, x_bytes, x_f32, flat)?;
                fake_quant_scalar_f32(xv, s32, zps[ch] as f32, qmin32, qmax32, zp_is_float)
            } else {
                let xv = read_view_f64(&x, x_bytes, x_f32, flat)?;
                fake_quant_scalar_f64(xv, s64, zps[ch], qmin_f64, qmax_f64, zp_is_float) as f32
            };
            if x.dtype == DType::F32 {
                out.as_f32_mut_slice()[flat] = y;
            } else {
                write_float_at(out.as_mut_slice(), x.dtype, flat, y)?;
            }
        }
    }
    Ok(out)
}

/// PyTorch-compatible `fake_quantize_per_channel_affine` STE backward on CPU.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_fake_quantize_per_channel_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    scale: TensorView<'_>,
    zero_point: TensorView<'_>,
    axis: usize,
    quant_min: i32,
    quant_max: i32,
) -> FireResult<PooledCpuBuffer> {
    let layout = validate_fake_quantize_per_channel(
        &x,
        &scale,
        &zero_point,
        axis,
        quant_min,
        quant_max,
        "fake_quantize_per_channel_backward",
    )?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "fake_quantize_per_channel_backward: grad_out dtype {} != x dtype {}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "fake_quantize_per_channel_backward: grad_out shape {} != x shape {}",
            grad_out.shape, x.shape
        )));
    }
    let go_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let (scales, zps) = load_per_channel_params_cpu(
        &scale,
        &zero_point,
        layout.channels,
        quant_min,
        quant_max,
        "fake_quantize_per_channel_backward",
    )?;

    let out_bytes = layout
        .numel
        .checked_mul(x.dtype.byte_size())
        .ok_or_else(|| {
            FireError::InvalidArgument(
                "fake_quantize_per_channel_backward: output byte overflow".into(),
            )
        })?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if layout.numel == 0 {
        return Ok(out);
    }

    let go_bytes = go_buf.as_slice();
    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let x_bytes = x_buf.as_slice();
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let qmin_f64 = f64::from(quant_min);
    let qmax_f64 = f64::from(quant_max);
    let zp_is_float = zero_point.dtype.is_floating_point();

    if x.dtype == DType::F64 {
        let dst = out.as_mut_slice();
        for flat in 0..layout.numel {
            let ch = (flat / layout.inner) % layout.channels;
            let xv = read_view_f64(&x, x_bytes, None, flat)?;
            let gv = read_view_f64(&grad_out, go_bytes, None, flat)?;
            let q_unclamped = fake_quant_unclamped_f64(xv, scales[ch], zps[ch], zp_is_float);
            let gx = if q_unclamped >= qmin_f64 && q_unclamped <= qmax_f64 {
                gv
            } else {
                0.0
            };
            write_f64_at(dst, DType::F64, flat, gx)?;
        }
    } else {
        let qmin32 = quant_min as f32;
        let qmax32 = quant_max as f32;
        for flat in 0..layout.numel {
            let ch = (flat / layout.inner) % layout.channels;
            let gv = read_view_f32(&grad_out, go_bytes, go_f32, flat)?;
            let s64 = scales[ch];
            let s32 = s64 as f32;
            let in_bounds = if s32.is_finite() && s32 > 0.0 {
                let xv = read_view_f32(&x, x_bytes, x_f32, flat)?;
                let q_unclamped = fake_quant_unclamped_f32(xv, s32, zps[ch] as f32, zp_is_float);
                q_unclamped >= qmin32 && q_unclamped <= qmax32
            } else {
                let xv = read_view_f64(&x, x_bytes, x_f32, flat)?;
                let q_unclamped = fake_quant_unclamped_f64(xv, s64, zps[ch], zp_is_float);
                q_unclamped >= qmin_f64 && q_unclamped <= qmax_f64
            };
            let gx = if in_bounds { gv } else { 0.0 };
            if x.dtype == DType::F32 {
                out.as_f32_mut_slice()[flat] = gx;
            } else {
                write_float_at(out.as_mut_slice(), x.dtype, flat, gx)?;
            }
        }
    }
    Ok(out)
}
