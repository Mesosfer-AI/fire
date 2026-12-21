use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::cpu::{materialize_contiguous, read_f64_at, require_cpu_buf, write_f64_at};
use crate::dispatch_cuda_rocm::run_discrete_gpu_host_fallback;
use crate::{
    cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};

use super::{
    checked_bytes, checked_dim_product, cmul_f64, read_complex_at, write_complex_at,
    ComplexBinaryOp, ComplexUnaryOp,
};

/// Overflow-safe complex division (Smith's algorithm).
#[inline]
fn cdiv_f64(ar: f64, ai: f64, br: f64, bi: f64) -> (f64, f64) {
    if br.abs() >= bi.abs() {
        let r = bi / br;
        let d = br + bi * r;
        ((ar + ai * r) / d, (ai - ar * r) / d)
    } else {
        let r = br / bi;
        let d = bi + br * r;
        ((ar * r + ai) / d, (ai * r - ar) / d)
    }
}

/// Packs matching-shape real `(a, b)` (`F32 -> Complex64`, `F64 -> Complex128`), optionally polar.
pub fn run_complex_pack_or_polar_cpu(
    pool: &Arc<CpuSlabPool>,
    a: TensorView<'_>,
    b: TensorView<'_>,
    is_polar: bool,
) -> FireResult<PooledCpuBuffer> {
    let out_dtype = match a.dtype {
        DType::F32 => DType::Complex64,
        DType::F64 => DType::Complex128,
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "complex/polar requires F32 or F64 inputs, got {other}"
            )));
        }
    };
    let numel = a.shape.checked_numel()?;
    let out_bytes = checked_bytes(numel, out_dtype, "complex_pack_or_polar")?;
    if numel == 0 {
        return pool.alloc_zeroed(0);
    }
    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;
    let a_bytes = a_buf.as_slice();
    let b_bytes = b_buf.as_slice();
    let mut out = pool.alloc_zeroed(out_bytes)?;
    let dst = out.as_mut_slice();

    let a_dense = a.is_contiguous();
    let b_dense = b.is_contiguous();
    for flat in 0..numel {
        let ia = if a_dense {
            a.offset + flat
        } else {
            a.strides.offset_for_flat(a.shape, a.offset, flat)
        };
        let ib = if b_dense {
            b.offset + flat
        } else {
            b.strides.offset_for_flat(b.shape, b.offset, flat)
        };
        let av = read_f64_at(a_bytes, a.dtype, ia)?;
        let bv = read_f64_at(b_bytes, b.dtype, ib)?;
        let (re, im) = if is_polar {
            let (s, c) = bv.sin_cos();
            (av * c, av * s)
        } else {
            (av, bv)
        };
        write_complex_at(dst, out_dtype, flat, re, im)?;
    }
    Ok(out)
}

/// Runs a unary complex operation (`Real`, `Imag`, `Conj`, `Abs`, `Angle`, `Neg`) on CPU.
pub fn run_complex_unary_cpu(
    pool: &Arc<CpuSlabPool>,
    op: ComplexUnaryOp,
    x: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    if !x.dtype.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "complex unary op requires Complex64 or Complex128, got {}",
            x.dtype
        )));
    }
    let out_dtype = match op {
        ComplexUnaryOp::Real
        | ComplexUnaryOp::Imag
        | ComplexUnaryOp::Abs
        | ComplexUnaryOp::Angle => x.dtype.real_dtype(),
        ComplexUnaryOp::Conj | ComplexUnaryOp::Neg => x.dtype,
    };
    let numel = x.shape.checked_numel()?;
    let out_bytes = checked_bytes(numel, out_dtype, "complex_unary")?;
    if numel == 0 {
        return pool.alloc_zeroed(0);
    }
    let src = require_cpu_buf(&x)?.as_slice();
    let mut out = pool.alloc_zeroed(out_bytes)?;
    let dst = out.as_mut_slice();
    let dense = x.is_contiguous();

    for flat in 0..numel {
        let ix = if dense {
            x.offset + flat
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let (re, im) = read_complex_at(src, x.dtype, ix)?;
        match op {
            ComplexUnaryOp::Real => write_f64_at(dst, out_dtype, flat, re)?,
            ComplexUnaryOp::Imag => write_f64_at(dst, out_dtype, flat, im)?,
            ComplexUnaryOp::Abs => write_f64_at(dst, out_dtype, flat, re.hypot(im))?,
            ComplexUnaryOp::Angle => write_f64_at(dst, out_dtype, flat, im.atan2(re))?,
            ComplexUnaryOp::Conj => write_complex_at(dst, out_dtype, flat, re, -im)?,
            ComplexUnaryOp::Neg => write_complex_at(dst, out_dtype, flat, -re, -im)?,
        }
    }
    Ok(out)
}

/// Runs analytical Wirtinger backward for `complex_abs` (`is_angle == false`) or `angle` (`true`) on CPU.
pub fn run_complex_abs_or_angle_bwd_cpu(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    is_angle: bool,
) -> FireResult<PooledCpuBuffer> {
    let numel = x.shape.checked_numel()?;
    let out_bytes = checked_bytes(numel, x.dtype, "complex_abs_angle_bwd")?;
    if numel == 0 {
        return pool.alloc_zeroed(0);
    }
    let g_bytes = require_cpu_buf(&grad_out)?.as_slice();
    let x_bytes = require_cpu_buf(&x)?.as_slice();
    let mut out = pool.alloc_zeroed(out_bytes)?;
    let dst = out.as_mut_slice();
    let g_dense = grad_out.is_contiguous();
    let x_dense = x.is_contiguous();

    for flat in 0..numel {
        let ig = if g_dense {
            grad_out.offset + flat
        } else {
            grad_out
                .strides
                .offset_for_flat(grad_out.shape, grad_out.offset, flat)
        };
        let ix = if x_dense {
            x.offset + flat
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let g = read_f64_at(g_bytes, grad_out.dtype, ig)?;
        let (re, im) = read_complex_at(x_bytes, x.dtype, ix)?;
        let r = re.hypot(im);
        let (gr, gi) = if r == 0.0 {
            (0.0, 0.0)
        } else if !is_angle {
            let inv_r = 1.0 / r;
            (g * (re * inv_r), g * (im * inv_r))
        } else {
            let inv_r = 1.0 / r;
            (-(g * (im * inv_r)) * inv_r, (g * (re * inv_r)) * inv_r)
        };
        write_complex_at(dst, x.dtype, flat, gr, gi)?;
    }
    Ok(out)
}

/// Runs broadcasted binary complex arithmetic (`Add`, `Sub`, `Mul`, `Div`) on CPU.
pub fn run_complex_binary_cpu(
    pool: &Arc<CpuSlabPool>,
    op: ComplexBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    let a_strides = a.strides.expand(a.shape, out_shape)?;
    let b_strides = b.strides.expand(b.shape, out_shape)?;
    let numel = out_shape.checked_numel()?;
    let out_bytes = checked_bytes(numel, a.dtype, "complex_binary")?;
    if numel == 0 {
        return pool.alloc_zeroed(0);
    }
    let a_bytes = require_cpu_buf(&a)?.as_slice();
    let b_bytes = require_cpu_buf(&b)?.as_slice();
    let mut out = pool.alloc_zeroed(out_bytes)?;
    let dst = out.as_mut_slice();
    let dense =
        a.shape == out_shape && b.shape == out_shape && a.is_contiguous() && b.is_contiguous();

    for flat in 0..numel {
        let (ia, ib) = if dense {
            (a.offset + flat, b.offset + flat)
        } else {
            (
                a_strides.offset_for_flat(out_shape, a.offset, flat),
                b_strides.offset_for_flat(out_shape, b.offset, flat),
            )
        };
        let (ar, ai) = read_complex_at(a_bytes, a.dtype, ia)?;
        let (br, bi) = read_complex_at(b_bytes, b.dtype, ib)?;
        let (or, oi) = match op {
            ComplexBinaryOp::Add => (ar + br, ai + bi),
            ComplexBinaryOp::Sub => (ar - br, ai - bi),
            ComplexBinaryOp::Mul => cmul_f64(ar, ai, br, bi),
            ComplexBinaryOp::Div => cdiv_f64(ar, ai, br, bi),
        };
        write_complex_at(dst, a.dtype, flat, or, oi)?;
    }
    Ok(out)
}

/// Scales interior one-sided FFT bins `1 .. (fft_n - 1)/2 + 1` along `dim` by `factor` on CPU.
pub fn run_scale_rfft_bins_cpu(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    fft_n: usize,
    factor: f64,
) -> FireResult<PooledCpuBuffer> {
    if !x.dtype.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "scale_rfft_bins requires complex input, got {}",
            x.dtype
        )));
    }
    let dims = x.shape.dims();
    if dim >= dims.len() {
        return Err(FireError::InvalidArgument(format!(
            "scale_rfft_bins: dim {dim} out of range for shape {}",
            x.shape
        )));
    }
    let numel = x.shape.checked_numel()?;
    let out_bytes = checked_bytes(numel, x.dtype, "scale_rfft_bins")?;
    if numel == 0 {
        return pool.alloc_zeroed(0);
    }
    let axis_len = dims[dim];
    let inner = checked_dim_product(&dims[dim + 1..], "scale_rfft_bins")?;
    let interior_end = if fft_n > 1 { (fft_n - 1) / 2 + 1 } else { 1 };
    let src = require_cpu_buf(&x)?.as_slice();
    let mut out = pool.alloc_zeroed(out_bytes)?;
    let dst = out.as_mut_slice();
    let dense = x.is_contiguous();

    for flat in 0..numel {
        let ix = if dense {
            x.offset + flat
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let k = (flat / inner) % axis_len;
        let (re, im) = read_complex_at(src, x.dtype, ix)?;
        if k >= 1 && k < interior_end {
            write_complex_at(dst, x.dtype, flat, re * factor, im * factor)?;
        } else {
            write_complex_at(dst, x.dtype, flat, re, im)?;
        }
    }
    Ok(out)
}

/// Deterministic overlap-add `[B, n_frames, n_fft] -> [B, out_len]` on CPU for `F32`/`F64`/`Complex64`/`Complex128`.
pub fn run_overlap_add_cpu(
    pool: &Arc<CpuSlabPool>,
    frames: TensorView<'_>,
    hop: usize,
    out_len: usize,
) -> FireResult<PooledCpuBuffer> {
    let dims = frames.shape.dims();
    if dims.len() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "overlap_add expects 3D [B, n_frames, n_fft], got {}",
            frames.shape
        )));
    }
    if hop == 0 {
        return Err(FireError::InvalidArgument(
            "overlap_add: hop_length must be > 0".into(),
        ));
    }
    let (batch, n_frames, n_fft) = (dims[0], dims[1], dims[2]);
    let total = batch
        .checked_mul(out_len)
        .ok_or_else(|| FireError::InvalidArgument("overlap_add output numel overflow".into()))?;
    let out_bytes = checked_bytes(total, frames.dtype, "overlap_add")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if total == 0 || n_frames == 0 || n_fft == 0 {
        return Ok(out);
    }

    let contig_holder;
    let (src_bytes, src_off) = if frames.is_contiguous() {
        (require_cpu_buf(&frames)?.as_slice(), frames.offset)
    } else {
        contig_holder = materialize_contiguous(pool, frames)?;
        (contig_holder.as_slice(), 0usize)
    };
    let dst = out.as_mut_slice();
    let is_complex = frames.dtype.is_complex();

    for b in 0..batch {
        for pos in 0..out_len {
            let t_min = if pos + 1 > n_fft {
                (pos - n_fft + hop) / hop
            } else {
                0
            };
            let t_max = (pos / hop).min(n_frames - 1);
            let mut acc_r = 0.0f64;
            let mut acc_i = 0.0f64;
            if t_min <= t_max {
                for t in t_min..=t_max {
                    let k = pos - t * hop;
                    let elem = src_off + (b * n_frames + t) * n_fft + k;
                    if is_complex {
                        let (re, im) = read_complex_at(src_bytes, frames.dtype, elem)?;
                        acc_r += re;
                        acc_i += im;
                    } else {
                        acc_r += read_f64_at(src_bytes, frames.dtype, elem)?;
                    }
                }
            }
            let out_idx = b * out_len + pos;
            if is_complex {
                write_complex_at(dst, frames.dtype, out_idx, acc_r, acc_i)?;
            } else {
                write_f64_at(dst, frames.dtype, out_idx, acc_r)?;
            }
        }
    }
    Ok(out)
}

/// Dispatches `complex(real, imag)` (`is_polar=false`) or `polar(abs, angle)` (`is_polar=true`).
pub fn dispatch_complex_pack_or_polar(
    a: TensorView<'_>,
    b: TensorView<'_>,
    is_polar: bool,
) -> FireResult<(DType, StorageBuffer)> {
    let op_name = if is_polar { "polar" } else { "complex" };
    ensure_same_device(a.device(), b.device(), op_name)?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op_name}: dtype mismatch ({} vs {})",
            a.dtype, b.dtype
        )));
    }
    if a.shape != b.shape {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name}: shape mismatch ({} vs {})",
            a.shape, b.shape
        )));
    }
    let out_dtype = match a.dtype {
        DType::F32 => DType::Complex64,
        DType::F64 => DType::Complex128,
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "{op_name}: expected F32 or F64 inputs, got {other}"
            )));
        }
    };
    match a.device() {
        Device::Cpu => {
            let out = run_complex_pack_or_polar_cpu(cpu_pool(), a, b, is_polar)?;
            record_cpu_op();
            Ok((out_dtype, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if a.dtype == DType::F32 {
                let (out, cu, hit) = ctx.run_complex_pack_or_polar_c64(a, b, is_polar)?;
                record_igpu_op(cu, hit);
                return Ok((out_dtype, StorageBuffer::Igpu(out)));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let cpu_out = run_complex_pack_or_polar_cpu(
                cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                is_polar,
            )?;
            record_fallback_op();
            Ok((
                out_dtype,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((out_dtype, meta::empty_output(a.shape, out_dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            let out = run_discrete_gpu_host_fallback(dev, || {
                let ha = host_copy_buffer(a)?;
                let hb = host_copy_buffer(b)?;
                run_complex_pack_or_polar_cpu(
                    cpu_pool(),
                    rebind_view(a, &ha),
                    rebind_view(b, &hb),
                    is_polar,
                )
            })?;
            Ok((out_dtype, out))
        }
    }
}

/// Dispatches unary complex operations (`Real`, `Imag`, `Conj`, `Abs`, `Angle`, `Neg`).
pub fn dispatch_complex_unary(
    op: ComplexUnaryOp,
    x: TensorView<'_>,
) -> FireResult<(DType, StorageBuffer)> {
    if !x.dtype.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "complex unary op requires Complex64 or Complex128, got {}",
            x.dtype
        )));
    }
    let out_dtype = match op {
        ComplexUnaryOp::Real
        | ComplexUnaryOp::Imag
        | ComplexUnaryOp::Abs
        | ComplexUnaryOp::Angle => x.dtype.real_dtype(),
        ComplexUnaryOp::Conj | ComplexUnaryOp::Neg => x.dtype,
    };
    match x.device() {
        Device::Cpu => {
            let out = run_complex_unary_cpu(cpu_pool(), op, x)?;
            record_cpu_op();
            Ok((out_dtype, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if x.dtype == DType::Complex64 {
                let (out, cu, hit) = ctx.run_complex_unary_c64(op, x)?;
                record_igpu_op(cu, hit);
                return Ok((out_dtype, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = run_complex_unary_cpu(cpu_pool(), op, rebind_view(x, &hx))?;
            record_fallback_op();
            Ok((
                out_dtype,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((out_dtype, meta::empty_output(x.shape, out_dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            let out = run_discrete_gpu_host_fallback(dev, || {
                let hx = host_copy_buffer(x)?;
                run_complex_unary_cpu(cpu_pool(), op, rebind_view(x, &hx))
            })?;
            Ok((out_dtype, out))
        }
    }
}

/// Dispatches analytical Wirtinger backward for `complex_abs` (`is_angle=false`) or `angle` (`true`).
pub fn dispatch_complex_abs_or_angle_bwd(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    is_angle: bool,
) -> FireResult<StorageBuffer> {
    let op_name = if is_angle {
        "angle_backward"
    } else {
        "complex_abs_backward"
    };
    ensure_same_device(grad_out.device(), x.device(), op_name)?;
    if !x.dtype.is_complex() || grad_out.dtype != x.dtype.real_dtype() {
        return Err(FireError::DTypeMismatch(format!(
            "{op_name}: expected real grad_out matching complex x, got {} and {}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name}: shape mismatch ({} vs {})",
            grad_out.shape, x.shape
        )));
    }
    match x.device() {
        Device::Cpu => {
            let out = run_complex_abs_or_angle_bwd_cpu(cpu_pool(), grad_out, x, is_angle)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if x.dtype == DType::Complex64 {
                let (out, cu, hit) = ctx.run_complex_abs_or_angle_bwd_c64(grad_out, x, is_angle)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let cpu_out = run_complex_abs_or_angle_bwd_cpu(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                is_angle,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            run_complex_abs_or_angle_bwd_cpu(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                is_angle,
            )
        }),
    }
}

/// Dispatches broadcasted binary complex arithmetic (`Add`, `Sub`, `Mul`, `Div`).
pub fn dispatch_complex_binary(
    op: ComplexBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "complex_binary")?;
    if !a.dtype.is_complex() || a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "complex_binary: expected matching complex dtypes, got {} and {}",
            a.dtype, b.dtype
        )));
    }
    match a.device() {
        Device::Cpu => {
            let out = run_complex_binary_cpu(cpu_pool(), op, a, b, out_shape)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if a.dtype == DType::Complex64 {
                let (out, cu, hit) = ctx.run_complex_binary_c64(op, a, b, out_shape)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let cpu_out = run_complex_binary_cpu(
                cpu_pool(),
                op,
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                out_shape,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let _ = a.strides.expand(a.shape, out_shape)?;
            let _ = b.strides.expand(b.shape, out_shape)?;
            record_meta_op();
            Ok(meta::empty_output(out_shape, a.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            run_complex_binary_cpu(
                cpu_pool(),
                op,
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                out_shape,
            )
        }),
    }
}

/// Dispatches interior one-sided FFT bin scaling (`1 .. (fft_n - 1)/2 + 1`) along `dim`.
pub fn dispatch_scale_rfft_bins(
    x: TensorView<'_>,
    dim: usize,
    fft_n: usize,
    factor: f64,
) -> FireResult<StorageBuffer> {
    if !x.dtype.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "scale_rfft_bins requires complex input, got {}",
            x.dtype
        )));
    }
    if dim >= x.shape.rank() {
        return Err(FireError::InvalidArgument(format!(
            "scale_rfft_bins dim {dim} out of range for shape {}",
            x.shape
        )));
    }
    match x.device() {
        Device::Cpu => {
            let out = run_scale_rfft_bins_cpu(cpu_pool(), x, dim, fft_n, factor)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if x.dtype == DType::Complex64 {
                let (out, cu, hit) = ctx.run_scale_rfft_bins_c64(x, dim, fft_n, factor as f32)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out =
                run_scale_rfft_bins_cpu(cpu_pool(), rebind_view(x, &hx), dim, fft_n, factor)?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            run_scale_rfft_bins_cpu(cpu_pool(), rebind_view(x, &hx), dim, fft_n, factor)
        }),
    }
}

/// Dispatches deterministic overlap-add `[B, n_frames, n_fft] -> [B, out_len]`.
pub fn dispatch_overlap_add(
    frames: TensorView<'_>,
    hop: usize,
    out_len: usize,
) -> FireResult<(Shape, StorageBuffer)> {
    let dims = frames.shape.dims();
    if dims.len() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "overlap_add expects 3D [B, n_frames, n_fft], got {}",
            frames.shape
        )));
    }
    if hop == 0 {
        return Err(FireError::InvalidArgument(
            "overlap_add: hop_length must be > 0".into(),
        ));
    }
    if !matches!(
        frames.dtype,
        DType::F32 | DType::F64 | DType::Complex64 | DType::Complex128
    ) {
        return Err(FireError::DTypeMismatch(format!(
            "overlap_add requires F32, F64, Complex64, or Complex128, got {}",
            frames.dtype
        )));
    }
    let out_shape = Shape::try_new(&[dims[0], out_len])?;
    match frames.device() {
        Device::Cpu => {
            let out = run_overlap_add_cpu(cpu_pool(), frames, hop, out_len)?;
            record_cpu_op();
            Ok((out_shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if matches!(frames.dtype, DType::F32 | DType::Complex64) {
                let (out, cu, hit) = ctx.run_overlap_add_igpu(frames, hop, out_len)?;
                record_igpu_op(cu, hit);
                return Ok((out_shape, StorageBuffer::Igpu(out)));
            }
            let hf = host_copy_buffer(frames)?;
            let cpu_out = run_overlap_add_cpu(cpu_pool(), rebind_view(frames, &hf), hop, out_len)?;
            record_fallback_op();
            Ok((
                out_shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                out_shape.clone(),
                meta::empty_output(&out_shape, frames.dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            let out = run_discrete_gpu_host_fallback(dev, || {
                let hf = host_copy_buffer(frames)?;
                run_overlap_add_cpu(cpu_pool(), rebind_view(frames, &hf), hop, out_len)
            })?;
            Ok((out_shape, out))
        }
    }
}
