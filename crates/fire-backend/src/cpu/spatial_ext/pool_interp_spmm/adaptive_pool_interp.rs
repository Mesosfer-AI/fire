//! CPU kernels and multi-device dispatchers for adaptive 2D pooling and interpolation.

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::dispatch_cuda_rocm::{
    run_discrete_gpu_host_fallback, run_discrete_gpu_host_fallback_shaped,
    run_discrete_gpu_host_fallback_shaped_pair,
};
use crate::{
    cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};

use super::super::{
    checked_bytes, f64_slice_to_cpu_buf, i32_slice_to_cpu_buf, is_igpu_native_float,
    materialize_f64, materialize_i32, validate_adaptive_max_pool2d_backward,
    validate_adaptive_pool2d, validate_adaptive_pool2d_backward, validate_interpolate,
    validate_interpolate_backward, InterpolateMode,
};

// CPU Kernels: Adaptive Avg/Max Pool 2D

#[inline]
fn adaptive_start(idx: usize, in_sz: usize, out_sz: usize) -> usize {
    ((idx as u128 * in_sz as u128) / out_sz as u128) as usize
}

#[inline]
fn adaptive_end(idx: usize, in_sz: usize, out_sz: usize) -> usize {
    ((idx as u128 + 1) * in_sz as u128).div_ceil(out_sz as u128) as usize
}

fn cpu_adaptive_avg_pool2d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    output_size: [usize; 2],
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_adaptive_pool2d(&x, output_size, "adaptive_avg_pool2d")?;
    let total = out_shape.numel();
    if total == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let xd = materialize_f64(x)?;
    let dims = x.shape.dims();
    let (planes, h, w) = if x.shape.rank() == 3 {
        (dims[0], dims[1], dims[2])
    } else {
        (dims[0] * dims[1], dims[2], dims[3])
    };
    let [h_out, w_out] = output_size;
    let hw_in = h * w;
    let hw_out = h_out * w_out;

    let mut out = vec![0.0f64; total];
    for p in 0..planes {
        let x_p = p * hw_in;
        let o_p = p * hw_out;
        for oh in 0..h_out {
            let ih0 = adaptive_start(oh, h, h_out);
            let ih1 = adaptive_end(oh, h, h_out);
            for ow in 0..w_out {
                let iw0 = adaptive_start(ow, w, w_out);
                let iw1 = adaptive_end(ow, w, w_out);
                let mut sum = 0.0f64;
                for ih in ih0..ih1 {
                    let row = x_p + ih * w;
                    for iw in iw0..iw1 {
                        sum += xd[row + iw];
                    }
                }
                let denom = ((ih1 - ih0) * (iw1 - iw0)) as f64;
                out[o_p + oh * w_out + ow] = sum / denom;
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

fn cpu_adaptive_avg_pool2d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    validate_adaptive_pool2d_backward(&grad_out, in_shape, "adaptive_avg_pool2d_backward")?;
    let in_numel = in_shape.checked_numel()?;
    if in_numel == 0 || grad_out.shape.numel() == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "adaptive_avg_pool2d_backward",
        )?);
    }
    let go = materialize_f64(grad_out)?;
    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let (planes, h, w, h_out, w_out) = if in_shape.rank() == 3 {
        (in_d[0], in_d[1], in_d[2], go_d[1], go_d[2])
    } else {
        (in_d[0] * in_d[1], in_d[2], in_d[3], go_d[2], go_d[3])
    };
    let hw_in = h * w;
    let hw_out = h_out * w_out;
    let mut gi = vec![0.0f64; in_numel];
    for p in 0..planes {
        let g_p = p * hw_in;
        let o_p = p * hw_out;
        for oh in 0..h_out {
            let ih0 = adaptive_start(oh, h, h_out);
            let ih1 = adaptive_end(oh, h, h_out);
            for ow in 0..w_out {
                let iw0 = adaptive_start(ow, w, w_out);
                let iw1 = adaptive_end(ow, w, w_out);
                let denom = ((ih1 - ih0) * (iw1 - iw0)) as f64;
                let delta = go[o_p + oh * w_out + ow] / denom;
                for ih in ih0..ih1 {
                    let row = g_p + ih * w;
                    for iw in iw0..iw1 {
                        gi[row + iw] += delta;
                    }
                }
            }
        }
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &gi)
}

fn cpu_adaptive_max_pool2d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    output_size: [usize; 2],
) -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)> {
    let out_shape = validate_adaptive_pool2d(&x, output_size, "adaptive_max_pool2d")?;
    let total = out_shape.numel();
    if total == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, h, w) = if x.shape.rank() == 3 {
        (dims[0], dims[1], dims[2])
    } else {
        (dims[0] * dims[1], dims[2], dims[3])
    };
    let hw_in = h
        .checked_mul(w)
        .ok_or_else(|| FireError::InvalidArgument("adaptive_max_pool2d: H*W overflow".into()))?;
    if hw_in > i32::MAX as usize {
        return Err(FireError::InvalidArgument(format!(
            "adaptive_max_pool2d spatial area {hw_in} exceeds i32::MAX"
        )));
    }
    let xd = materialize_f64(x)?;
    let [h_out, w_out] = output_size;
    let hw_out = h_out * w_out;

    let mut vals = vec![0.0f64; total];
    let mut idxs = vec![0i32; total];
    for p in 0..planes {
        let x_p = p * hw_in;
        let o_p = p * hw_out;
        for oh in 0..h_out {
            let ih0 = adaptive_start(oh, h, h_out);
            let ih1 = adaptive_end(oh, h, h_out);
            for ow in 0..w_out {
                let iw0 = adaptive_start(ow, w, w_out);
                let iw1 = adaptive_end(ow, w, w_out);
                let mut best_val = f64::NEG_INFINITY;
                let mut best_idx = -1i32;
                let mut stop_nan = false;
                for ih in ih0..ih1 {
                    if stop_nan {
                        break;
                    }
                    let row = x_p + ih * w;
                    for iw in iw0..iw1 {
                        let v = xd[row + iw];
                        let flat_hw = (ih * w + iw) as i32;
                        if best_idx < 0 || v.is_nan() {
                            best_val = v;
                            best_idx = flat_hw;
                            if v.is_nan() {
                                stop_nan = true;
                                break;
                            }
                        } else if v > best_val {
                            best_val = v;
                            best_idx = flat_hw;
                        }
                    }
                }
                let pos = o_p + oh * w_out + ow;
                vals[pos] = best_val;
                idxs[pos] = best_idx.max(0);
            }
        }
    }
    Ok((
        out_shape,
        f64_slice_to_cpu_buf(pool, x.dtype, &vals)?,
        i32_slice_to_cpu_buf(pool, &idxs)?,
    ))
}

fn cpu_adaptive_max_pool2d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    validate_adaptive_max_pool2d_backward(&grad_out, &indices, in_shape)?;
    let in_numel = in_shape.checked_numel()?;
    let total_out = grad_out.shape.numel();
    if in_numel == 0 || total_out == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "adaptive_max_pool2d_backward",
        )?);
    }
    let go = materialize_f64(grad_out)?;
    let idxs = materialize_i32(indices, "adaptive_max_pool2d_backward")?;

    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let (h_in, w_in, h_out, w_out) = if in_shape.rank() == 3 {
        (in_d[1], in_d[2], go_d[1], go_d[2])
    } else {
        (in_d[2], in_d[3], go_d[2], go_d[3])
    };
    let in_plane = h_in * w_in;
    let out_plane = h_out * w_out;

    let mut gi = vec![0.0f64; in_numel];
    for pos in 0..total_out {
        let plane = pos / out_plane;
        let idx = idxs[pos];
        if idx < 0 || (idx as usize) >= in_plane {
            return Err(FireError::OutOfBounds(format!(
                "adaptive_max_pool2d_backward: index {idx} out of bounds for spatial plane {in_plane}"
            )));
        }
        gi[plane * in_plane + idx as usize] += go[pos];
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &gi)
}

// CPU Kernels: Interpolation (Nearest, Linear, Bilinear, Bicubic, Trilinear)

#[inline]
fn nearest_src_index(dst: usize, in_sz: usize, out_sz: usize) -> usize {
    if out_sz == in_sz {
        return dst;
    }
    if out_sz == 2 * in_sz {
        return dst >> 1;
    }
    let scale = (in_sz as f64) / (out_sz as f64);
    let idx = ((dst as f64) * scale).floor() as isize;
    idx.clamp(0, (in_sz - 1) as isize) as usize
}

/// Computes linear sampling `(i0, i1, w0, w1)` matching PyTorch `UpSample.h`.
#[inline]
fn linear_sample_weights(
    dst: usize,
    in_sz: usize,
    out_sz: usize,
    align_corners: bool,
) -> (usize, usize, f64, f64) {
    if out_sz == in_sz {
        return (dst, dst, 1.0, 0.0);
    }
    let real = if align_corners {
        if out_sz > 1 {
            (dst as f64) * ((in_sz - 1) as f64) / ((out_sz - 1) as f64)
        } else {
            0.0
        }
    } else {
        let scale = (in_sz as f64) / (out_sz as f64);
        let r = ((dst as f64) + 0.5) * scale - 0.5;
        if r < 0.0 {
            0.0
        } else {
            r
        }
    };
    let i0 = (real.floor() as isize).clamp(0, (in_sz - 1) as isize) as usize;
    let i1 = (i0 + 1).min(in_sz - 1);
    let w1 = (real - i0 as f64).clamp(0.0, 1.0);
    let w0 = 1.0 - w1;
    (i0, i1, w0, w1)
}

/// Keys cubic convolution kernel (`a = -0.75`) matching PyTorch `UpSampleBicubic2d.cpp`.
#[inline]
fn cubic_weights(t: f64) -> [f64; 4] {
    const A: f64 = -0.75;
    let x0 = t + 1.0;
    let w0 = ((A * x0 - 5.0 * A) * x0 + 8.0 * A) * x0 - 4.0 * A;
    let w1 = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
    let s = 1.0 - t;
    let w2 = ((A + 2.0) * s - (A + 3.0)) * s * s + 1.0;
    let x3 = 2.0 - t;
    let w3 = ((A * x3 - 5.0 * A) * x3 + 8.0 * A) * x3 - 4.0 * A;
    [w0, w1, w2, w3]
}

/// Computes bicubic 4-tap clamped indices and Keys weights matching PyTorch `UpSampleBicubic2d.cpp`.
#[inline]
fn bicubic_taps(
    dst: usize,
    in_sz: usize,
    out_sz: usize,
    align_corners: bool,
) -> ([usize; 4], [f64; 4]) {
    let real = if align_corners {
        if out_sz > 1 {
            (dst as f64) * ((in_sz - 1) as f64) / ((out_sz - 1) as f64)
        } else {
            0.0
        }
    } else {
        let scale = (in_sz as f64) / (out_sz as f64);
        ((dst as f64) + 0.5) * scale - 0.5
    };
    let in_max = (in_sz - 1) as isize;
    let base = (real.floor() as isize).min(in_max);
    let t = (real - base as f64).clamp(0.0, 1.0);
    let w = cubic_weights(t);
    let idxs = [
        (base - 1).clamp(0, in_max) as usize,
        base.clamp(0, in_max) as usize,
        (base + 1).clamp(0, in_max) as usize,
        (base + 2).clamp(0, in_max) as usize,
    ];
    (idxs, w)
}

fn cpu_interpolate(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    out_spatial: &[usize],
    mode: InterpolateMode,
    align_corners: bool,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_interpolate(&x, out_spatial, mode)?;
    let total = out_shape.numel();
    if total == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let xd = materialize_f64(x)?;
    let dims = x.shape.dims();
    let planes = dims[0] * dims[1];
    let mut out = vec![0.0f64; total];

    match mode {
        InterpolateMode::Nearest => {
            let (d_in, h_in, w_in, d_out, h_out, w_out) = match x.shape.rank() {
                3 => (1, 1, dims[2], 1, 1, out_spatial[0]),
                4 => (1, dims[2], dims[3], 1, out_spatial[0], out_spatial[1]),
                5 => (
                    dims[2],
                    dims[3],
                    dims[4],
                    out_spatial[0],
                    out_spatial[1],
                    out_spatial[2],
                ),
                _ => unreachable!(),
            };
            let id_map: Vec<usize> = (0..d_out)
                .map(|od| nearest_src_index(od, d_in, d_out))
                .collect();
            let ih_map: Vec<usize> = (0..h_out)
                .map(|oh| nearest_src_index(oh, h_in, h_out))
                .collect();
            let iw_map: Vec<usize> = (0..w_out)
                .map(|ow| nearest_src_index(ow, w_in, w_out))
                .collect();
            let in_vol = d_in * h_in * w_in;
            let out_vol = d_out * h_out * w_out;
            for p in 0..planes {
                let xp = p * in_vol;
                let op = p * out_vol;
                for (od, &id) in id_map.iter().enumerate() {
                    let xd_off = xp + id * h_in * w_in;
                    let od_off = op + od * h_out * w_out;
                    for (oh, &ih) in ih_map.iter().enumerate() {
                        let xh_off = xd_off + ih * w_in;
                        let oh_off = od_off + oh * w_out;
                        for (ow, &iw) in iw_map.iter().enumerate() {
                            out[oh_off + ow] = xd[xh_off + iw];
                        }
                    }
                }
            }
        }
        InterpolateMode::Linear => {
            let (l_in, l_out) = (dims[2], out_spatial[0]);
            let taps: Vec<_> = (0..l_out)
                .map(|ol| linear_sample_weights(ol, l_in, l_out, align_corners))
                .collect();
            for p in 0..planes {
                let xp = p * l_in;
                let op = p * l_out;
                for (ol, &(i0, i1, w0, w1)) in taps.iter().enumerate() {
                    out[op + ol] = xd[xp + i0] * w0 + xd[xp + i1] * w1;
                }
            }
        }
        InterpolateMode::Bilinear => {
            let (h_in, w_in) = (dims[2], dims[3]);
            let (h_out, w_out) = (out_spatial[0], out_spatial[1]);
            let htaps: Vec<_> = (0..h_out)
                .map(|oh| linear_sample_weights(oh, h_in, h_out, align_corners))
                .collect();
            let wtaps: Vec<_> = (0..w_out)
                .map(|ow| linear_sample_weights(ow, w_in, w_out, align_corners))
                .collect();
            let hw_in = h_in * w_in;
            let hw_out = h_out * w_out;
            for p in 0..planes {
                let xp = p * hw_in;
                let op = p * hw_out;
                for (oh, &(y0, y1, wy0, wy1)) in htaps.iter().enumerate() {
                    let r0 = xp + y0 * w_in;
                    let r1 = xp + y1 * w_in;
                    let orow = op + oh * w_out;
                    for (ow, &(x0, x1, wx0, wx1)) in wtaps.iter().enumerate() {
                        let v00 = xd[r0 + x0];
                        let v01 = xd[r0 + x1];
                        let v10 = xd[r1 + x0];
                        let v11 = xd[r1 + x1];
                        out[orow + ow] =
                            wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
                    }
                }
            }
        }
        InterpolateMode::Bicubic => {
            let (h_in, w_in) = (dims[2], dims[3]);
            let (h_out, w_out) = (out_spatial[0], out_spatial[1]);
            if h_in == h_out && w_in == w_out {
                out.copy_from_slice(&xd);
            } else {
                let htaps: Vec<_> = (0..h_out)
                    .map(|oh| bicubic_taps(oh, h_in, h_out, align_corners))
                    .collect();
                let wtaps: Vec<_> = (0..w_out)
                    .map(|ow| bicubic_taps(ow, w_in, w_out, align_corners))
                    .collect();
                let hw_in = h_in * w_in;
                let hw_out = h_out * w_out;
                for p in 0..planes {
                    let xp = p * hw_in;
                    let op = p * hw_out;
                    for (oh, &(ys, wy)) in htaps.iter().enumerate() {
                        let orow = op + oh * w_out;
                        for (ow, &(xs, wx)) in wtaps.iter().enumerate() {
                            let mut acc = 0.0f64;
                            for j in 0..4 {
                                let row = xp + ys[j] * w_in;
                                let row_sum = wx[0] * xd[row + xs[0]]
                                    + wx[1] * xd[row + xs[1]]
                                    + wx[2] * xd[row + xs[2]]
                                    + wx[3] * xd[row + xs[3]];
                                acc += wy[j] * row_sum;
                            }
                            out[orow + ow] = acc;
                        }
                    }
                }
            }
        }
        InterpolateMode::Trilinear => {
            let (d_in, h_in, w_in) = (dims[2], dims[3], dims[4]);
            let (d_out, h_out, w_out) = (out_spatial[0], out_spatial[1], out_spatial[2]);
            let dtaps: Vec<_> = (0..d_out)
                .map(|od| linear_sample_weights(od, d_in, d_out, align_corners))
                .collect();
            let htaps: Vec<_> = (0..h_out)
                .map(|oh| linear_sample_weights(oh, h_in, h_out, align_corners))
                .collect();
            let wtaps: Vec<_> = (0..w_out)
                .map(|ow| linear_sample_weights(ow, w_in, w_out, align_corners))
                .collect();
            let hw_in = h_in * w_in;
            let dhw_in = d_in * hw_in;
            let hw_out = h_out * w_out;
            let dhw_out = d_out * hw_out;
            for p in 0..planes {
                let xp = p * dhw_in;
                let op = p * dhw_out;
                for (od, &(z0, z1, wz0, wz1)) in dtaps.iter().enumerate() {
                    let s0 = xp + z0 * hw_in;
                    let s1 = xp + z1 * hw_in;
                    let od_off = op + od * hw_out;
                    for (oh, &(y0, y1, wy0, wy1)) in htaps.iter().enumerate() {
                        let r00 = s0 + y0 * w_in;
                        let r01 = s0 + y1 * w_in;
                        let r10 = s1 + y0 * w_in;
                        let r11 = s1 + y1 * w_in;
                        let oh_off = od_off + oh * w_out;
                        for (ow, &(x0, x1, wx0, wx1)) in wtaps.iter().enumerate() {
                            let c00 = wx0 * xd[r00 + x0] + wx1 * xd[r00 + x1];
                            let c01 = wx0 * xd[r01 + x0] + wx1 * xd[r01 + x1];
                            let c10 = wx0 * xd[r10 + x0] + wx1 * xd[r10 + x1];
                            let c11 = wx0 * xd[r11 + x0] + wx1 * xd[r11 + x1];
                            out[oh_off + ow] =
                                wz0 * (wy0 * c00 + wy1 * c01) + wz1 * (wy0 * c10 + wy1 * c11);
                        }
                    }
                }
            }
        }
    }

    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

fn cpu_interpolate_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    mode: InterpolateMode,
    align_corners: bool,
) -> FireResult<PooledCpuBuffer> {
    validate_interpolate_backward(&grad_out, in_shape, mode)?;
    let in_numel = in_shape.checked_numel()?;
    let total_out = grad_out.shape.numel();
    if in_numel == 0 || total_out == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "interpolate_backward",
        )?);
    }
    let go = materialize_f64(grad_out)?;
    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let planes = in_d[0] * in_d[1];
    let mut gi = vec![0.0f64; in_numel];

    match mode {
        InterpolateMode::Nearest => {
            let (d_in, h_in, w_in, d_out, h_out, w_out) = match in_shape.rank() {
                3 => (1, 1, in_d[2], 1, 1, go_d[2]),
                4 => (1, in_d[2], in_d[3], 1, go_d[2], go_d[3]),
                5 => (in_d[2], in_d[3], in_d[4], go_d[2], go_d[3], go_d[4]),
                _ => unreachable!(),
            };
            let id_map: Vec<usize> = (0..d_out)
                .map(|od| nearest_src_index(od, d_in, d_out))
                .collect();
            let ih_map: Vec<usize> = (0..h_out)
                .map(|oh| nearest_src_index(oh, h_in, h_out))
                .collect();
            let iw_map: Vec<usize> = (0..w_out)
                .map(|ow| nearest_src_index(ow, w_in, w_out))
                .collect();
            let in_vol = d_in * h_in * w_in;
            let out_vol = d_out * h_out * w_out;
            for p in 0..planes {
                let gp = p * in_vol;
                let op = p * out_vol;
                for (od, &id) in id_map.iter().enumerate() {
                    let gd_off = gp + id * h_in * w_in;
                    let od_off = op + od * h_out * w_out;
                    for (oh, &ih) in ih_map.iter().enumerate() {
                        let gh_off = gd_off + ih * w_in;
                        let oh_off = od_off + oh * w_out;
                        for (ow, &iw) in iw_map.iter().enumerate() {
                            gi[gh_off + iw] += go[oh_off + ow];
                        }
                    }
                }
            }
        }
        InterpolateMode::Linear => {
            let (l_in, l_out) = (in_d[2], go_d[2]);
            let taps: Vec<_> = (0..l_out)
                .map(|ol| linear_sample_weights(ol, l_in, l_out, align_corners))
                .collect();
            for p in 0..planes {
                let gp = p * l_in;
                let op = p * l_out;
                for (ol, &(i0, i1, w0, w1)) in taps.iter().enumerate() {
                    let g = go[op + ol];
                    gi[gp + i0] += g * w0;
                    gi[gp + i1] += g * w1;
                }
            }
        }
        InterpolateMode::Bilinear => {
            let (h_in, w_in) = (in_d[2], in_d[3]);
            let (h_out, w_out) = (go_d[2], go_d[3]);
            let htaps: Vec<_> = (0..h_out)
                .map(|oh| linear_sample_weights(oh, h_in, h_out, align_corners))
                .collect();
            let wtaps: Vec<_> = (0..w_out)
                .map(|ow| linear_sample_weights(ow, w_in, w_out, align_corners))
                .collect();
            let hw_in = h_in * w_in;
            let hw_out = h_out * w_out;
            for p in 0..planes {
                let gp = p * hw_in;
                let op = p * hw_out;
                for (oh, &(y0, y1, wy0, wy1)) in htaps.iter().enumerate() {
                    let r0 = gp + y0 * w_in;
                    let r1 = gp + y1 * w_in;
                    let orow = op + oh * w_out;
                    for (ow, &(x0, x1, wx0, wx1)) in wtaps.iter().enumerate() {
                        let g = go[orow + ow];
                        gi[r0 + x0] += g * wy0 * wx0;
                        gi[r0 + x1] += g * wy0 * wx1;
                        gi[r1 + x0] += g * wy1 * wx0;
                        gi[r1 + x1] += g * wy1 * wx1;
                    }
                }
            }
        }
        InterpolateMode::Bicubic => {
            let (h_in, w_in) = (in_d[2], in_d[3]);
            let (h_out, w_out) = (go_d[2], go_d[3]);
            if h_in == h_out && w_in == w_out {
                gi.copy_from_slice(&go);
            } else {
                let htaps: Vec<_> = (0..h_out)
                    .map(|oh| bicubic_taps(oh, h_in, h_out, align_corners))
                    .collect();
                let wtaps: Vec<_> = (0..w_out)
                    .map(|ow| bicubic_taps(ow, w_in, w_out, align_corners))
                    .collect();
                let hw_in = h_in * w_in;
                let hw_out = h_out * w_out;
                for p in 0..planes {
                    let gp = p * hw_in;
                    let op = p * hw_out;
                    for (oh, &(ys, wy)) in htaps.iter().enumerate() {
                        let orow = op + oh * w_out;
                        for (ow, &(xs, wx)) in wtaps.iter().enumerate() {
                            let g = go[orow + ow];
                            for j in 0..4 {
                                let gy = g * wy[j];
                                let row = gp + ys[j] * w_in;
                                for i in 0..4 {
                                    gi[row + xs[i]] += gy * wx[i];
                                }
                            }
                        }
                    }
                }
            }
        }
        InterpolateMode::Trilinear => {
            let (d_in, h_in, w_in) = (in_d[2], in_d[3], in_d[4]);
            let (d_out, h_out, w_out) = (go_d[2], go_d[3], go_d[4]);
            let dtaps: Vec<_> = (0..d_out)
                .map(|od| linear_sample_weights(od, d_in, d_out, align_corners))
                .collect();
            let htaps: Vec<_> = (0..h_out)
                .map(|oh| linear_sample_weights(oh, h_in, h_out, align_corners))
                .collect();
            let wtaps: Vec<_> = (0..w_out)
                .map(|ow| linear_sample_weights(ow, w_in, w_out, align_corners))
                .collect();
            let hw_in = h_in * w_in;
            let dhw_in = d_in * hw_in;
            let hw_out = h_out * w_out;
            let dhw_out = d_out * hw_out;
            for p in 0..planes {
                let gp = p * dhw_in;
                let op = p * dhw_out;
                for (od, &(z0, z1, wz0, wz1)) in dtaps.iter().enumerate() {
                    let s0 = gp + z0 * hw_in;
                    let s1 = gp + z1 * hw_in;
                    let od_off = op + od * hw_out;
                    for (oh, &(y0, y1, wy0, wy1)) in htaps.iter().enumerate() {
                        let r00 = s0 + y0 * w_in;
                        let r01 = s0 + y1 * w_in;
                        let r10 = s1 + y0 * w_in;
                        let r11 = s1 + y1 * w_in;
                        let oh_off = od_off + oh * w_out;
                        for (ow, &(x0, x1, wx0, wx1)) in wtaps.iter().enumerate() {
                            let g = go[oh_off + ow];
                            gi[r00 + x0] += g * wz0 * wy0 * wx0;
                            gi[r00 + x1] += g * wz0 * wy0 * wx1;
                            gi[r01 + x0] += g * wz0 * wy1 * wx0;
                            gi[r01 + x1] += g * wz0 * wy1 * wx1;
                            gi[r10 + x0] += g * wz1 * wy0 * wx0;
                            gi[r10 + x1] += g * wz1 * wy0 * wx1;
                            gi[r11 + x0] += g * wz1 * wy1 * wx0;
                            gi[r11 + x1] += g * wz1 * wy1 * wx1;
                        }
                    }
                }
            }
        }
    }

    f64_slice_to_cpu_buf(pool, grad_out.dtype, &gi)
}

/// Dispatches `adaptive_avg_pool2d` forward across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_avg_pool2d(
    x: TensorView<'_>,
    output_size: [usize; 2],
) -> FireResult<(Shape, StorageBuffer)> {
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_adaptive_avg_pool2d(cpu_pool(), x, output_size)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_adaptive_avg_pool2d(x, output_size)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu_adaptive_avg_pool2d(cpu_pool(), rebind_view(x, &hx), output_size)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_adaptive_pool2d(&x, output_size, "adaptive_avg_pool2d")?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_adaptive_avg_pool2d(cpu_pool(), rebind_view(x, &hx), output_size)
            })
        }
    }
}

/// Dispatches `adaptive_avg_pool2d` backward across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_avg_pool2d_backward(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    match grad_out.device() {
        Device::Cpu => {
            let gi = cpu_adaptive_avg_pool2d_backward(cpu_pool(), grad_out, in_shape)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(gi))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (gi, cu, hit) = ctx.run_adaptive_avg_pool2d_backward(grad_out, in_shape)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(gi));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let cpu_out = cpu_adaptive_avg_pool2d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            validate_adaptive_pool2d_backward(&grad_out, in_shape, "adaptive_avg_pool2d_backward")?;
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            crate::dispatch_gpu_spatial_bwd::run_adaptive_avg_pool2d_backward_gpu(
                grad_out, in_shape,
            )
        }
    }
}

/// Dispatches `adaptive_max_pool2d` forward across CPU, OpenCL iGPU, and Meta, returning
/// `(out_shape, values_buf, i32_indices_buf)`.
pub fn run_adaptive_max_pool2d(
    x: TensorView<'_>,
    output_size: [usize; 2],
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu_adaptive_max_pool2d(cpu_pool(), x, output_size)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, vals, idxs, cu, hit) = ctx.run_adaptive_max_pool2d(x, output_size)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu_adaptive_max_pool2d(cpu_pool(), rebind_view(x, &hx), output_size)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_adaptive_pool2d(&x, output_size, "adaptive_max_pool2d")?;
            record_meta_op();
            Ok((
                out_shape.clone(),
                meta::empty_output(&out_shape, x.dtype),
                meta::empty_output(&out_shape, DType::I32),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped_pair(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_adaptive_max_pool2d(cpu_pool(), rebind_view(x, &hx), output_size)
            })
        }
    }
}

/// Dispatches `adaptive_max_pool2d` backward across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_max_pool2d_backward(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    ensure_same_device(
        grad_out.device(),
        indices.device(),
        "adaptive_max_pool2d_backward",
    )?;
    match grad_out.device() {
        Device::Cpu => {
            let gi = cpu_adaptive_max_pool2d_backward(cpu_pool(), grad_out, indices, in_shape)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(gi))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (gi, cu, hit) =
                    ctx.run_adaptive_max_pool2d_backward(grad_out, indices, in_shape)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(gi));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            let cpu_out = cpu_adaptive_max_pool2d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(indices, &hi),
                in_shape,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            validate_adaptive_max_pool2d_backward(&grad_out, &indices, in_shape)?;
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            crate::dispatch_gpu_spatial_bwd::run_adaptive_max_pool2d_backward_gpu(
                grad_out, indices, in_shape,
            )
        }
    }
}

/// Dispatches `interpolate` forward across CPU, OpenCL iGPU (all 5 modes native), and Meta.
pub fn run_interpolate(
    x: TensorView<'_>,
    out_spatial: &[usize],
    mode: InterpolateMode,
    align_corners: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_interpolate(cpu_pool(), x, out_spatial, mode, align_corners)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) =
                    ctx.run_interpolate(x, out_spatial, mode, align_corners)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) = cpu_interpolate(
                cpu_pool(),
                rebind_view(x, &hx),
                out_spatial,
                mode,
                align_corners,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_interpolate(&x, out_spatial, mode)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_interpolate(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    out_spatial,
                    mode,
                    align_corners,
                )
            })
        }
    }
}

/// Dispatches `interpolate` backward across CPU, OpenCL iGPU (all 5 modes native), and Meta.
pub fn run_interpolate_backward(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    mode: InterpolateMode,
    align_corners: bool,
) -> FireResult<StorageBuffer> {
    match grad_out.device() {
        Device::Cpu => {
            let gi = cpu_interpolate_backward(cpu_pool(), grad_out, in_shape, mode, align_corners)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(gi))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (gi, cu, hit) =
                    ctx.run_interpolate_backward(grad_out, in_shape, mode, align_corners)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(gi));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let cpu_out = cpu_interpolate_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
                mode,
                align_corners,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            validate_interpolate_backward(&grad_out, in_shape, mode)?;
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            cpu_interpolate_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
                mode,
                align_corners,
            )
        }),
    }
}
