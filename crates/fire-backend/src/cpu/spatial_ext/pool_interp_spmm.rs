use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::dispatch_cuda_rocm::{
    run_discrete_gpu_host_fallback, run_discrete_gpu_host_fallback_opt_pair,
    run_discrete_gpu_host_fallback_shaped, run_discrete_gpu_host_fallback_shaped_pair,
    run_discrete_gpu_host_fallback_with, upload_to_discrete_gpu,
};
use crate::{
    cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};

use super::{
    checked_bytes, f64_slice_to_cpu_buf, i32_slice_to_cpu_buf, is_igpu_native_float,
    materialize_f64, materialize_i32, materialize_i64_indices,
    validate_adaptive_max_pool2d_backward, validate_adaptive_pool2d,
    validate_adaptive_pool2d_backward, validate_csr_spmm, validate_embedding_bag_args,
    validate_fold_col2im, validate_interpolate, validate_interpolate_backward,
    validate_unfold_im2col, EmbeddingBagMode, InterpolateMode,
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

// CPU Kernels: Unfold (im2col) & Fold (col2im)

fn cpu_unfold_im2col(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let (out_shape, h_out, w_out) =
        validate_unfold_im2col(&x, kernel_size, dilation, padding, stride)?;
    let total = out_shape.numel();
    if total == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let xd = materialize_f64(x)?;
    let dims = x.shape.dims();
    let (n, c, h, w) = if x.shape.rank() == 4 {
        (dims[0], dims[1], dims[2], dims[3])
    } else {
        (1, dims[0], dims[1], dims[2])
    };
    let [kh, kw] = kernel_size;
    let l = h_out * w_out;
    let col_ch = c * kh * kw;
    let hw = h * w;

    let mut out = vec![0.0f64; total];
    for batch in 0..n {
        let x_n = batch * c * hw;
        let o_n = batch * col_ch * l;
        for ch in 0..c {
            let x_c = x_n + ch * hw;
            for tkh in 0..kh {
                for tkw in 0..kw {
                    let row = o_n + ((ch * kh + tkh) * kw + tkw) * l;
                    for oh in 0..h_out {
                        let ih =
                            (oh * stride[0] + tkh * dilation[0]) as isize - padding[0] as isize;
                        if ih < 0 || ih >= h as isize {
                            continue;
                        }
                        let x_row = x_c + (ih as usize) * w;
                        let o_row = row + oh * w_out;
                        for ow in 0..w_out {
                            let iw =
                                (ow * stride[1] + tkw * dilation[1]) as isize - padding[1] as isize;
                            if iw >= 0 && iw < w as isize {
                                out[o_row + ow] = xd[x_row + iw as usize];
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

fn cpu_fold_col2im(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    output_size: [usize; 2],
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let (out_shape, h_out, w_out) =
        validate_fold_col2im(&x, output_size, kernel_size, dilation, padding, stride)?;
    let total = out_shape.numel();
    if total == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let xd = materialize_f64(x)?;
    let (n, c) = if out_shape.rank() == 4 {
        (out_shape.dims()[0], out_shape.dims()[1])
    } else {
        (1, out_shape.dims()[0])
    };
    let [h, w] = output_size;
    let [kh, kw] = kernel_size;
    let l = h_out * w_out;
    let col_ch = c * kh * kw;
    let hw = h * w;

    let mut out = vec![0.0f64; total];
    for batch in 0..n {
        let x_n = batch * col_ch * l;
        let o_n = batch * c * hw;
        for ch in 0..c {
            let o_c = o_n + ch * hw;
            for tkh in 0..kh {
                for tkw in 0..kw {
                    let row = x_n + ((ch * kh + tkh) * kw + tkw) * l;
                    for oh in 0..h_out {
                        let ih =
                            (oh * stride[0] + tkh * dilation[0]) as isize - padding[0] as isize;
                        if ih < 0 || ih >= h as isize {
                            continue;
                        }
                        let o_row = o_c + (ih as usize) * w;
                        let x_row = row + oh * w_out;
                        for ow in 0..w_out {
                            let iw =
                                (ow * stride[1] + tkw * dilation[1]) as isize - padding[1] as isize;
                            if iw >= 0 && iw < w as isize {
                                out[o_row + iw as usize] += xd[x_row + ow];
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

// CPU Kernels: EmbeddingBag

fn compute_bag_bounds(
    offsets_vec: Option<&[i64]>,
    num_bags: usize,
    num_indices: usize,
    fixed_bag_len: usize,
    is_2d: bool,
) -> FireResult<Vec<(usize, usize)>> {
    let mut bounds = Vec::with_capacity(num_bags);
    if is_2d {
        for bag in 0..num_bags {
            let s = bag * fixed_bag_len;
            bounds.push((s, s + fixed_bag_len));
        }
        return Ok(bounds);
    }
    let offs = offsets_vec.ok_or_else(|| {
        FireError::InvalidArgument("embedding_bag: missing offsets for 1D indices".into())
    })?;
    if num_bags == 0 {
        return Ok(bounds);
    }
    if offs[0] != 0 {
        return Err(FireError::InvalidArgument(format!(
            "embedding_bag: offsets[0] must be 0, got {}",
            offs[0]
        )));
    }
    let ni_i64 = num_indices as i64;
    for bag in 0..num_bags {
        let s = offs[bag];
        let e = if bag + 1 < num_bags {
            offs[bag + 1]
        } else {
            ni_i64
        };
        if s < 0 || e < s || e > ni_i64 {
            return Err(FireError::InvalidArgument(format!(
                "embedding_bag: invalid bag {bag} offset range [{s}, {e}) for indices.len()={num_indices}"
            )));
        }
        bounds.push((s as usize, e as usize));
    }
    Ok(bounds)
}

#[allow(clippy::too_many_arguments)]
fn cpu_embedding_bag(
    pool: &Arc<CpuSlabPool>,
    weight: TensorView<'_>,
    indices: TensorView<'_>,
    offsets: Option<TensorView<'_>>,
    mode: EmbeddingBagMode,
    per_sample_weights: Option<TensorView<'_>>,
    padding_idx: Option<i64>,
) -> FireResult<(Shape, PooledCpuBuffer, Option<PooledCpuBuffer>)> {
    let (out_shape, resolved_pad, num_bags, fixed_bag_len, is_2d) = validate_embedding_bag_args(
        &weight,
        &indices,
        offsets.as_ref(),
        mode,
        per_sample_weights.as_ref(),
        padding_idx,
    )?;
    let v = weight.shape.dims()[0];
    let d = weight.shape.dims()[1];
    let num_indices = indices.shape.numel();
    let total = out_shape.numel();
    let is_max = mode == EmbeddingBagMode::Max;

    // Validate offsets & indices even when `d == 0` for strict error-contract parity.
    let idxs = materialize_i64_indices(indices, "embedding_bag indices")?;
    let offs_vec = offsets
        .map(|ov| materialize_i64_indices(ov, "embedding_bag offsets"))
        .transpose()?;
    let bounds = compute_bag_bounds(
        offs_vec.as_deref(),
        num_bags,
        num_indices,
        fixed_bag_len,
        is_2d,
    )?;
    for &raw_idx in &idxs {
        if raw_idx < 0 || (raw_idx as usize) >= v {
            return Err(FireError::OutOfBounds(format!(
                "embedding_bag: index {raw_idx} out of bounds for vocab size {v}"
            )));
        }
    }

    if total == 0 {
        let max_buf = is_max.then(|| pool.alloc_zeroed(0)).transpose()?;
        return Ok((out_shape, pool.alloc_zeroed(0)?, max_buf));
    }

    let wd = materialize_f64(weight)?;
    let psw = per_sample_weights.map(materialize_f64).transpose()?;

    let mut out = vec![0.0f64; total];
    let mut max_idxs = if is_max {
        vec![-1i32; total]
    } else {
        Vec::new()
    };

    for (bag, &(s, e)) in bounds.iter().enumerate() {
        let out_row = bag * d;
        match mode {
            EmbeddingBagMode::Sum => {
                for pos in s..e {
                    let row_idx = idxs[pos] as usize;
                    if resolved_pad == Some(row_idx) {
                        continue;
                    }
                    let scale = psw.as_ref().map_or(1.0, |p| p[pos]);
                    let w_row = row_idx * d;
                    for col in 0..d {
                        out[out_row + col] += wd[w_row + col] * scale;
                    }
                }
            }
            EmbeddingBagMode::Mean => {
                let mut count = 0usize;
                for &raw in &idxs[s..e] {
                    let row_idx = raw as usize;
                    if resolved_pad == Some(row_idx) {
                        continue;
                    }
                    count += 1;
                    let w_row = row_idx * d;
                    for col in 0..d {
                        out[out_row + col] += wd[w_row + col];
                    }
                }
                if count > 0 {
                    let inv = 1.0 / (count as f64);
                    for col in 0..d {
                        out[out_row + col] *= inv;
                    }
                }
            }
            EmbeddingBagMode::Max => {
                for col in 0..d {
                    let mut best = f64::NEG_INFINITY;
                    let mut best_row = -1i32;
                    for &raw in &idxs[s..e] {
                        let row_idx = raw as usize;
                        if resolved_pad == Some(row_idx) {
                            continue;
                        }
                        let val = wd[row_idx * d + col];
                        if best_row < 0 || val > best {
                            best = val;
                            best_row = row_idx as i32;
                        }
                    }
                    out[out_row + col] = if best_row < 0 { 0.0 } else { best };
                    max_idxs[out_row + col] = best_row;
                }
            }
        }
    }

    let out_buf = f64_slice_to_cpu_buf(pool, weight.dtype, &out)?;
    let max_buf = if is_max {
        Some(i32_slice_to_cpu_buf(pool, &max_idxs)?)
    } else {
        None
    };
    Ok((out_shape, out_buf, max_buf))
}

#[allow(clippy::too_many_arguments)]
fn cpu_embedding_bag_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    weight: TensorView<'_>,
    indices: TensorView<'_>,
    offsets: Option<TensorView<'_>>,
    mode: EmbeddingBagMode,
    per_sample_weights: Option<TensorView<'_>>,
    max_indices: Option<TensorView<'_>>,
    padding_idx: Option<i64>,
    need_weight_grad: bool,
    need_psw_grad: bool,
) -> FireResult<(Option<PooledCpuBuffer>, Option<PooledCpuBuffer>)> {
    let (out_shape, resolved_pad, num_bags, fixed_bag_len, is_2d) = validate_embedding_bag_args(
        &weight,
        &indices,
        offsets.as_ref(),
        mode,
        per_sample_weights.as_ref(),
        padding_idx,
    )?;
    if grad_out.dtype != weight.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "embedding_bag_backward: grad_out dtype {} does not match weight dtype {}",
            grad_out.dtype, weight.dtype
        )));
    }
    if grad_out.shape != &out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "embedding_bag_backward: grad_out shape {} does not match expected {}",
            grad_out.shape, out_shape
        )));
    }
    if mode == EmbeddingBagMode::Max {
        let max_v = max_indices.ok_or_else(|| {
            FireError::InvalidArgument(
                "embedding_bag_backward: Max mode requires saved max_indices".into(),
            )
        })?;
        if max_v.dtype != DType::I32 {
            return Err(FireError::DTypeMismatch(format!(
                "embedding_bag_backward: max_indices must be I32, got {}",
                max_v.dtype
            )));
        }
        if max_v.shape != &out_shape {
            return Err(FireError::ShapeMismatch(format!(
                "embedding_bag_backward: max_indices shape {} does not match expected {}",
                max_v.shape, out_shape
            )));
        }
    }

    let v = weight.shape.dims()[0];
    let d = weight.shape.dims()[1];
    let w_numel = weight.shape.checked_numel()?;
    let num_indices = indices.shape.checked_numel()?;
    let elem_size = weight.dtype.byte_size();

    let idxs = materialize_i64_indices(indices, "embedding_bag_backward indices")?;
    let offs_vec = offsets
        .map(|ov| materialize_i64_indices(ov, "embedding_bag_backward offsets"))
        .transpose()?;
    let bounds = compute_bag_bounds(
        offs_vec.as_deref(),
        num_bags,
        num_indices,
        fixed_bag_len,
        is_2d,
    )?;
    for &(s, e) in &bounds {
        for &raw in &idxs[s..e] {
            if raw < 0 || (raw as usize) >= v {
                return Err(FireError::OutOfBounds(format!(
                    "embedding_bag_backward: index {raw} out of bounds for vocab size {v}"
                )));
            }
        }
    }

    if out_shape.numel() == 0 || num_indices == 0 {
        let gw_bytes = checked_bytes(w_numel, elem_size, "embedding_bag_backward gw")?;
        let gpsw_bytes = checked_bytes(num_indices, elem_size, "embedding_bag_backward gpsw")?;
        let gw = need_weight_grad
            .then(|| pool.alloc_zeroed(gw_bytes))
            .transpose()?;
        let gpsw = (need_psw_grad && per_sample_weights.is_some())
            .then(|| pool.alloc_zeroed(gpsw_bytes))
            .transpose()?;
        return Ok((gw, gpsw));
    }

    let go = materialize_f64(grad_out)?;
    let psw = per_sample_weights.map(materialize_f64).transpose()?;

    let gw_buf = if need_weight_grad {
        let mut gw = vec![0.0f64; w_numel];
        match mode {
            EmbeddingBagMode::Sum => {
                for (bag, &(s, e)) in bounds.iter().enumerate() {
                    let go_row = bag * d;
                    for pos in s..e {
                        let row_idx = idxs[pos] as usize;
                        if resolved_pad == Some(row_idx) {
                            continue;
                        }
                        let scale = psw.as_ref().map_or(1.0, |p| p[pos]);
                        let gw_row = row_idx * d;
                        for col in 0..d {
                            gw[gw_row + col] += go[go_row + col] * scale;
                        }
                    }
                }
            }
            EmbeddingBagMode::Mean => {
                for (bag, &(s, e)) in bounds.iter().enumerate() {
                    let mut count = 0usize;
                    for &raw in &idxs[s..e] {
                        let row_idx = raw as usize;
                        if resolved_pad != Some(row_idx) {
                            count += 1;
                        }
                    }
                    if count == 0 {
                        continue;
                    }
                    let inv = 1.0 / (count as f64);
                    let go_row = bag * d;
                    for &raw in &idxs[s..e] {
                        let row_idx = raw as usize;
                        if resolved_pad == Some(row_idx) {
                            continue;
                        }
                        let gw_row = row_idx * d;
                        for col in 0..d {
                            gw[gw_row + col] += go[go_row + col] * inv;
                        }
                    }
                }
            }
            EmbeddingBagMode::Max => {
                let max_v = max_indices.ok_or_else(|| {
                    FireError::InvalidArgument(
                        "embedding_bag_backward: Max mode requires saved max_indices".into(),
                    )
                })?;
                if max_v.shape != &out_shape {
                    return Err(FireError::ShapeMismatch(format!(
                        "embedding_bag_backward: max_indices shape {} does not match expected {}",
                        max_v.shape, out_shape
                    )));
                }
                let max_idxs = materialize_i32(max_v, "embedding_bag_backward max_indices")?;
                for bag in 0..num_bags {
                    let go_row = bag * d;
                    for col in 0..d {
                        let r = max_idxs[go_row + col];
                        if r >= 0 && (r as usize) < v {
                            if resolved_pad != Some(r as usize) {
                                gw[(r as usize) * d + col] += go[go_row + col];
                            }
                        } else if r != -1 {
                            return Err(FireError::OutOfBounds(format!(
                                "embedding_bag_backward: max_indices value {r} out of bounds for vocab size {v}"
                            )));
                        }
                    }
                }
            }
        }
        Some(f64_slice_to_cpu_buf(pool, weight.dtype, &gw)?)
    } else {
        None
    };

    let gpsw_buf = if need_psw_grad && per_sample_weights.is_some() {
        let wd = materialize_f64(weight)?;
        let mut gpsw = vec![0.0f64; num_indices];
        for (bag, &(s, e)) in bounds.iter().enumerate() {
            let go_row = bag * d;
            for pos in s..e {
                let row_idx = idxs[pos] as usize;
                if resolved_pad == Some(row_idx) {
                    continue;
                }
                let w_row = row_idx * d;
                let mut dot = 0.0f64;
                for col in 0..d {
                    dot += go[go_row + col] * wd[w_row + col];
                }
                gpsw[pos] = dot;
            }
        }
        Some(f64_slice_to_cpu_buf(pool, weight.dtype, &gpsw)?)
    } else {
        None
    };

    Ok((gw_buf, gpsw_buf))
}

// CPU Kernel: CSR SpMM

#[allow(clippy::too_many_arguments)]
pub(crate) fn cpu_csr_spmm(
    pool: &Arc<CpuSlabPool>,
    crow: TensorView<'_>,
    col: TensorView<'_>,
    values: TensorView<'_>,
    dense_b: TensorView<'_>,
    m: usize,
    k: usize,
    n: usize,
) -> FireResult<PooledCpuBuffer> {
    let out_shape = validate_csr_spmm(&crow, &col, &values, &dense_b, m, k, n)?;
    let total = out_shape.numel();
    let crow_v = materialize_i64_indices(crow, "csr_spmm crow_indices")?;
    let col_v = materialize_i64_indices(col, "csr_spmm col_indices")?;
    let nnz = values.shape.numel();
    let nnz_i64 = nnz as i64;

    for row in 0..m {
        let s = crow_v[row];
        let e = crow_v[row + 1];
        if s < 0 || e < s || e > nnz_i64 {
            return Err(FireError::InvalidArgument(format!(
                "csr_spmm: invalid crow_indices range [{s}, {e}) at row {row} for nnz={nnz}"
            )));
        }
        for &c in &col_v[(s as usize)..(e as usize)] {
            if c < 0 || (c as usize) >= k {
                return Err(FireError::OutOfBounds(format!(
                    "csr_spmm: column index {c} out of bounds for K={k}"
                )));
            }
        }
    }

    if total == 0 {
        return pool.alloc_zeroed(0);
    }

    let vals_v = materialize_f64(values)?;
    let b_v = materialize_f64(dense_b)?;
    let mut out = vec![0.0f64; total];
    for row in 0..m {
        let s = crow_v[row] as usize;
        let e = crow_v[row + 1] as usize;
        let out_row = row * n;
        for p in s..e {
            let c = col_v[p] as usize;
            let a_val = vals_v[p];
            let b_row = c * n;
            for j in 0..n {
                out[out_row + j] += a_val * b_v[b_row + j];
            }
        }
    }
    f64_slice_to_cpu_buf(pool, values.dtype, &out)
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

/// Dispatches `unfold_im2col` across CPU, OpenCL iGPU, and Meta.
pub fn run_unfold_im2col(
    x: TensorView<'_>,
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<(Shape, StorageBuffer)> {
    match x.device() {
        Device::Cpu => {
            let (shape, out) =
                cpu_unfold_im2col(cpu_pool(), x, kernel_size, dilation, padding, stride)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) =
                    ctx.run_unfold_im2col(x, kernel_size, dilation, padding, stride)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) = cpu_unfold_im2col(
                cpu_pool(),
                rebind_view(x, &hx),
                kernel_size,
                dilation,
                padding,
                stride,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let (out_shape, _, _) =
                validate_unfold_im2col(&x, kernel_size, dilation, padding, stride)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            crate::dispatch_gpu_spatial_bwd::run_unfold_im2col_gpu(
                x,
                kernel_size,
                dilation,
                padding,
                stride,
            )
        }
    }
}

/// Dispatches `fold_col2im` across CPU, OpenCL iGPU, and Meta.
pub fn run_fold_col2im(
    x: TensorView<'_>,
    output_size: [usize; 2],
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<(Shape, StorageBuffer)> {
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_fold_col2im(
                cpu_pool(),
                x,
                output_size,
                kernel_size,
                dilation,
                padding,
                stride,
            )?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) =
                    ctx.run_fold_col2im(x, output_size, kernel_size, dilation, padding, stride)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) = cpu_fold_col2im(
                cpu_pool(),
                rebind_view(x, &hx),
                output_size,
                kernel_size,
                dilation,
                padding,
                stride,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let (out_shape, _, _) =
                validate_fold_col2im(&x, output_size, kernel_size, dilation, padding, stride)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        Device::Cuda(_) | Device::Rocm(_) => crate::dispatch_gpu_spatial_bwd::run_fold_col2im_gpu(
            x,
            output_size,
            kernel_size,
            dilation,
            padding,
            stride,
        ),
    }
}

/// Dispatches `embedding_bag` forward across CPU, OpenCL iGPU, and Meta, returning
/// `(out_shape, output_buf, Option<max_indices_i32_buf>)`.
pub fn run_embedding_bag(
    weight: TensorView<'_>,
    indices: TensorView<'_>,
    offsets: Option<TensorView<'_>>,
    mode: EmbeddingBagMode,
    per_sample_weights: Option<TensorView<'_>>,
    padding_idx: Option<i64>,
) -> FireResult<(Shape, StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(weight.device(), indices.device(), "embedding_bag")?;
    if let Some(ov) = offsets {
        ensure_same_device(weight.device(), ov.device(), "embedding_bag")?;
    }
    if let Some(pv) = per_sample_weights {
        ensure_same_device(weight.device(), pv.device(), "embedding_bag")?;
    }
    match weight.device() {
        Device::Cpu => {
            let (shape, out, max_buf) = cpu_embedding_bag(
                cpu_pool(),
                weight,
                indices,
                offsets,
                mode,
                per_sample_weights,
                padding_idx,
            )?;
            record_cpu_op();
            Ok((
                shape,
                StorageBuffer::Cpu(out),
                max_buf.map(StorageBuffer::Cpu),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(weight.dtype) {
                let (shape, out, max_buf, cu, hit) = ctx.run_embedding_bag(
                    weight,
                    indices,
                    offsets,
                    mode,
                    per_sample_weights,
                    padding_idx,
                )?;
                record_igpu_op(cu, hit);
                return Ok((
                    shape,
                    StorageBuffer::Igpu(out),
                    max_buf.map(StorageBuffer::Igpu),
                ));
            }
            let hw = host_copy_buffer(weight)?;
            let hi = host_copy_buffer(indices)?;
            let ho = offsets.map(host_copy_buffer).transpose()?;
            let hp = per_sample_weights.map(host_copy_buffer).transpose()?;
            let ov = offsets.zip(ho.as_ref()).map(|(v, b)| rebind_view(v, b));
            let pv = per_sample_weights
                .zip(hp.as_ref())
                .map(|(v, b)| rebind_view(v, b));
            let (shape, out, max_buf) = cpu_embedding_bag(
                cpu_pool(),
                rebind_view(weight, &hw),
                rebind_view(indices, &hi),
                ov,
                mode,
                pv,
                padding_idx,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, out.as_slice())?,
                max_buf
                    .map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                    .transpose()?,
            ))
        }
        Device::Meta => {
            let (out_shape, _, _, _, _) = validate_embedding_bag_args(
                &weight,
                &indices,
                offsets.as_ref(),
                mode,
                per_sample_weights.as_ref(),
                padding_idx,
            )?;
            record_meta_op();
            Ok((
                out_shape.clone(),
                meta::empty_output(&out_shape, weight.dtype),
                (mode == EmbeddingBagMode::Max).then(|| meta::empty_output(&out_shape, DType::I32)),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback_with(
            dev,
            || {
                let hw = host_copy_buffer(weight)?;
                let hi = host_copy_buffer(indices)?;
                let ho = offsets.map(host_copy_buffer).transpose()?;
                let hp = per_sample_weights.map(host_copy_buffer).transpose()?;
                let ov = offsets.zip(ho.as_ref()).map(|(v, b)| rebind_view(v, b));
                let pv = per_sample_weights
                    .zip(hp.as_ref())
                    .map(|(v, b)| rebind_view(v, b));
                cpu_embedding_bag(
                    cpu_pool(),
                    rebind_view(weight, &hw),
                    rebind_view(indices, &hi),
                    ov,
                    mode,
                    pv,
                    padding_idx,
                )
            },
            |(shape, out, max_buf), d| {
                let go = upload_to_discrete_gpu(d, out.as_slice())?;
                let gm = max_buf
                    .as_ref()
                    .map(|b| upload_to_discrete_gpu(d, b.as_slice()))
                    .transpose()?;
                Ok((shape, go, gm))
            },
        ),
    }
}

/// Dispatches `embedding_bag` backward across CPU, OpenCL iGPU, and Meta, returning
/// `(Option<grad_weight>, Option<grad_per_sample_weights>)`.
#[allow(clippy::too_many_arguments)]
pub fn run_embedding_bag_backward(
    grad_out: TensorView<'_>,
    weight: TensorView<'_>,
    indices: TensorView<'_>,
    offsets: Option<TensorView<'_>>,
    mode: EmbeddingBagMode,
    per_sample_weights: Option<TensorView<'_>>,
    max_indices: Option<TensorView<'_>>,
    padding_idx: Option<i64>,
    need_weight_grad: bool,
    need_psw_grad: bool,
) -> FireResult<(Option<StorageBuffer>, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), weight.device(), "embedding_bag_backward")?;
    ensure_same_device(weight.device(), indices.device(), "embedding_bag_backward")?;
    if let Some(ov) = offsets {
        ensure_same_device(weight.device(), ov.device(), "embedding_bag_backward")?;
    }
    if let Some(pv) = per_sample_weights {
        ensure_same_device(weight.device(), pv.device(), "embedding_bag_backward")?;
    }
    if let Some(mv) = max_indices {
        ensure_same_device(weight.device(), mv.device(), "embedding_bag_backward")?;
    }
    match weight.device() {
        Device::Cpu => {
            let (gw, gpsw) = cpu_embedding_bag_backward(
                cpu_pool(),
                grad_out,
                weight,
                indices,
                offsets,
                mode,
                per_sample_weights,
                max_indices,
                padding_idx,
                need_weight_grad,
                need_psw_grad,
            )?;
            record_cpu_op();
            Ok((gw.map(StorageBuffer::Cpu), gpsw.map(StorageBuffer::Cpu)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(weight.dtype) {
                let (gw, gpsw, cu, hit) = ctx.run_embedding_bag_backward(
                    grad_out,
                    weight,
                    indices,
                    offsets,
                    mode,
                    per_sample_weights,
                    max_indices,
                    padding_idx,
                    need_weight_grad,
                    need_psw_grad,
                )?;
                record_igpu_op(cu, hit);
                return Ok((gw.map(StorageBuffer::Igpu), gpsw.map(StorageBuffer::Igpu)));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hw = host_copy_buffer(weight)?;
            let hi = host_copy_buffer(indices)?;
            let ho = offsets.map(host_copy_buffer).transpose()?;
            let hp = per_sample_weights.map(host_copy_buffer).transpose()?;
            let hm = max_indices.map(host_copy_buffer).transpose()?;
            let ov = offsets.zip(ho.as_ref()).map(|(v, b)| rebind_view(v, b));
            let pv = per_sample_weights
                .zip(hp.as_ref())
                .map(|(v, b)| rebind_view(v, b));
            let mv = max_indices.zip(hm.as_ref()).map(|(v, b)| rebind_view(v, b));
            let (gw, gpsw) = cpu_embedding_bag_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(weight, &hw),
                rebind_view(indices, &hi),
                ov,
                mode,
                pv,
                mv,
                padding_idx,
                need_weight_grad,
                need_psw_grad,
            )?;
            record_fallback_op();
            Ok((
                gw.map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                    .transpose()?,
                gpsw.map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                    .transpose()?,
            ))
        }
        Device::Meta => {
            let (out_shape, _, _, _, _) = validate_embedding_bag_args(
                &weight,
                &indices,
                offsets.as_ref(),
                mode,
                per_sample_weights.as_ref(),
                padding_idx,
            )?;
            if grad_out.dtype != weight.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "embedding_bag_backward: grad_out dtype {} does not match weight dtype {}",
                    grad_out.dtype, weight.dtype
                )));
            }
            if grad_out.shape != &out_shape {
                return Err(FireError::ShapeMismatch(format!(
                    "embedding_bag_backward: grad_out shape {} does not match expected {}",
                    grad_out.shape, out_shape
                )));
            }
            if mode == EmbeddingBagMode::Max {
                let mv = max_indices.ok_or_else(|| {
                    FireError::InvalidArgument(
                        "embedding_bag_backward: Max mode requires saved max_indices".into(),
                    )
                })?;
                if mv.dtype != DType::I32 {
                    return Err(FireError::DTypeMismatch(format!(
                        "embedding_bag_backward: max_indices must be I32, got {}",
                        mv.dtype
                    )));
                }
                if mv.shape != &out_shape {
                    return Err(FireError::ShapeMismatch(format!(
                        "embedding_bag_backward: max_indices shape {} does not match expected {}",
                        mv.shape, out_shape
                    )));
                }
            }
            record_meta_op();
            Ok((
                need_weight_grad.then(|| meta::empty_output(weight.shape, weight.dtype)),
                (need_psw_grad && per_sample_weights.is_some())
                    .then(|| meta::empty_output(indices.shape, weight.dtype)),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_opt_pair(dev, || {
                let hgo = host_copy_buffer(grad_out)?;
                let hw = host_copy_buffer(weight)?;
                let hi = host_copy_buffer(indices)?;
                let ho = offsets.map(host_copy_buffer).transpose()?;
                let hp = per_sample_weights.map(host_copy_buffer).transpose()?;
                let hm = max_indices.map(host_copy_buffer).transpose()?;
                let ov = offsets.zip(ho.as_ref()).map(|(v, b)| rebind_view(v, b));
                let pv = per_sample_weights
                    .zip(hp.as_ref())
                    .map(|(v, b)| rebind_view(v, b));
                let mv = max_indices.zip(hm.as_ref()).map(|(v, b)| rebind_view(v, b));
                cpu_embedding_bag_backward(
                    cpu_pool(),
                    rebind_view(grad_out, &hgo),
                    rebind_view(weight, &hw),
                    rebind_view(indices, &hi),
                    ov,
                    mode,
                    pv,
                    mv,
                    padding_idx,
                    need_weight_grad,
                    need_psw_grad,
                )
            })
        }
    }
}

/// Dispatches CSR SpMM `C[m, n] = A_csr[m, k] @ B[k, n]` across CPU, native OpenCL iGPU
/// (`F32`/`F16`/`BF16`, zero CPU fallback), and Meta.
#[allow(clippy::too_many_arguments)]
pub fn run_csr_spmm_dispatch(
    crow: TensorView<'_>,
    col: TensorView<'_>,
    values: TensorView<'_>,
    dense_b: TensorView<'_>,
    m: usize,
    k: usize,
    n: usize,
) -> FireResult<StorageBuffer> {
    let dev = values.device();
    ensure_same_device(dev, crow.device(), "csr_spmm")?;
    ensure_same_device(dev, col.device(), "csr_spmm")?;
    ensure_same_device(dev, dense_b.device(), "csr_spmm")?;
    match dev {
        Device::Cpu => {
            let out = cpu_csr_spmm(cpu_pool(), crow, col, values, dense_b, m, k, n)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(values.dtype) {
                let (out, cu, hit) = ctx.run_csr_spmm(crow, col, values, dense_b, m, k, n)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hcrow = host_copy_buffer(crow)?;
            let hcol = host_copy_buffer(col)?;
            let hval = host_copy_buffer(values)?;
            let hb = host_copy_buffer(dense_b)?;
            let cpu_out = cpu_csr_spmm(
                cpu_pool(),
                rebind_view(crow, &hcrow),
                rebind_view(col, &hcol),
                rebind_view(values, &hval),
                rebind_view(dense_b, &hb),
                m,
                k,
                n,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let out_shape = validate_csr_spmm(&crow, &col, &values, &dense_b, m, k, n)?;
            record_meta_op();
            Ok(meta::empty_output(&out_shape, values.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            if let Some(res) = crate::dispatch_gpu_reduce_spatial::try_run_csr_spmm_gpu(
                crow, col, values, dense_b, m, k, n,
            ) {
                return res;
            }
            run_discrete_gpu_host_fallback(dev, || {
                let hcrow = host_copy_buffer(crow)?;
                let hcol = host_copy_buffer(col)?;
                let hval = host_copy_buffer(values)?;
                let hb = host_copy_buffer(dense_b)?;
                cpu_csr_spmm(
                    cpu_pool(),
                    rebind_view(crow, &hcrow),
                    rebind_view(col, &hcol),
                    rebind_view(values, &hval),
                    rebind_view(dense_b, &hb),
                    m,
                    k,
                    n,
                )
            })
        }
    }
}
