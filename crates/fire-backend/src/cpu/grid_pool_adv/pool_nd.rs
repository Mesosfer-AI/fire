use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{FireError, FireResult, Shape};

use crate::cpu::spatial_ext::checked_bytes;
use crate::dispatch_adv_vision::{MaxUnpool2dParams, Pool1dParams, Pool3dParams};
use crate::TensorView;

use super::{
    adaptive_end, adaptive_start, checked_mul_all, f64_slice_to_cpu_buf, i32_slice_to_cpu_buf,
    materialize_f64, materialize_i64_indices, validate_adaptive_pool1d,
    validate_adaptive_pool1d_backward, validate_adaptive_pool3d, validate_adaptive_pool3d_backward,
    validate_avg_pool1d_backward, validate_avg_pool3d_backward, validate_max_pool1d_backward,
    validate_max_pool3d_backward, validate_max_unpool2d, validate_max_unpool2d_backward,
    validate_pool1d, validate_pool3d,
};

// 1D Pooling CPU Kernels (Max, Avg, AdaptiveAvg, AdaptiveMax + Backwards)

pub(crate) fn run_max_pool1d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    params: Pool1dParams,
) -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)> {
    let out_shape = validate_pool1d(&x, params, false, "max_pool1d")?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, l_in) = if x.shape.rank() == 2 {
        (dims[0], dims[1])
    } else {
        (dims[0] * dims[1], dims[2])
    };
    if l_in > i32::MAX as usize {
        return Err(FireError::InvalidArgument(format!(
            "max_pool1d input length {l_in} exceeds i32::MAX"
        )));
    }
    let l_out = out_shape.dims()[out_shape.rank() - 1];
    let xd = materialize_f64(x)?;
    let mut vals = vec![0.0f64; out_numel];
    let mut idxs = vec![0i32; out_numel];

    for p in 0..planes {
        let in_base = p * l_in;
        let out_base = p * l_out;
        for ol in 0..l_out {
            let mut best_val = f64::NEG_INFINITY;
            let mut best_idx = 0i32;
            let mut first = true;
            for kl in 0..params.kernel_size {
                let il = (ol as i128) * (params.stride as i128)
                    + (kl as i128) * (params.dilation as i128)
                    - (params.padding as i128);
                if il >= 0 && il < (l_in as i128) {
                    let ilu = il as usize;
                    let v = xd[in_base + ilu];
                    if first || v > best_val || v.is_nan() {
                        best_val = v;
                        best_idx = ilu as i32;
                        first = false;
                    }
                }
            }
            vals[out_base + ol] = best_val;
            idxs[out_base + ol] = best_idx;
        }
    }

    Ok((
        out_shape,
        f64_slice_to_cpu_buf(pool, x.dtype, &vals)?,
        i32_slice_to_cpu_buf(pool, &idxs)?,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_max_pool_nd_backward_cpu(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
    planes: usize,
    in_plane_size: usize,
    out_plane_size: usize,
    op_name: &str,
) -> FireResult<PooledCpuBuffer> {
    let in_numel = in_shape.checked_numel()?;
    let out_numel = grad_out.shape.checked_numel()?;
    if out_numel == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            op_name,
        )?);
    }
    let go = materialize_f64(grad_out)?;
    let idx = materialize_i64_indices(indices, op_name)?;
    let mut grad_in = vec![0.0f64; in_numel];

    for p in 0..planes {
        let go_base = p * out_plane_size;
        let gi_base = p * in_plane_size;
        for s in 0..out_plane_size {
            let pos = idx[go_base + s];
            if pos < 0 || (pos as usize) >= in_plane_size {
                return Err(FireError::OutOfBounds(format!(
                    "{op_name} index {pos} out of bounds for plane size {in_plane_size}"
                )));
            }
            grad_in[gi_base + pos as usize] += go[go_base + s];
        }
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &grad_in)
}

pub(crate) fn run_max_pool1d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
    op_name: &str,
) -> FireResult<PooledCpuBuffer> {
    validate_max_pool1d_backward(&grad_out, &indices, in_shape, op_name)?;
    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let (planes, l_in, l_out) = if in_shape.rank() == 2 {
        (in_d[0], in_d[1], go_d[1])
    } else {
        (in_d[0] * in_d[1], in_d[2], go_d[2])
    };
    run_max_pool_nd_backward_cpu(
        pool, grad_out, indices, in_shape, planes, l_in, l_out, op_name,
    )
}

pub(crate) fn run_avg_pool1d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    params: Pool1dParams,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_pool1d(&x, params, true, "avg_pool1d")?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, l_in) = if x.shape.rank() == 2 {
        (dims[0], dims[1])
    } else {
        (dims[0] * dims[1], dims[2])
    };
    let l_out = out_shape.dims()[out_shape.rank() - 1];
    let xd = materialize_f64(x)?;
    let mut out = vec![0.0f64; out_numel];

    for p in 0..planes {
        let in_base = p * l_in;
        let out_base = p * l_out;
        for ol in 0..l_out {
            let lstart_raw = (ol * params.stride) as i128 - params.padding as i128;
            let lend_raw =
                (lstart_raw + params.kernel_size as i128).min((l_in + params.padding) as i128);
            let pool_size = (lend_raw - lstart_raw) as usize;
            let lstart = lstart_raw.max(0) as usize;
            let lend = lend_raw.min(l_in as i128).max(0) as usize;
            if lstart >= lend {
                continue;
            }
            let denom = if params.count_include_pad {
                pool_size
            } else {
                lend - lstart
            };
            let mut sum = 0.0f64;
            for il in lstart..lend {
                sum += xd[in_base + il];
            }
            out[out_base + ol] = sum / denom as f64;
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

pub(crate) fn run_avg_pool1d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    params: Pool1dParams,
) -> FireResult<PooledCpuBuffer> {
    let out_shape = validate_avg_pool1d_backward(&grad_out, in_shape, params)?;
    let in_numel = in_shape.checked_numel()?;
    if grad_out.shape.checked_numel()? == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "avg_pool1d_backward",
        )?);
    }
    let in_d = in_shape.dims();
    let (planes, l_in) = if in_shape.rank() == 2 {
        (in_d[0], in_d[1])
    } else {
        (in_d[0] * in_d[1], in_d[2])
    };
    let l_out = out_shape.dims()[out_shape.rank() - 1];
    let go = materialize_f64(grad_out)?;
    let mut grad_in = vec![0.0f64; in_numel];

    for p in 0..planes {
        let go_base = p * l_out;
        let gi_base = p * l_in;
        for ol in 0..l_out {
            let lstart_raw = (ol * params.stride) as i128 - params.padding as i128;
            let lend_raw =
                (lstart_raw + params.kernel_size as i128).min((l_in + params.padding) as i128);
            let pool_size = (lend_raw - lstart_raw) as usize;
            let lstart = lstart_raw.max(0) as usize;
            let lend = lend_raw.min(l_in as i128).max(0) as usize;
            if lstart >= lend {
                continue;
            }
            let denom = if params.count_include_pad {
                pool_size
            } else {
                lend - lstart
            };
            let delta = go[go_base + ol] / denom as f64;
            for il in lstart..lend {
                grad_in[gi_base + il] += delta;
            }
        }
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &grad_in)
}

pub(crate) fn run_adaptive_avg_pool1d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    output_size: usize,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_adaptive_pool1d(&x, output_size, "adaptive_avg_pool1d")?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, l_in) = if x.shape.rank() == 2 {
        (dims[0], dims[1])
    } else {
        (dims[0] * dims[1], dims[2])
    };
    let xd = materialize_f64(x)?;
    let mut out = vec![0.0f64; out_numel];

    for p in 0..planes {
        let in_base = p * l_in;
        let out_base = p * output_size;
        for ol in 0..output_size {
            let il0 = adaptive_start(ol, output_size, l_in);
            let il1 = adaptive_end(ol, output_size, l_in);
            let mut sum = 0.0f64;
            for il in il0..il1 {
                sum += xd[in_base + il];
            }
            out[out_base + ol] = sum / (il1 - il0) as f64;
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

pub(crate) fn run_adaptive_avg_pool1d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    validate_adaptive_pool1d_backward(&grad_out, in_shape, "adaptive_avg_pool1d_backward")?;
    let in_numel = in_shape.checked_numel()?;
    if grad_out.shape.checked_numel()? == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "adaptive_avg_pool1d_backward",
        )?);
    }
    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let (planes, l_in, l_out) = if in_shape.rank() == 2 {
        (in_d[0], in_d[1], go_d[1])
    } else {
        (in_d[0] * in_d[1], in_d[2], go_d[2])
    };
    let go = materialize_f64(grad_out)?;
    let mut grad_in = vec![0.0f64; in_numel];

    for p in 0..planes {
        let go_base = p * l_out;
        let gi_base = p * l_in;
        for ol in 0..l_out {
            let il0 = adaptive_start(ol, l_out, l_in);
            let il1 = adaptive_end(ol, l_out, l_in);
            let delta = go[go_base + ol] / (il1 - il0) as f64;
            for il in il0..il1 {
                grad_in[gi_base + il] += delta;
            }
        }
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &grad_in)
}

pub(crate) fn run_adaptive_max_pool1d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    output_size: usize,
) -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)> {
    let out_shape = validate_adaptive_pool1d(&x, output_size, "adaptive_max_pool1d")?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, l_in) = if x.shape.rank() == 2 {
        (dims[0], dims[1])
    } else {
        (dims[0] * dims[1], dims[2])
    };
    if l_in > i32::MAX as usize {
        return Err(FireError::InvalidArgument(format!(
            "adaptive_max_pool1d input length {l_in} exceeds i32::MAX"
        )));
    }
    let xd = materialize_f64(x)?;
    let mut vals = vec![0.0f64; out_numel];
    let mut idxs = vec![0i32; out_numel];

    for p in 0..planes {
        let in_base = p * l_in;
        let out_base = p * output_size;
        for ol in 0..output_size {
            let il0 = adaptive_start(ol, output_size, l_in);
            let il1 = adaptive_end(ol, output_size, l_in);
            let mut best_val = f64::NEG_INFINITY;
            let mut best_idx = il0 as i32;
            let mut first = true;
            for il in il0..il1 {
                let v = xd[in_base + il];
                if first || v > best_val || v.is_nan() {
                    best_val = v;
                    best_idx = il as i32;
                    first = false;
                }
            }
            vals[out_base + ol] = best_val;
            idxs[out_base + ol] = best_idx;
        }
    }
    Ok((
        out_shape,
        f64_slice_to_cpu_buf(pool, x.dtype, &vals)?,
        i32_slice_to_cpu_buf(pool, &idxs)?,
    ))
}

// 3D Pooling CPU Kernels (Max, Avg, AdaptiveAvg, AdaptiveMax + Backwards)

pub(crate) fn run_max_pool3d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    params: Pool3dParams,
) -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)> {
    let out_shape = validate_pool3d(&x, params, false, "max_pool3d")?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, d_in, h_in, w_in) = if x.shape.rank() == 4 {
        (dims[0], dims[1], dims[2], dims[3])
    } else {
        (dims[0] * dims[1], dims[2], dims[3], dims[4])
    };
    let in_hw = h_in * w_in;
    let in_dhw = checked_mul_all(&[d_in, h_in, w_in], "max_pool3d spatial")?;
    if in_dhw > i32::MAX as usize {
        return Err(FireError::InvalidArgument(format!(
            "max_pool3d spatial volume {in_dhw} exceeds i32::MAX"
        )));
    }
    let out_d = out_shape.dims();
    let (d_out, h_out, w_out) = (
        out_d[out_shape.rank() - 3],
        out_d[out_shape.rank() - 2],
        out_d[out_shape.rank() - 1],
    );
    let out_dhw = d_out * h_out * w_out;

    let xd = materialize_f64(x)?;
    let mut vals = vec![0.0f64; out_numel];
    let mut idxs = vec![0i32; out_numel];

    for p in 0..planes {
        let in_base = p * in_dhw;
        let out_base = p * out_dhw;
        for od in 0..d_out {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let mut best_val = f64::NEG_INFINITY;
                    let mut best_idx = 0i32;
                    let mut first = true;
                    for kd in 0..params.kernel_size[0] {
                        let id = (od as i128) * (params.stride[0] as i128)
                            + (kd as i128) * (params.dilation[0] as i128)
                            - (params.padding[0] as i128);
                        if id < 0 || id >= (d_in as i128) {
                            continue;
                        }
                        let idu = id as usize;
                        for kh in 0..params.kernel_size[1] {
                            let ih = (oh as i128) * (params.stride[1] as i128)
                                + (kh as i128) * (params.dilation[1] as i128)
                                - (params.padding[1] as i128);
                            if ih < 0 || ih >= (h_in as i128) {
                                continue;
                            }
                            let ihu = ih as usize;
                            for kw in 0..params.kernel_size[2] {
                                let iw = (ow as i128) * (params.stride[2] as i128)
                                    + (kw as i128) * (params.dilation[2] as i128)
                                    - (params.padding[2] as i128);
                                if iw < 0 || iw >= (w_in as i128) {
                                    continue;
                                }
                                let iwu = iw as usize;
                                let flat_dhw = idu * in_hw + ihu * w_in + iwu;
                                let v = xd[in_base + flat_dhw];
                                if first || v > best_val || v.is_nan() {
                                    best_val = v;
                                    best_idx = flat_dhw as i32;
                                    first = false;
                                }
                            }
                        }
                    }
                    let o_pos = out_base + (od * h_out + oh) * w_out + ow;
                    vals[o_pos] = best_val;
                    idxs[o_pos] = best_idx;
                }
            }
        }
    }

    Ok((
        out_shape,
        f64_slice_to_cpu_buf(pool, x.dtype, &vals)?,
        i32_slice_to_cpu_buf(pool, &idxs)?,
    ))
}

pub(crate) fn run_max_pool3d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
    op_name: &str,
) -> FireResult<PooledCpuBuffer> {
    validate_max_pool3d_backward(&grad_out, &indices, in_shape, op_name)?;
    let in_numel = in_shape.checked_numel()?;
    if grad_out.shape.checked_numel()? == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            op_name,
        )?);
    }
    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let (planes, in_dhw, out_dhw) = if in_shape.rank() == 4 {
        (
            in_d[0],
            checked_mul_all(&in_d[1..4], op_name)?,
            checked_mul_all(&go_d[1..4], op_name)?,
        )
    } else {
        (
            checked_mul_all(&in_d[0..2], op_name)?,
            checked_mul_all(&in_d[2..5], op_name)?,
            checked_mul_all(&go_d[2..5], op_name)?,
        )
    };
    run_max_pool_nd_backward_cpu(
        pool, grad_out, indices, in_shape, planes, in_dhw, out_dhw, op_name,
    )
}

pub(crate) fn run_avg_pool3d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    params: Pool3dParams,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_pool3d(&x, params, true, "avg_pool3d")?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, d_in, h_in, w_in) = if x.shape.rank() == 4 {
        (dims[0], dims[1], dims[2], dims[3])
    } else {
        (dims[0] * dims[1], dims[2], dims[3], dims[4])
    };
    let out_d = out_shape.dims();
    let (d_out, h_out, w_out) = (
        out_d[out_shape.rank() - 3],
        out_d[out_shape.rank() - 2],
        out_d[out_shape.rank() - 1],
    );
    let in_hw = h_in * w_in;
    let in_dhw = d_in * in_hw;
    let out_dhw = d_out * h_out * w_out;

    let xd = materialize_f64(x)?;
    let mut out = vec![0.0f64; out_numel];

    for p in 0..planes {
        let in_base = p * in_dhw;
        let out_base = p * out_dhw;
        for od in 0..d_out {
            let d0_raw = (od * params.stride[0]) as i128 - params.padding[0] as i128;
            let d1_raw =
                (d0_raw + params.kernel_size[0] as i128).min((d_in + params.padding[0]) as i128);
            let d0 = d0_raw.max(0) as usize;
            let d1 = d1_raw.min(d_in as i128).max(0) as usize;
            for oh in 0..h_out {
                let h0_raw = (oh * params.stride[1]) as i128 - params.padding[1] as i128;
                let h1_raw = (h0_raw + params.kernel_size[1] as i128)
                    .min((h_in + params.padding[1]) as i128);
                let h0 = h0_raw.max(0) as usize;
                let h1 = h1_raw.min(h_in as i128).max(0) as usize;
                for ow in 0..w_out {
                    let w0_raw = (ow * params.stride[2]) as i128 - params.padding[2] as i128;
                    let w1_raw = (w0_raw + params.kernel_size[2] as i128)
                        .min((w_in + params.padding[2]) as i128);
                    let pool_size =
                        ((d1_raw - d0_raw) * (h1_raw - h0_raw) * (w1_raw - w0_raw)) as usize;
                    let w0 = w0_raw.max(0) as usize;
                    let w1 = w1_raw.min(w_in as i128).max(0) as usize;
                    if d0 >= d1 || h0 >= h1 || w0 >= w1 {
                        continue;
                    }
                    let denom = if params.count_include_pad {
                        pool_size
                    } else {
                        (d1 - d0) * (h1 - h0) * (w1 - w0)
                    };
                    let mut sum = 0.0f64;
                    for id in d0..d1 {
                        let d_off = in_base + id * in_hw;
                        for ih in h0..h1 {
                            let h_off = d_off + ih * w_in;
                            for iw in w0..w1 {
                                sum += xd[h_off + iw];
                            }
                        }
                    }
                    out[out_base + (od * h_out + oh) * w_out + ow] = sum / denom as f64;
                }
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

pub(crate) fn run_avg_pool3d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    params: Pool3dParams,
) -> FireResult<PooledCpuBuffer> {
    let out_shape = validate_avg_pool3d_backward(&grad_out, in_shape, params)?;
    let in_numel = in_shape.checked_numel()?;
    if grad_out.shape.checked_numel()? == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "avg_pool3d_backward",
        )?);
    }
    let in_d = in_shape.dims();
    let (planes, d_in, h_in, w_in) = if in_shape.rank() == 4 {
        (in_d[0], in_d[1], in_d[2], in_d[3])
    } else {
        (in_d[0] * in_d[1], in_d[2], in_d[3], in_d[4])
    };
    let out_d = out_shape.dims();
    let (d_out, h_out, w_out) = (
        out_d[out_shape.rank() - 3],
        out_d[out_shape.rank() - 2],
        out_d[out_shape.rank() - 1],
    );
    let in_hw = h_in * w_in;
    let in_dhw = d_in * in_hw;
    let out_dhw = d_out * h_out * w_out;

    let go = materialize_f64(grad_out)?;
    let mut grad_in = vec![0.0f64; in_numel];

    for p in 0..planes {
        let go_base = p * out_dhw;
        let gi_base = p * in_dhw;
        for od in 0..d_out {
            let d0_raw = (od * params.stride[0]) as i128 - params.padding[0] as i128;
            let d1_raw =
                (d0_raw + params.kernel_size[0] as i128).min((d_in + params.padding[0]) as i128);
            let d0 = d0_raw.max(0) as usize;
            let d1 = d1_raw.min(d_in as i128).max(0) as usize;
            for oh in 0..h_out {
                let h0_raw = (oh * params.stride[1]) as i128 - params.padding[1] as i128;
                let h1_raw = (h0_raw + params.kernel_size[1] as i128)
                    .min((h_in + params.padding[1]) as i128);
                let h0 = h0_raw.max(0) as usize;
                let h1 = h1_raw.min(h_in as i128).max(0) as usize;
                for ow in 0..w_out {
                    let w0_raw = (ow * params.stride[2]) as i128 - params.padding[2] as i128;
                    let w1_raw = (w0_raw + params.kernel_size[2] as i128)
                        .min((w_in + params.padding[2]) as i128);
                    let pool_size =
                        ((d1_raw - d0_raw) * (h1_raw - h0_raw) * (w1_raw - w0_raw)) as usize;
                    let w0 = w0_raw.max(0) as usize;
                    let w1 = w1_raw.min(w_in as i128).max(0) as usize;
                    if d0 >= d1 || h0 >= h1 || w0 >= w1 {
                        continue;
                    }
                    let denom = if params.count_include_pad {
                        pool_size
                    } else {
                        (d1 - d0) * (h1 - h0) * (w1 - w0)
                    };
                    let delta = go[go_base + (od * h_out + oh) * w_out + ow] / denom as f64;
                    for id in d0..d1 {
                        let d_off = gi_base + id * in_hw;
                        for ih in h0..h1 {
                            let h_off = d_off + ih * w_in;
                            for iw in w0..w1 {
                                grad_in[h_off + iw] += delta;
                            }
                        }
                    }
                }
            }
        }
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &grad_in)
}

pub(crate) fn run_adaptive_avg_pool3d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    output_size: [usize; 3],
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_adaptive_pool3d(&x, output_size, "adaptive_avg_pool3d")?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, d_in, h_in, w_in) = if x.shape.rank() == 4 {
        (dims[0], dims[1], dims[2], dims[3])
    } else {
        (dims[0] * dims[1], dims[2], dims[3], dims[4])
    };
    let [d_out, h_out, w_out] = output_size;
    let in_hw = h_in * w_in;
    let in_dhw = d_in * in_hw;
    let out_dhw = d_out * h_out * w_out;

    let xd = materialize_f64(x)?;
    let mut out = vec![0.0f64; out_numel];

    for p in 0..planes {
        let in_base = p * in_dhw;
        let out_base = p * out_dhw;
        for od in 0..d_out {
            let id0 = adaptive_start(od, d_out, d_in);
            let id1 = adaptive_end(od, d_out, d_in);
            for oh in 0..h_out {
                let ih0 = adaptive_start(oh, h_out, h_in);
                let ih1 = adaptive_end(oh, h_out, h_in);
                for ow in 0..w_out {
                    let iw0 = adaptive_start(ow, w_out, w_in);
                    let iw1 = adaptive_end(ow, w_out, w_in);
                    let mut sum = 0.0f64;
                    for id in id0..id1 {
                        let d_off = in_base + id * in_hw;
                        for ih in ih0..ih1 {
                            let h_off = d_off + ih * w_in;
                            for iw in iw0..iw1 {
                                sum += xd[h_off + iw];
                            }
                        }
                    }
                    let count = (id1 - id0) * (ih1 - ih0) * (iw1 - iw0);
                    out[out_base + (od * h_out + oh) * w_out + ow] = sum / count as f64;
                }
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

pub(crate) fn run_adaptive_avg_pool3d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    validate_adaptive_pool3d_backward(&grad_out, in_shape, "adaptive_avg_pool3d_backward")?;
    let in_numel = in_shape.checked_numel()?;
    if grad_out.shape.checked_numel()? == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "adaptive_avg_pool3d_backward",
        )?);
    }
    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let (planes, d_in, h_in, w_in, d_out, h_out, w_out) = if in_shape.rank() == 4 {
        (
            in_d[0], in_d[1], in_d[2], in_d[3], go_d[1], go_d[2], go_d[3],
        )
    } else {
        (
            in_d[0] * in_d[1],
            in_d[2],
            in_d[3],
            in_d[4],
            go_d[2],
            go_d[3],
            go_d[4],
        )
    };
    let in_hw = h_in * w_in;
    let in_dhw = d_in * in_hw;
    let out_dhw = d_out * h_out * w_out;

    let go = materialize_f64(grad_out)?;
    let mut grad_in = vec![0.0f64; in_numel];

    for p in 0..planes {
        let go_base = p * out_dhw;
        let gi_base = p * in_dhw;
        for od in 0..d_out {
            let id0 = adaptive_start(od, d_out, d_in);
            let id1 = adaptive_end(od, d_out, d_in);
            for oh in 0..h_out {
                let ih0 = adaptive_start(oh, h_out, h_in);
                let ih1 = adaptive_end(oh, h_out, h_in);
                for ow in 0..w_out {
                    let iw0 = adaptive_start(ow, w_out, w_in);
                    let iw1 = adaptive_end(ow, w_out, w_in);
                    let count = (id1 - id0) * (ih1 - ih0) * (iw1 - iw0);
                    let delta = go[go_base + (od * h_out + oh) * w_out + ow] / count as f64;
                    for id in id0..id1 {
                        let d_off = gi_base + id * in_hw;
                        for ih in ih0..ih1 {
                            let h_off = d_off + ih * w_in;
                            for iw in iw0..iw1 {
                                grad_in[h_off + iw] += delta;
                            }
                        }
                    }
                }
            }
        }
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &grad_in)
}

pub(crate) fn run_adaptive_max_pool3d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    output_size: [usize; 3],
) -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)> {
    let out_shape = validate_adaptive_pool3d(&x, output_size, "adaptive_max_pool3d")?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, d_in, h_in, w_in) = if x.shape.rank() == 4 {
        (dims[0], dims[1], dims[2], dims[3])
    } else {
        (dims[0] * dims[1], dims[2], dims[3], dims[4])
    };
    let in_hw = h_in * w_in;
    let in_dhw = checked_mul_all(&[d_in, h_in, w_in], "adaptive_max_pool3d spatial")?;
    if in_dhw > i32::MAX as usize {
        return Err(FireError::InvalidArgument(format!(
            "adaptive_max_pool3d spatial volume {in_dhw} exceeds i32::MAX"
        )));
    }
    let [d_out, h_out, w_out] = output_size;
    let out_dhw = d_out * h_out * w_out;

    let xd = materialize_f64(x)?;
    let mut vals = vec![0.0f64; out_numel];
    let mut idxs = vec![0i32; out_numel];

    for p in 0..planes {
        let in_base = p * in_dhw;
        let out_base = p * out_dhw;
        for od in 0..d_out {
            let id0 = adaptive_start(od, d_out, d_in);
            let id1 = adaptive_end(od, d_out, d_in);
            for oh in 0..h_out {
                let ih0 = adaptive_start(oh, h_out, h_in);
                let ih1 = adaptive_end(oh, h_out, h_in);
                for ow in 0..w_out {
                    let iw0 = adaptive_start(ow, w_out, w_in);
                    let iw1 = adaptive_end(ow, w_out, w_in);
                    let mut best_val = f64::NEG_INFINITY;
                    let mut best_idx = (id0 * in_hw + ih0 * w_in + iw0) as i32;
                    let mut first = true;
                    for id in id0..id1 {
                        let d_flat = id * in_hw;
                        for ih in ih0..ih1 {
                            let h_flat = d_flat + ih * w_in;
                            for iw in iw0..iw1 {
                                let flat_dhw = h_flat + iw;
                                let v = xd[in_base + flat_dhw];
                                if first || v > best_val || v.is_nan() {
                                    best_val = v;
                                    best_idx = flat_dhw as i32;
                                    first = false;
                                }
                            }
                        }
                    }
                    let o_pos = out_base + (od * h_out + oh) * w_out + ow;
                    vals[o_pos] = best_val;
                    idxs[o_pos] = best_idx;
                }
            }
        }
    }

    Ok((
        out_shape,
        f64_slice_to_cpu_buf(pool, x.dtype, &vals)?,
        i32_slice_to_cpu_buf(pool, &idxs)?,
    ))
}

// MaxUnpool2d CPU Kernels (Forward & Backward)

pub(crate) fn run_max_unpool2d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    indices: TensorView<'_>,
    params: MaxUnpool2dParams,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_max_unpool2d(&x, &indices, params)?;
    let x_numel = x.shape.checked_numel()?;
    let out_numel = out_shape.checked_numel()?;
    if x_numel == 0 {
        return Ok((
            out_shape,
            pool.alloc_zeroed(checked_bytes(
                out_numel,
                x.dtype.byte_size(),
                "max_unpool2d",
            )?)?,
        ));
    }
    let dims = x.shape.dims();
    let out_d = out_shape.dims();
    let (planes, in_hw, out_hw) = if x.shape.rank() == 3 {
        (dims[0], dims[1] * dims[2], out_d[1] * out_d[2])
    } else {
        (dims[0] * dims[1], dims[2] * dims[3], out_d[2] * out_d[3])
    };
    if out_hw == 0 {
        return Err(FireError::OutOfBounds(
            "max_unpool2d index out of bounds for empty output spatial plane".into(),
        ));
    }

    let xd = materialize_f64(x)?;
    let idx = materialize_i64_indices(indices, "max_unpool2d")?;
    let mut out = vec![0.0f64; out_numel];

    for p in 0..planes {
        let in_base = p * in_hw;
        let out_base = p * out_hw;
        for i in 0..in_hw {
            let dst = idx[in_base + i];
            if dst < 0 || (dst as usize) >= out_hw {
                return Err(FireError::OutOfBounds(format!(
                    "max_unpool2d index {dst} out of bounds for H_out*W_out={out_hw}"
                )));
            }
            out[out_base + dst as usize] = xd[in_base + i];
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

pub(crate) fn run_max_unpool2d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
    params: MaxUnpool2dParams,
) -> FireResult<PooledCpuBuffer> {
    let out_shape = validate_max_unpool2d_backward(&grad_out, &indices, in_shape, params)?;
    let in_numel = in_shape.checked_numel()?;
    if in_numel == 0 {
        return pool.alloc_zeroed(0);
    }
    let in_d = in_shape.dims();
    let out_d = out_shape.dims();
    let (planes, in_hw, out_hw) = if in_shape.rank() == 3 {
        (in_d[0], in_d[1] * in_d[2], out_d[1] * out_d[2])
    } else {
        (in_d[0] * in_d[1], in_d[2] * in_d[3], out_d[2] * out_d[3])
    };
    if out_hw == 0 {
        return Err(FireError::OutOfBounds(
            "max_unpool2d_backward index out of bounds for empty output spatial plane".into(),
        ));
    }

    let go = materialize_f64(grad_out)?;
    let idx = materialize_i64_indices(indices, "max_unpool2d_backward")?;
    let mut grad_in = vec![0.0f64; in_numel];

    for p in 0..planes {
        let in_base = p * in_hw;
        let out_base = p * out_hw;
        for i in 0..in_hw {
            let src = idx[in_base + i];
            if src < 0 || (src as usize) >= out_hw {
                return Err(FireError::OutOfBounds(format!(
                    "max_unpool2d_backward index {src} out of bounds for H_out*W_out={out_hw}"
                )));
            }
            grad_in[in_base + i] = go[out_base + src as usize];
        }
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &grad_in)
}
