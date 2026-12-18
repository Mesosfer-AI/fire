use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{Device, FireResult, Shape};

use crate::dispatch_cuda_rocm::{
    run_discrete_gpu_host_fallback_pair_opt, run_discrete_gpu_host_fallback_shaped,
};
use crate::{
    cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};

use super::{
    checked_bytes, f64_slice_to_cpu_buf, is_igpu_native_float, materialize_f64, validate_conv3d,
    validate_conv3d_backward, validate_conv_transpose1d, validate_conv_transpose1d_backward,
    validate_conv_transpose2d, validate_conv_transpose2d_backward, validate_conv_transpose3d,
    validate_conv_transpose3d_backward, Conv3dParams, ConvTranspose1dParams, ConvTranspose2dParams,
    ConvTranspose3dParams,
};

// CPU Kernels: Conv3d & ConvTranspose1d/2d/3d

pub(crate) fn cpu_conv3d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: Conv3dParams,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_conv3d(&x, &w, bias.as_ref(), params)?;
    let out_numel = out_shape.numel();
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let xd = materialize_f64(x)?;
    let wd = materialize_f64(w)?;
    let bd = bias.map(materialize_f64).transpose()?;

    let x_dims = x.shape.dims();
    let w_dims = w.shape.dims();
    let o_dims = out_shape.dims();
    let (n, c_in, d_in, h_in, w_in) = (x_dims[0], x_dims[1], x_dims[2], x_dims[3], x_dims[4]);
    let (c_out, c_in_g, kd, kh, kw) = (w_dims[0], w_dims[1], w_dims[2], w_dims[3], w_dims[4]);
    let (d_out, h_out, w_out) = (o_dims[2], o_dims[3], o_dims[4]);
    let c_out_g = c_out / params.groups;

    let hw_in = h_in * w_in;
    let dhw_in = d_in * hw_in;
    let hw_out = h_out * w_out;
    let dhw_out = d_out * hw_out;
    let k_hw = kh * kw;
    let k_dhw = kd * k_hw;

    let mut out = vec![0.0f64; out_numel];
    for batch in 0..n {
        let x_n = batch * c_in * dhw_in;
        let o_n = batch * c_out * dhw_out;
        for g in 0..params.groups {
            for ocl in 0..c_out_g {
                let oc = g * c_out_g + ocl;
                let b_val = bd.as_ref().map_or(0.0, |b| b[oc]);
                let o_c = o_n + oc * dhw_out;
                let w_oc = oc * c_in_g * k_dhw;
                for od in 0..d_out {
                    let o_d = o_c + od * hw_out;
                    for oh in 0..h_out {
                        let o_h = o_d + oh * w_out;
                        for ow in 0..w_out {
                            let mut acc = b_val;
                            for icl in 0..c_in_g {
                                let ic = g * c_in_g + icl;
                                let x_c = x_n + ic * dhw_in;
                                let w_c = w_oc + icl * k_dhw;
                                for tkd in 0..kd {
                                    let id = (od * params.stride[0] + tkd * params.dilation[0])
                                        as isize
                                        - params.padding[0] as isize;
                                    if id < 0 || id >= d_in as isize {
                                        continue;
                                    }
                                    let x_d = x_c + (id as usize) * hw_in;
                                    let w_d = w_c + tkd * k_hw;
                                    for tkh in 0..kh {
                                        let ih = (oh * params.stride[1] + tkh * params.dilation[1])
                                            as isize
                                            - params.padding[1] as isize;
                                        if ih < 0 || ih >= h_in as isize {
                                            continue;
                                        }
                                        let x_h = x_d + (ih as usize) * w_in;
                                        let w_h = w_d + tkh * kw;
                                        for tkw in 0..kw {
                                            let iw = (ow * params.stride[2]
                                                + tkw * params.dilation[2])
                                                as isize
                                                - params.padding[2] as isize;
                                            if iw < 0 || iw >= w_in as isize {
                                                continue;
                                            }
                                            acc += xd[x_h + iw as usize] * wd[w_h + tkw];
                                        }
                                    }
                                }
                            }
                            out[o_h + ow] = acc;
                        }
                    }
                }
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

fn cpu_conv_grad_bias(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    n: usize,
    c_out: usize,
    spatial: usize,
) -> FireResult<PooledCpuBuffer> {
    let go = materialize_f64(grad_out)?;
    let mut gb = vec![0.0f64; c_out];
    for batch in 0..n {
        for (oc, gbo) in gb.iter_mut().enumerate() {
            let base = (batch * c_out + oc) * spatial;
            *gbo += go[base..base + spatial].iter().sum::<f64>();
        }
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &gb)
}

fn cpu_conv3d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: Conv3dParams,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, Option<PooledCpuBuffer>)> {
    let out_shape = validate_conv3d_backward(&grad_out, &x, &w, params)?;
    let x_numel = x.shape.checked_numel()?;
    let w_numel = w.shape.checked_numel()?;
    let go_numel = grad_out.shape.checked_numel()?;
    let c_out = out_shape.dims()[1];
    let elem_size = x.dtype.byte_size();
    if go_numel == 0 || x_numel == 0 || w_numel == 0 {
        let gx = pool.alloc_zeroed(checked_bytes(x_numel, elem_size, "conv3d_backward gx")?)?;
        let gw = pool.alloc_zeroed(checked_bytes(w_numel, elem_size, "conv3d_backward gw")?)?;
        let gb = if has_bias {
            if go_numel == 0 {
                Some(pool.alloc_zeroed(checked_bytes(c_out, elem_size, "conv3d_backward gb")?)?)
            } else {
                let n = out_shape.dims()[0];
                let spatial = go_numel / (n * c_out);
                Some(cpu_conv_grad_bias(pool, grad_out, n, c_out, spatial)?)
            }
        } else {
            None
        };
        return Ok((gx, gw, gb));
    }

    let go = materialize_f64(grad_out)?;
    let xd = materialize_f64(x)?;
    let wd = materialize_f64(w)?;

    let x_dims = x.shape.dims();
    let w_dims = w.shape.dims();
    let o_dims = out_shape.dims();
    let (n, c_in, d_in, h_in, w_in) = (x_dims[0], x_dims[1], x_dims[2], x_dims[3], x_dims[4]);
    let (c_in_g, kd, kh, kw) = (w_dims[1], w_dims[2], w_dims[3], w_dims[4]);
    let (d_out, h_out, w_out) = (o_dims[2], o_dims[3], o_dims[4]);
    let c_out_g = c_out / params.groups;

    let hw_in = h_in * w_in;
    let dhw_in = d_in * hw_in;
    let hw_out = h_out * w_out;
    let dhw_out = d_out * hw_out;
    let k_hw = kh * kw;
    let k_dhw = kd * k_hw;

    let mut gx = vec![0.0f64; x_numel];
    let mut gw = vec![0.0f64; w_numel];
    let mut gb = if has_bias {
        vec![0.0f64; c_out]
    } else {
        Vec::new()
    };

    for batch in 0..n {
        let x_n = batch * c_in * dhw_in;
        let o_n = batch * c_out * dhw_out;
        for g in 0..params.groups {
            for ocl in 0..c_out_g {
                let oc = g * c_out_g + ocl;
                let o_c = o_n + oc * dhw_out;
                let w_oc = oc * c_in_g * k_dhw;
                for od in 0..d_out {
                    let o_d = o_c + od * hw_out;
                    for oh in 0..h_out {
                        let o_h = o_d + oh * w_out;
                        for ow in 0..w_out {
                            let gv = go[o_h + ow];
                            if has_bias {
                                gb[oc] += gv;
                            }
                            for icl in 0..c_in_g {
                                let ic = g * c_in_g + icl;
                                let x_c = x_n + ic * dhw_in;
                                let w_c = w_oc + icl * k_dhw;
                                for tkd in 0..kd {
                                    let id = (od * params.stride[0] + tkd * params.dilation[0])
                                        as isize
                                        - params.padding[0] as isize;
                                    if id < 0 || id >= d_in as isize {
                                        continue;
                                    }
                                    let x_d = x_c + (id as usize) * hw_in;
                                    let w_d = w_c + tkd * k_hw;
                                    for tkh in 0..kh {
                                        let ih = (oh * params.stride[1] + tkh * params.dilation[1])
                                            as isize
                                            - params.padding[1] as isize;
                                        if ih < 0 || ih >= h_in as isize {
                                            continue;
                                        }
                                        let x_h = x_d + (ih as usize) * w_in;
                                        let w_h = w_d + tkh * kw;
                                        for tkw in 0..kw {
                                            let iw = (ow * params.stride[2]
                                                + tkw * params.dilation[2])
                                                as isize
                                                - params.padding[2] as isize;
                                            if iw < 0 || iw >= w_in as isize {
                                                continue;
                                            }
                                            let xi = x_h + iw as usize;
                                            let wi = w_h + tkw;
                                            gx[xi] += gv * wd[wi];
                                            gw[wi] += gv * xd[xi];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let gx_buf = f64_slice_to_cpu_buf(pool, x.dtype, &gx)?;
    let gw_buf = f64_slice_to_cpu_buf(pool, x.dtype, &gw)?;
    let gb_buf = if has_bias {
        Some(f64_slice_to_cpu_buf(pool, x.dtype, &gb)?)
    } else {
        None
    };
    Ok((gx_buf, gw_buf, gb_buf))
}

fn cpu_conv_transpose1d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: ConvTranspose1dParams,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_conv_transpose1d(&x, &w, bias.as_ref(), params)?;
    let out_numel = out_shape.numel();
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let xd = materialize_f64(x)?;
    let wd = materialize_f64(w)?;
    let bd = bias.map(materialize_f64).transpose()?;

    let (n, c_in, l_in) = (x.shape.dims()[0], x.shape.dims()[1], x.shape.dims()[2]);
    let (c_out_g, k) = (w.shape.dims()[1], w.shape.dims()[2]);
    let (c_out, l_out) = (out_shape.dims()[1], out_shape.dims()[2]);
    let c_in_g = c_in / params.groups;

    let mut out = vec![0.0f64; out_numel];
    if let Some(ref b) = bd {
        for batch in 0..n {
            for (oc, &bv) in b.iter().enumerate() {
                let base = (batch * c_out + oc) * l_out;
                out[base..base + l_out].fill(bv);
            }
        }
    }

    for batch in 0..n {
        let x_n = batch * c_in * l_in;
        let o_n = batch * c_out * l_out;
        for g in 0..params.groups {
            for icl in 0..c_in_g {
                let ic = g * c_in_g + icl;
                let x_c = x_n + ic * l_in;
                let w_ic = ic * c_out_g * k;
                for il in 0..l_in {
                    let xv = xd[x_c + il];
                    for ocl in 0..c_out_g {
                        let oc = g * c_out_g + ocl;
                        let o_c = o_n + oc * l_out;
                        let w_c = w_ic + ocl * k;
                        for tk in 0..k {
                            let ol = (il * params.stride + tk * params.dilation) as isize
                                - params.padding as isize;
                            if ol >= 0 && ol < l_out as isize {
                                out[o_c + ol as usize] += xv * wd[w_c + tk];
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

fn cpu_conv_transpose1d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: ConvTranspose1dParams,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, Option<PooledCpuBuffer>)> {
    let out_shape = validate_conv_transpose1d_backward(&grad_out, &x, &w, params)?;
    let x_numel = x.shape.checked_numel()?;
    let w_numel = w.shape.checked_numel()?;
    let go_numel = grad_out.shape.checked_numel()?;
    let c_out = out_shape.dims()[1];
    let elem_size = x.dtype.byte_size();
    if go_numel == 0 || x_numel == 0 || w_numel == 0 {
        let gx = pool.alloc_zeroed(checked_bytes(
            x_numel,
            elem_size,
            "conv_transpose1d_backward gx",
        )?)?;
        let gw = pool.alloc_zeroed(checked_bytes(
            w_numel,
            elem_size,
            "conv_transpose1d_backward gw",
        )?)?;
        let gb = if has_bias {
            if go_numel == 0 {
                Some(pool.alloc_zeroed(checked_bytes(
                    c_out,
                    elem_size,
                    "conv_transpose1d_backward gb",
                )?)?)
            } else {
                let n = out_shape.dims()[0];
                let spatial = go_numel / (n * c_out);
                Some(cpu_conv_grad_bias(pool, grad_out, n, c_out, spatial)?)
            }
        } else {
            None
        };
        return Ok((gx, gw, gb));
    }

    let go = materialize_f64(grad_out)?;
    let xd = materialize_f64(x)?;
    let wd = materialize_f64(w)?;

    let (n, c_in, l_in) = (x.shape.dims()[0], x.shape.dims()[1], x.shape.dims()[2]);
    let (c_out_g, k) = (w.shape.dims()[1], w.shape.dims()[2]);
    let l_out = out_shape.dims()[2];
    let c_in_g = c_in / params.groups;

    let mut gx = vec![0.0f64; x_numel];
    let mut gw = vec![0.0f64; w_numel];
    let mut gb = if has_bias {
        vec![0.0f64; c_out]
    } else {
        Vec::new()
    };

    if has_bias {
        for batch in 0..n {
            for (oc, gbo) in gb.iter_mut().enumerate() {
                let base = (batch * c_out + oc) * l_out;
                *gbo += go[base..base + l_out].iter().sum::<f64>();
            }
        }
    }

    for batch in 0..n {
        let x_n = batch * c_in * l_in;
        let o_n = batch * c_out * l_out;
        for g in 0..params.groups {
            for icl in 0..c_in_g {
                let ic = g * c_in_g + icl;
                let x_c = x_n + ic * l_in;
                let w_ic = ic * c_out_g * k;
                for il in 0..l_in {
                    let xi = x_c + il;
                    let xv = xd[xi];
                    let mut gxv = 0.0f64;
                    for ocl in 0..c_out_g {
                        let oc = g * c_out_g + ocl;
                        let o_c = o_n + oc * l_out;
                        let w_c = w_ic + ocl * k;
                        for tk in 0..k {
                            let ol = (il * params.stride + tk * params.dilation) as isize
                                - params.padding as isize;
                            if ol >= 0 && ol < l_out as isize {
                                let gv = go[o_c + ol as usize];
                                let wi = w_c + tk;
                                gxv += gv * wd[wi];
                                gw[wi] += gv * xv;
                            }
                        }
                    }
                    gx[xi] = gxv;
                }
            }
        }
    }

    let gx_buf = f64_slice_to_cpu_buf(pool, x.dtype, &gx)?;
    let gw_buf = f64_slice_to_cpu_buf(pool, x.dtype, &gw)?;
    let gb_buf = if has_bias {
        Some(f64_slice_to_cpu_buf(pool, x.dtype, &gb)?)
    } else {
        None
    };
    Ok((gx_buf, gw_buf, gb_buf))
}

pub(crate) fn cpu_conv_transpose2d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: ConvTranspose2dParams,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_conv_transpose2d(&x, &w, bias.as_ref(), params)?;
    let out_numel = out_shape.numel();
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let xd = materialize_f64(x)?;
    let wd = materialize_f64(w)?;
    let bd = bias.map(materialize_f64).transpose()?;

    let x_d = x.shape.dims();
    let w_d = w.shape.dims();
    let o_d = out_shape.dims();
    let (n, c_in, h_in, w_in) = (x_d[0], x_d[1], x_d[2], x_d[3]);
    let (c_out_g, kh, kw) = (w_d[1], w_d[2], w_d[3]);
    let (c_out, h_out, w_out) = (o_d[1], o_d[2], o_d[3]);
    let c_in_g = c_in / params.groups;

    let hw_in = h_in * w_in;
    let hw_out = h_out * w_out;
    let k_hw = kh * kw;

    let mut out = vec![0.0f64; out_numel];
    if let Some(ref b) = bd {
        for batch in 0..n {
            for (oc, &bv) in b.iter().enumerate() {
                let base = (batch * c_out + oc) * hw_out;
                out[base..base + hw_out].fill(bv);
            }
        }
    }

    for batch in 0..n {
        let x_n = batch * c_in * hw_in;
        let o_n = batch * c_out * hw_out;
        for g in 0..params.groups {
            for icl in 0..c_in_g {
                let ic = g * c_in_g + icl;
                let x_c = x_n + ic * hw_in;
                let w_ic = ic * c_out_g * k_hw;
                for ih in 0..h_in {
                    for iw in 0..w_in {
                        let xv = xd[x_c + ih * w_in + iw];
                        for ocl in 0..c_out_g {
                            let oc = g * c_out_g + ocl;
                            let o_c = o_n + oc * hw_out;
                            let w_c = w_ic + ocl * k_hw;
                            for tkh in 0..kh {
                                let oh = (ih * params.stride[0] + tkh * params.dilation[0])
                                    as isize
                                    - params.padding[0] as isize;
                                if oh < 0 || oh >= h_out as isize {
                                    continue;
                                }
                                let o_h = o_c + (oh as usize) * w_out;
                                let w_h = w_c + tkh * kw;
                                for tkw in 0..kw {
                                    let ow = (iw * params.stride[1] + tkw * params.dilation[1])
                                        as isize
                                        - params.padding[1] as isize;
                                    if ow >= 0 && ow < w_out as isize {
                                        out[o_h + ow as usize] += xv * wd[w_h + tkw];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

fn cpu_conv_transpose2d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: ConvTranspose2dParams,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, Option<PooledCpuBuffer>)> {
    let out_shape = validate_conv_transpose2d_backward(&grad_out, &x, &w, params)?;
    let x_numel = x.shape.checked_numel()?;
    let w_numel = w.shape.checked_numel()?;
    let go_numel = grad_out.shape.checked_numel()?;
    let c_out = out_shape.dims()[1];
    let elem_size = x.dtype.byte_size();
    if go_numel == 0 || x_numel == 0 || w_numel == 0 {
        let gx = pool.alloc_zeroed(checked_bytes(
            x_numel,
            elem_size,
            "conv_transpose2d_backward gx",
        )?)?;
        let gw = pool.alloc_zeroed(checked_bytes(
            w_numel,
            elem_size,
            "conv_transpose2d_backward gw",
        )?)?;
        let gb = if has_bias {
            if go_numel == 0 {
                Some(pool.alloc_zeroed(checked_bytes(
                    c_out,
                    elem_size,
                    "conv_transpose2d_backward gb",
                )?)?)
            } else {
                let n = out_shape.dims()[0];
                let spatial = go_numel / (n * c_out);
                Some(cpu_conv_grad_bias(pool, grad_out, n, c_out, spatial)?)
            }
        } else {
            None
        };
        return Ok((gx, gw, gb));
    }

    let go = materialize_f64(grad_out)?;
    let xd = materialize_f64(x)?;
    let wd = materialize_f64(w)?;

    let x_d = x.shape.dims();
    let w_d = w.shape.dims();
    let o_d = out_shape.dims();
    let (n, c_in, h_in, w_in) = (x_d[0], x_d[1], x_d[2], x_d[3]);
    let (c_out_g, kh, kw) = (w_d[1], w_d[2], w_d[3]);
    let (h_out, w_out) = (o_d[2], o_d[3]);
    let c_in_g = c_in / params.groups;

    let hw_in = h_in * w_in;
    let hw_out = h_out * w_out;
    let k_hw = kh * kw;

    let mut gx = vec![0.0f64; x_numel];
    let mut gw = vec![0.0f64; w_numel];
    let mut gb = if has_bias {
        vec![0.0f64; c_out]
    } else {
        Vec::new()
    };

    if has_bias {
        for batch in 0..n {
            for (oc, gbo) in gb.iter_mut().enumerate() {
                let base = (batch * c_out + oc) * hw_out;
                *gbo += go[base..base + hw_out].iter().sum::<f64>();
            }
        }
    }

    for batch in 0..n {
        let x_n = batch * c_in * hw_in;
        let o_n = batch * c_out * hw_out;
        for g in 0..params.groups {
            for icl in 0..c_in_g {
                let ic = g * c_in_g + icl;
                let x_c = x_n + ic * hw_in;
                let w_ic = ic * c_out_g * k_hw;
                for ih in 0..h_in {
                    for iw in 0..w_in {
                        let xi = x_c + ih * w_in + iw;
                        let xv = xd[xi];
                        let mut gxv = 0.0f64;
                        for ocl in 0..c_out_g {
                            let oc = g * c_out_g + ocl;
                            let o_c = o_n + oc * hw_out;
                            let w_c = w_ic + ocl * k_hw;
                            for tkh in 0..kh {
                                let oh = (ih * params.stride[0] + tkh * params.dilation[0])
                                    as isize
                                    - params.padding[0] as isize;
                                if oh < 0 || oh >= h_out as isize {
                                    continue;
                                }
                                let o_h = o_c + (oh as usize) * w_out;
                                let w_h = w_c + tkh * kw;
                                for tkw in 0..kw {
                                    let ow = (iw * params.stride[1] + tkw * params.dilation[1])
                                        as isize
                                        - params.padding[1] as isize;
                                    if ow >= 0 && ow < w_out as isize {
                                        let gv = go[o_h + ow as usize];
                                        let wi = w_h + tkw;
                                        gxv += gv * wd[wi];
                                        gw[wi] += gv * xv;
                                    }
                                }
                            }
                        }
                        gx[xi] = gxv;
                    }
                }
            }
        }
    }

    let gx_buf = f64_slice_to_cpu_buf(pool, x.dtype, &gx)?;
    let gw_buf = f64_slice_to_cpu_buf(pool, x.dtype, &gw)?;
    let gb_buf = if has_bias {
        Some(f64_slice_to_cpu_buf(pool, x.dtype, &gb)?)
    } else {
        None
    };
    Ok((gx_buf, gw_buf, gb_buf))
}

fn cpu_conv_transpose3d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: ConvTranspose3dParams,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_conv_transpose3d(&x, &w, bias.as_ref(), params)?;
    let out_numel = out_shape.numel();
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let xd = materialize_f64(x)?;
    let wd = materialize_f64(w)?;
    let bd = bias.map(materialize_f64).transpose()?;

    let x_d = x.shape.dims();
    let w_d = w.shape.dims();
    let o_d = out_shape.dims();
    let (n, c_in, d_in, h_in, w_in) = (x_d[0], x_d[1], x_d[2], x_d[3], x_d[4]);
    let (c_out_g, kd, kh, kw) = (w_d[1], w_d[2], w_d[3], w_d[4]);
    let (c_out, d_out, h_out, w_out) = (o_d[1], o_d[2], o_d[3], o_d[4]);
    let c_in_g = c_in / params.groups;

    let hw_in = h_in * w_in;
    let dhw_in = d_in * hw_in;
    let hw_out = h_out * w_out;
    let dhw_out = d_out * hw_out;
    let k_hw = kh * kw;
    let k_dhw = kd * k_hw;

    let mut out = vec![0.0f64; out_numel];
    if let Some(ref b) = bd {
        for batch in 0..n {
            for (oc, &bv) in b.iter().enumerate() {
                let base = (batch * c_out + oc) * dhw_out;
                out[base..base + dhw_out].fill(bv);
            }
        }
    }

    for batch in 0..n {
        let x_n = batch * c_in * dhw_in;
        let o_n = batch * c_out * dhw_out;
        for g in 0..params.groups {
            for icl in 0..c_in_g {
                let ic = g * c_in_g + icl;
                let x_c = x_n + ic * dhw_in;
                let w_ic = ic * c_out_g * k_dhw;
                for id in 0..d_in {
                    for ih in 0..h_in {
                        for iw in 0..w_in {
                            let xv = xd[x_c + id * hw_in + ih * w_in + iw];
                            for ocl in 0..c_out_g {
                                let oc = g * c_out_g + ocl;
                                let o_c = o_n + oc * dhw_out;
                                let w_c = w_ic + ocl * k_dhw;
                                for tkd in 0..kd {
                                    let od = (id * params.stride[0] + tkd * params.dilation[0])
                                        as isize
                                        - params.padding[0] as isize;
                                    if od < 0 || od >= d_out as isize {
                                        continue;
                                    }
                                    let o_d_off = o_c + (od as usize) * hw_out;
                                    let w_d_off = w_c + tkd * k_hw;
                                    for tkh in 0..kh {
                                        let oh = (ih * params.stride[1] + tkh * params.dilation[1])
                                            as isize
                                            - params.padding[1] as isize;
                                        if oh < 0 || oh >= h_out as isize {
                                            continue;
                                        }
                                        let o_h_off = o_d_off + (oh as usize) * w_out;
                                        let w_h_off = w_d_off + tkh * kw;
                                        for tkw in 0..kw {
                                            let ow = (iw * params.stride[2]
                                                + tkw * params.dilation[2])
                                                as isize
                                                - params.padding[2] as isize;
                                            if ow >= 0 && ow < w_out as isize {
                                                out[o_h_off + ow as usize] +=
                                                    xv * wd[w_h_off + tkw];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

fn cpu_conv_transpose3d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: ConvTranspose3dParams,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, Option<PooledCpuBuffer>)> {
    let out_shape = validate_conv_transpose3d_backward(&grad_out, &x, &w, params)?;
    let x_numel = x.shape.checked_numel()?;
    let w_numel = w.shape.checked_numel()?;
    let go_numel = grad_out.shape.checked_numel()?;
    let c_out = out_shape.dims()[1];
    let elem_size = x.dtype.byte_size();
    if go_numel == 0 || x_numel == 0 || w_numel == 0 {
        let gx = pool.alloc_zeroed(checked_bytes(
            x_numel,
            elem_size,
            "conv_transpose3d_backward gx",
        )?)?;
        let gw = pool.alloc_zeroed(checked_bytes(
            w_numel,
            elem_size,
            "conv_transpose3d_backward gw",
        )?)?;
        let gb = if has_bias {
            if go_numel == 0 {
                Some(pool.alloc_zeroed(checked_bytes(
                    c_out,
                    elem_size,
                    "conv_transpose3d_backward gb",
                )?)?)
            } else {
                let n = out_shape.dims()[0];
                let spatial = go_numel / (n * c_out);
                Some(cpu_conv_grad_bias(pool, grad_out, n, c_out, spatial)?)
            }
        } else {
            None
        };
        return Ok((gx, gw, gb));
    }

    let go = materialize_f64(grad_out)?;
    let xd = materialize_f64(x)?;
    let wd = materialize_f64(w)?;

    let x_d = x.shape.dims();
    let w_d = w.shape.dims();
    let o_d = out_shape.dims();
    let (n, c_in, d_in, h_in, w_in) = (x_d[0], x_d[1], x_d[2], x_d[3], x_d[4]);
    let (c_out_g, kd, kh, kw) = (w_d[1], w_d[2], w_d[3], w_d[4]);
    let (d_out, h_out, w_out) = (o_d[2], o_d[3], o_d[4]);
    let c_in_g = c_in / params.groups;

    let hw_in = h_in * w_in;
    let dhw_in = d_in * hw_in;
    let hw_out = h_out * w_out;
    let dhw_out = d_out * hw_out;
    let k_hw = kh * kw;
    let k_dhw = kd * k_hw;

    let mut gx = vec![0.0f64; x_numel];
    let mut gw = vec![0.0f64; w_numel];
    let mut gb = if has_bias {
        vec![0.0f64; c_out]
    } else {
        Vec::new()
    };

    if has_bias {
        for batch in 0..n {
            for (oc, gbo) in gb.iter_mut().enumerate() {
                let base = (batch * c_out + oc) * dhw_out;
                *gbo += go[base..base + dhw_out].iter().sum::<f64>();
            }
        }
    }

    for batch in 0..n {
        let x_n = batch * c_in * dhw_in;
        let o_n = batch * c_out * dhw_out;
        for g in 0..params.groups {
            for icl in 0..c_in_g {
                let ic = g * c_in_g + icl;
                let x_c = x_n + ic * dhw_in;
                let w_ic = ic * c_out_g * k_dhw;
                for id in 0..d_in {
                    for ih in 0..h_in {
                        for iw in 0..w_in {
                            let xi = x_c + id * hw_in + ih * w_in + iw;
                            let xv = xd[xi];
                            let mut gxv = 0.0f64;
                            for ocl in 0..c_out_g {
                                let oc = g * c_out_g + ocl;
                                let o_c = o_n + oc * dhw_out;
                                let w_c = w_ic + ocl * k_dhw;
                                for tkd in 0..kd {
                                    let od = (id * params.stride[0] + tkd * params.dilation[0])
                                        as isize
                                        - params.padding[0] as isize;
                                    if od < 0 || od >= d_out as isize {
                                        continue;
                                    }
                                    let o_d_off = o_c + (od as usize) * hw_out;
                                    let w_d_off = w_c + tkd * k_hw;
                                    for tkh in 0..kh {
                                        let oh = (ih * params.stride[1] + tkh * params.dilation[1])
                                            as isize
                                            - params.padding[1] as isize;
                                        if oh < 0 || oh >= h_out as isize {
                                            continue;
                                        }
                                        let o_h_off = o_d_off + (oh as usize) * w_out;
                                        let w_h_off = w_d_off + tkh * kw;
                                        for tkw in 0..kw {
                                            let ow = (iw * params.stride[2]
                                                + tkw * params.dilation[2])
                                                as isize
                                                - params.padding[2] as isize;
                                            if ow >= 0 && ow < w_out as isize {
                                                let gv = go[o_h_off + ow as usize];
                                                let wi = w_h_off + tkw;
                                                gxv += gv * wd[wi];
                                                gw[wi] += gv * xv;
                                            }
                                        }
                                    }
                                }
                            }
                            gx[xi] = gxv;
                        }
                    }
                }
            }
        }
    }

    let gx_buf = f64_slice_to_cpu_buf(pool, x.dtype, &gx)?;
    let gw_buf = f64_slice_to_cpu_buf(pool, x.dtype, &gw)?;
    let gb_buf = if has_bias {
        Some(f64_slice_to_cpu_buf(pool, x.dtype, &gb)?)
    } else {
        None
    };
    Ok((gx_buf, gw_buf, gb_buf))
}

// Top-Level Unified Dispatchers (CPU + OpenCL iGPU + Meta)

/// Dispatches 3D convolution forward across CPU, OpenCL iGPU (`F32`/`F16`/`BF16` native), and Meta.
pub fn run_conv3d(
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: Conv3dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), w.device(), "conv3d")?;
    if let Some(b) = bias {
        ensure_same_device(x.device(), b.device(), "conv3d")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_conv3d(cpu_pool(), x, w, bias, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_conv3d(x, w, bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let hb = bias.map(host_copy_buffer).transpose()?;
            let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
            let (shape, cpu_out) = cpu_conv3d(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                bv,
                params,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_conv3d(&x, &w, bias.as_ref(), params)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if let Some(res) = crate::dispatch_gpu_reduce_spatial::try_run_conv3d_fwd_gpu(
                x,
                w,
                bias,
                params.stride,
                params.padding,
                params.dilation,
                params.groups,
            ) {
                let out = res?;
                let out_shape = validate_conv3d(&x, &w, bias.as_ref(), params)?;
                return Ok((out_shape, out));
            }
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                let hb = bias.map(host_copy_buffer).transpose()?;
                let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
                cpu_conv3d(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    bv,
                    params,
                )
            })
        }
    }
}

/// Dispatches 3D convolution backward across CPU, OpenCL iGPU, and Meta.
pub fn run_conv3d_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: Conv3dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), x.device(), "conv3d_backward")?;
    ensure_same_device(x.device(), w.device(), "conv3d_backward")?;
    match x.device() {
        Device::Cpu => {
            let (gx, gw, gb) = cpu_conv3d_backward(cpu_pool(), grad_out, x, w, has_bias, params)?;
            record_cpu_op();
            Ok((
                StorageBuffer::Cpu(gx),
                StorageBuffer::Cpu(gw),
                gb.map(StorageBuffer::Cpu),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (gx, gw, gb, cu, hit) =
                    ctx.run_conv3d_backward(grad_out, x, w, has_bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((
                    StorageBuffer::Igpu(gx),
                    StorageBuffer::Igpu(gw),
                    gb.map(StorageBuffer::Igpu),
                ));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let (gx, gw, gb) = cpu_conv3d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                has_bias,
                params,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gw.as_slice())?,
                gb.map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                    .transpose()?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_conv3d_backward(&grad_out, &x, &w, params)?;
            let c_out = out_shape.dims()[1];
            record_meta_op();
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(w.shape, w.dtype),
                has_bias.then(|| meta::empty_output(&Shape::new(&[c_out]), x.dtype)),
            ))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            crate::dispatch_gpu_spatial_bwd::run_conv3d_backward_gpu(
                grad_out, x, w, has_bias, params,
            )
        }
    }
}

/// Dispatches 1D transposed convolution forward across CPU, OpenCL iGPU, and Meta.
pub fn run_conv_transpose1d(
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: ConvTranspose1dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), w.device(), "conv_transpose1d")?;
    if let Some(b) = bias {
        ensure_same_device(x.device(), b.device(), "conv_transpose1d")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_conv_transpose1d(cpu_pool(), x, w, bias, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_conv_transpose1d(x, w, bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let hb = bias.map(host_copy_buffer).transpose()?;
            let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
            let (shape, cpu_out) = cpu_conv_transpose1d(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                bv,
                params,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_conv_transpose1d(&x, &w, bias.as_ref(), params)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                let hb = bias.map(host_copy_buffer).transpose()?;
                let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
                cpu_conv_transpose1d(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    bv,
                    params,
                )
            })
        }
    }
}

/// Dispatches 1D transposed convolution backward across CPU, OpenCL iGPU, and Meta.
pub fn run_conv_transpose1d_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: ConvTranspose1dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), x.device(), "conv_transpose1d_backward")?;
    ensure_same_device(x.device(), w.device(), "conv_transpose1d_backward")?;
    match x.device() {
        Device::Cpu => {
            let (gx, gw, gb) =
                cpu_conv_transpose1d_backward(cpu_pool(), grad_out, x, w, has_bias, params)?;
            record_cpu_op();
            Ok((
                StorageBuffer::Cpu(gx),
                StorageBuffer::Cpu(gw),
                gb.map(StorageBuffer::Cpu),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (gx, gw, gb, cu, hit) =
                    ctx.run_conv_transpose1d_backward(grad_out, x, w, has_bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((
                    StorageBuffer::Igpu(gx),
                    StorageBuffer::Igpu(gw),
                    gb.map(StorageBuffer::Igpu),
                ));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let (gx, gw, gb) = cpu_conv_transpose1d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                has_bias,
                params,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gw.as_slice())?,
                gb.map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                    .transpose()?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_conv_transpose1d_backward(&grad_out, &x, &w, params)?;
            let c_out = out_shape.dims()[1];
            record_meta_op();
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(w.shape, w.dtype),
                has_bias.then(|| meta::empty_output(&Shape::new(&[c_out]), x.dtype)),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_pair_opt(dev, || {
                let hgo = host_copy_buffer(grad_out)?;
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                cpu_conv_transpose1d_backward(
                    cpu_pool(),
                    rebind_view(grad_out, &hgo),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    has_bias,
                    params,
                )
            })
        }
    }
}

/// Dispatches 2D transposed convolution forward across CPU, OpenCL iGPU, and Meta.
pub fn run_conv_transpose2d(
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: ConvTranspose2dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), w.device(), "conv_transpose2d")?;
    if let Some(b) = bias {
        ensure_same_device(x.device(), b.device(), "conv_transpose2d")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_conv_transpose2d(cpu_pool(), x, w, bias, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_conv_transpose2d(x, w, bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let hb = bias.map(host_copy_buffer).transpose()?;
            let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
            let (shape, cpu_out) = cpu_conv_transpose2d(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                bv,
                params,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_conv_transpose2d(&x, &w, bias.as_ref(), params)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if let Some(res) = crate::dispatch_gpu_reduce_spatial::try_run_conv_transpose2d_fwd_gpu(
                x,
                w,
                bias,
                params.stride,
                params.padding,
                params.output_padding,
                params.dilation,
                params.groups,
            ) {
                let out = res?;
                let out_shape = validate_conv_transpose2d(&x, &w, bias.as_ref(), params)?;
                return Ok((out_shape, out));
            }
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                let hb = bias.map(host_copy_buffer).transpose()?;
                let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
                cpu_conv_transpose2d(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    bv,
                    params,
                )
            })
        }
    }
}

/// Dispatches 2D transposed convolution backward across CPU, OpenCL iGPU, and Meta.
pub fn run_conv_transpose2d_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: ConvTranspose2dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), x.device(), "conv_transpose2d_backward")?;
    ensure_same_device(x.device(), w.device(), "conv_transpose2d_backward")?;
    match x.device() {
        Device::Cpu => {
            let (gx, gw, gb) =
                cpu_conv_transpose2d_backward(cpu_pool(), grad_out, x, w, has_bias, params)?;
            record_cpu_op();
            Ok((
                StorageBuffer::Cpu(gx),
                StorageBuffer::Cpu(gw),
                gb.map(StorageBuffer::Cpu),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (gx, gw, gb, cu, hit) =
                    ctx.run_conv_transpose2d_backward(grad_out, x, w, has_bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((
                    StorageBuffer::Igpu(gx),
                    StorageBuffer::Igpu(gw),
                    gb.map(StorageBuffer::Igpu),
                ));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let (gx, gw, gb) = cpu_conv_transpose2d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                has_bias,
                params,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gw.as_slice())?,
                gb.map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                    .transpose()?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_conv_transpose2d_backward(&grad_out, &x, &w, params)?;
            let c_out = out_shape.dims()[1];
            record_meta_op();
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(w.shape, w.dtype),
                has_bias.then(|| meta::empty_output(&Shape::new(&[c_out]), x.dtype)),
            ))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            crate::dispatch_gpu_spatial_bwd::run_conv_transpose2d_backward_gpu(
                grad_out, x, w, has_bias, params,
            )
        }
    }
}

/// Dispatches 3D transposed convolution forward across CPU, OpenCL iGPU, and Meta.
pub fn run_conv_transpose3d(
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: ConvTranspose3dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), w.device(), "conv_transpose3d")?;
    if let Some(b) = bias {
        ensure_same_device(x.device(), b.device(), "conv_transpose3d")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_conv_transpose3d(cpu_pool(), x, w, bias, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_conv_transpose3d(x, w, bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let hb = bias.map(host_copy_buffer).transpose()?;
            let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
            let (shape, cpu_out) = cpu_conv_transpose3d(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                bv,
                params,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_conv_transpose3d(&x, &w, bias.as_ref(), params)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                let hb = bias.map(host_copy_buffer).transpose()?;
                let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
                cpu_conv_transpose3d(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    bv,
                    params,
                )
            })
        }
    }
}

/// Dispatches 3D transposed convolution backward across CPU, OpenCL iGPU, and Meta.
pub fn run_conv_transpose3d_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: ConvTranspose3dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), x.device(), "conv_transpose3d_backward")?;
    ensure_same_device(x.device(), w.device(), "conv_transpose3d_backward")?;
    match x.device() {
        Device::Cpu => {
            let (gx, gw, gb) =
                cpu_conv_transpose3d_backward(cpu_pool(), grad_out, x, w, has_bias, params)?;
            record_cpu_op();
            Ok((
                StorageBuffer::Cpu(gx),
                StorageBuffer::Cpu(gw),
                gb.map(StorageBuffer::Cpu),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (gx, gw, gb, cu, hit) =
                    ctx.run_conv_transpose3d_backward(grad_out, x, w, has_bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((
                    StorageBuffer::Igpu(gx),
                    StorageBuffer::Igpu(gw),
                    gb.map(StorageBuffer::Igpu),
                ));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let (gx, gw, gb) = cpu_conv_transpose3d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                has_bias,
                params,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gw.as_slice())?,
                gb.map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                    .transpose()?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_conv_transpose3d_backward(&grad_out, &x, &w, params)?;
            let c_out = out_shape.dims()[1];
            record_meta_op();
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(w.shape, w.dtype),
                has_bias.then(|| meta::empty_output(&Shape::new(&[c_out]), x.dtype)),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_pair_opt(dev, || {
                let hgo = host_copy_buffer(grad_out)?;
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                cpu_conv_transpose3d_backward(
                    cpu_pool(),
                    rebind_view(grad_out, &hgo),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    has_bias,
                    params,
                )
            })
        }
    }
}
