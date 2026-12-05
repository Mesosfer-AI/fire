//! CPU convolution (`conv1d`, `conv2d`), 2D pooling (`max_pool2d`, `avg_pool2d`),
//! backward passes, and constant N-D padding (`F.pad` last-dim-first semantics).

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::{ensure_float_dtype, read_f64_at, read_i32_at, require_cpu_buf, write_f64_at};
use crate::{Conv1dParams, Conv2dParams, Pool2dParams, TensorView};

#[inline]
fn read_at_f64(
    f32_slice: Option<&[f32]>,
    bytes: &[u8],
    dtype: DType,
    idx: usize,
) -> FireResult<f64> {
    if let Some(s) = f32_slice {
        s.get(idx).copied().map(f64::from).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "conv_pool index {idx} out of bounds for length {}",
                s.len()
            ))
        })
    } else {
        read_f64_at(bytes, dtype, idx)
    }
}

fn f64_vec_to_cpu_buf(
    pool: &Arc<CpuSlabPool>,
    dtype: DType,
    vals: &[f64],
) -> FireResult<PooledCpuBuffer> {
    let mut out = pool.alloc_zeroed(vals.len() * dtype.byte_size())?;
    if vals.is_empty() {
        return Ok(out);
    }
    if dtype == DType::F32 {
        let dst = out.as_f32_mut_slice();
        for (o, &v) in dst.iter_mut().zip(vals) {
            *o = v as f32;
        }
        return Ok(out);
    }
    let out_bytes = out.as_mut_slice();
    for (idx, &v) in vals.iter().enumerate() {
        write_f64_at(out_bytes, dtype, idx, v)?;
    }
    Ok(out)
}

fn conv_output_dim(
    in_size: usize,
    kernel_size: usize,
    padding: usize,
    stride: usize,
    dilation: usize,
    op_name: &str,
) -> FireResult<usize> {
    if kernel_size == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name} kernel size must be > 0"
        )));
    }
    let eff_k = dilation
        .checked_mul(kernel_size - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("{op_name} effective kernel size overflows"))
        })?;
    let padded = padding
        .checked_mul(2)
        .and_then(|p2| in_size.checked_add(p2))
        .ok_or_else(|| FireError::InvalidArgument(format!("{op_name} padded size overflows")))?;
    if padded < eff_k {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name} padded input size {padded} is smaller than effective kernel size {eff_k}"
        )));
    }
    Ok((padded - eff_k) / stride + 1)
}

/// Validates 1D convolution inputs (`x [N, Cin, L]`, `w [Cout, Cin/groups, K]`, optional `bias [Cout]`)
/// and returns output shape `[N, Cout, Lout]`.
pub(crate) fn validate_conv1d(
    x: &TensorView<'_>,
    w: &TensorView<'_>,
    bias: Option<&TensorView<'_>>,
    params: Conv1dParams,
) -> FireResult<Shape> {
    ensure_float_dtype(x.dtype, "conv1d")?;
    if x.dtype != w.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "conv1d dtype mismatch: x={} vs weight={}",
            x.dtype, w.dtype
        )));
    }
    if let Some(b) = bias {
        if b.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "conv1d bias dtype mismatch: expected {}, got {}",
                x.dtype, b.dtype
            )));
        }
    }
    if params.stride == 0 || params.dilation == 0 || params.groups == 0 {
        return Err(FireError::InvalidArgument(format!(
            "conv1d requires stride >= 1, dilation >= 1, groups >= 1; got {params:?}"
        )));
    }
    if x.shape.rank() != 3 || w.shape.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "conv1d expects 3D input [N, Cin, L] and 3D weight [Cout, Cin/groups, K], got {} and {}",
            x.shape, w.shape
        )));
    }

    let n = x.shape.dims()[0];
    let c_in = x.shape.dims()[1];
    let l_in = x.shape.dims()[2];
    let c_out = w.shape.dims()[0];
    let w_cin = w.shape.dims()[1];
    let k = w.shape.dims()[2];

    let expected_cin = w_cin.checked_mul(params.groups).ok_or_else(|| {
        FireError::InvalidArgument("conv1d weight channels * groups overflow".into())
    })?;
    if c_in != expected_cin || c_out < params.groups || !c_out.is_multiple_of(params.groups) {
        return Err(FireError::ShapeMismatch(format!(
            "conv1d channel/groups mismatch: input={}, weight={}, groups={}",
            x.shape, w.shape, params.groups
        )));
    }
    if let Some(b) = bias {
        if b.shape.dims() != [c_out] {
            return Err(FireError::ShapeMismatch(format!(
                "conv1d bias shape {} must match [{c_out}]",
                b.shape
            )));
        }
    }

    let l_out = conv_output_dim(
        l_in,
        k,
        params.padding,
        params.stride,
        params.dilation,
        "conv1d",
    )?;
    Shape::try_new(&[n, c_out, l_out])
}

/// Executes 1D convolution forward matching `torch.nn.functional.conv1d`.
pub(crate) fn run_conv1d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: Conv1dParams,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_conv1d(&x, &w, bias.as_ref(), params)?;
    let x_buf = require_cpu_buf(&x)?;
    let w_buf = require_cpu_buf(&w)?;
    let b_buf = bias.as_ref().map(require_cpu_buf).transpose()?;

    let out_numel = out_shape.numel();
    let mut out = pool.alloc_zeroed(out_numel * x.dtype.byte_size())?;
    if out_numel == 0 {
        return Ok((out_shape, out));
    }

    let n = x.shape.dims()[0];
    let l_in = x.shape.dims()[2];
    let c_out = w.shape.dims()[0];
    let c_in_g = w.shape.dims()[1];
    let k = w.shape.dims()[2];
    let l_out = out_shape.dims()[2];
    let c_out_g = c_out / params.groups;

    let xs = x.strides.as_slice();
    let ws = w.strides.as_slice();
    let x_f32 =
        (x.dtype == DType::F32 && x_buf.len().is_multiple_of(4)).then(|| x_buf.as_f32_slice());
    let w_f32 =
        (w.dtype == DType::F32 && w_buf.len().is_multiple_of(4)).then(|| w_buf.as_f32_slice());
    let b_f32 = b_buf.and_then(|bb| {
        (x.dtype == DType::F32 && bb.len().is_multiple_of(4)).then(|| bb.as_f32_slice())
    });

    let mut bias_vals = vec![0.0f64; c_out];
    if let (Some(bv), Some(bb)) = (bias.as_ref(), b_buf) {
        let bs = bv.strides.as_slice()[0];
        for (oc, slot) in bias_vals.iter_mut().enumerate() {
            *slot = read_at_f64(b_f32, bb.as_slice(), bv.dtype, bv.offset + oc * bs)?;
        }
    }

    for ni in 0..n {
        let x_n = x.offset + ni * xs[0];
        for g in 0..params.groups {
            let ic_base = g * c_in_g;
            let oc_base = g * c_out_g;
            for oc_l in 0..c_out_g {
                let oc = oc_base + oc_l;
                let w_oc = w.offset + oc * ws[0];
                let b_val = bias_vals[oc];
                let out_noc = (ni * c_out + oc) * l_out;
                for ol in 0..l_out {
                    let ol_s = ol * params.stride;
                    let mut acc = b_val;
                    for ic_l in 0..c_in_g {
                        let x_nic = x_n + (ic_base + ic_l) * xs[1];
                        let w_oc_ic = w_oc + ic_l * ws[1];
                        for kl in 0..k {
                            let pos = ol_s + kl * params.dilation;
                            if pos < params.padding {
                                continue;
                            }
                            let il = pos - params.padding;
                            if il >= l_in {
                                continue;
                            }
                            let xv =
                                read_at_f64(x_f32, x_buf.as_slice(), x.dtype, x_nic + il * xs[2])?;
                            let wv = read_at_f64(
                                w_f32,
                                w_buf.as_slice(),
                                w.dtype,
                                w_oc_ic + kl * ws[2],
                            )?;
                            acc += xv * wv;
                        }
                    }
                    if x.dtype == DType::F32 {
                        out.as_f32_mut_slice()[out_noc + ol] = acc as f32;
                    } else {
                        write_f64_at(out.as_mut_slice(), x.dtype, out_noc + ol, acc)?;
                    }
                }
            }
        }
    }

    Ok((out_shape, out))
}

/// Validates 1D convolution backward inputs and returns the expected `grad_out` shape `[N, Cout, Lout]`.
pub(crate) fn validate_conv1d_backward(
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    w: &TensorView<'_>,
    params: Conv1dParams,
) -> FireResult<Shape> {
    let expected_out = validate_conv1d(x, w, None, params)?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "conv1d_backward grad_out dtype mismatch: expected {}, got {}",
            x.dtype, grad_out.dtype
        )));
    }
    if grad_out.shape != &expected_out {
        return Err(FireError::ShapeMismatch(format!(
            "conv1d_backward grad_out shape {} does not match expected {expected_out}",
            grad_out.shape
        )));
    }
    Ok(expected_out)
}

/// Executes 1D convolution backward returning `(grad_x, grad_w, Option<grad_bias>)`.
pub(crate) fn run_conv1d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: Conv1dParams,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, Option<PooledCpuBuffer>)> {
    let expected_out = validate_conv1d_backward(&grad_out, &x, &w, params)?;

    let go_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let w_buf = require_cpu_buf(&w)?;

    let n = x.shape.dims()[0];
    let c_in = x.shape.dims()[1];
    let l_in = x.shape.dims()[2];
    let c_out = w.shape.dims()[0];
    let c_in_g = w.shape.dims()[1];
    let k = w.shape.dims()[2];
    let l_out = expected_out.dims()[2];
    let c_out_g = c_out / params.groups;

    let mut gx_acc = vec![0.0f64; x.shape.numel()];
    let mut gw_acc = vec![0.0f64; w.shape.numel()];
    let mut gb_acc = has_bias.then(|| vec![0.0f64; c_out]);

    let gos = grad_out.strides.as_slice();
    let xs = x.strides.as_slice();
    let ws = w.strides.as_slice();
    let go_f32 = (grad_out.dtype == DType::F32 && go_buf.len().is_multiple_of(4))
        .then(|| go_buf.as_f32_slice());
    let x_f32 =
        (x.dtype == DType::F32 && x_buf.len().is_multiple_of(4)).then(|| x_buf.as_f32_slice());
    let w_f32 =
        (w.dtype == DType::F32 && w_buf.len().is_multiple_of(4)).then(|| w_buf.as_f32_slice());

    for ni in 0..n {
        let go_n = grad_out.offset + ni * gos[0];
        let x_n = x.offset + ni * xs[0];
        for g in 0..params.groups {
            let ic_base = g * c_in_g;
            let oc_base = g * c_out_g;
            for oc_l in 0..c_out_g {
                let oc = oc_base + oc_l;
                let go_noc = go_n + oc * gos[1];
                let w_oc = w.offset + oc * ws[0];
                for ol in 0..l_out {
                    let go_v = read_at_f64(
                        go_f32,
                        go_buf.as_slice(),
                        grad_out.dtype,
                        go_noc + ol * gos[2],
                    )?;
                    if let Some(gb) = gb_acc.as_mut() {
                        gb[oc] += go_v;
                    }
                    let ol_s = ol * params.stride;
                    for ic_l in 0..c_in_g {
                        let ic = ic_base + ic_l;
                        let x_nic = x_n + ic * xs[1];
                        let w_oc_ic = w_oc + ic_l * ws[1];
                        let gx_nic = (ni * c_in + ic) * l_in;
                        let gw_oc_ic = (oc * c_in_g + ic_l) * k;
                        for kl in 0..k {
                            let pos = ol_s + kl * params.dilation;
                            if pos < params.padding {
                                continue;
                            }
                            let il = pos - params.padding;
                            if il >= l_in {
                                continue;
                            }
                            let xv =
                                read_at_f64(x_f32, x_buf.as_slice(), x.dtype, x_nic + il * xs[2])?;
                            let wv = read_at_f64(
                                w_f32,
                                w_buf.as_slice(),
                                w.dtype,
                                w_oc_ic + kl * ws[2],
                            )?;
                            gx_acc[gx_nic + il] += go_v * wv;
                            gw_acc[gw_oc_ic + kl] += go_v * xv;
                        }
                    }
                }
            }
        }
    }

    let gx = f64_vec_to_cpu_buf(pool, x.dtype, &gx_acc)?;
    let gw = f64_vec_to_cpu_buf(pool, w.dtype, &gw_acc)?;
    let gb = match gb_acc {
        Some(vals) => Some(f64_vec_to_cpu_buf(pool, x.dtype, &vals)?),
        None => None,
    };
    Ok((gx, gw, gb))
}

/// Validates 2D convolution inputs (`x [N, Cin, H, W]`, `w [Cout, Cin/groups, KH, KW]`, optional `bias [Cout]`)
/// and returns output shape `[N, Cout, Hout, Wout]`.
pub(crate) fn validate_conv2d(
    x: &TensorView<'_>,
    w: &TensorView<'_>,
    bias: Option<&TensorView<'_>>,
    params: Conv2dParams,
) -> FireResult<Shape> {
    ensure_float_dtype(x.dtype, "conv2d")?;
    if x.dtype != w.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "conv2d dtype mismatch: x={} vs weight={}",
            x.dtype, w.dtype
        )));
    }
    if let Some(b) = bias {
        if b.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "conv2d bias dtype mismatch: expected {}, got {}",
                x.dtype, b.dtype
            )));
        }
    }
    if params.stride[0] == 0
        || params.stride[1] == 0
        || params.dilation[0] == 0
        || params.dilation[1] == 0
        || params.groups == 0
    {
        return Err(FireError::InvalidArgument(format!(
            "conv2d requires stride >= 1, dilation >= 1, groups >= 1; got {params:?}"
        )));
    }
    if x.shape.rank() != 4 || w.shape.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "conv2d expects 4D input [N, Cin, H, W] and 4D weight [Cout, Cin/groups, KH, KW], got {} and {}",
            x.shape, w.shape
        )));
    }

    let n = x.shape.dims()[0];
    let c_in = x.shape.dims()[1];
    let h_in = x.shape.dims()[2];
    let w_in = x.shape.dims()[3];
    let c_out = w.shape.dims()[0];
    let w_cin = w.shape.dims()[1];
    let kh = w.shape.dims()[2];
    let kw = w.shape.dims()[3];

    let expected_cin = w_cin.checked_mul(params.groups).ok_or_else(|| {
        FireError::InvalidArgument("conv2d weight channels * groups overflow".into())
    })?;
    if c_in != expected_cin || c_out < params.groups || !c_out.is_multiple_of(params.groups) {
        return Err(FireError::ShapeMismatch(format!(
            "conv2d channel/groups mismatch: input={}, weight={}, groups={}",
            x.shape, w.shape, params.groups
        )));
    }
    if let Some(b) = bias {
        if b.shape.dims() != [c_out] {
            return Err(FireError::ShapeMismatch(format!(
                "conv2d bias shape {} must match [{c_out}]",
                b.shape
            )));
        }
    }

    let h_out = conv_output_dim(
        h_in,
        kh,
        params.padding[0],
        params.stride[0],
        params.dilation[0],
        "conv2d",
    )?;
    let w_out = conv_output_dim(
        w_in,
        kw,
        params.padding[1],
        params.stride[1],
        params.dilation[1],
        "conv2d",
    )?;
    Shape::try_new(&[n, c_out, h_out, w_out])
}

/// Executes 2D convolution forward matching `torch.nn.functional.conv2d`.
pub(crate) fn run_conv2d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: Conv2dParams,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_conv2d(&x, &w, bias.as_ref(), params)?;
    let x_buf = require_cpu_buf(&x)?;
    let w_buf = require_cpu_buf(&w)?;
    let b_buf = bias.as_ref().map(require_cpu_buf).transpose()?;

    let out_numel = out_shape.numel();
    let mut out = pool.alloc_zeroed(out_numel * x.dtype.byte_size())?;
    if out_numel == 0 {
        return Ok((out_shape, out));
    }

    let n = x.shape.dims()[0];
    let h_in = x.shape.dims()[2];
    let w_in = x.shape.dims()[3];
    let c_out = w.shape.dims()[0];
    let c_in_g = w.shape.dims()[1];
    let kh = w.shape.dims()[2];
    let kw = w.shape.dims()[3];
    let h_out = out_shape.dims()[2];
    let w_out = out_shape.dims()[3];
    let c_out_g = c_out / params.groups;

    let [sh, sw] = params.stride;
    let [ph, pw] = params.padding;
    let [dh, dw] = params.dilation;

    let xs = x.strides.as_slice();
    let ws = w.strides.as_slice();
    let x_f32 =
        (x.dtype == DType::F32 && x_buf.len().is_multiple_of(4)).then(|| x_buf.as_f32_slice());
    let w_f32 =
        (w.dtype == DType::F32 && w_buf.len().is_multiple_of(4)).then(|| w_buf.as_f32_slice());
    let b_f32 = b_buf.and_then(|bb| {
        (x.dtype == DType::F32 && bb.len().is_multiple_of(4)).then(|| bb.as_f32_slice())
    });

    let mut bias_vals = vec![0.0f64; c_out];
    if let (Some(bv), Some(bb)) = (bias.as_ref(), b_buf) {
        let bs = bv.strides.as_slice()[0];
        for (oc, slot) in bias_vals.iter_mut().enumerate() {
            *slot = read_at_f64(b_f32, bb.as_slice(), bv.dtype, bv.offset + oc * bs)?;
        }
    }

    for ni in 0..n {
        let x_n = x.offset + ni * xs[0];
        for g in 0..params.groups {
            let ic_base = g * c_in_g;
            let oc_base = g * c_out_g;
            for oc_l in 0..c_out_g {
                let oc = oc_base + oc_l;
                let w_oc = w.offset + oc * ws[0];
                let b_val = bias_vals[oc];
                let out_noc = (ni * c_out + oc) * h_out * w_out;
                for oh in 0..h_out {
                    let oh_s = oh * sh;
                    for ow in 0..w_out {
                        let ow_s = ow * sw;
                        let mut acc = b_val;
                        for ic_l in 0..c_in_g {
                            let x_nic = x_n + (ic_base + ic_l) * xs[1];
                            let w_oc_ic = w_oc + ic_l * ws[1];
                            for kh_i in 0..kh {
                                let pos_h = oh_s + kh_i * dh;
                                if pos_h < ph {
                                    continue;
                                }
                                let ih = pos_h - ph;
                                if ih >= h_in {
                                    continue;
                                }
                                let x_row = x_nic + ih * xs[2];
                                let w_row = w_oc_ic + kh_i * ws[2];
                                for kw_i in 0..kw {
                                    let pos_w = ow_s + kw_i * dw;
                                    if pos_w < pw {
                                        continue;
                                    }
                                    let iw = pos_w - pw;
                                    if iw >= w_in {
                                        continue;
                                    }
                                    let xv = read_at_f64(
                                        x_f32,
                                        x_buf.as_slice(),
                                        x.dtype,
                                        x_row + iw * xs[3],
                                    )?;
                                    let wv = read_at_f64(
                                        w_f32,
                                        w_buf.as_slice(),
                                        w.dtype,
                                        w_row + kw_i * ws[3],
                                    )?;
                                    acc += xv * wv;
                                }
                            }
                        }
                        let out_idx = out_noc + oh * w_out + ow;
                        if x.dtype == DType::F32 {
                            out.as_f32_mut_slice()[out_idx] = acc as f32;
                        } else {
                            write_f64_at(out.as_mut_slice(), x.dtype, out_idx, acc)?;
                        }
                    }
                }
            }
        }
    }

    Ok((out_shape, out))
}

/// Validates 2D convolution backward inputs and returns the expected `grad_out` shape `[N, Cout, Hout, Wout]`.
pub(crate) fn validate_conv2d_backward(
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    w: &TensorView<'_>,
    params: Conv2dParams,
) -> FireResult<Shape> {
    let expected_out = validate_conv2d(x, w, None, params)?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "conv2d_backward grad_out dtype mismatch: expected {}, got {}",
            x.dtype, grad_out.dtype
        )));
    }
    if grad_out.shape != &expected_out {
        return Err(FireError::ShapeMismatch(format!(
            "conv2d_backward grad_out shape {} does not match expected {expected_out}",
            grad_out.shape
        )));
    }
    Ok(expected_out)
}

/// Executes 2D convolution backward returning `(grad_x, grad_w, Option<grad_bias>)`.
pub(crate) fn run_conv2d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: Conv2dParams,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, Option<PooledCpuBuffer>)> {
    let expected_out = validate_conv2d_backward(&grad_out, &x, &w, params)?;

    let go_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let w_buf = require_cpu_buf(&w)?;

    let n = x.shape.dims()[0];
    let c_in = x.shape.dims()[1];
    let h_in = x.shape.dims()[2];
    let w_in = x.shape.dims()[3];
    let c_out = w.shape.dims()[0];
    let c_in_g = w.shape.dims()[1];
    let kh = w.shape.dims()[2];
    let kw = w.shape.dims()[3];
    let h_out = expected_out.dims()[2];
    let w_out = expected_out.dims()[3];
    let c_out_g = c_out / params.groups;

    let [sh, sw] = params.stride;
    let [ph, pw] = params.padding;
    let [dh, dw] = params.dilation;

    let mut gx_acc = vec![0.0f64; x.shape.numel()];
    let mut gw_acc = vec![0.0f64; w.shape.numel()];
    let mut gb_acc = has_bias.then(|| vec![0.0f64; c_out]);

    let gos = grad_out.strides.as_slice();
    let xs = x.strides.as_slice();
    let ws = w.strides.as_slice();
    let go_f32 = (grad_out.dtype == DType::F32 && go_buf.len().is_multiple_of(4))
        .then(|| go_buf.as_f32_slice());
    let x_f32 =
        (x.dtype == DType::F32 && x_buf.len().is_multiple_of(4)).then(|| x_buf.as_f32_slice());
    let w_f32 =
        (w.dtype == DType::F32 && w_buf.len().is_multiple_of(4)).then(|| w_buf.as_f32_slice());

    for ni in 0..n {
        let go_n = grad_out.offset + ni * gos[0];
        let x_n = x.offset + ni * xs[0];
        for g in 0..params.groups {
            let ic_base = g * c_in_g;
            let oc_base = g * c_out_g;
            for oc_l in 0..c_out_g {
                let oc = oc_base + oc_l;
                let go_noc = go_n + oc * gos[1];
                let w_oc = w.offset + oc * ws[0];
                for oh in 0..h_out {
                    let go_row = go_noc + oh * gos[2];
                    let oh_s = oh * sh;
                    for ow in 0..w_out {
                        let go_v = read_at_f64(
                            go_f32,
                            go_buf.as_slice(),
                            grad_out.dtype,
                            go_row + ow * gos[3],
                        )?;
                        if let Some(gb) = gb_acc.as_mut() {
                            gb[oc] += go_v;
                        }
                        let ow_s = ow * sw;
                        for ic_l in 0..c_in_g {
                            let ic = ic_base + ic_l;
                            let x_nic = x_n + ic * xs[1];
                            let w_oc_ic = w_oc + ic_l * ws[1];
                            let gx_nic = (ni * c_in + ic) * h_in * w_in;
                            let gw_oc_ic = (oc * c_in_g + ic_l) * kh * kw;
                            for kh_i in 0..kh {
                                let pos_h = oh_s + kh_i * dh;
                                if pos_h < ph {
                                    continue;
                                }
                                let ih = pos_h - ph;
                                if ih >= h_in {
                                    continue;
                                }
                                let x_row = x_nic + ih * xs[2];
                                let w_row = w_oc_ic + kh_i * ws[2];
                                let gx_row = gx_nic + ih * w_in;
                                let gw_row = gw_oc_ic + kh_i * kw;
                                for kw_i in 0..kw {
                                    let pos_w = ow_s + kw_i * dw;
                                    if pos_w < pw {
                                        continue;
                                    }
                                    let iw = pos_w - pw;
                                    if iw >= w_in {
                                        continue;
                                    }
                                    let xv = read_at_f64(
                                        x_f32,
                                        x_buf.as_slice(),
                                        x.dtype,
                                        x_row + iw * xs[3],
                                    )?;
                                    let wv = read_at_f64(
                                        w_f32,
                                        w_buf.as_slice(),
                                        w.dtype,
                                        w_row + kw_i * ws[3],
                                    )?;
                                    gx_acc[gx_row + iw] += go_v * wv;
                                    gw_acc[gw_row + kw_i] += go_v * xv;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let gx = f64_vec_to_cpu_buf(pool, x.dtype, &gx_acc)?;
    let gw = f64_vec_to_cpu_buf(pool, w.dtype, &gw_acc)?;
    let gb = match gb_acc {
        Some(vals) => Some(f64_vec_to_cpu_buf(pool, x.dtype, &vals)?),
        None => None,
    };
    Ok((gx, gw, gb))
}

pub(crate) fn validate_pool2d_shape(in_shape: &Shape, params: Pool2dParams) -> FireResult<Shape> {
    if in_shape.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "pool2d expects 4D [N, C, H, W] input, got {in_shape}"
        )));
    }
    let [kh, kw] = params.kernel_size;
    let [sh, sw] = params.stride;
    let [ph, pw] = params.padding;
    if kh == 0 || kw == 0 || sh == 0 || sw == 0 {
        return Err(FireError::InvalidArgument(format!(
            "pool2d requires kernel_size >= 1 and stride >= 1, got {params:?}"
        )));
    }
    if ph > kh / 2 || pw > kw / 2 {
        return Err(FireError::InvalidArgument(format!(
            "pad should be at most half of kernel size, got pad={:?} and kernel_size={:?}",
            params.padding, params.kernel_size
        )));
    }

    let n = in_shape.dims()[0];
    let c = in_shape.dims()[1];
    let h_in = in_shape.dims()[2];
    let w_in = in_shape.dims()[3];
    if c == 0 || h_in == 0 || w_in == 0 {
        return Err(FireError::InvalidArgument(format!(
            "pool2d requires non-zero channel and spatial dimensions [N, C>0, H>0, W>0], got {in_shape}"
        )));
    }

    let padded_h = ph
        .checked_mul(2)
        .and_then(|p2| h_in.checked_add(p2))
        .ok_or_else(|| FireError::InvalidArgument("pool2d padded height overflows".into()))?;
    let padded_w = pw
        .checked_mul(2)
        .and_then(|p2| w_in.checked_add(p2))
        .ok_or_else(|| FireError::InvalidArgument("pool2d padded width overflows".into()))?;
    if padded_h < kh || padded_w < kw {
        return Err(FireError::InvalidArgument(format!(
            "pool2d padded input ({padded_h}, {padded_w}) is smaller than kernel ({kh}, {kw})"
        )));
    }

    let h_out = (padded_h - kh) / sh + 1;
    let w_out = (padded_w - kw) / sw + 1;
    Shape::try_new(&[n, c, h_out, w_out])
}

/// Validates 2D pooling input (`[N, C, H, W]`) and parameters (`pad <= kernel_size / 2`).
pub(crate) fn validate_pool2d(x: &TensorView<'_>, params: Pool2dParams) -> FireResult<Shape> {
    ensure_float_dtype(x.dtype, "pool2d")?;
    validate_pool2d_shape(x.shape, params)
}

/// Executes 2D max pooling returning `(shape, values, i32_flat_hw_indices)`.
///
/// Padding is treated as `-inf`, ties select the first maximum in row-major `(ih, iw)` order,
/// and indices store `ih * w_in + iw` as `i32`.
pub(crate) fn run_max_pool2d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    params: Pool2dParams,
) -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)> {
    let out_shape = validate_pool2d(&x, params)?;
    let x_buf = require_cpu_buf(&x)?;

    let out_numel = out_shape.numel();
    let mut vals = pool.alloc_zeroed(out_numel * x.dtype.byte_size())?;
    let mut idxs = pool.alloc_zeroed(out_numel * DType::I32.byte_size())?;
    if out_numel == 0 {
        return Ok((out_shape, vals, idxs));
    }

    let n = x.shape.dims()[0];
    let c = x.shape.dims()[1];
    let h_in = x.shape.dims()[2];
    let w_in = x.shape.dims()[3];
    let h_out = out_shape.dims()[2];
    let w_out = out_shape.dims()[3];
    let [kh, kw] = params.kernel_size;
    let [sh, sw] = params.stride;
    let [ph, pw] = params.padding;

    let xs = x.strides.as_slice();
    let x_f32 =
        (x.dtype == DType::F32 && x_buf.len().is_multiple_of(4)).then(|| x_buf.as_f32_slice());

    for ni in 0..n {
        let x_n = x.offset + ni * xs[0];
        for ci in 0..c {
            let x_nc = x_n + ci * xs[1];
            let out_nc = (ni * c + ci) * h_out * w_out;
            for oh in 0..h_out {
                let ih0_raw = (oh * sh) as i128 - ph as i128;
                let ih0 = ih0_raw.max(0) as usize;
                let ih1 = (ih0_raw + kh as i128).min(h_in as i128).max(0) as usize;
                for ow in 0..w_out {
                    let iw0_raw = (ow * sw) as i128 - pw as i128;
                    let iw0 = iw0_raw.max(0) as usize;
                    let iw1 = (iw0_raw + kw as i128).min(w_in as i128).max(0) as usize;

                    let mut best_val = f64::NEG_INFINITY;
                    let mut best_idx = (ih0 * w_in + iw0) as i32;
                    let mut first = true;

                    'window: for ih in ih0..ih1 {
                        let x_row = x_nc + ih * xs[2];
                        for iw in iw0..iw1 {
                            let v =
                                read_at_f64(x_f32, x_buf.as_slice(), x.dtype, x_row + iw * xs[3])?;
                            let flat_hw = (ih * w_in + iw) as i32;
                            if first {
                                best_val = v;
                                best_idx = flat_hw;
                                first = false;
                                if v.is_nan() {
                                    break 'window;
                                }
                            } else if v.is_nan() {
                                best_val = v;
                                best_idx = flat_hw;
                                break 'window;
                            } else if v > best_val {
                                best_val = v;
                                best_idx = flat_hw;
                            }
                        }
                    }

                    let out_idx = out_nc + oh * w_out + ow;
                    if x.dtype == DType::F32 {
                        vals.as_f32_mut_slice()[out_idx] = best_val as f32;
                    } else {
                        write_f64_at(vals.as_mut_slice(), x.dtype, out_idx, best_val)?;
                    }
                    idxs.as_i32_mut_slice()[out_idx] = best_idx;
                }
            }
        }
    }

    Ok((out_shape, vals, idxs))
}

/// Validates 2D max pooling backward inputs (`grad_out`, `indices`, 4D `in_shape`, `dtype`).
pub(crate) fn validate_max_pool2d_backward(
    grad_out: &TensorView<'_>,
    indices: &TensorView<'_>,
    in_shape: &Shape,
    dtype: DType,
) -> FireResult<()> {
    ensure_float_dtype(dtype, "max_pool2d_backward")?;
    if grad_out.dtype != dtype {
        return Err(FireError::DTypeMismatch(format!(
            "max_pool2d_backward grad_out dtype mismatch: expected {dtype}, got {}",
            grad_out.dtype
        )));
    }
    if indices.dtype != DType::I32 {
        return Err(FireError::DTypeMismatch(format!(
            "max_pool2d_backward indices must be I32, got {}",
            indices.dtype
        )));
    }
    if in_shape.rank() != 4 || grad_out.shape.rank() != 4 || indices.shape != grad_out.shape {
        return Err(FireError::ShapeMismatch(format!(
            "max_pool2d_backward shape mismatch: in_shape={in_shape}, grad_out={}, indices={}",
            grad_out.shape, indices.shape
        )));
    }
    let n = in_shape.dims()[0];
    let c = in_shape.dims()[1];
    if grad_out.shape.dims()[0] != n || grad_out.shape.dims()[1] != c {
        return Err(FireError::ShapeMismatch(format!(
            "max_pool2d_backward batch/channel mismatch: in_shape={in_shape}, grad_out={}",
            grad_out.shape
        )));
    }
    Ok(())
}

/// Executes 2D max pooling backward scattering `grad_out` into `in_shape` via `i32` flat `(ih*w_in+iw)` indices.
pub(crate) fn run_max_pool2d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
    dtype: DType,
) -> FireResult<PooledCpuBuffer> {
    validate_max_pool2d_backward(&grad_out, &indices, in_shape, dtype)?;

    let n = in_shape.dims()[0];
    let c = in_shape.dims()[1];
    let h_in = in_shape.dims()[2];
    let w_in = in_shape.dims()[3];
    let h_out = grad_out.shape.dims()[2];
    let w_out = grad_out.shape.dims()[3];

    let go_buf = require_cpu_buf(&grad_out)?;
    let idx_buf = require_cpu_buf(&indices)?;
    let hw_in = h_in * w_in;
    let mut grad_in = vec![0.0f64; in_shape.numel()];

    let gos = grad_out.strides.as_slice();
    let is = indices.strides.as_slice();
    let go_f32 =
        (dtype == DType::F32 && go_buf.len().is_multiple_of(4)).then(|| go_buf.as_f32_slice());

    for ni in 0..n {
        let go_n = grad_out.offset + ni * gos[0];
        let i_n = indices.offset + ni * is[0];
        for ci in 0..c {
            let go_nc = go_n + ci * gos[1];
            let i_nc = i_n + ci * is[1];
            let in_nc = (ni * c + ci) * hw_in;
            for oh in 0..h_out {
                let go_row = go_nc + oh * gos[2];
                let i_row = i_nc + oh * is[2];
                for ow in 0..w_out {
                    let flat_hw = read_i32_at(idx_buf.as_slice(), i_row + ow * is[3])?;
                    if flat_hw < 0 || (flat_hw as usize) >= hw_in {
                        return Err(FireError::OutOfBounds(format!(
                            "max_pool2d_backward index {flat_hw} out of bounds for H*W={hw_in}"
                        )));
                    }
                    let g = read_at_f64(go_f32, go_buf.as_slice(), dtype, go_row + ow * gos[3])?;
                    grad_in[in_nc + flat_hw as usize] += g;
                }
            }
        }
    }

    f64_vec_to_cpu_buf(pool, dtype, &grad_in)
}

/// Executes 2D average pooling forward matching PyTorch `torch.nn.functional.avg_pool2d`
/// including exact `count_include_pad` divisor semantics.
pub(crate) fn run_avg_pool2d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    params: Pool2dParams,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_pool2d(&x, params)?;
    let x_buf = require_cpu_buf(&x)?;

    let out_numel = out_shape.numel();
    let mut out = pool.alloc_zeroed(out_numel * x.dtype.byte_size())?;
    if out_numel == 0 {
        return Ok((out_shape, out));
    }

    let n = x.shape.dims()[0];
    let c = x.shape.dims()[1];
    let h_in = x.shape.dims()[2];
    let w_in = x.shape.dims()[3];
    let h_out = out_shape.dims()[2];
    let w_out = out_shape.dims()[3];
    let [kh, kw] = params.kernel_size;
    let [sh, sw] = params.stride;
    let [ph, pw] = params.padding;

    let xs = x.strides.as_slice();
    let x_f32 =
        (x.dtype == DType::F32 && x_buf.len().is_multiple_of(4)).then(|| x_buf.as_f32_slice());

    for ni in 0..n {
        let x_n = x.offset + ni * xs[0];
        for ci in 0..c {
            let x_nc = x_n + ci * xs[1];
            let out_nc = (ni * c + ci) * h_out * w_out;
            for oh in 0..h_out {
                let ih0_raw = (oh * sh) as i128 - ph as i128;
                let ih1_raw = (ih0_raw + kh as i128).min((h_in + ph) as i128);
                let ih0 = ih0_raw.max(0) as usize;
                let ih1 = ih1_raw.min(h_in as i128).max(0) as usize;
                for ow in 0..w_out {
                    let iw0_raw = (ow * sw) as i128 - pw as i128;
                    let iw1_raw = (iw0_raw + kw as i128).min((w_in + pw) as i128);
                    let pool_size = ((ih1_raw - ih0_raw) * (iw1_raw - iw0_raw)) as usize;
                    let iw0 = iw0_raw.max(0) as usize;
                    let iw1 = iw1_raw.min(w_in as i128).max(0) as usize;

                    let val = if ih0 >= ih1 || iw0 >= iw1 {
                        0.0f64
                    } else {
                        let divide_factor = if params.count_include_pad {
                            pool_size
                        } else {
                            (ih1 - ih0) * (iw1 - iw0)
                        };
                        let mut sum = 0.0f64;
                        for ih in ih0..ih1 {
                            let x_row = x_nc + ih * xs[2];
                            for iw in iw0..iw1 {
                                sum += read_at_f64(
                                    x_f32,
                                    x_buf.as_slice(),
                                    x.dtype,
                                    x_row + iw * xs[3],
                                )?;
                            }
                        }
                        sum / divide_factor as f64
                    };

                    let out_idx = out_nc + oh * w_out + ow;
                    if x.dtype == DType::F32 {
                        out.as_f32_mut_slice()[out_idx] = val as f32;
                    } else {
                        write_f64_at(out.as_mut_slice(), x.dtype, out_idx, val)?;
                    }
                }
            }
        }
    }

    Ok((out_shape, out))
}

/// Validates 2D average pooling backward inputs and returns the expected `grad_out` shape.
pub(crate) fn validate_avg_pool2d_backward(
    grad_out: &TensorView<'_>,
    in_shape: &Shape,
    params: Pool2dParams,
) -> FireResult<Shape> {
    ensure_float_dtype(grad_out.dtype, "avg_pool2d_backward")?;
    let expected_out = validate_pool2d_shape(in_shape, params)?;
    if grad_out.shape != &expected_out {
        return Err(FireError::ShapeMismatch(format!(
            "avg_pool2d_backward grad_out shape {} does not match expected {expected_out}",
            grad_out.shape
        )));
    }
    Ok(expected_out)
}

/// Executes 2D average pooling backward matching PyTorch `avg_pool2d_backward`.
pub(crate) fn run_avg_pool2d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    params: Pool2dParams,
) -> FireResult<PooledCpuBuffer> {
    let expected_out = validate_avg_pool2d_backward(&grad_out, in_shape, params)?;

    let go_buf = require_cpu_buf(&grad_out)?;
    let n = in_shape.dims()[0];
    let c = in_shape.dims()[1];
    let h_in = in_shape.dims()[2];
    let w_in = in_shape.dims()[3];
    let h_out = expected_out.dims()[2];
    let w_out = expected_out.dims()[3];
    let [kh, kw] = params.kernel_size;
    let [sh, sw] = params.stride;
    let [ph, pw] = params.padding;

    let mut grad_in = vec![0.0f64; in_shape.numel()];
    let gos = grad_out.strides.as_slice();
    let go_f32 = (grad_out.dtype == DType::F32 && go_buf.len().is_multiple_of(4))
        .then(|| go_buf.as_f32_slice());

    for ni in 0..n {
        let go_n = grad_out.offset + ni * gos[0];
        for ci in 0..c {
            let go_nc = go_n + ci * gos[1];
            let in_nc = (ni * c + ci) * h_in * w_in;
            for oh in 0..h_out {
                let go_row = go_nc + oh * gos[2];
                let ih0_raw = (oh * sh) as i128 - ph as i128;
                let ih1_raw = (ih0_raw + kh as i128).min((h_in + ph) as i128);
                let ih0 = ih0_raw.max(0) as usize;
                let ih1 = ih1_raw.min(h_in as i128).max(0) as usize;
                for ow in 0..w_out {
                    let iw0_raw = (ow * sw) as i128 - pw as i128;
                    let iw1_raw = (iw0_raw + kw as i128).min((w_in + pw) as i128);
                    let pool_size = ((ih1_raw - ih0_raw) * (iw1_raw - iw0_raw)) as usize;
                    let iw0 = iw0_raw.max(0) as usize;
                    let iw1 = iw1_raw.min(w_in as i128).max(0) as usize;
                    if ih0 >= ih1 || iw0 >= iw1 {
                        continue;
                    }
                    let divide_factor = if params.count_include_pad {
                        pool_size
                    } else {
                        (ih1 - ih0) * (iw1 - iw0)
                    };
                    let go_v = read_at_f64(
                        go_f32,
                        go_buf.as_slice(),
                        grad_out.dtype,
                        go_row + ow * gos[3],
                    )?;
                    let grad_delta = go_v / divide_factor as f64;
                    for ih in ih0..ih1 {
                        let in_row = in_nc + ih * w_in;
                        for iw in iw0..iw1 {
                            grad_in[in_row + iw] += grad_delta;
                        }
                    }
                }
            }
        }
    }

    f64_vec_to_cpu_buf(pool, grad_out.dtype, &grad_in)
}

/// Validates constant N-D padding (PyTorch `F.pad` last-dim-first pairs) supporting both
/// positive padding and negative cropping, returning the resulting output shape.
pub(crate) fn validate_pad(x: &TensorView<'_>, pad: &[isize]) -> FireResult<Shape> {
    if !pad.len().is_multiple_of(2) {
        return Err(FireError::InvalidArgument(format!(
            "Length of pad must be even, got {}",
            pad.len()
        )));
    }
    let l_pad = pad.len() / 2;
    let rank = x.shape.rank();
    if l_pad > rank {
        return Err(FireError::InvalidArgument(format!(
            "Padding length {} exceeds twice input rank {rank}",
            pad.len()
        )));
    }

    let l_diff = rank - l_pad;
    let in_dims = x.shape.dims();
    let mut out_dims = Vec::with_capacity(rank);
    out_dims.extend_from_slice(&in_dims[..l_diff]);

    for (d, &in_dim) in in_dims.iter().enumerate().skip(l_diff) {
        let pad_idx = 2 * (rank - 1 - d);
        let left = pad[pad_idx] as i128;
        let right = pad[pad_idx + 1] as i128;
        let in_sz = in_dim as i128;
        let crop_l = (-left).max(0);
        let crop_r = (-right).max(0);
        if in_sz - crop_l - crop_r < 0 {
            return Err(FireError::InvalidArgument(format!(
                "Negative padding ({left}, {right}) exceeds input size {in_sz} on dim {d}"
            )));
        }
        let new_dim = in_sz + left + right;
        if new_dim < 0 || new_dim > usize::MAX as i128 {
            return Err(FireError::InvalidArgument(format!(
                "Padded dimension {new_dim} on dim {d} is out of valid range"
            )));
        }
        out_dims.push(new_dim as usize);
    }

    Shape::try_new(&out_dims)
}

/// Executes constant N-D padding / negative cropping matching PyTorch `F.pad(..., mode="constant")`.
pub(crate) fn run_pad(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    pad: &[isize],
    value: f64,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    ensure_float_dtype(x.dtype, "pad")?;
    let out_shape = validate_pad(&x, pad)?;
    let src_buf = require_cpu_buf(&x)?;

    let out_numel = out_shape.numel();
    let elem_size = x.dtype.byte_size();
    let mut out = pool.alloc_zeroed(out_numel * elem_size)?;
    if out_numel == 0 {
        return Ok((out_shape, out));
    }

    // Fill output with constant value (alloc_zeroed already initialized +0.0 bits).
    if value.to_bits() != 0 {
        if x.dtype == DType::F32 {
            out.as_f32_mut_slice().fill(value as f32);
        } else {
            let out_bytes = out.as_mut_slice();
            for flat in 0..out_numel {
                write_f64_at(out_bytes, x.dtype, flat, value)?;
            }
        }
    }

    let rank = x.shape.rank();
    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();

    if rank == 0 {
        let s_start = x
            .offset
            .checked_mul(elem_size)
            .ok_or_else(|| FireError::OutOfBounds("pad scalar offset overflow".into()))?;
        let s_end = s_start + elem_size;
        if s_end > src_bytes.len() {
            return Err(FireError::OutOfBounds(format!(
                "pad scalar offset {} exceeds storage length {}",
                x.offset,
                src_bytes.len()
            )));
        }
        dst_bytes[..elem_size].copy_from_slice(&src_bytes[s_start..s_end]);
        return Ok((out_shape, out));
    }

    let l_pad = pad.len() / 2;
    let l_diff = rank - l_pad;
    let in_dims = x.shape.dims();
    let in_strides = x.strides.as_slice();
    let out_strides_obj = Strides::contiguous(&out_shape);
    let out_strides = out_strides_obj.as_slice();

    let mut in_starts = vec![0usize; rank];
    let mut out_starts = vec![0usize; rank];
    let mut copy_dims = vec![0usize; rank];
    let mut copy_numel = 1usize;

    for d in 0..rank {
        if d < l_diff {
            copy_dims[d] = in_dims[d];
        } else {
            let pad_idx = 2 * (rank - 1 - d);
            let left = pad[pad_idx] as i128;
            let right = pad[pad_idx + 1] as i128;
            let crop_l = (-left).max(0);
            let crop_r = (-right).max(0);
            in_starts[d] = crop_l as usize;
            out_starts[d] = left.max(0) as usize;
            copy_dims[d] = (in_dims[d] as i128 - crop_l - crop_r) as usize;
        }
        copy_numel = copy_numel.saturating_mul(copy_dims[d]);
    }

    if copy_numel == 0 {
        return Ok((out_shape, out));
    }

    let mut src_pos = x.offset;
    let mut dst_pos = 0usize;
    for d in 0..rank {
        src_pos += in_starts[d] * in_strides[d];
        dst_pos += out_starts[d] * out_strides[d];
    }

    let mut coords = vec![0usize; rank];
    for _ in 0..copy_numel {
        let s_start = src_pos
            .checked_mul(elem_size)
            .ok_or_else(|| FireError::OutOfBounds("pad src byte offset overflow".into()))?;
        let s_end = s_start + elem_size;
        if s_end > src_bytes.len() {
            return Err(FireError::OutOfBounds(format!(
                "pad source element {src_pos} exceeds storage length {} bytes",
                src_bytes.len()
            )));
        }
        let d_start = dst_pos * elem_size;
        dst_bytes[d_start..d_start + elem_size].copy_from_slice(&src_bytes[s_start..s_end]);

        for d in (0..rank).rev() {
            if coords[d] + 1 < copy_dims[d] {
                coords[d] += 1;
                src_pos += in_strides[d];
                dst_pos += out_strides[d];
                break;
            }
            src_pos -= coords[d] * in_strides[d];
            dst_pos -= coords[d] * out_strides[d];
            coords[d] = 0;
        }
    }

    Ok((out_shape, out))
}

/// Concatenates CPU tensor views along dimension `dim` for any dtype.
pub(crate) fn run_cat(
    pool: &Arc<CpuSlabPool>,
    views: &[TensorView<'_>],
    dim: usize,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let first = views.first().ok_or_else(|| {
        FireError::InvalidArgument("cat() expects a non-empty list of tensors".into())
    })?;
    let rank = first.shape.rank();
    if rank == 0 || dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "cat(): dim {dim} invalid for rank {rank}"
        )));
    }
    let dtype = first.dtype;
    let ref_dims = first.shape.dims();
    let mut axis_total = 0usize;
    for v in views {
        if v.dtype != dtype {
            return Err(FireError::DTypeMismatch(format!(
                "cat(): dtype mismatch ({dtype} vs {})",
                v.dtype
            )));
        }
        if v.shape.rank() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "cat(): rank mismatch (expected {rank}, got {})",
                v.shape.rank()
            )));
        }
        for (ax, (&e, &a)) in ref_dims.iter().zip(v.shape.dims()).enumerate() {
            if ax != dim && e != a {
                return Err(FireError::ShapeMismatch(format!(
                    "cat(): size mismatch at dim {ax} (expected {e}, got {a})"
                )));
            }
        }
        axis_total = axis_total
            .checked_add(v.shape.dims()[dim])
            .ok_or_else(|| FireError::InvalidArgument("cat(): output dim overflow".into()))?;
    }

    let mut out_dims = ref_dims.to_vec();
    out_dims[dim] = axis_total;
    let out_shape = Shape::try_new(&out_dims)?;
    let elem_size = dtype.byte_size();
    let total_bytes = out_shape
        .numel()
        .checked_mul(elem_size)
        .ok_or_else(|| FireError::InvalidArgument("cat(): byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(total_bytes)?;
    if out_shape.numel() == 0 {
        return Ok((out_shape, out));
    }

    let outer: usize = out_dims[..dim].iter().copied().product();
    let inner: usize = out_dims[dim + 1..].iter().copied().product();
    let inner_bytes = inner * elem_size;
    let out_outer_stride = axis_total * inner_bytes;
    let dst = out.as_mut_slice();
    let mut axis_offset = 0usize;

    for v in views {
        let t_axis = v.shape.dims()[dim];
        if t_axis > 0 {
            let dense = crate::cpu::materialize_contiguous(pool, *v)?;
            let src = dense.as_slice();
            let block_bytes = t_axis * inner_bytes;
            let dst_base = axis_offset * inner_bytes;
            for o in 0..outer {
                let s_off = o * block_bytes;
                let d_off = o * out_outer_stride + dst_base;
                dst[d_off..d_off + block_bytes].copy_from_slice(&src[s_off..s_off + block_bytes]);
            }
        }
        axis_offset += t_axis;
    }
    Ok((out_shape, out))
}
