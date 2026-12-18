//! 1D/2D convolutions, 2D max/avg pooling, backward kernels, and tensor padding dispatchers.

use fire_types::{DType, Device, FireResult, Shape};

use super::{is_igpu_native_float, Conv1dParams, Conv2dParams, Pool2dParams};
use crate::dispatch_cuda_rocm::{
    run_discrete_gpu_host_fallback, run_discrete_gpu_host_fallback_shaped,
    run_discrete_gpu_host_fallback_shaped_pair, run_discrete_gpu_host_fallback_with,
    upload_to_discrete_gpu,
};
use crate::{
    cpu, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};
/// Dispatches 1D convolution forward.
pub fn run_conv1d(
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: Conv1dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), w.device(), "conv1d")?;
    if let Some(b) = bias {
        ensure_same_device(x.device(), b.device(), "conv1d")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::conv_pool::run_conv1d(crate::cpu_pool(), x, w, bias, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_conv1d(x, w, bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let hb = bias.map(host_copy_buffer).transpose()?;
            let bv = match (bias, hb.as_ref()) {
                (Some(b), Some(buf)) => Some(rebind_view(b, buf)),
                _ => None,
            };
            let (shape, cpu_out) = cpu::conv_pool::run_conv1d(
                crate::cpu_pool(),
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
            let shape = cpu::conv_pool::validate_conv1d(&x, &w, bias.as_ref(), params)?;
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                let hb = bias.map(host_copy_buffer).transpose()?;
                let bv = match (bias, hb.as_ref()) {
                    (Some(b), Some(buf)) => Some(rebind_view(b, buf)),
                    _ => None,
                };
                cpu::conv_pool::run_conv1d(
                    crate::cpu_pool(),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    bv,
                    params,
                )
            })
        }
    }
}

/// Dispatches 1D convolution backward returning `(grad_x, grad_w, grad_bias)`.
pub fn run_conv1d_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: Conv1dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), x.device(), "conv1d_backward")?;
    ensure_same_device(x.device(), w.device(), "conv1d_backward")?;
    match x.device() {
        Device::Cpu => {
            let (gx, gw, gb) = cpu::conv_pool::run_conv1d_backward(
                crate::cpu_pool(),
                grad_out,
                x,
                w,
                has_bias,
                params,
            )?;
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
                    ctx.run_conv1d_backward(grad_out, x, w, has_bias, params)?;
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
            let (gx, gw, gb) = cpu::conv_pool::run_conv1d_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                has_bias,
                params,
            )?;
            record_fallback_op();
            let gb_gpu = match gb {
                Some(b) => Some(StorageBuffer::from_bytes(Device::Igpu, b.as_slice())?),
                None => None,
            };
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gw.as_slice())?,
                gb_gpu,
            ))
        }
        Device::Meta => {
            let _ = cpu::conv_pool::validate_conv1d_backward(&grad_out, &x, &w, params)?;
            record_meta_op();
            let gb = if has_bias {
                Some(meta::empty_output(
                    &Shape::new(&[w.shape.dims()[0]]),
                    x.dtype,
                ))
            } else {
                None
            };
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(w.shape, w.dtype),
                gb,
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback_with(
            dev,
            || {
                let hgo = host_copy_buffer(grad_out)?;
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                cpu::conv_pool::run_conv1d_backward(
                    crate::cpu_pool(),
                    rebind_view(grad_out, &hgo),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    has_bias,
                    params,
                )
            },
            |(gx, gw, gb), d| {
                Ok((
                    upload_to_discrete_gpu(d, gx.as_slice())?,
                    upload_to_discrete_gpu(d, gw.as_slice())?,
                    gb.as_ref()
                        .map(|b| upload_to_discrete_gpu(d, b.as_slice()))
                        .transpose()?,
                ))
            },
        ),
    }
}

/// Dispatches 2D convolution forward.
pub fn run_conv2d(
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: Conv2dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), w.device(), "conv2d")?;
    if let Some(b) = bias {
        ensure_same_device(x.device(), b.device(), "conv2d")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::conv_pool::run_conv2d(crate::cpu_pool(), x, w, bias, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_conv2d(x, w, bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let hb = bias.map(host_copy_buffer).transpose()?;
            let bv = match (bias, hb.as_ref()) {
                (Some(b), Some(buf)) => Some(rebind_view(b, buf)),
                _ => None,
            };
            let (shape, cpu_out) = cpu::conv_pool::run_conv2d(
                crate::cpu_pool(),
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
            let shape = cpu::conv_pool::validate_conv2d(&x, &w, bias.as_ref(), params)?;
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                let hb = bias.map(host_copy_buffer).transpose()?;
                let bv = match (bias, hb.as_ref()) {
                    (Some(b), Some(buf)) => Some(rebind_view(b, buf)),
                    _ => None,
                };
                cpu::conv_pool::run_conv2d(
                    crate::cpu_pool(),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    bv,
                    params,
                )
            })
        }
    }
}

/// Dispatches 2D convolution backward returning `(grad_x, grad_w, grad_bias)`.
pub fn run_conv2d_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: Conv2dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), x.device(), "conv2d_backward")?;
    ensure_same_device(x.device(), w.device(), "conv2d_backward")?;
    match x.device() {
        Device::Cpu => {
            let (gx, gw, gb) = cpu::conv_pool::run_conv2d_backward(
                crate::cpu_pool(),
                grad_out,
                x,
                w,
                has_bias,
                params,
            )?;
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
                    ctx.run_conv2d_backward(grad_out, x, w, has_bias, params)?;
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
            let (gx, gw, gb) = cpu::conv_pool::run_conv2d_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                has_bias,
                params,
            )?;
            record_fallback_op();
            let gb_gpu = match gb {
                Some(b) => Some(StorageBuffer::from_bytes(Device::Igpu, b.as_slice())?),
                None => None,
            };
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gw.as_slice())?,
                gb_gpu,
            ))
        }
        Device::Meta => {
            let _ = cpu::conv_pool::validate_conv2d_backward(&grad_out, &x, &w, params)?;
            record_meta_op();
            let gb = if has_bias {
                Some(meta::empty_output(
                    &Shape::new(&[w.shape.dims()[0]]),
                    x.dtype,
                ))
            } else {
                None
            };
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(w.shape, w.dtype),
                gb,
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback_with(
            dev,
            || {
                let hgo = host_copy_buffer(grad_out)?;
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                cpu::conv_pool::run_conv2d_backward(
                    crate::cpu_pool(),
                    rebind_view(grad_out, &hgo),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    has_bias,
                    params,
                )
            },
            |(gx, gw, gb), d| {
                Ok((
                    upload_to_discrete_gpu(d, gx.as_slice())?,
                    upload_to_discrete_gpu(d, gw.as_slice())?,
                    gb.as_ref()
                        .map(|b| upload_to_discrete_gpu(d, b.as_slice()))
                        .transpose()?,
                ))
            },
        ),
    }
}

/// Dispatches 2D max pooling returning `(shape, values, i32_argmax_indices)`.
pub fn run_max_pool2d(
    x: TensorView<'_>,
    params: Pool2dParams,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    cpu::ensure_float_dtype(x.dtype, "max_pool2d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu::conv_pool::run_max_pool2d(crate::cpu_pool(), x, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, vals, idxs, cu, hit) = ctx.run_max_pool2d(x, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu::conv_pool::run_max_pool2d(crate::cpu_pool(), rebind_view(x, &hx), params)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::conv_pool::validate_pool2d(&x, params)?;
            record_meta_op();
            Ok((
                shape.clone(),
                meta::empty_output(&shape, x.dtype),
                meta::empty_output(&shape, DType::I32),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped_pair(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu::conv_pool::run_max_pool2d(crate::cpu_pool(), rebind_view(x, &hx), params)
            })
        }
    }
}

/// Dispatches 2D max pooling backward.
pub fn run_max_pool2d_backward(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), indices.device(), "max_pool2d_backward")?;
    match grad_out.device() {
        Device::Cpu => {
            let out = cpu::conv_pool::run_max_pool2d_backward(
                crate::cpu_pool(),
                grad_out,
                indices,
                in_shape,
                grad_out.dtype,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) = ctx.run_max_pool2d_backward(grad_out, indices, in_shape)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            let cpu_out = cpu::conv_pool::run_max_pool2d_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(indices, &hi),
                in_shape,
                grad_out.dtype,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            cpu::conv_pool::validate_max_pool2d_backward(
                &grad_out,
                &indices,
                in_shape,
                grad_out.dtype,
            )?;
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            cpu::conv_pool::run_max_pool2d_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(indices, &hi),
                in_shape,
                grad_out.dtype,
            )
        }),
    }
}

/// Dispatches 2D average pooling forward.
pub fn run_avg_pool2d(
    x: TensorView<'_>,
    params: Pool2dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    cpu::ensure_float_dtype(x.dtype, "avg_pool2d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::conv_pool::run_avg_pool2d(crate::cpu_pool(), x, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_avg_pool2d(x, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu::conv_pool::run_avg_pool2d(crate::cpu_pool(), rebind_view(x, &hx), params)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::conv_pool::validate_pool2d(&x, params)?;
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu::conv_pool::run_avg_pool2d(crate::cpu_pool(), rebind_view(x, &hx), params)
            })
        }
    }
}

/// Dispatches 2D average pooling backward.
pub fn run_avg_pool2d_backward(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    params: Pool2dParams,
) -> FireResult<StorageBuffer> {
    cpu::ensure_float_dtype(grad_out.dtype, "avg_pool2d_backward")?;
    match grad_out.device() {
        Device::Cpu => {
            let out = cpu::conv_pool::run_avg_pool2d_backward(
                crate::cpu_pool(),
                grad_out,
                in_shape,
                params,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) = ctx.run_avg_pool2d_backward(grad_out, in_shape, params)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let cpu_out = cpu::conv_pool::run_avg_pool2d_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                in_shape,
                params,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let _ = cpu::conv_pool::validate_avg_pool2d_backward(&grad_out, in_shape, params)?;
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            cpu::conv_pool::run_avg_pool2d_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                in_shape,
                params,
            )
        }),
    }
}

/// Dispatches constant N-D padding (PyTorch `F.pad` last-dim-first pairs).
pub fn run_pad(x: TensorView<'_>, pad: &[isize], value: f64) -> FireResult<(Shape, StorageBuffer)> {
    cpu::ensure_float_dtype(x.dtype, "pad")?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::conv_pool::run_pad(crate::cpu_pool(), x, pad, value)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_pad(x, pad, value as f32)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu::conv_pool::run_pad(crate::cpu_pool(), rebind_view(x, &hx), pad, value)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::conv_pool::validate_pad(&x, pad)?;
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, x.dtype)))
        }
        Device::Cuda(ord) if x.shape.rank() <= 8 => {
            crate::dispatch_cuda_rocm::run_cuda_pad(ord, x, pad, value)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu::conv_pool::run_pad(crate::cpu_pool(), rebind_view(x, &hx), pad, value)
            })
        }
    }
}
