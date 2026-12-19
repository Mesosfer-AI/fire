//! Backend dispatchers for 1D/3D pooling and 2D max unpooling forward/backward.

use fire_types::{DType, Device, FireResult, Shape};

use super::{MaxUnpool2dParams, Pool1dParams, Pool3dParams};
use crate::cpu::grid_pool_adv as cpu_ops;
use crate::dispatch_cuda_rocm::{
    run_discrete_gpu_host_fallback, run_discrete_gpu_host_fallback_shaped,
    run_discrete_gpu_host_fallback_shaped_pair,
};
use crate::dispatch_ext::is_igpu_native_float;
use crate::{
    cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};
/// Dispatches 1D max pooling (`[C, L]` or `[N, C, L]`) returning `(shape, vals, indices_i32)`.
pub fn run_max_pool1d(
    x: TensorView<'_>,
    params: Pool1dParams,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    let out_shape = cpu_ops::validate_pool1d(&x, params, false, "max_pool1d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu_ops::run_max_pool1d(cpu_pool(), x, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, vals, idxs, cu, hit) = ctx.run_max_pool1d(x, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu_ops::run_max_pool1d(cpu_pool(), rebind_view(x, &hx), params)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?,
            ))
        }
        Device::Meta => {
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
                cpu_ops::run_max_pool1d(cpu_pool(), rebind_view(x, &hx), params)
            })
        }
    }
}

/// Dispatches 1D max pooling backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_max_pool1d_backward(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    dispatch_max_pool1d_bwd_impl(grad_out, indices, in_shape, "max_pool1d_backward")
}

fn dispatch_max_pool1d_bwd_impl(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
    op_name: &str,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), indices.device(), op_name)?;
    cpu_ops::validate_max_pool1d_backward(&grad_out, &indices, in_shape, op_name)?;
    match grad_out.device() {
        Device::Cpu => {
            let out =
                cpu_ops::run_max_pool1d_backward(cpu_pool(), grad_out, indices, in_shape, op_name)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) =
                    ctx.run_max_pool1d_backward(grad_out, indices, in_shape, op_name)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            let cpu_out = cpu_ops::run_max_pool1d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(indices, &hi),
                in_shape,
                op_name,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            cpu_ops::run_max_pool1d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(indices, &hi),
                in_shape,
                op_name,
            )
        }),
    }
}

/// Dispatches 1D average pooling (`[C, L]` or `[N, C, L]`) natively across CPU, OpenCL iGPU, and Meta.
pub fn run_avg_pool1d(
    x: TensorView<'_>,
    params: Pool1dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    let out_shape = cpu_ops::validate_pool1d(&x, params, true, "avg_pool1d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_avg_pool1d(cpu_pool(), x, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_avg_pool1d(x, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu_ops::run_avg_pool1d(cpu_pool(), rebind_view(x, &hx), params)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_ops::run_avg_pool1d(cpu_pool(), rebind_view(x, &hx), params)
            })
        }
    }
}

/// Dispatches 1D average pooling backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_avg_pool1d_backward(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    params: Pool1dParams,
) -> FireResult<StorageBuffer> {
    let _expected = cpu_ops::validate_avg_pool1d_backward(&grad_out, in_shape, params)?;
    match grad_out.device() {
        Device::Cpu => {
            let out = cpu_ops::run_avg_pool1d_backward(cpu_pool(), grad_out, in_shape, params)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) = ctx.run_avg_pool1d_backward(grad_out, in_shape, params)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let cpu_out = cpu_ops::run_avg_pool1d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
                params,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            cpu_ops::run_avg_pool1d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
                params,
            )
        }),
    }
}

/// Dispatches 1D adaptive average pooling natively across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_avg_pool1d(
    x: TensorView<'_>,
    output_size: usize,
) -> FireResult<(Shape, StorageBuffer)> {
    let out_shape = cpu_ops::validate_adaptive_pool1d(&x, output_size, "adaptive_avg_pool1d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_adaptive_avg_pool1d(cpu_pool(), x, output_size)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_adaptive_avg_pool1d(x, output_size)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu_ops::run_adaptive_avg_pool1d(cpu_pool(), rebind_view(x, &hx), output_size)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_ops::run_adaptive_avg_pool1d(cpu_pool(), rebind_view(x, &hx), output_size)
            })
        }
    }
}

/// Dispatches 1D adaptive average pooling backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_avg_pool1d_backward(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    cpu_ops::validate_adaptive_pool1d_backward(
        &grad_out,
        in_shape,
        "adaptive_avg_pool1d_backward",
    )?;
    match grad_out.device() {
        Device::Cpu => {
            let out = cpu_ops::run_adaptive_avg_pool1d_backward(cpu_pool(), grad_out, in_shape)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) = ctx.run_adaptive_avg_pool1d_backward(grad_out, in_shape)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let cpu_out = cpu_ops::run_adaptive_avg_pool1d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            cpu_ops::run_adaptive_avg_pool1d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
            )
        }),
    }
}

/// Dispatches 1D adaptive max pooling returning `(shape, vals, indices_i32)`.
pub fn run_adaptive_max_pool1d(
    x: TensorView<'_>,
    output_size: usize,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    let out_shape = cpu_ops::validate_adaptive_pool1d(&x, output_size, "adaptive_max_pool1d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu_ops::run_adaptive_max_pool1d(cpu_pool(), x, output_size)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, vals, idxs, cu, hit) = ctx.run_adaptive_max_pool1d(x, output_size)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu_ops::run_adaptive_max_pool1d(cpu_pool(), rebind_view(x, &hx), output_size)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?,
            ))
        }
        Device::Meta => {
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
                cpu_ops::run_adaptive_max_pool1d(cpu_pool(), rebind_view(x, &hx), output_size)
            })
        }
    }
}

/// Dispatches 1D adaptive max pooling backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_max_pool1d_backward(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    dispatch_max_pool1d_bwd_impl(grad_out, indices, in_shape, "adaptive_max_pool1d_backward")
}

/// Dispatches 3D max pooling (`[C, D, H, W]` or `[N, C, D, H, W]`) returning `(shape, vals, indices_i32)`.
pub fn run_max_pool3d(
    x: TensorView<'_>,
    params: Pool3dParams,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    let out_shape = cpu_ops::validate_pool3d(&x, params, false, "max_pool3d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu_ops::run_max_pool3d(cpu_pool(), x, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, vals, idxs, cu, hit) = ctx.run_max_pool3d(x, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu_ops::run_max_pool3d(cpu_pool(), rebind_view(x, &hx), params)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?,
            ))
        }
        Device::Meta => {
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
                cpu_ops::run_max_pool3d(cpu_pool(), rebind_view(x, &hx), params)
            })
        }
    }
}

/// Dispatches 3D max pooling backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_max_pool3d_backward(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    dispatch_max_pool3d_bwd_impl(grad_out, indices, in_shape, "max_pool3d_backward")
}

fn dispatch_max_pool3d_bwd_impl(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
    op_name: &str,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), indices.device(), op_name)?;
    cpu_ops::validate_max_pool3d_backward(&grad_out, &indices, in_shape, op_name)?;
    match grad_out.device() {
        Device::Cpu => {
            let out =
                cpu_ops::run_max_pool3d_backward(cpu_pool(), grad_out, indices, in_shape, op_name)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) =
                    ctx.run_max_pool3d_backward(grad_out, indices, in_shape, op_name)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            let cpu_out = cpu_ops::run_max_pool3d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(indices, &hi),
                in_shape,
                op_name,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            cpu_ops::run_max_pool3d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(indices, &hi),
                in_shape,
                op_name,
            )
        }),
    }
}

/// Dispatches 3D average pooling (`[C, D, H, W]` or `[N, C, D, H, W]`) natively across CPU, OpenCL iGPU, and Meta.
pub fn run_avg_pool3d(
    x: TensorView<'_>,
    params: Pool3dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    let out_shape = cpu_ops::validate_pool3d(&x, params, true, "avg_pool3d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_avg_pool3d(cpu_pool(), x, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_avg_pool3d(x, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu_ops::run_avg_pool3d(cpu_pool(), rebind_view(x, &hx), params)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_ops::run_avg_pool3d(cpu_pool(), rebind_view(x, &hx), params)
            })
        }
    }
}

/// Dispatches 3D average pooling backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_avg_pool3d_backward(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    params: Pool3dParams,
) -> FireResult<StorageBuffer> {
    let _expected = cpu_ops::validate_avg_pool3d_backward(&grad_out, in_shape, params)?;
    match grad_out.device() {
        Device::Cpu => {
            let out = cpu_ops::run_avg_pool3d_backward(cpu_pool(), grad_out, in_shape, params)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) = ctx.run_avg_pool3d_backward(grad_out, in_shape, params)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let cpu_out = cpu_ops::run_avg_pool3d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
                params,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            cpu_ops::run_avg_pool3d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
                params,
            )
        }),
    }
}

/// Dispatches 3D adaptive average pooling natively across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_avg_pool3d(
    x: TensorView<'_>,
    output_size: [usize; 3],
) -> FireResult<(Shape, StorageBuffer)> {
    let out_shape = cpu_ops::validate_adaptive_pool3d(&x, output_size, "adaptive_avg_pool3d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_adaptive_avg_pool3d(cpu_pool(), x, output_size)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_adaptive_avg_pool3d(x, output_size)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu_ops::run_adaptive_avg_pool3d(cpu_pool(), rebind_view(x, &hx), output_size)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_ops::run_adaptive_avg_pool3d(cpu_pool(), rebind_view(x, &hx), output_size)
            })
        }
    }
}

/// Dispatches 3D adaptive average pooling backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_avg_pool3d_backward(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    cpu_ops::validate_adaptive_pool3d_backward(
        &grad_out,
        in_shape,
        "adaptive_avg_pool3d_backward",
    )?;
    match grad_out.device() {
        Device::Cpu => {
            let out = cpu_ops::run_adaptive_avg_pool3d_backward(cpu_pool(), grad_out, in_shape)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) = ctx.run_adaptive_avg_pool3d_backward(grad_out, in_shape)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let cpu_out = cpu_ops::run_adaptive_avg_pool3d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            cpu_ops::run_adaptive_avg_pool3d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
            )
        }),
    }
}

/// Dispatches 3D adaptive max pooling returning `(shape, vals, indices_i32)`.
pub fn run_adaptive_max_pool3d(
    x: TensorView<'_>,
    output_size: [usize; 3],
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    let out_shape = cpu_ops::validate_adaptive_pool3d(&x, output_size, "adaptive_max_pool3d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu_ops::run_adaptive_max_pool3d(cpu_pool(), x, output_size)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, vals, idxs, cu, hit) = ctx.run_adaptive_max_pool3d(x, output_size)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu_ops::run_adaptive_max_pool3d(cpu_pool(), rebind_view(x, &hx), output_size)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?,
            ))
        }
        Device::Meta => {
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
                cpu_ops::run_adaptive_max_pool3d(cpu_pool(), rebind_view(x, &hx), output_size)
            })
        }
    }
}

/// Dispatches 3D adaptive max pooling backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_max_pool3d_backward(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    dispatch_max_pool3d_bwd_impl(grad_out, indices, in_shape, "adaptive_max_pool3d_backward")
}

/// Dispatches 2D max unpooling (`[C, H, W]` or `[N, C, H, W]`, `I32`/`I64` indices)
/// natively across CPU, OpenCL iGPU, and Meta.
pub fn run_max_unpool2d(
    x: TensorView<'_>,
    indices: TensorView<'_>,
    params: MaxUnpool2dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), indices.device(), "max_unpool2d")?;
    let out_shape = cpu_ops::validate_max_unpool2d(&x, &indices, params)?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_max_unpool2d(cpu_pool(), x, indices, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_max_unpool2d(x, indices, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(indices)?;
            let (shape, cpu_out) = cpu_ops::run_max_unpool2d(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(indices, &hi),
                params,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                let hi = host_copy_buffer(indices)?;
                cpu_ops::run_max_unpool2d(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    rebind_view(indices, &hi),
                    params,
                )
            })
        }
    }
}

/// Dispatches 2D max unpooling backward (`grad_x[i] = grad_out[indices[i]]`)
/// natively across CPU, OpenCL iGPU, and Meta.
pub fn run_max_unpool2d_backward(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
    params: MaxUnpool2dParams,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), indices.device(), "max_unpool2d_backward")?;
    let _out_shape =
        cpu_ops::validate_max_unpool2d_backward(&grad_out, &indices, in_shape, params)?;
    match grad_out.device() {
        Device::Cpu => {
            let out = cpu_ops::run_max_unpool2d_backward(
                cpu_pool(),
                grad_out,
                indices,
                in_shape,
                params,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) =
                    ctx.run_max_unpool2d_backward(grad_out, indices, in_shape, params)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            let cpu_out = cpu_ops::run_max_unpool2d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(indices, &hi),
                in_shape,
                params,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            cpu_ops::run_max_unpool2d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(indices, &hi),
                in_shape,
                params,
            )
        }),
    }
}
