//! Per-tensor and per-channel FakeQuantize forward and STE backward dispatchers.

use fire_types::{Device, FireError, FireResult};

use super::{is_igpu_f32_scale_valid, is_igpu_native_zp_dtype};
use crate::dispatch_cuda_rocm::{
    run_cuda_or_rocm_fake_quantize_per_tensor, run_discrete_gpu_host_fallback,
};
use crate::dispatch_ext::is_igpu_native_float;
use crate::{
    cpu, cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};
/// PyTorch-compatible `fake_quantize_per_tensor_affine` forward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_fake_quantize_per_tensor(
    x: TensorView<'_>,
    scale: f64,
    zero_point: i32,
    quant_min: i32,
    quant_max: i32,
) -> FireResult<StorageBuffer> {
    cpu::quant_adv::validate_fake_quantize_per_tensor(
        &x,
        scale,
        quant_min,
        quant_max,
        "fake_quantize_per_tensor",
    )?;
    cpu::quant_adv::validate_fake_quantize_per_tensor_zp(
        zero_point,
        quant_min,
        quant_max,
        "fake_quantize_per_tensor",
    )?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::quant_adv::run_fake_quantize_per_tensor(
                cpu_pool(),
                x,
                scale,
                zero_point,
                quant_min,
                quant_max,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) && is_igpu_f32_scale_valid(scale) {
                let (out, cu, hit) =
                    ctx.run_fake_quantize_per_tensor(x, scale, zero_point, quant_min, quant_max)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu::quant_adv::run_fake_quantize_per_tensor(
                cpu_pool(),
                rebind_view(x, &hx),
                scale,
                zero_point,
                quant_min,
                quant_max,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            run_cuda_or_rocm_fake_quantize_per_tensor(x, scale, zero_point, quant_min, quant_max)
        }
    }
}

/// PyTorch-compatible `fake_quantize_per_tensor_affine` STE backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_fake_quantize_per_tensor_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    scale: f64,
    zero_point: i32,
    quant_min: i32,
    quant_max: i32,
) -> FireResult<StorageBuffer> {
    ensure_same_device(
        grad_out.device(),
        x.device(),
        "fake_quantize_per_tensor_backward",
    )?;
    cpu::quant_adv::validate_fake_quantize_per_tensor(
        &x,
        scale,
        quant_min,
        quant_max,
        "fake_quantize_per_tensor_backward",
    )?;
    cpu::quant_adv::validate_fake_quantize_per_tensor_zp(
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

    match x.device() {
        Device::Cpu => {
            let out = cpu::quant_adv::run_fake_quantize_per_tensor_backward(
                cpu_pool(),
                grad_out,
                x,
                scale,
                zero_point,
                quant_min,
                quant_max,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) && is_igpu_f32_scale_valid(scale) {
                let (out, cu, hit) = ctx.run_fake_quantize_per_tensor_backward(
                    grad_out, x, scale, zero_point, quant_min, quant_max,
                )?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu::quant_adv::run_fake_quantize_per_tensor_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                scale,
                zero_point,
                quant_min,
                quant_max,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            cpu::quant_adv::run_fake_quantize_per_tensor_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                scale,
                zero_point,
                quant_min,
                quant_max,
            )
        }),
    }
}

/// PyTorch-compatible `fake_quantize_per_channel_affine` forward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_fake_quantize_per_channel(
    x: TensorView<'_>,
    scale: TensorView<'_>,
    zero_point: TensorView<'_>,
    axis: usize,
    quant_min: i32,
    quant_max: i32,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), scale.device(), "fake_quantize_per_channel")?;
    ensure_same_device(x.device(), zero_point.device(), "fake_quantize_per_channel")?;
    let _ = cpu::quant_adv::validate_fake_quantize_per_channel(
        &x,
        &scale,
        &zero_point,
        axis,
        quant_min,
        quant_max,
        "fake_quantize_per_channel",
    )?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::quant_adv::run_fake_quantize_per_channel(
                cpu_pool(),
                x,
                scale,
                zero_point,
                axis,
                quant_min,
                quant_max,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype)
                && is_igpu_native_float(scale.dtype)
                && is_igpu_native_zp_dtype(zero_point.dtype)
            {
                let (out, cu, hit) = ctx.run_fake_quantize_per_channel(
                    x, scale, zero_point, axis, quant_min, quant_max,
                )?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let hs = host_copy_buffer(scale)?;
            let hz = host_copy_buffer(zero_point)?;
            let cpu_out = cpu::quant_adv::run_fake_quantize_per_channel(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(scale, &hs),
                rebind_view(zero_point, &hz),
                axis,
                quant_min,
                quant_max,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            let hs = host_copy_buffer(scale)?;
            let hz = host_copy_buffer(zero_point)?;
            cpu::quant_adv::run_fake_quantize_per_channel(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(scale, &hs),
                rebind_view(zero_point, &hz),
                axis,
                quant_min,
                quant_max,
            )
        }),
    }
}

/// PyTorch-compatible `fake_quantize_per_channel_affine` STE backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_fake_quantize_per_channel_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    scale: TensorView<'_>,
    zero_point: TensorView<'_>,
    axis: usize,
    quant_min: i32,
    quant_max: i32,
) -> FireResult<StorageBuffer> {
    ensure_same_device(
        grad_out.device(),
        x.device(),
        "fake_quantize_per_channel_backward",
    )?;
    ensure_same_device(
        x.device(),
        scale.device(),
        "fake_quantize_per_channel_backward",
    )?;
    ensure_same_device(
        x.device(),
        zero_point.device(),
        "fake_quantize_per_channel_backward",
    )?;
    let _ = cpu::quant_adv::validate_fake_quantize_per_channel(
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

    match x.device() {
        Device::Cpu => {
            let out = cpu::quant_adv::run_fake_quantize_per_channel_backward(
                cpu_pool(),
                grad_out,
                x,
                scale,
                zero_point,
                axis,
                quant_min,
                quant_max,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype)
                && is_igpu_native_float(scale.dtype)
                && is_igpu_native_zp_dtype(zero_point.dtype)
            {
                let (out, cu, hit) = ctx.run_fake_quantize_per_channel_backward(
                    grad_out, x, scale, zero_point, axis, quant_min, quant_max,
                )?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hs = host_copy_buffer(scale)?;
            let hz = host_copy_buffer(zero_point)?;
            let cpu_out = cpu::quant_adv::run_fake_quantize_per_channel_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                rebind_view(scale, &hs),
                rebind_view(zero_point, &hz),
                axis,
                quant_min,
                quant_max,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hs = host_copy_buffer(scale)?;
            let hz = host_copy_buffer(zero_point)?;
            cpu::quant_adv::run_fake_quantize_per_channel_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                rebind_view(scale, &hs),
                rebind_view(zero_point, &hz),
                axis,
                quant_min,
                quant_max,
            )
        }),
    }
}
