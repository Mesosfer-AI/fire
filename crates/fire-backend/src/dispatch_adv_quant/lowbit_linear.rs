//! Packed INT4 and NF4 dequantization, linear forward, and input-gradient dispatchers.

use fire_types::{DType, Device, FireResult, Shape};

use crate::dispatch_cuda_rocm::{
    run_cuda_or_rocm_int4_linear, run_cuda_or_rocm_nf4_linear, run_discrete_gpu_host_fallback,
    run_discrete_gpu_host_fallback_shaped,
};
use crate::dispatch_ext::is_igpu_native_float;
use crate::{
    cpu, cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};
/// Dequantizes packed INT4 weights `[out_features, ceil(in_features / 2)]` into `[out_features, in_features]`
/// natively across CPU (`F64`/`F32`/`F16`/`BF16`), OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
pub fn run_int4_dequant(
    w_packed: TensorView<'_>,
    scales: TensorView<'_>,
    zeros: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    group_size: usize,
    out_dtype: DType,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(w_packed.device(), scales.device(), "int4_dequant")?;
    if let Some(z) = zeros {
        ensure_same_device(w_packed.device(), z.device(), "int4_dequant")?;
    }
    cpu::ensure_float_dtype(out_dtype, "int4_dequant")?;
    let layout = cpu::quant_adv::validate_int4_weight(
        &w_packed,
        &scales,
        zeros.as_ref(),
        out_features,
        in_features,
        group_size,
        "int4_dequant",
    )?;
    let out_shape = Shape::new(&[layout.out_features, layout.in_features]);

    match w_packed.device() {
        Device::Cpu => {
            let (shape, out) = cpu::quant_adv::run_int4_dequant(
                cpu_pool(),
                w_packed,
                scales,
                zeros,
                out_features,
                in_features,
                group_size,
                out_dtype,
            )?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(out_dtype) {
                let (shape, out, cu, hit) = ctx.run_int4_dequant(
                    w_packed,
                    scales,
                    zeros,
                    out_features,
                    in_features,
                    group_size,
                    out_dtype,
                )?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hw = host_copy_buffer(w_packed)?;
            let hs = host_copy_buffer(scales)?;
            let hz = zeros.map(host_copy_buffer).transpose()?;
            let z_view = match (zeros, hz.as_ref()) {
                (Some(zv), Some(buf)) => Some(rebind_view(zv, buf)),
                _ => None,
            };
            let (shape, cpu_out) = cpu::quant_adv::run_int4_dequant(
                cpu_pool(),
                rebind_view(w_packed, &hw),
                rebind_view(scales, &hs),
                z_view,
                out_features,
                in_features,
                group_size,
                out_dtype,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            let buf = meta::empty_output(&out_shape, out_dtype);
            Ok((out_shape, buf))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hw = host_copy_buffer(w_packed)?;
                let hs = host_copy_buffer(scales)?;
                let hz = zeros.map(host_copy_buffer).transpose()?;
                let z_view = match (zeros, hz.as_ref()) {
                    (Some(zv), Some(buf)) => Some(rebind_view(zv, buf)),
                    _ => None,
                };
                cpu::quant_adv::run_int4_dequant(
                    cpu_pool(),
                    rebind_view(w_packed, &hw),
                    rebind_view(scales, &hs),
                    z_view,
                    out_features,
                    in_features,
                    group_size,
                    out_dtype,
                )
            })
        }
    }
}

/// Fused packed INT4 weight-only linear `x @ dequant(w_packed)^T + bias`
/// natively across CPU (`F64`/`F32`/`F16`/`BF16`), OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
#[allow(clippy::too_many_arguments)]
pub fn run_int4_linear(
    x: TensorView<'_>,
    w_packed: TensorView<'_>,
    scales: TensorView<'_>,
    zeros: Option<TensorView<'_>>,
    bias: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    group_size: usize,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), w_packed.device(), "int4_linear")?;
    ensure_same_device(x.device(), scales.device(), "int4_linear")?;
    if let Some(z) = zeros {
        ensure_same_device(x.device(), z.device(), "int4_linear")?;
    }
    if let Some(b) = bias {
        ensure_same_device(x.device(), b.device(), "int4_linear")?;
    }
    let layout = cpu::quant_adv::validate_int4_weight(
        &w_packed,
        &scales,
        zeros.as_ref(),
        out_features,
        in_features,
        group_size,
        "int4_linear",
    )?;
    let (_, out_shape) = cpu::quant_adv::validate_linear_input(
        &x,
        bias.as_ref(),
        layout.out_features,
        layout.in_features,
        "int4_linear",
    )?;

    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::quant_adv::run_int4_linear(
                cpu_pool(),
                x,
                w_packed,
                scales,
                zeros,
                bias,
                out_features,
                in_features,
                group_size,
            )?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_int4_linear(
                    x,
                    w_packed,
                    scales,
                    zeros,
                    bias,
                    out_features,
                    in_features,
                    group_size,
                )?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w_packed)?;
            let hs = host_copy_buffer(scales)?;
            let hz = zeros.map(host_copy_buffer).transpose()?;
            let hb = bias.map(host_copy_buffer).transpose()?;
            let z_view = match (zeros, hz.as_ref()) {
                (Some(zv), Some(buf)) => Some(rebind_view(zv, buf)),
                _ => None,
            };
            let b_view = match (bias, hb.as_ref()) {
                (Some(bv), Some(buf)) => Some(rebind_view(bv, buf)),
                _ => None,
            };
            let (shape, cpu_out) = cpu::quant_adv::run_int4_linear(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(w_packed, &hw),
                rebind_view(scales, &hs),
                z_view,
                b_view,
                out_features,
                in_features,
                group_size,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            let buf = meta::empty_output(&out_shape, x.dtype);
            Ok((out_shape, buf))
        }
        Device::Cuda(_) | Device::Rocm(_) => run_cuda_or_rocm_int4_linear(
            x,
            w_packed,
            scales,
            zeros,
            bias,
            out_features,
            in_features,
            group_size,
            &out_shape,
        ),
    }
}

/// Backward pass with respect to `x` for packed INT4 linear: `grad_x = grad_out @ dequant(w_packed)`
/// natively across CPU (`F64`/`F32`/`F16`/`BF16`), OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
pub fn run_int4_linear_backward_x(
    grad_out: TensorView<'_>,
    w_packed: TensorView<'_>,
    scales: TensorView<'_>,
    zeros: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    group_size: usize,
) -> FireResult<StorageBuffer> {
    ensure_same_device(
        grad_out.device(),
        w_packed.device(),
        "int4_linear_backward_x",
    )?;
    ensure_same_device(grad_out.device(), scales.device(), "int4_linear_backward_x")?;
    if let Some(z) = zeros {
        ensure_same_device(grad_out.device(), z.device(), "int4_linear_backward_x")?;
    }
    let layout = cpu::quant_adv::validate_int4_weight(
        &w_packed,
        &scales,
        zeros.as_ref(),
        out_features,
        in_features,
        group_size,
        "int4_linear_backward_x",
    )?;
    let (_, gx_shape) = cpu::quant_adv::validate_linear_backward_x(
        &grad_out,
        layout.out_features,
        layout.in_features,
        "int4_linear_backward_x",
    )?;

    match grad_out.device() {
        Device::Cpu => {
            let out = cpu::quant_adv::run_int4_linear_backward_x(
                cpu_pool(),
                grad_out,
                w_packed,
                scales,
                zeros,
                out_features,
                in_features,
                group_size,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) = ctx.run_int4_linear_backward_x(
                    grad_out,
                    w_packed,
                    scales,
                    zeros,
                    out_features,
                    in_features,
                    group_size,
                )?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hw = host_copy_buffer(w_packed)?;
            let hs = host_copy_buffer(scales)?;
            let hz = zeros.map(host_copy_buffer).transpose()?;
            let z_view = match (zeros, hz.as_ref()) {
                (Some(zv), Some(buf)) => Some(rebind_view(zv, buf)),
                _ => None,
            };
            let cpu_out = cpu::quant_adv::run_int4_linear_backward_x(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(w_packed, &hw),
                rebind_view(scales, &hs),
                z_view,
                out_features,
                in_features,
                group_size,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(&gx_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            let hw = host_copy_buffer(w_packed)?;
            let hs = host_copy_buffer(scales)?;
            let hz = zeros.map(host_copy_buffer).transpose()?;
            let z_view = match (zeros, hz.as_ref()) {
                (Some(zv), Some(buf)) => Some(rebind_view(zv, buf)),
                _ => None,
            };
            cpu::quant_adv::run_int4_linear_backward_x(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(w_packed, &hw),
                rebind_view(scales, &hs),
                z_view,
                out_features,
                in_features,
                group_size,
            )
        }),
    }
}

/// Dequantizes packed QLoRA NF4 weights (with optional double quantization) into `[out_features, in_features]`
/// natively across CPU (`F64`/`F32`/`F16`/`BF16`), OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
#[allow(clippy::too_many_arguments)]
pub fn run_nf4_dequant(
    w_packed: TensorView<'_>,
    absmax: TensorView<'_>,
    dq_scales: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    block_size: usize,
    dq_block_size: usize,
    out_dtype: DType,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(w_packed.device(), absmax.device(), "nf4_dequant")?;
    if let Some(s2) = dq_scales {
        ensure_same_device(w_packed.device(), s2.device(), "nf4_dequant")?;
    }
    cpu::ensure_float_dtype(out_dtype, "nf4_dequant")?;
    let layout = cpu::quant_adv::validate_nf4_weight(
        &w_packed,
        &absmax,
        dq_scales.as_ref(),
        out_features,
        in_features,
        block_size,
        dq_block_size,
        "nf4_dequant",
    )?;
    let out_shape = Shape::new(&[layout.out_features, layout.in_features]);

    match w_packed.device() {
        Device::Cpu => {
            let (shape, out) = cpu::quant_adv::run_nf4_dequant(
                cpu_pool(),
                w_packed,
                absmax,
                dq_scales,
                out_features,
                in_features,
                block_size,
                dq_block_size,
                out_dtype,
            )?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(out_dtype) {
                let (shape, out, cu, hit) = ctx.run_nf4_dequant(
                    w_packed,
                    absmax,
                    dq_scales,
                    out_features,
                    in_features,
                    block_size,
                    dq_block_size,
                    out_dtype,
                )?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hw = host_copy_buffer(w_packed)?;
            let ha = host_copy_buffer(absmax)?;
            let hd = dq_scales.map(host_copy_buffer).transpose()?;
            let d_view = match (dq_scales, hd.as_ref()) {
                (Some(dv), Some(buf)) => Some(rebind_view(dv, buf)),
                _ => None,
            };
            let (shape, cpu_out) = cpu::quant_adv::run_nf4_dequant(
                cpu_pool(),
                rebind_view(w_packed, &hw),
                rebind_view(absmax, &ha),
                d_view,
                out_features,
                in_features,
                block_size,
                dq_block_size,
                out_dtype,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            let buf = meta::empty_output(&out_shape, out_dtype);
            Ok((out_shape, buf))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hw = host_copy_buffer(w_packed)?;
                let ha = host_copy_buffer(absmax)?;
                let hd = dq_scales.map(host_copy_buffer).transpose()?;
                let d_view = match (dq_scales, hd.as_ref()) {
                    (Some(dv), Some(buf)) => Some(rebind_view(dv, buf)),
                    _ => None,
                };
                cpu::quant_adv::run_nf4_dequant(
                    cpu_pool(),
                    rebind_view(w_packed, &hw),
                    rebind_view(absmax, &ha),
                    d_view,
                    out_features,
                    in_features,
                    block_size,
                    dq_block_size,
                    out_dtype,
                )
            })
        }
    }
}

/// Fused packed QLoRA NF4 linear `x @ dequant(w_packed)^T + bias`
/// natively across CPU (`F64`/`F32`/`F16`/`BF16`), OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
#[allow(clippy::too_many_arguments)]
pub fn run_nf4_linear(
    x: TensorView<'_>,
    w_packed: TensorView<'_>,
    absmax: TensorView<'_>,
    dq_scales: Option<TensorView<'_>>,
    bias: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    block_size: usize,
    dq_block_size: usize,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), w_packed.device(), "nf4_linear")?;
    ensure_same_device(x.device(), absmax.device(), "nf4_linear")?;
    if let Some(s2) = dq_scales {
        ensure_same_device(x.device(), s2.device(), "nf4_linear")?;
    }
    if let Some(b) = bias {
        ensure_same_device(x.device(), b.device(), "nf4_linear")?;
    }
    let layout = cpu::quant_adv::validate_nf4_weight(
        &w_packed,
        &absmax,
        dq_scales.as_ref(),
        out_features,
        in_features,
        block_size,
        dq_block_size,
        "nf4_linear",
    )?;
    let (_, out_shape) = cpu::quant_adv::validate_linear_input(
        &x,
        bias.as_ref(),
        layout.out_features,
        layout.in_features,
        "nf4_linear",
    )?;

    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::quant_adv::run_nf4_linear(
                cpu_pool(),
                x,
                w_packed,
                absmax,
                dq_scales,
                bias,
                out_features,
                in_features,
                block_size,
                dq_block_size,
            )?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_nf4_linear(
                    x,
                    w_packed,
                    absmax,
                    dq_scales,
                    bias,
                    out_features,
                    in_features,
                    block_size,
                    dq_block_size,
                )?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w_packed)?;
            let ha = host_copy_buffer(absmax)?;
            let hd = dq_scales.map(host_copy_buffer).transpose()?;
            let hb = bias.map(host_copy_buffer).transpose()?;
            let d_view = match (dq_scales, hd.as_ref()) {
                (Some(dv), Some(buf)) => Some(rebind_view(dv, buf)),
                _ => None,
            };
            let b_view = match (bias, hb.as_ref()) {
                (Some(bv), Some(buf)) => Some(rebind_view(bv, buf)),
                _ => None,
            };
            let (shape, cpu_out) = cpu::quant_adv::run_nf4_linear(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(w_packed, &hw),
                rebind_view(absmax, &ha),
                d_view,
                b_view,
                out_features,
                in_features,
                block_size,
                dq_block_size,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            let buf = meta::empty_output(&out_shape, x.dtype);
            Ok((out_shape, buf))
        }
        Device::Cuda(_) | Device::Rocm(_) => run_cuda_or_rocm_nf4_linear(
            x,
            w_packed,
            absmax,
            dq_scales,
            bias,
            out_features,
            in_features,
            block_size,
            dq_block_size,
            &out_shape,
        ),
    }
}

/// Backward pass with respect to `x` for packed QLoRA NF4 linear: `grad_x = grad_out @ dequant(w_packed)`
/// natively across CPU (`F64`/`F32`/`F16`/`BF16`), OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
#[allow(clippy::too_many_arguments)]
pub fn run_nf4_linear_backward_x(
    grad_out: TensorView<'_>,
    w_packed: TensorView<'_>,
    absmax: TensorView<'_>,
    dq_scales: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    block_size: usize,
    dq_block_size: usize,
) -> FireResult<StorageBuffer> {
    ensure_same_device(
        grad_out.device(),
        w_packed.device(),
        "nf4_linear_backward_x",
    )?;
    ensure_same_device(grad_out.device(), absmax.device(), "nf4_linear_backward_x")?;
    if let Some(s2) = dq_scales {
        ensure_same_device(grad_out.device(), s2.device(), "nf4_linear_backward_x")?;
    }
    let layout = cpu::quant_adv::validate_nf4_weight(
        &w_packed,
        &absmax,
        dq_scales.as_ref(),
        out_features,
        in_features,
        block_size,
        dq_block_size,
        "nf4_linear_backward_x",
    )?;
    let (_, gx_shape) = cpu::quant_adv::validate_linear_backward_x(
        &grad_out,
        layout.out_features,
        layout.in_features,
        "nf4_linear_backward_x",
    )?;

    match grad_out.device() {
        Device::Cpu => {
            let out = cpu::quant_adv::run_nf4_linear_backward_x(
                cpu_pool(),
                grad_out,
                w_packed,
                absmax,
                dq_scales,
                out_features,
                in_features,
                block_size,
                dq_block_size,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) = ctx.run_nf4_linear_backward_x(
                    grad_out,
                    w_packed,
                    absmax,
                    dq_scales,
                    out_features,
                    in_features,
                    block_size,
                    dq_block_size,
                )?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hw = host_copy_buffer(w_packed)?;
            let ha = host_copy_buffer(absmax)?;
            let hd = dq_scales.map(host_copy_buffer).transpose()?;
            let d_view = match (dq_scales, hd.as_ref()) {
                (Some(dv), Some(buf)) => Some(rebind_view(dv, buf)),
                _ => None,
            };
            let cpu_out = cpu::quant_adv::run_nf4_linear_backward_x(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(w_packed, &hw),
                rebind_view(absmax, &ha),
                d_view,
                out_features,
                in_features,
                block_size,
                dq_block_size,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(&gx_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            let hw = host_copy_buffer(w_packed)?;
            let ha = host_copy_buffer(absmax)?;
            let hd = dq_scales.map(host_copy_buffer).transpose()?;
            let d_view = match (dq_scales, hd.as_ref()) {
                (Some(dv), Some(buf)) => Some(rebind_view(dv, buf)),
                _ => None,
            };
            cpu::quant_adv::run_nf4_linear_backward_x(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(w_packed, &hw),
                rebind_view(absmax, &ha),
                d_view,
                out_features,
                in_features,
                block_size,
                dq_block_size,
            )
        }),
    }
}
