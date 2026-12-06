//! Backend dispatchers for Wave 9 low-bit INT4/NF4 quantization and FakeQuantize STE ops.

use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::dispatch_cuda_rocm::{
    run_cuda_or_rocm_fake_quantize_per_tensor, run_cuda_or_rocm_int4_linear,
    run_cuda_or_rocm_nf4_linear, run_discrete_gpu_host_fallback,
    run_discrete_gpu_host_fallback_shaped,
};
use crate::dispatch_ext::is_igpu_native_float;
use crate::{
    cpu, cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};

pub use crate::cpu::quant_adv::NF4_CODEBOOK;

#[inline]
fn is_igpu_native_zp_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F16 | DType::BF16 | DType::I32 | DType::I64
    )
}

#[inline]
fn is_igpu_f32_scale_valid(scale: f64) -> bool {
    let s32 = scale as f32;
    s32.is_finite() && s32 > 0.0
}

// ============================================================================
// 1. Packed INT4 Quantization Ops
// ============================================================================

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

// ============================================================================
// 2. Packed NF4 (+ Double Quantization) Ops
// ============================================================================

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

// ============================================================================
// 3. FakeQuantize (Per-Tensor & Per-Channel, Forward + STE Backward)
// ============================================================================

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

// ============================================================================
// Unit Tests (CPU F32/F64/F16/BF16, Meta, Errors, Live iGPU Parity)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use fire_types::Strides;

    fn encode_float_bytes(vals: &[f64], dtype: DType) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * dtype.byte_size());
        for &v in vals {
            match dtype {
                DType::F64 => out.extend_from_slice(&v.to_le_bytes()),
                DType::F32 => out.extend_from_slice(&(v as f32).to_le_bytes()),
                DType::F16 => {
                    out.extend_from_slice(&DType::f32_to_f16_bits(v as f32).to_le_bytes())
                }
                DType::BF16 => {
                    out.extend_from_slice(&DType::f32_to_bf16_bits(v as f32).to_le_bytes())
                }
                other => panic!("unexpected float dtype {other}"),
            }
        }
        out
    }

    fn decode_float_bytes(bytes: &[u8], dtype: DType) -> Vec<f64> {
        let stride = dtype.byte_size();
        let n = bytes.len() / stride;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let s = i * stride;
            let v = match dtype {
                DType::F64 => f64::from_le_bytes([
                    bytes[s],
                    bytes[s + 1],
                    bytes[s + 2],
                    bytes[s + 3],
                    bytes[s + 4],
                    bytes[s + 5],
                    bytes[s + 6],
                    bytes[s + 7],
                ]),
                DType::F32 => f64::from(f32::from_le_bytes([
                    bytes[s],
                    bytes[s + 1],
                    bytes[s + 2],
                    bytes[s + 3],
                ])),
                DType::F16 => f64::from(DType::f16_bits_to_f32(u16::from_le_bytes([
                    bytes[s],
                    bytes[s + 1],
                ]))),
                DType::BF16 => f64::from(DType::bf16_bits_to_f32(u16::from_le_bytes([
                    bytes[s],
                    bytes[s + 1],
                ]))),
                other => panic!("unexpected float dtype {other}"),
            };
            out.push(v);
        }
        out
    }

    fn make_float_buf(dev: Device, vals: &[f64], dtype: DType) -> StorageBuffer {
        StorageBuffer::from_bytes(dev, &encode_float_bytes(vals, dtype)).expect("alloc float buf")
    }

    fn make_u8_buf(dev: Device, vals: &[u8]) -> StorageBuffer {
        StorageBuffer::from_bytes(dev, vals).expect("alloc u8 buf")
    }

    fn make_i32_buf(dev: Device, vals: &[i32]) -> StorageBuffer {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        StorageBuffer::from_bytes(dev, &bytes).expect("alloc i32 buf")
    }

    fn make_i64_buf(dev: Device, vals: &[i64]) -> StorageBuffer {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        StorageBuffer::from_bytes(dev, &bytes).expect("alloc i64 buf")
    }

    fn pack_nibbles_2d(rows: usize, cols: usize, nibbles: &[u8]) -> Vec<u8> {
        let packed_cols = cols.div_ceil(2);
        let mut out = vec![0u8; rows * packed_cols];
        for r in 0..rows {
            for c in 0..cols {
                let nib = nibbles[r * cols + c] & 0x0F;
                let idx = r * packed_cols + (c >> 1);
                if (c & 1) == 0 {
                    out[idx] |= nib;
                } else {
                    out[idx] |= nib << 4;
                }
            }
        }
        out
    }

    fn pack_nibbles_flat(nibbles: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; nibbles.len().div_ceil(2)];
        for (i, &nib) in nibbles.iter().enumerate() {
            let n = nib & 0x0F;
            if (i & 1) == 0 {
                out[i >> 1] |= n;
            } else {
                out[i >> 1] |= n << 4;
            }
        }
        out
    }

    fn assert_close(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
        assert_eq!(
            actual.len(),
            expected.len(),
            "{label}: length mismatch {} vs {}",
            actual.len(),
            expected.len()
        );
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            if e.is_nan() {
                assert!(a.is_nan(), "{label}[{i}]: expected NaN, got {a}");
            } else {
                let diff = (a - e).abs();
                assert!(
                    diff <= tol,
                    "{label}[{i}]: actual={a} expected={e} diff={diff} > tol={tol}"
                );
            }
        }
    }

    #[test]
    fn int4_cpu_symmetric_asymmetric_all_dtypes_and_f64_gradcheck() {
        // Test odd in_features=5, group_size=5, out_features=3, plus even in_features=4, group_size=2.
        let out_f = 3usize;
        let in_f = 4usize;
        let group_size = 2usize;
        let nibbles: Vec<u8> = vec![
            0, 8, 15, 3, // row 0
            7, 9, 1, 14, // row 1
            4, 12, 6, 10, // row 2
        ];
        let packed = pack_nibbles_2d(out_f, in_f, &nibbles);
        let scales = vec![0.25f64, 0.5, 0.125, 0.75, 0.4, 0.2];
        let zeros = vec![8u8, 6, 7, 5, 9, 8];

        let w_shape = Shape::new(&[out_f, in_f.div_ceil(2)]);
        let w_st = Strides::contiguous(&w_shape);
        let sg_shape = Shape::new(&[out_f, in_f / group_size]);
        let sg_st = Strides::contiguous(&sg_shape);

        let w_buf = make_u8_buf(Device::Cpu, &packed);
        let s_buf = make_float_buf(Device::Cpu, &scales, DType::F32);
        let z_buf = make_u8_buf(Device::Cpu, &zeros);

        let vw = TensorView {
            buf: &w_buf,
            shape: &w_shape,
            strides: &w_st,
            offset: 0,
            dtype: DType::U8,
        };
        let vs = TensorView {
            buf: &s_buf,
            shape: &sg_shape,
            strides: &sg_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vz = TensorView {
            buf: &z_buf,
            shape: &sg_shape,
            strides: &sg_st,
            offset: 0,
            dtype: DType::U8,
        };

        for asymmetric in [false, true] {
            let z_opt = asymmetric.then_some(vz);
            let mut expected_w = vec![0.0f64; out_f * in_f];
            for o in 0..out_f {
                for k in 0..in_f {
                    let g = k / group_size;
                    let zp = if asymmetric {
                        f64::from(zeros[o * 2 + g])
                    } else {
                        8.0
                    };
                    expected_w[o * in_f + k] = (f64::from(nibbles[o * in_f + k]) - zp)
                        * f64::from(scales[o * 2 + g] as f32);
                }
            }

            for dtype in [DType::F64, DType::F32, DType::F16, DType::BF16] {
                let tol = match dtype {
                    DType::F64 => 1e-12,
                    DType::F32 => 1e-6,
                    DType::F16 => 1e-2,
                    DType::BF16 => 4e-2,
                    _ => 1e-5,
                };
                let (dshape, dbuf) =
                    run_int4_dequant(vw, vs, z_opt, out_f, in_f, group_size, dtype)
                        .expect("int4_dequant");
                assert_eq!(dshape.dims(), &[out_f, in_f]);
                let got_w = decode_float_bytes(&dbuf.copy_to_host_bytes().expect("d2h"), dtype);
                assert_close(&got_w, &expected_w, tol, "int4_dequant");

                // 2D batched linear with bias
                let x_vals = vec![1.0, -0.5, 0.25, 2.0, -1.5, 0.75, 1.25, -0.5];
                let bias_vals = vec![0.1, -0.2, 0.3];
                let x_shape = Shape::new(&[2, in_f]);
                let x_st = Strides::contiguous(&x_shape);
                let b_shape = Shape::new(&[out_f]);
                let b_st = Strides::contiguous(&b_shape);
                let x_buf = make_float_buf(Device::Cpu, &x_vals, dtype);
                let b_buf = make_float_buf(Device::Cpu, &bias_vals, dtype);
                let vx = TensorView {
                    buf: &x_buf,
                    shape: &x_shape,
                    strides: &x_st,
                    offset: 0,
                    dtype,
                };
                let vb = TensorView {
                    buf: &b_buf,
                    shape: &b_shape,
                    strides: &b_st,
                    offset: 0,
                    dtype,
                };
                let (y_shape, y_buf) =
                    run_int4_linear(vx, vw, vs, z_opt, Some(vb), out_f, in_f, group_size)
                        .expect("int4_linear");
                assert_eq!(y_shape.dims(), &[2, out_f]);
                let got_y = decode_float_bytes(&y_buf.copy_to_host_bytes().expect("d2h"), dtype);

                let mut exp_y = vec![0.0f64; 2 * out_f];
                for m in 0..2 {
                    for o in 0..out_f {
                        let mut acc = bias_vals[o];
                        for k in 0..in_f {
                            acc += x_vals[m * in_f + k] * expected_w[o * in_f + k];
                        }
                        exp_y[m * out_f + o] = acc;
                    }
                }
                assert_close(&got_y, &exp_y, tol * 4.0, "int4_linear");

                // 1D rank-1 linear without bias
                let x1_shape = Shape::new(&[in_f]);
                let x1_st = Strides::contiguous(&x1_shape);
                let x1_buf = make_float_buf(Device::Cpu, &x_vals[..in_f], dtype);
                let vx1 = TensorView {
                    buf: &x1_buf,
                    shape: &x1_shape,
                    strides: &x1_st,
                    offset: 0,
                    dtype,
                };
                let (y1_shape, y1_buf) =
                    run_int4_linear(vx1, vw, vs, z_opt, None, out_f, in_f, group_size)
                        .expect("int4_linear 1d");
                assert_eq!(y1_shape.dims(), &[out_f]);
                let got_y1 = decode_float_bytes(&y1_buf.copy_to_host_bytes().expect("d2h"), dtype);
                let exp_y1: Vec<f64> = (0..out_f).map(|o| exp_y[o] - bias_vals[o]).collect();
                assert_close(&got_y1, &exp_y1, tol * 4.0, "int4_linear_1d");

                // Backward_x check
                let go_vals = vec![0.5, -1.0, 0.25, -0.75, 0.4, 1.2];
                let go_shape = Shape::new(&[2, out_f]);
                let go_st = Strides::contiguous(&go_shape);
                let go_buf = make_float_buf(Device::Cpu, &go_vals, dtype);
                let vgo = TensorView {
                    buf: &go_buf,
                    shape: &go_shape,
                    strides: &go_st,
                    offset: 0,
                    dtype,
                };
                let gx_buf =
                    run_int4_linear_backward_x(vgo, vw, vs, z_opt, out_f, in_f, group_size)
                        .expect("int4_bwd_x");
                let got_gx = decode_float_bytes(&gx_buf.copy_to_host_bytes().expect("d2h"), dtype);
                let mut exp_gx = vec![0.0f64; 2 * in_f];
                for m in 0..2 {
                    for k in 0..in_f {
                        let mut acc = 0.0f64;
                        for o in 0..out_f {
                            acc += go_vals[m * out_f + o] * expected_w[o * in_f + k];
                        }
                        exp_gx[m * in_f + k] = acc;
                    }
                }
                assert_close(&got_gx, &exp_gx, tol * 4.0, "int4_bwd_x");
            }
        }

        // Finite-difference F64 gradcheck for INT4 linear
        let x_vals = vec![0.3, -1.1, 0.7, 0.2, -0.5, 0.9, -0.4, 1.3];
        let go_vals = vec![0.6, -0.3, 1.1, -0.8, 0.5, 0.2];
        let x_shape = Shape::new(&[2, in_f]);
        let x_st = Strides::contiguous(&x_shape);
        let go_shape = Shape::new(&[2, out_f]);
        let go_st = Strides::contiguous(&go_shape);
        let go_buf = make_float_buf(Device::Cpu, &go_vals, DType::F64);
        let vgo = TensorView {
            buf: &go_buf,
            shape: &go_shape,
            strides: &go_st,
            offset: 0,
            dtype: DType::F64,
        };
        let gx_analytic =
            run_int4_linear_backward_x(vgo, vw, vs, Some(vz), out_f, in_f, group_size)
                .expect("f64 analytic gx")
                .copy_to_host_f64()
                .expect("d2h");
        let eps = 1e-6f64;
        for idx in 0..x_vals.len() {
            let mut xp = x_vals.clone();
            let mut xm = x_vals.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let bp = make_float_buf(Device::Cpu, &xp, DType::F64);
            let bm = make_float_buf(Device::Cpu, &xm, DType::F64);
            let yp = run_int4_linear(
                TensorView {
                    buf: &bp,
                    shape: &x_shape,
                    strides: &x_st,
                    offset: 0,
                    dtype: DType::F64,
                },
                vw,
                vs,
                Some(vz),
                None,
                out_f,
                in_f,
                group_size,
            )
            .expect("fwd+")
            .1
            .copy_to_host_f64()
            .expect("d2h");
            let ym = run_int4_linear(
                TensorView {
                    buf: &bm,
                    shape: &x_shape,
                    strides: &x_st,
                    offset: 0,
                    dtype: DType::F64,
                },
                vw,
                vs,
                Some(vz),
                None,
                out_f,
                in_f,
                group_size,
            )
            .expect("fwd-")
            .1
            .copy_to_host_f64()
            .expect("d2h");
            let lp: f64 = yp.iter().zip(&go_vals).map(|(a, b)| a * b).sum();
            let lm: f64 = ym.iter().zip(&go_vals).map(|(a, b)| a * b).sum();
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (gx_analytic[idx] - fd).abs() < 1e-9,
                "INT4 gradcheck mismatch at {idx}: analytic={} fd={fd}",
                gx_analytic[idx]
            );
        }

        // Odd in_features=3, group_size=3, 0-batch M=0
        let odd_nibbles = vec![1u8, 15, 7, 2, 10, 0];
        let odd_packed = pack_nibbles_2d(2, 3, &odd_nibbles);
        let odd_w_shape = Shape::new(&[2, 2]);
        let odd_w_st = Strides::contiguous(&odd_w_shape);
        let odd_s_shape = Shape::new(&[2, 1]);
        let odd_s_st = Strides::contiguous(&odd_s_shape);
        let odd_w_buf = make_u8_buf(Device::Cpu, &odd_packed);
        let odd_s_buf = make_float_buf(Device::Cpu, &[0.5, 1.0], DType::F32);
        let odd_vw = TensorView {
            buf: &odd_w_buf,
            shape: &odd_w_shape,
            strides: &odd_w_st,
            offset: 0,
            dtype: DType::U8,
        };
        let odd_vs = TensorView {
            buf: &odd_s_buf,
            shape: &odd_s_shape,
            strides: &odd_s_st,
            offset: 0,
            dtype: DType::F32,
        };
        let (_, odd_deq) =
            run_int4_dequant(odd_vw, odd_vs, None, 2, 3, 3, DType::F32).expect("odd dequant");
        assert_eq!(
            odd_deq.copy_to_host_f32().expect("d2h"),
            vec![-3.5, 3.5, -0.5, -6.0, 2.0, -8.0]
        );
        let empty_x_shape = Shape::new(&[0, 3]);
        let empty_x_st = Strides::contiguous(&empty_x_shape);
        let empty_x_buf = StorageBuffer::alloc_zeroed(Device::Cpu, 0).expect("empty");
        let (empty_y_shape, empty_y_buf) = run_int4_linear(
            TensorView {
                buf: &empty_x_buf,
                shape: &empty_x_shape,
                strides: &empty_x_st,
                offset: 0,
                dtype: DType::F32,
            },
            odd_vw,
            odd_vs,
            None,
            None,
            2,
            3,
            3,
        )
        .expect("M=0 int4_linear");
        assert_eq!(empty_y_shape.dims(), &[0, 2]);
        assert_eq!(empty_y_buf.byte_len(), 0);
    }

    #[test]
    fn nf4_cpu_single_and_double_quant_all_dtypes_and_f64_gradcheck() {
        // Odd total: 3x3 = 9, block_size = 3 (3 blocks), dq_block_size = 2 (2 superblocks)
        let out_f = 3usize;
        let in_f = 3usize;
        let block_size = 3usize;
        let dq_block_size = 2usize;
        let nibbles: Vec<u8> = vec![0, 7, 15, 3, 11, 14, 1, 8, 12];
        let packed = pack_nibbles_flat(&nibbles);
        let absmax_f32 = vec![0.5f64, 1.25, 0.75];
        let absmax_u8 = vec![100u8, 250, 150];
        let dq_scales = vec![0.005f64, 0.004];

        let w_shape = Shape::new(&[packed.len()]);
        let w_st = Strides::contiguous(&w_shape);
        let abs_shape = Shape::new(&[3]);
        let abs_st = Strides::contiguous(&abs_shape);
        let dq_shape = Shape::new(&[2]);
        let dq_st = Strides::contiguous(&dq_shape);

        let w_buf = make_u8_buf(Device::Cpu, &packed);
        let abs_f32_buf = make_float_buf(Device::Cpu, &absmax_f32, DType::F32);
        let abs_u8_buf = make_u8_buf(Device::Cpu, &absmax_u8);
        let dq_buf = make_float_buf(Device::Cpu, &dq_scales, DType::F32);

        let vw = TensorView {
            buf: &w_buf,
            shape: &w_shape,
            strides: &w_st,
            offset: 0,
            dtype: DType::U8,
        };
        let vabs_f32 = TensorView {
            buf: &abs_f32_buf,
            shape: &abs_shape,
            strides: &abs_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vabs_u8 = TensorView {
            buf: &abs_u8_buf,
            shape: &abs_shape,
            strides: &abs_st,
            offset: 0,
            dtype: DType::U8,
        };
        let vdq = TensorView {
            buf: &dq_buf,
            shape: &dq_shape,
            strides: &dq_st,
            offset: 0,
            dtype: DType::F32,
        };

        for double_q in [false, true] {
            let (vabs, dq_opt) = if double_q {
                (vabs_u8, Some(vdq))
            } else {
                (vabs_f32, None)
            };

            let mut exp_w = vec![0.0f64; out_f * in_f];
            for idx in 0..(out_f * in_f) {
                let blk = idx / block_size;
                let s = if double_q {
                    f64::from(absmax_u8[blk]) * f64::from(dq_scales[blk / dq_block_size] as f32)
                } else {
                    f64::from(absmax_f32[blk] as f32)
                };
                exp_w[idx] = f64::from(NF4_CODEBOOK[nibbles[idx] as usize]) * s;
            }

            for dtype in [DType::F64, DType::F32, DType::F16, DType::BF16] {
                let tol = match dtype {
                    DType::F64 => 1e-12,
                    DType::F32 => 1e-6,
                    DType::F16 => 1e-2,
                    DType::BF16 => 4e-2,
                    _ => 1e-5,
                };
                let (dshape, dbuf) = run_nf4_dequant(
                    vw,
                    vabs,
                    dq_opt,
                    out_f,
                    in_f,
                    block_size,
                    dq_block_size,
                    dtype,
                )
                .expect("nf4_dequant");
                assert_eq!(dshape.dims(), &[out_f, in_f]);
                let got_w = decode_float_bytes(&dbuf.copy_to_host_bytes().expect("d2h"), dtype);
                assert_close(&got_w, &exp_w, tol, "nf4_dequant");

                // 3D batched input [2, 1, 3]
                let x_vals = vec![0.5, -1.0, 2.0, -0.25, 0.75, -1.5];
                let bias_vals = vec![0.2, -0.1, 0.05];
                let x_shape = Shape::new(&[2, 1, in_f]);
                let x_st = Strides::contiguous(&x_shape);
                let b_shape = Shape::new(&[out_f]);
                let b_st = Strides::contiguous(&b_shape);
                let x_buf = make_float_buf(Device::Cpu, &x_vals, dtype);
                let b_buf = make_float_buf(Device::Cpu, &bias_vals, dtype);
                let vx = TensorView {
                    buf: &x_buf,
                    shape: &x_shape,
                    strides: &x_st,
                    offset: 0,
                    dtype,
                };
                let vb = TensorView {
                    buf: &b_buf,
                    shape: &b_shape,
                    strides: &b_st,
                    offset: 0,
                    dtype,
                };
                let (y_shape, y_buf) = run_nf4_linear(
                    vx,
                    vw,
                    vabs,
                    dq_opt,
                    Some(vb),
                    out_f,
                    in_f,
                    block_size,
                    dq_block_size,
                )
                .expect("nf4_linear");
                assert_eq!(y_shape.dims(), &[2, 1, out_f]);
                let got_y = decode_float_bytes(&y_buf.copy_to_host_bytes().expect("d2h"), dtype);
                let mut exp_y = vec![0.0f64; 2 * out_f];
                for m in 0..2 {
                    for o in 0..out_f {
                        let mut acc = bias_vals[o];
                        for k in 0..in_f {
                            acc += x_vals[m * in_f + k] * exp_w[o * in_f + k];
                        }
                        exp_y[m * out_f + o] = acc;
                    }
                }
                assert_close(&got_y, &exp_y, tol * 4.0, "nf4_linear");

                let go_vals = vec![1.0, -0.5, 0.25, -0.4, 0.8, 0.6];
                let go_shape = Shape::new(&[2, 1, out_f]);
                let go_st = Strides::contiguous(&go_shape);
                let go_buf = make_float_buf(Device::Cpu, &go_vals, dtype);
                let vgo = TensorView {
                    buf: &go_buf,
                    shape: &go_shape,
                    strides: &go_st,
                    offset: 0,
                    dtype,
                };
                let gx_buf = run_nf4_linear_backward_x(
                    vgo,
                    vw,
                    vabs,
                    dq_opt,
                    out_f,
                    in_f,
                    block_size,
                    dq_block_size,
                )
                .expect("nf4_bwd_x");
                let got_gx = decode_float_bytes(&gx_buf.copy_to_host_bytes().expect("d2h"), dtype);
                let mut exp_gx = vec![0.0f64; 2 * in_f];
                for m in 0..2 {
                    for k in 0..in_f {
                        let mut acc = 0.0f64;
                        for o in 0..out_f {
                            acc += go_vals[m * out_f + o] * exp_w[o * in_f + k];
                        }
                        exp_gx[m * in_f + k] = acc;
                    }
                }
                assert_close(&got_gx, &exp_gx, tol * 4.0, "nf4_bwd_x");
            }
        }

        // F64 finite-difference gradcheck for double-quant NF4 linear
        let x_vals = vec![0.4, -0.7, 1.2, -0.9, 0.3, 0.8];
        let go_vals = vec![0.5, -0.2, 0.9, 0.1, -0.6, 0.7];
        let x_shape = Shape::new(&[2, in_f]);
        let x_st = Strides::contiguous(&x_shape);
        let go_shape = Shape::new(&[2, out_f]);
        let go_st = Strides::contiguous(&go_shape);
        let go_buf = make_float_buf(Device::Cpu, &go_vals, DType::F64);
        let vgo = TensorView {
            buf: &go_buf,
            shape: &go_shape,
            strides: &go_st,
            offset: 0,
            dtype: DType::F64,
        };
        let gx_analytic = run_nf4_linear_backward_x(
            vgo,
            vw,
            vabs_u8,
            Some(vdq),
            out_f,
            in_f,
            block_size,
            dq_block_size,
        )
        .expect("nf4 f64 analytic gx")
        .copy_to_host_f64()
        .expect("d2h");
        let eps = 1e-6f64;
        for idx in 0..x_vals.len() {
            let mut xp = x_vals.clone();
            let mut xm = x_vals.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let bp = make_float_buf(Device::Cpu, &xp, DType::F64);
            let bm = make_float_buf(Device::Cpu, &xm, DType::F64);
            let yp = run_nf4_linear(
                TensorView {
                    buf: &bp,
                    shape: &x_shape,
                    strides: &x_st,
                    offset: 0,
                    dtype: DType::F64,
                },
                vw,
                vabs_u8,
                Some(vdq),
                None,
                out_f,
                in_f,
                block_size,
                dq_block_size,
            )
            .expect("fwd+")
            .1
            .copy_to_host_f64()
            .expect("d2h");
            let ym = run_nf4_linear(
                TensorView {
                    buf: &bm,
                    shape: &x_shape,
                    strides: &x_st,
                    offset: 0,
                    dtype: DType::F64,
                },
                vw,
                vabs_u8,
                Some(vdq),
                None,
                out_f,
                in_f,
                block_size,
                dq_block_size,
            )
            .expect("fwd-")
            .1
            .copy_to_host_f64()
            .expect("d2h");
            let lp: f64 = yp.iter().zip(&go_vals).map(|(a, b)| a * b).sum();
            let lm: f64 = ym.iter().zip(&go_vals).map(|(a, b)| a * b).sum();
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (gx_analytic[idx] - fd).abs() < 1e-9,
                "NF4 gradcheck mismatch at {idx}: analytic={} fd={fd}",
                gx_analytic[idx]
            );
        }
    }

    #[test]
    fn fake_quantize_per_tensor_and_per_channel_cpu_semantics() {
        // Test IEEE round-half-to-even (ties to even), clamping, and exact STE boundary mask!
        // scale = 0.5, zp = 1, qmin = -2, qmax = 3
        // x / scale:
        //  -2.0 -> -4.0 -> +1 = -3 (clamped to -2 -> y = -1.5, grad = 0)
        //  -1.5 -> -3.0 -> +1 = -2 (exact qmin boundary -> y = -1.5, grad = go!)
        //  -0.75 -> -1.5 -> ties_even(-1.5) = -2 -> +1 = -1 (y = -1.0, grad = go)
        //  -0.25 -> -0.5 -> ties_even(-0.5) = 0 -> +1 = 1 (y = 0.0, grad = go)
        //   0.25 ->  0.5 -> ties_even(0.5)  = 0 -> +1 = 1 (y = 0.0, grad = go)
        //   0.75 ->  1.5 -> ties_even(1.5)  = 2 -> +1 = 3 (exact qmax boundary -> y = 1.0, grad = go!)
        //   1.25 ->  2.5 -> ties_even(2.5)  = 2 -> +1 = 3 (exact qmax boundary -> y = 1.0, grad = go!)
        //   1.75 ->  3.5 -> ties_even(3.5)  = 4 -> +1 = 5 (clamped to 3 -> y = 1.0, grad = 0)
        let x_vals = vec![-2.0, -1.5, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75];
        let go_vals = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let exp_y = vec![-1.5, -1.5, -1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let exp_gx = vec![0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0];

        let shape = Shape::new(&[2, 4]);
        let strides = Strides::contiguous(&shape);

        for dtype in [DType::F64, DType::F32, DType::F16, DType::BF16] {
            let x_buf = make_float_buf(Device::Cpu, &x_vals, dtype);
            let go_buf = make_float_buf(Device::Cpu, &go_vals, dtype);
            let vx = TensorView {
                buf: &x_buf,
                shape: &shape,
                strides: &strides,
                offset: 0,
                dtype,
            };
            let vgo = TensorView {
                buf: &go_buf,
                shape: &shape,
                strides: &strides,
                offset: 0,
                dtype,
            };
            let y_buf = run_fake_quantize_per_tensor(vx, 0.5, 1, -2, 3).expect("fq_pt");
            let gx_buf =
                run_fake_quantize_per_tensor_backward(vgo, vx, 0.5, 1, -2, 3).expect("fq_pt_bwd");
            let got_y = decode_float_bytes(&y_buf.copy_to_host_bytes().expect("d2h"), dtype);
            let got_gx = decode_float_bytes(&gx_buf.copy_to_host_bytes().expect("d2h"), dtype);
            assert_close(&got_y, &exp_y, 1e-6, "fq_pt_y");
            assert_close(&got_gx, &exp_gx, 1e-6, "fq_pt_gx");
        }

        // Per-channel along axis=1 on [2, 3, 2], testing I32, I64, and F32 zero_point
        let pc_x: Vec<f64> = vec![
            -2.0, 0.25, // n=0, c=0 (scale=0.5, zp=0)
            0.75, 2.5, // n=0, c=1 (scale=0.25, zp=2)
            -1.0, 0.5, // n=0, c=2 (scale=1.0, zp=-1)
            1.5, -0.5, // n=1, c=0
            -1.0, 0.125, // n=1, c=1
            5.0, -4.0, // n=1, c=2
        ];
        let pc_go: Vec<f64> = (1..=12).map(|v| v as f64).collect();
        let pc_scales: Vec<f64> = vec![0.5, 0.25, 1.0];
        let pc_zps_i32 = vec![0i32, 2, -1];
        let pc_zps_i64 = vec![0i64, 2, -1];
        let pc_zps_f32 = vec![0.0f64, 2.0, -1.0];

        let pc_shape = Shape::new(&[2, 3, 2]);
        let pc_st = Strides::contiguous(&pc_shape);
        let c_shape = Shape::new(&[3]);
        let c_st = Strides::contiguous(&c_shape);

        let mut exp_pc_y_int = Vec::with_capacity(12);
        let mut exp_pc_gx_int = Vec::with_capacity(12);
        let mut exp_pc_y_flt = Vec::with_capacity(12);
        let mut exp_pc_gx_flt = Vec::with_capacity(12);
        for flat in 0..12 {
            let ch = (flat / 2) % 3;
            let s = pc_scales[ch];
            let zp = f64::from(pc_zps_i32[ch]);
            let qu_i = (pc_x[flat] / s).round_ties_even() + zp;
            let q_i = qu_i.clamp(-3.0, 3.0);
            exp_pc_y_int.push((q_i - zp) * s);
            exp_pc_gx_int.push(if (-3.0..=3.0).contains(&qu_i) {
                pc_go[flat]
            } else {
                0.0
            });
            let qu_f = (pc_x[flat] / s + zp).round_ties_even();
            let q_f = qu_f.clamp(-3.0, 3.0);
            exp_pc_y_flt.push((q_f - zp) * s);
            exp_pc_gx_flt.push(if (-3.0..=3.0).contains(&qu_f) {
                pc_go[flat]
            } else {
                0.0
            });
        }

        let x_buf = make_float_buf(Device::Cpu, &pc_x, DType::F32);
        let go_buf = make_float_buf(Device::Cpu, &pc_go, DType::F32);
        let s_buf = make_float_buf(Device::Cpu, &pc_scales, DType::F32);
        let z_i32 = make_i32_buf(Device::Cpu, &pc_zps_i32);
        let z_i64 = make_i64_buf(Device::Cpu, &pc_zps_i64);
        let z_f32 = make_float_buf(Device::Cpu, &pc_zps_f32, DType::F32);

        let vx = TensorView {
            buf: &x_buf,
            shape: &pc_shape,
            strides: &pc_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vgo = TensorView {
            buf: &go_buf,
            shape: &pc_shape,
            strides: &pc_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vs = TensorView {
            buf: &s_buf,
            shape: &c_shape,
            strides: &c_st,
            offset: 0,
            dtype: DType::F32,
        };

        for (zbuf, zdt) in [
            (&z_i32, DType::I32),
            (&z_i64, DType::I64),
            (&z_f32, DType::F32),
        ] {
            let vz = TensorView {
                buf: zbuf,
                shape: &c_shape,
                strides: &c_st,
                offset: 0,
                dtype: zdt,
            };
            let y = run_fake_quantize_per_channel(vx, vs, vz, 1, -3, 3)
                .expect("fq_pc")
                .copy_to_host_f32()
                .expect("d2h");
            let gx = run_fake_quantize_per_channel_backward(vgo, vx, vs, vz, 1, -3, 3)
                .expect("fq_pc_bwd")
                .copy_to_host_f32()
                .expect("d2h");
            let y64: Vec<f64> = y.into_iter().map(f64::from).collect();
            let gx64: Vec<f64> = gx.into_iter().map(f64::from).collect();
            let (exp_y, exp_gx) = if zdt.is_floating_point() {
                (&exp_pc_y_flt, &exp_pc_gx_flt)
            } else {
                (&exp_pc_y_int, &exp_pc_gx_int)
            };
            assert_close(&y64, exp_y, 1e-6, "fq_pc_y");
            assert_close(&gx64, exp_gx, 1e-6, "fq_pc_gx");
        }
    }

    #[test]
    fn meta_device_all_ops_zero_byte_and_validation_errors() {
        let meta_before = crate::execution_stats().meta_ops;

        let w4_s = Shape::new(&[3, 2]);
        let w4_st = Strides::contiguous(&w4_s);
        let sc4_s = Shape::new(&[3, 2]);
        let sc4_st = Strides::contiguous(&sc4_s);
        let x_s = Shape::new(&[2, 4]);
        let x_st = Strides::contiguous(&x_s);
        let go_s = Shape::new(&[2, 3]);
        let go_st = Strides::contiguous(&go_s);
        let b_s = Shape::new(&[3]);
        let b_st = Strides::contiguous(&b_s);

        let mw4 = meta::empty_output(&w4_s, DType::U8);
        let msc4 = meta::empty_output(&sc4_s, DType::F32);
        let mz4 = meta::empty_output(&sc4_s, DType::U8);
        let mx = meta::empty_output(&x_s, DType::F16);
        let mgo = meta::empty_output(&go_s, DType::F16);
        let mb = meta::empty_output(&b_s, DType::F16);

        let vw4 = TensorView {
            buf: &mw4,
            shape: &w4_s,
            strides: &w4_st,
            offset: 0,
            dtype: DType::U8,
        };
        let vsc4 = TensorView {
            buf: &msc4,
            shape: &sc4_s,
            strides: &sc4_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vz4 = TensorView {
            buf: &mz4,
            shape: &sc4_s,
            strides: &sc4_st,
            offset: 0,
            dtype: DType::U8,
        };
        let vx = TensorView {
            buf: &mx,
            shape: &x_s,
            strides: &x_st,
            offset: 0,
            dtype: DType::F16,
        };
        let vgo = TensorView {
            buf: &mgo,
            shape: &go_s,
            strides: &go_st,
            offset: 0,
            dtype: DType::F16,
        };
        let vb = TensorView {
            buf: &mb,
            shape: &b_s,
            strides: &b_st,
            offset: 0,
            dtype: DType::F16,
        };

        let (ds, db) = run_int4_dequant(vw4, vsc4, Some(vz4), 3, 4, 2, DType::F16).expect("m1");
        assert_eq!(ds.dims(), &[3, 4]);
        assert_eq!(db.device(), Device::Meta);
        assert_eq!(db.byte_len(), 24);

        let (ls, lb) = run_int4_linear(vx, vw4, vsc4, Some(vz4), Some(vb), 3, 4, 2).expect("m2");
        assert_eq!(ls.dims(), &[2, 3]);
        assert_eq!(lb.byte_len(), 12);

        let gxb = run_int4_linear_backward_x(vgo, vw4, vsc4, Some(vz4), 3, 4, 2).expect("m3");
        assert_eq!(gxb.device(), Device::Meta);
        assert_eq!(gxb.byte_len(), 16);

        // NF4 double-quant on Meta
        let nf_w_s = Shape::new(&[6]);
        let nf_w_st = Strides::contiguous(&nf_w_s);
        let nf_abs_s = Shape::new(&[3]);
        let nf_abs_st = Strides::contiguous(&nf_abs_s);
        let nf_dq_s = Shape::new(&[2]);
        let nf_dq_st = Strides::contiguous(&nf_dq_s);
        let mnfw = meta::empty_output(&nf_w_s, DType::U8);
        let mnfa = meta::empty_output(&nf_abs_s, DType::U8);
        let mnfd = meta::empty_output(&nf_dq_s, DType::F32);
        let vnfw = TensorView {
            buf: &mnfw,
            shape: &nf_w_s,
            strides: &nf_w_st,
            offset: 0,
            dtype: DType::U8,
        };
        let vnfa = TensorView {
            buf: &mnfa,
            shape: &nf_abs_s,
            strides: &nf_abs_st,
            offset: 0,
            dtype: DType::U8,
        };
        let vnfd = TensorView {
            buf: &mnfd,
            shape: &nf_dq_s,
            strides: &nf_dq_st,
            offset: 0,
            dtype: DType::F32,
        };

        let (nds, ndb) =
            run_nf4_dequant(vnfw, vnfa, Some(vnfd), 3, 4, 4, 2, DType::BF16).expect("m4");
        assert_eq!(nds.dims(), &[3, 4]);
        assert_eq!(ndb.byte_len(), 24);
        let (nls, nlb) =
            run_nf4_linear(vx, vnfw, vnfa, Some(vnfd), Some(vb), 3, 4, 4, 2).expect("m5");
        assert_eq!(nls.dims(), &[2, 3]);
        assert_eq!(nlb.byte_len(), 12);
        let ngxb = run_nf4_linear_backward_x(vgo, vnfw, vnfa, Some(vnfd), 3, 4, 4, 2).expect("m6");
        assert_eq!(ngxb.byte_len(), 16);

        // FakeQuantize per-tensor & per-channel on Meta
        let fq1 = run_fake_quantize_per_tensor(vx, 0.1, 0, -128, 127).expect("m7");
        assert_eq!(fq1.byte_len(), 16);
        let fq2 = run_fake_quantize_per_tensor_backward(vx, vx, 0.1, 0, -128, 127).expect("m8");
        assert_eq!(fq2.byte_len(), 16);

        let c4_s = Shape::new(&[4]);
        let c4_st = Strides::contiguous(&c4_s);
        let msc = meta::empty_output(&c4_s, DType::F32);
        let mzp = meta::empty_output(&c4_s, DType::I32);
        let vsc = TensorView {
            buf: &msc,
            shape: &c4_s,
            strides: &c4_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vzp = TensorView {
            buf: &mzp,
            shape: &c4_s,
            strides: &c4_st,
            offset: 0,
            dtype: DType::I32,
        };
        let fq3 = run_fake_quantize_per_channel(vx, vsc, vzp, 1, 0, 255).expect("m9");
        assert_eq!(fq3.byte_len(), 16);
        let fq4 = run_fake_quantize_per_channel_backward(vx, vx, vsc, vzp, 1, 0, 255).expect("m10");
        assert_eq!(fq4.byte_len(), 16);

        assert!(crate::execution_stats().meta_ops >= meta_before + 10);

        // Error cases
        assert!(matches!(
            run_int4_dequant(vw4, vsc4, None, 3, 4, 0, DType::F32),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            run_int4_dequant(vw4, vsc4, None, 3, 4, 3, DType::F32),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            run_int4_dequant(vw4, vsc4, None, 0, 4, 2, DType::F32),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            run_nf4_dequant(vnfw, vnfa, Some(vnfd), 3, 4, 0, 2, DType::F32),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            run_nf4_dequant(vnfw, vnfa, Some(vnfd), 3, 4, 5, 2, DType::F32),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            run_nf4_dequant(vnfw, vnfa, Some(vnfd), 3, 4, 4, 0, DType::F32),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            run_fake_quantize_per_tensor(vx, 0.0, 0, -128, 127),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            run_fake_quantize_per_tensor(vx, -0.5, 0, -128, 127),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            run_fake_quantize_per_tensor(vx, f64::NAN, 0, -128, 127),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            run_fake_quantize_per_tensor(vx, f64::INFINITY, 0, -128, 127),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            run_fake_quantize_per_tensor(vx, 0.1, 0, 10, 5),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            run_fake_quantize_per_channel(vx, vsc, vzp, 2, 0, 255),
            Err(FireError::OutOfBounds(_) | FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            run_fake_quantize_per_channel(vx, vsc, vzp, 1, 10, 5),
            Err(FireError::InvalidArgument(_))
        ));

        // CPU invalid per-channel scale values (negative, zero, NaN, Inf)
        let bad_x = make_float_buf(Device::Cpu, &[1.0, 2.0, 3.0, 4.0], DType::F32);
        let bad_z = make_i32_buf(Device::Cpu, &[0, 0]);
        let bx_s = Shape::new(&[2, 2]);
        let bx_st = Strides::contiguous(&bx_s);
        let c2_s = Shape::new(&[2]);
        let c2_st = Strides::contiguous(&c2_s);
        let vbx = TensorView {
            buf: &bad_x,
            shape: &bx_s,
            strides: &bx_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vbz = TensorView {
            buf: &bad_z,
            shape: &c2_s,
            strides: &c2_st,
            offset: 0,
            dtype: DType::I32,
        };
        for bad_val in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            let bad_sc = make_float_buf(Device::Cpu, &[0.5, bad_val], DType::F32);
            let vbsc = TensorView {
                buf: &bad_sc,
                shape: &c2_s,
                strides: &c2_st,
                offset: 0,
                dtype: DType::F32,
            };
            assert!(matches!(
                run_fake_quantize_per_channel(vbx, vbsc, vbz, 1, -8, 7),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                run_fake_quantize_per_channel_backward(vbx, vbx, vbsc, vbz, 1, -8, 7),
                Err(FireError::InvalidArgument(_))
            ));
        }
    }

    #[test]
    fn igpu_parity_all_ops_f32_f16_bf16_zero_fallback() {
        if !crate::igpu_is_available() {
            return;
        }

        let fb_before = crate::execution_stats().cpu_fallback_ops;
        let igpu_before = crate::execution_stats().igpu_ops;

        // 1) INT4 symmetric + asymmetric (dequant, linear, backward_x) across F32, F16, BF16
        let out_f = 3usize;
        let in_f = 6usize;
        let group_size = 3usize;
        let nibbles: Vec<u8> = (0..(out_f * in_f))
            .map(|i| ((i * 5 + 1) % 16) as u8)
            .collect();
        let packed = pack_nibbles_2d(out_f, in_f, &nibbles);
        let scales = vec![0.25, 0.5, 0.125, 0.75, 0.375, 0.625];
        let zeros = vec![8u8, 5, 7, 10, 6, 9];
        let x_vals = vec![
            0.5, -1.0, 0.25, 1.5, -0.75, 0.5, // row 0
            -0.25, 0.75, -1.25, 0.5, 1.0, -0.5, // row 1
        ];
        let bias_vals = vec![0.125, -0.25, 0.5];
        let go_vals = vec![1.0, -0.5, 0.25, -0.75, 0.5, 1.25];

        let w_s = Shape::new(&[out_f, in_f.div_ceil(2)]);
        let w_st = Strides::contiguous(&w_s);
        let sg_s = Shape::new(&[out_f, in_f / group_size]);
        let sg_st = Strides::contiguous(&sg_s);
        let x_s = Shape::new(&[2, in_f]);
        let x_st = Strides::contiguous(&x_s);
        let b_s = Shape::new(&[out_f]);
        let b_st = Strides::contiguous(&b_s);
        let go_s = Shape::new(&[2, out_f]);
        let go_st = Strides::contiguous(&go_s);

        let w_cpu = make_u8_buf(Device::Cpu, &packed);
        let s_cpu = make_float_buf(Device::Cpu, &scales, DType::F32);
        let z_cpu = make_u8_buf(Device::Cpu, &zeros);
        let w_gpu = make_u8_buf(Device::Igpu, &packed);
        let s_gpu = make_float_buf(Device::Igpu, &scales, DType::F32);
        let z_gpu = make_u8_buf(Device::Igpu, &zeros);

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let tol = match dtype {
                DType::F32 => 1e-5,
                DType::F16 => 1e-2,
                DType::BF16 => 4e-2,
                _ => 1e-4,
            };
            let x_cpu = make_float_buf(Device::Cpu, &x_vals, dtype);
            let b_cpu = make_float_buf(Device::Cpu, &bias_vals, dtype);
            let go_cpu = make_float_buf(Device::Cpu, &go_vals, dtype);
            let x_gpu = make_float_buf(Device::Igpu, &x_vals, dtype);
            let b_gpu = make_float_buf(Device::Igpu, &bias_vals, dtype);
            let go_gpu = make_float_buf(Device::Igpu, &go_vals, dtype);

            let vw_c = TensorView {
                buf: &w_cpu,
                shape: &w_s,
                strides: &w_st,
                offset: 0,
                dtype: DType::U8,
            };
            let vs_c = TensorView {
                buf: &s_cpu,
                shape: &sg_s,
                strides: &sg_st,
                offset: 0,
                dtype: DType::F32,
            };
            let vz_c = TensorView {
                buf: &z_cpu,
                shape: &sg_s,
                strides: &sg_st,
                offset: 0,
                dtype: DType::U8,
            };
            let vx_c = TensorView {
                buf: &x_cpu,
                shape: &x_s,
                strides: &x_st,
                offset: 0,
                dtype,
            };
            let vb_c = TensorView {
                buf: &b_cpu,
                shape: &b_s,
                strides: &b_st,
                offset: 0,
                dtype,
            };
            let vgo_c = TensorView {
                buf: &go_cpu,
                shape: &go_s,
                strides: &go_st,
                offset: 0,
                dtype,
            };

            let vw_g = TensorView {
                buf: &w_gpu,
                shape: &w_s,
                strides: &w_st,
                offset: 0,
                dtype: DType::U8,
            };
            let vs_g = TensorView {
                buf: &s_gpu,
                shape: &sg_s,
                strides: &sg_st,
                offset: 0,
                dtype: DType::F32,
            };
            let vz_g = TensorView {
                buf: &z_gpu,
                shape: &sg_s,
                strides: &sg_st,
                offset: 0,
                dtype: DType::U8,
            };
            let vx_g = TensorView {
                buf: &x_gpu,
                shape: &x_s,
                strides: &x_st,
                offset: 0,
                dtype,
            };
            let vb_g = TensorView {
                buf: &b_gpu,
                shape: &b_s,
                strides: &b_st,
                offset: 0,
                dtype,
            };
            let vgo_g = TensorView {
                buf: &go_gpu,
                shape: &go_s,
                strides: &go_st,
                offset: 0,
                dtype,
            };

            for asym in [false, true] {
                let zc = asym.then_some(vz_c);
                let zg = asym.then_some(vz_g);

                let (_, dc) = run_int4_dequant(vw_c, vs_c, zc, out_f, in_f, group_size, dtype)
                    .expect("cpu deq");
                let (_, dg) = run_int4_dequant(vw_g, vs_g, zg, out_f, in_f, group_size, dtype)
                    .expect("gpu deq");
                assert_close(
                    &decode_float_bytes(&dg.copy_to_host_bytes().expect("d2h"), dtype),
                    &decode_float_bytes(&dc.copy_to_host_bytes().expect("d2h"), dtype),
                    tol,
                    "igpu int4_dequant",
                );

                let (_, yc) =
                    run_int4_linear(vx_c, vw_c, vs_c, zc, Some(vb_c), out_f, in_f, group_size)
                        .expect("cpu lin");
                let (_, yg) =
                    run_int4_linear(vx_g, vw_g, vs_g, zg, Some(vb_g), out_f, in_f, group_size)
                        .expect("gpu lin");
                assert_close(
                    &decode_float_bytes(&yg.copy_to_host_bytes().expect("d2h"), dtype),
                    &decode_float_bytes(&yc.copy_to_host_bytes().expect("d2h"), dtype),
                    tol,
                    "igpu int4_linear",
                );

                let gxc =
                    run_int4_linear_backward_x(vgo_c, vw_c, vs_c, zc, out_f, in_f, group_size)
                        .expect("cpu gx");
                let gxg =
                    run_int4_linear_backward_x(vgo_g, vw_g, vs_g, zg, out_f, in_f, group_size)
                        .expect("gpu gx");
                assert_close(
                    &decode_float_bytes(&gxg.copy_to_host_bytes().expect("d2h"), dtype),
                    &decode_float_bytes(&gxc.copy_to_host_bytes().expect("d2h"), dtype),
                    tol,
                    "igpu int4_bwd_x",
                );
            }
        }

        // 2) NF4 single + double quant across F32, F16, BF16
        let nf_nibbles: Vec<u8> = (0..(out_f * in_f))
            .map(|i| ((i * 7 + 2) % 16) as u8)
            .collect();
        let nf_packed = pack_nibbles_flat(&nf_nibbles);
        let block_size = 6usize; // 18 / 6 = 3 blocks
        let dq_block_size = 2usize; // ceil(3 / 2) = 2 superblocks
        let abs_f32 = vec![0.5, 1.25, 0.75];
        let abs_u8 = vec![120u8, 240, 180];
        let dq_s2 = vec![0.005, 0.004];

        let nfw_s = Shape::new(&[nf_packed.len()]);
        let nfw_st = Strides::contiguous(&nfw_s);
        let nfa_s = Shape::new(&[3]);
        let nfa_st = Strides::contiguous(&nfa_s);
        let nfd_s = Shape::new(&[2]);
        let nfd_st = Strides::contiguous(&nfd_s);

        let nfw_c = make_u8_buf(Device::Cpu, &nf_packed);
        let nfa_f_c = make_float_buf(Device::Cpu, &abs_f32, DType::F32);
        let nfa_u_c = make_u8_buf(Device::Cpu, &abs_u8);
        let nfd_c = make_float_buf(Device::Cpu, &dq_s2, DType::F32);

        let nfw_g = make_u8_buf(Device::Igpu, &nf_packed);
        let nfa_f_g = make_float_buf(Device::Igpu, &abs_f32, DType::F32);
        let nfa_u_g = make_u8_buf(Device::Igpu, &abs_u8);
        let nfd_g = make_float_buf(Device::Igpu, &dq_s2, DType::F32);

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let tol = match dtype {
                DType::F32 => 1e-5,
                DType::F16 => 1e-2,
                DType::BF16 => 4e-2,
                _ => 1e-4,
            };
            let x_cpu = make_float_buf(Device::Cpu, &x_vals, dtype);
            let b_cpu = make_float_buf(Device::Cpu, &bias_vals, dtype);
            let go_cpu = make_float_buf(Device::Cpu, &go_vals, dtype);
            let x_gpu = make_float_buf(Device::Igpu, &x_vals, dtype);
            let b_gpu = make_float_buf(Device::Igpu, &bias_vals, dtype);
            let go_gpu = make_float_buf(Device::Igpu, &go_vals, dtype);

            let vx_c = TensorView {
                buf: &x_cpu,
                shape: &x_s,
                strides: &x_st,
                offset: 0,
                dtype,
            };
            let vb_c = TensorView {
                buf: &b_cpu,
                shape: &b_s,
                strides: &b_st,
                offset: 0,
                dtype,
            };
            let vgo_c = TensorView {
                buf: &go_cpu,
                shape: &go_s,
                strides: &go_st,
                offset: 0,
                dtype,
            };
            let vx_g = TensorView {
                buf: &x_gpu,
                shape: &x_s,
                strides: &x_st,
                offset: 0,
                dtype,
            };
            let vb_g = TensorView {
                buf: &b_gpu,
                shape: &b_s,
                strides: &b_st,
                offset: 0,
                dtype,
            };
            let vgo_g = TensorView {
                buf: &go_gpu,
                shape: &go_s,
                strides: &go_st,
                offset: 0,
                dtype,
            };

            let vnfw_c = TensorView {
                buf: &nfw_c,
                shape: &nfw_s,
                strides: &nfw_st,
                offset: 0,
                dtype: DType::U8,
            };
            let vnfw_g = TensorView {
                buf: &nfw_g,
                shape: &nfw_s,
                strides: &nfw_st,
                offset: 0,
                dtype: DType::U8,
            };
            let vnfd_c = TensorView {
                buf: &nfd_c,
                shape: &nfd_s,
                strides: &nfd_st,
                offset: 0,
                dtype: DType::F32,
            };
            let vnfd_g = TensorView {
                buf: &nfd_g,
                shape: &nfd_s,
                strides: &nfd_st,
                offset: 0,
                dtype: DType::F32,
            };

            for dq in [false, true] {
                let (va_c, vd_c, va_g, vd_g) = if dq {
                    (
                        TensorView {
                            buf: &nfa_u_c,
                            shape: &nfa_s,
                            strides: &nfa_st,
                            offset: 0,
                            dtype: DType::U8,
                        },
                        Some(vnfd_c),
                        TensorView {
                            buf: &nfa_u_g,
                            shape: &nfa_s,
                            strides: &nfa_st,
                            offset: 0,
                            dtype: DType::U8,
                        },
                        Some(vnfd_g),
                    )
                } else {
                    (
                        TensorView {
                            buf: &nfa_f_c,
                            shape: &nfa_s,
                            strides: &nfa_st,
                            offset: 0,
                            dtype: DType::F32,
                        },
                        None,
                        TensorView {
                            buf: &nfa_f_g,
                            shape: &nfa_s,
                            strides: &nfa_st,
                            offset: 0,
                            dtype: DType::F32,
                        },
                        None,
                    )
                };

                let (_, dc) = run_nf4_dequant(
                    vnfw_c,
                    va_c,
                    vd_c,
                    out_f,
                    in_f,
                    block_size,
                    dq_block_size,
                    dtype,
                )
                .expect("cpu nf4 deq");
                let (_, dg) = run_nf4_dequant(
                    vnfw_g,
                    va_g,
                    vd_g,
                    out_f,
                    in_f,
                    block_size,
                    dq_block_size,
                    dtype,
                )
                .expect("gpu nf4 deq");
                assert_close(
                    &decode_float_bytes(&dg.copy_to_host_bytes().expect("d2h"), dtype),
                    &decode_float_bytes(&dc.copy_to_host_bytes().expect("d2h"), dtype),
                    tol,
                    "igpu nf4_dequant",
                );

                let (_, yc) = run_nf4_linear(
                    vx_c,
                    vnfw_c,
                    va_c,
                    vd_c,
                    Some(vb_c),
                    out_f,
                    in_f,
                    block_size,
                    dq_block_size,
                )
                .expect("cpu nf4 lin");
                let (_, yg) = run_nf4_linear(
                    vx_g,
                    vnfw_g,
                    va_g,
                    vd_g,
                    Some(vb_g),
                    out_f,
                    in_f,
                    block_size,
                    dq_block_size,
                )
                .expect("gpu nf4 lin");
                assert_close(
                    &decode_float_bytes(&yg.copy_to_host_bytes().expect("d2h"), dtype),
                    &decode_float_bytes(&yc.copy_to_host_bytes().expect("d2h"), dtype),
                    tol,
                    "igpu nf4_linear",
                );

                let gxc = run_nf4_linear_backward_x(
                    vgo_c,
                    vnfw_c,
                    va_c,
                    vd_c,
                    out_f,
                    in_f,
                    block_size,
                    dq_block_size,
                )
                .expect("cpu nf4 gx");
                let gxg = run_nf4_linear_backward_x(
                    vgo_g,
                    vnfw_g,
                    va_g,
                    vd_g,
                    out_f,
                    in_f,
                    block_size,
                    dq_block_size,
                )
                .expect("gpu nf4 gx");
                assert_close(
                    &decode_float_bytes(&gxg.copy_to_host_bytes().expect("d2h"), dtype),
                    &decode_float_bytes(&gxc.copy_to_host_bytes().expect("d2h"), dtype),
                    tol,
                    "igpu nf4_bwd_x",
                );
            }
        }

        // 3) FakeQuantize per-tensor & per-channel (I32, I64, F32 zero_point) across F32, F16, BF16
        let fq_x = vec![
            -2.0, -1.5, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75, -0.5, 0.5, 2.5, -3.0,
        ];
        let fq_go: Vec<f64> = (1..=12).map(|v| v as f64 * 0.5).collect();
        let fq_s = Shape::new(&[2, 3, 2]);
        let fq_st = Strides::contiguous(&fq_s);
        let c3_s = Shape::new(&[3]);
        let c3_st = Strides::contiguous(&c3_s);
        let sc_vals = vec![0.5, 0.25, 1.0];
        let zp_i32_vals = vec![1i32, 0, -2];
        let zp_i64_vals = vec![1i64, 0, -2];
        let zp_f32_vals = vec![1.0f64, 0.0, -2.0];

        let sc_c = make_float_buf(Device::Cpu, &sc_vals, DType::F32);
        let sc_g = make_float_buf(Device::Igpu, &sc_vals, DType::F32);
        let zi32_c = make_i32_buf(Device::Cpu, &zp_i32_vals);
        let zi32_g = make_i32_buf(Device::Igpu, &zp_i32_vals);
        let zi64_c = make_i64_buf(Device::Cpu, &zp_i64_vals);
        let zi64_g = make_i64_buf(Device::Igpu, &zp_i64_vals);
        let zf32_c = make_float_buf(Device::Cpu, &zp_f32_vals, DType::F32);
        let zf32_g = make_float_buf(Device::Igpu, &zp_f32_vals, DType::F32);

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let xc = make_float_buf(Device::Cpu, &fq_x, dtype);
            let goc = make_float_buf(Device::Cpu, &fq_go, dtype);
            let xg = make_float_buf(Device::Igpu, &fq_x, dtype);
            let gog = make_float_buf(Device::Igpu, &fq_go, dtype);

            let vxc = TensorView {
                buf: &xc,
                shape: &fq_s,
                strides: &fq_st,
                offset: 0,
                dtype,
            };
            let vgoc = TensorView {
                buf: &goc,
                shape: &fq_s,
                strides: &fq_st,
                offset: 0,
                dtype,
            };
            let vxg = TensorView {
                buf: &xg,
                shape: &fq_s,
                strides: &fq_st,
                offset: 0,
                dtype,
            };
            let vgog = TensorView {
                buf: &gog,
                shape: &fq_s,
                strides: &fq_st,
                offset: 0,
                dtype,
            };

            let yc = run_fake_quantize_per_tensor(vxc, 0.5, 1, -2, 3).expect("cpu fq_pt");
            let yg = run_fake_quantize_per_tensor(vxg, 0.5, 1, -2, 3).expect("gpu fq_pt");
            assert_close(
                &decode_float_bytes(&yg.copy_to_host_bytes().expect("d2h"), dtype),
                &decode_float_bytes(&yc.copy_to_host_bytes().expect("d2h"), dtype),
                1e-5,
                "igpu fq_pt",
            );

            let gxc = run_fake_quantize_per_tensor_backward(vgoc, vxc, 0.5, 1, -2, 3)
                .expect("cpu fq_pt_bwd");
            let gxg = run_fake_quantize_per_tensor_backward(vgog, vxg, 0.5, 1, -2, 3)
                .expect("gpu fq_pt_bwd");
            assert_close(
                &decode_float_bytes(&gxg.copy_to_host_bytes().expect("d2h"), dtype),
                &decode_float_bytes(&gxc.copy_to_host_bytes().expect("d2h"), dtype),
                1e-5,
                "igpu fq_pt_bwd",
            );

            let vsc_c = TensorView {
                buf: &sc_c,
                shape: &c3_s,
                strides: &c3_st,
                offset: 0,
                dtype: DType::F32,
            };
            let vsc_g = TensorView {
                buf: &sc_g,
                shape: &c3_s,
                strides: &c3_st,
                offset: 0,
                dtype: DType::F32,
            };

            for (zc_buf, zg_buf, zdt) in [
                (&zi32_c, &zi32_g, DType::I32),
                (&zi64_c, &zi64_g, DType::I64),
                (&zf32_c, &zf32_g, DType::F32),
            ] {
                let vzc = TensorView {
                    buf: zc_buf,
                    shape: &c3_s,
                    strides: &c3_st,
                    offset: 0,
                    dtype: zdt,
                };
                let vzg = TensorView {
                    buf: zg_buf,
                    shape: &c3_s,
                    strides: &c3_st,
                    offset: 0,
                    dtype: zdt,
                };

                let pcyc =
                    run_fake_quantize_per_channel(vxc, vsc_c, vzc, 1, -3, 3).expect("cpu fq_pc");
                let pcyg =
                    run_fake_quantize_per_channel(vxg, vsc_g, vzg, 1, -3, 3).expect("gpu fq_pc");
                assert_close(
                    &decode_float_bytes(&pcyg.copy_to_host_bytes().expect("d2h"), dtype),
                    &decode_float_bytes(&pcyc.copy_to_host_bytes().expect("d2h"), dtype),
                    1e-5,
                    "igpu fq_pc",
                );

                let pcgxc = run_fake_quantize_per_channel_backward(vgoc, vxc, vsc_c, vzc, 1, -3, 3)
                    .expect("cpu fq_pc_bwd");
                let pcgxg = run_fake_quantize_per_channel_backward(vgog, vxg, vsc_g, vzg, 1, -3, 3)
                    .expect("gpu fq_pc_bwd");
                assert_close(
                    &decode_float_bytes(&pcgxg.copy_to_host_bytes().expect("d2h"), dtype),
                    &decode_float_bytes(&pcgxc.copy_to_host_bytes().expect("d2h"), dtype),
                    1e-5,
                    "igpu fq_pc_bwd",
                );
            }
        }

        // 4) Per-channel invalid scale atomic err_flag on iGPU (0 fallback!) + 0-numel handling
        let bad_sc_g = make_float_buf(Device::Igpu, &[0.5, 0.0, 1.0], DType::F32);
        let xg_f32 = make_float_buf(Device::Igpu, &fq_x, DType::F32);
        let vxg_f32 = TensorView {
            buf: &xg_f32,
            shape: &fq_s,
            strides: &fq_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vbad_sc_g = TensorView {
            buf: &bad_sc_g,
            shape: &c3_s,
            strides: &c3_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vzi32_g = TensorView {
            buf: &zi32_g,
            shape: &c3_s,
            strides: &c3_st,
            offset: 0,
            dtype: DType::I32,
        };
        assert!(matches!(
            run_fake_quantize_per_channel(vxg_f32, vbad_sc_g, vzi32_g, 1, -3, 3),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            run_fake_quantize_per_channel_backward(vxg_f32, vxg_f32, vbad_sc_g, vzi32_g, 1, -3, 3),
            Err(FireError::InvalidArgument(_))
        ));

        // 0-numel tensors on iGPU (must NOT launch 0-size NDRange)
        let empty_s = Shape::new(&[0, 3, 2]);
        let empty_st = Strides::contiguous(&empty_s);
        let empty_g = StorageBuffer::alloc_zeroed(Device::Igpu, 0).expect("empty igpu");
        let vempty_g = TensorView {
            buf: &empty_g,
            shape: &empty_s,
            strides: &empty_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vsc_g = TensorView {
            buf: &sc_g,
            shape: &c3_s,
            strides: &c3_st,
            offset: 0,
            dtype: DType::F32,
        };
        let e1 = run_fake_quantize_per_tensor(vempty_g, 0.5, 0, -8, 7).expect("empty fq_pt");
        assert_eq!(e1.byte_len(), 0);
        let e2 =
            run_fake_quantize_per_channel(vempty_g, vsc_g, vzi32_g, 1, -8, 7).expect("empty fq_pc");
        assert_eq!(e2.byte_len(), 0);
        assert!(matches!(
            run_fake_quantize_per_channel(vempty_g, vbad_sc_g, vzi32_g, 1, -8, 7),
            Err(FireError::InvalidArgument(_))
        ));

        let empty_lin_s = Shape::new(&[0, in_f]);
        let empty_lin_st = Strides::contiguous(&empty_lin_s);
        let vempty_lin = TensorView {
            buf: &empty_g,
            shape: &empty_lin_s,
            strides: &empty_lin_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vw_g = TensorView {
            buf: &w_gpu,
            shape: &w_s,
            strides: &w_st,
            offset: 0,
            dtype: DType::U8,
        };
        let vs_g = TensorView {
            buf: &s_gpu,
            shape: &sg_s,
            strides: &sg_st,
            offset: 0,
            dtype: DType::F32,
        };
        let (es, eb) = run_int4_linear(vempty_lin, vw_g, vs_g, None, None, out_f, in_f, group_size)
            .expect("empty int4_linear");
        assert_eq!(es.dims(), &[0, out_f]);
        assert_eq!(eb.byte_len(), 0);

        let fb_after = crate::execution_stats().cpu_fallback_ops;
        let igpu_after = crate::execution_stats().igpu_ops;
        assert_eq!(
            fb_after - fb_before,
            0,
            "all iGPU INT4/NF4/FakeQuantize F32/F16/BF16 ops must have ZERO CPU fallbacks"
        );
        assert!(igpu_after > igpu_before + 30);
    }

    #[test]
    fn strided_views_scalar_and_nan_inf_edge_cases() {
        let devices: Vec<Device> = if crate::igpu_is_available() {
            vec![Device::Cpu, Device::Igpu]
        } else {
            vec![Device::Cpu]
        };

        // 0-D scalar fake_quantize_per_tensor + NaN/Inf behavior
        let s0 = Shape::new(&[]);
        let st0 = Strides::contiguous(&s0);
        let s4 = Shape::new(&[4]);
        let st4 = Strides::contiguous(&s4);

        for dev in &devices {
            let x0 = make_float_buf(*dev, &[0.75], DType::F32);
            let go0 = make_float_buf(*dev, &[3.0], DType::F32);
            let vx0 = TensorView {
                buf: &x0,
                shape: &s0,
                strides: &st0,
                offset: 0,
                dtype: DType::F32,
            };
            let vgo0 = TensorView {
                buf: &go0,
                shape: &s0,
                strides: &st0,
                offset: 0,
                dtype: DType::F32,
            };
            let y0 = run_fake_quantize_per_tensor(vx0, 0.5, 0, -4, 4)
                .expect("scalar fq")
                .copy_to_host_f32()
                .expect("d2h");
            assert_eq!(y0, vec![1.0]); // 0.75/0.5 = 1.5 -> ties_even = 2 -> 2*0.5 = 1.0
            let gx0 = run_fake_quantize_per_tensor_backward(vgo0, vx0, 0.5, 0, -4, 4)
                .expect("scalar fq bwd")
                .copy_to_host_f32()
                .expect("d2h");
            assert_eq!(gx0, vec![3.0]);

            // NaN, +Inf, -Inf, normal
            let special = make_float_buf(
                *dev,
                &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.5],
                DType::F32,
            );
            let go4 = make_float_buf(*dev, &[1.0, 2.0, 3.0, 4.0], DType::F32);
            let vsp = TensorView {
                buf: &special,
                shape: &s4,
                strides: &st4,
                offset: 0,
                dtype: DType::F32,
            };
            let vgo4 = TensorView {
                buf: &go4,
                shape: &s4,
                strides: &st4,
                offset: 0,
                dtype: DType::F32,
            };
            let y_sp = run_fake_quantize_per_tensor(vsp, 0.5, 1, -2, 3)
                .expect("special fq")
                .copy_to_host_f32()
                .expect("d2h");
            assert!(
                y_sp[0].is_nan(),
                "NaN must propagate in fake_quant on {dev}"
            );
            assert_eq!(y_sp[1], 1.0); // (3 - 1) * 0.5
            assert_eq!(y_sp[2], -1.5); // (-2 - 1) * 0.5
            assert_eq!(y_sp[3], 0.5);
            let gx_sp = run_fake_quantize_per_tensor_backward(vgo4, vsp, 0.5, 1, -2, 3)
                .expect("special fq bwd")
                .copy_to_host_f32()
                .expect("d2h");
            assert_eq!(gx_sp, vec![0.0, 0.0, 0.0, 4.0]);

            // Non-contiguous transposed + offset x view into INT4 linear
            // Underlying buffer has 2 prefix padding elements + [4, 2] column-major layout representing [2, 4]
            // Logical x [2, 4]: [[1, 2, 3, 4], [5, 6, 7, 8]]
            // Stored transposed as [4, 2]: [1, 5, 2, 6, 3, 7, 4, 8] at offset 2
            let raw_x = make_float_buf(
                *dev,
                &[99.0, 99.0, 1.0, 5.0, 2.0, 6.0, 3.0, 7.0, 4.0, 8.0],
                DType::F32,
            );
            let x_shape = Shape::new(&[2, 4]);
            let x_strides = Strides::new(&[1, 2]);
            let vx_strided = TensorView {
                buf: &raw_x,
                shape: &x_shape,
                strides: &x_strides,
                offset: 2,
                dtype: DType::F32,
            };
            // Weight [2, 4] symmetric INT4: row 0 = [9, 9, 9, 9] -> w_hat = [1, 1, 1, 1];
            // row 1 = [7, 9, 7, 9] -> w_hat = [-1, 1, -1, 1], scale = 1.0
            let packed = pack_nibbles_2d(2, 4, &[9, 9, 9, 9, 7, 9, 7, 9]);
            let w_buf = make_u8_buf(*dev, &packed);
            let s_buf = make_float_buf(*dev, &[1.0, 1.0], DType::F32);
            let w_shape = Shape::new(&[2, 2]);
            let w_st = Strides::contiguous(&w_shape);
            let s_shape = Shape::new(&[2, 1]);
            let s_st = Strides::contiguous(&s_shape);
            let vw = TensorView {
                buf: &w_buf,
                shape: &w_shape,
                strides: &w_st,
                offset: 0,
                dtype: DType::U8,
            };
            let vs = TensorView {
                buf: &s_buf,
                shape: &s_shape,
                strides: &s_st,
                offset: 0,
                dtype: DType::F32,
            };
            let (ys, yb) =
                run_int4_linear(vx_strided, vw, vs, None, None, 2, 4, 4).expect("strided int4");
            assert_eq!(ys.dims(), &[2, 2]);
            // row 0: [1+2+3+4=10, -1+2-3+4=2], row 1: [5+6+7+8=26, -5+6-7+8=2]
            assert_eq!(
                yb.copy_to_host_f32().expect("d2h"),
                vec![10.0, 2.0, 26.0, 2.0]
            );
        }
    }
}
