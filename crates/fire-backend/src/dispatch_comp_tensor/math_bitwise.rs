//! Complementary floating-point binary, `frexp`/`ldexp`, integer binary, and bitwise dispatchers.

use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::{CompFloatBinaryOp, CompIntBinaryOp};
use crate::cpu::comp_tensor_ops as cpu_ops;
use crate::cpu::ensure_float_dtype;
use crate::dispatch_cuda_rocm::{
    run_cuda_or_rocm_bitwise_not, run_cuda_or_rocm_comp_float_binary,
    run_cuda_or_rocm_comp_int_binary, run_discrete_gpu_host_fallback_pair,
    run_discrete_gpu_host_fallback_shaped,
};
use crate::dispatch_ext::is_igpu_native_float;
use crate::igpu::kernels_comp_tensor::is_igpu_native_scalar;
use crate::{
    cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};
/// Dispatches broadcasted `CompFloatBinaryOp` (`Hypot`, `Copysign`, `Nextafter`, `Heaviside`)
/// natively across CPU, OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
pub fn run_comp_float_binary(
    op: CompFloatBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "comp_float_binary")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op:?}: dtype mismatch ({} vs {})",
            a.dtype, b.dtype
        )));
    }
    ensure_float_dtype(a.dtype, "comp_float_binary")?;
    let out_shape = Shape::broadcast(a.shape, b.shape)?;
    match a.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_comp_float_binary(cpu_pool(), op, a, b)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(a.dtype) {
                let (shape, out, cu, hit) = ctx.run_comp_float_binary(op, a, b)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let (shape, cpu_out) = cpu_ops::run_comp_float_binary(
                cpu_pool(),
                op,
                rebind_view(a, &ha),
                rebind_view(b, &hb),
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let _ = a.strides.expand(a.shape, &out_shape)?;
            let _ = b.strides.expand(b.shape, &out_shape)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, a.dtype)))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            run_cuda_or_rocm_comp_float_binary(op, a, b, &out_shape)
        }
    }
}

/// Dispatches `frexp(x)` returning `(mantissa [x.dtype], exponent [DType::I32])`
/// natively across CPU, OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
pub fn run_frexp(x: TensorView<'_>) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_float_dtype(x.dtype, "frexp")?;
    match x.device() {
        Device::Cpu => {
            let (m, e) = cpu_ops::run_frexp(cpu_pool(), x)?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(m), StorageBuffer::Cpu(e)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (m, e, cu, hit) = ctx.run_frexp(x)?;
                record_igpu_op(cu, hit);
                return Ok((StorageBuffer::Igpu(m), StorageBuffer::Igpu(e)));
            }
            let hx = host_copy_buffer(x)?;
            let (m, e) = cpu_ops::run_frexp(cpu_pool(), rebind_view(x, &hx))?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, m.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, e.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(x.shape, DType::I32),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_pair(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_ops::run_frexp(cpu_pool(), rebind_view(x, &hx))
            })
        }
    }
}

/// Dispatches broadcasted `ldexp(x, exp) = x * 2^exp` natively across CPU,
/// OpenCL iGPU (`x` in `F32`/`F16`/`BF16`, `exp` in `I8`/`U8`/`I32`/`I64`/`Bool`), and Meta.
pub fn run_ldexp(x: TensorView<'_>, exp: TensorView<'_>) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), exp.device(), "ldexp")?;
    ensure_float_dtype(x.dtype, "ldexp")?;
    cpu_ops::ensure_int_or_bool_dtype(exp.dtype, "ldexp")?;
    let out_shape = Shape::broadcast(x.shape, exp.shape)?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_ldexp(cpu_pool(), x, exp)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) && is_igpu_native_scalar(exp.dtype) {
                let (shape, out, cu, hit) = ctx.run_ldexp(x, exp)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let he = host_copy_buffer(exp)?;
            let (shape, cpu_out) =
                cpu_ops::run_ldexp(cpu_pool(), rebind_view(x, &hx), rebind_view(exp, &he))?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let _ = x.strides.expand(x.shape, &out_shape)?;
            let _ = exp.strides.expand(exp.shape, &out_shape)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                let he = host_copy_buffer(exp)?;
                cpu_ops::run_ldexp(cpu_pool(), rebind_view(x, &hx), rebind_view(exp, &he))
            })
        }
    }
}

/// Dispatches broadcasted `CompIntBinaryOp` (`Gcd`, `Lcm`, `BitwiseAnd`/`Or`/`Xor`,
/// `BitwiseLeftShift`, `BitwiseRightShift`) natively across CPU, OpenCL iGPU, and Meta.
pub fn run_comp_int_binary(
    op: CompIntBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "comp_int_binary")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op:?}: dtype mismatch ({} vs {})",
            a.dtype, b.dtype
        )));
    }
    cpu_ops::ensure_comp_int_dtype(op, a.dtype)?;
    let out_shape = Shape::broadcast(a.shape, b.shape)?;
    match a.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_comp_int_binary(cpu_pool(), op, a, b)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_scalar(a.dtype) {
                let (shape, out, cu, hit) = ctx.run_comp_int_binary(op, a, b)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let (shape, cpu_out) = cpu_ops::run_comp_int_binary(
                cpu_pool(),
                op,
                rebind_view(a, &ha),
                rebind_view(b, &hb),
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let _ = a.strides.expand(a.shape, &out_shape)?;
            let _ = b.strides.expand(b.shape, &out_shape)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, a.dtype)))
        }
        Device::Cuda(_) | Device::Rocm(_) => run_cuda_or_rocm_comp_int_binary(op, a, b, &out_shape),
    }
}

/// Dispatches `bitwise_not` (`!b` on `Bool`, bitwise complement `!x` on all integer dtypes)
/// natively across CPU, OpenCL iGPU, and Meta.
pub fn run_bitwise_not(a: TensorView<'_>) -> FireResult<StorageBuffer> {
    cpu_ops::ensure_int_or_bool_dtype(a.dtype, "bitwise_not")?;
    match a.device() {
        Device::Cpu => {
            let out = cpu_ops::run_bitwise_not(cpu_pool(), a)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_scalar(a.dtype) {
                let (out, cu, hit) = ctx.run_bitwise_not(a)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let ha = host_copy_buffer(a)?;
            let cpu_out = cpu_ops::run_bitwise_not(cpu_pool(), rebind_view(a, &ha))?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(a.shape, a.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => run_cuda_or_rocm_bitwise_not(a),
    }
}

/// Dispatches broadcasted exact two's-complement wrapping integer subtraction (`a.wrapping_sub(b)`)
/// natively across CPU, OpenCL iGPU (`cpu_fallback_ops == 0`), and Meta for `I8`, `U8`, `I32`, `I64`.
pub fn run_int_sub_wrap(
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "int_sub_wrap")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "int_sub_wrap: dtype mismatch ({} vs {})",
            a.dtype, b.dtype
        )));
    }
    cpu_ops::ensure_int_dtype(a.dtype, "int_sub_wrap")?;
    let out_shape = Shape::broadcast(a.shape, b.shape)?;
    match a.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_int_sub_wrap(cpu_pool(), a, b)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (shape, out, cu, hit) = ctx.run_int_sub_wrap(a, b)?;
            record_igpu_op(cu, hit);
            Ok((shape, StorageBuffer::Igpu(out)))
        }
        Device::Meta => {
            let _ = a.strides.expand(a.shape, &out_shape)?;
            let _ = b.strides.expand(b.shape, &out_shape)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, a.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let ha = host_copy_buffer(a)?;
                let hb = host_copy_buffer(b)?;
                cpu_ops::run_int_sub_wrap(cpu_pool(), rebind_view(a, &ha), rebind_view(b, &hb))
            })
        }
    }
}
