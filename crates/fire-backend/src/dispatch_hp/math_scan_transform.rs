//! High-priority elementwise math, analytical backwards, scans, and tensor transform dispatchers.

use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::{
    is_igpu_native_float_or_fp8, is_igpu_native_non_f64, validate_dim, validate_index_dtype,
};
use crate::cuda::kernels_core_ext::CudaSpecialBinaryOp;
use crate::dispatch_cuda_rocm::{
    is_discrete_gpu_native_float, run_discrete_gpu_host_fallback,
    run_discrete_gpu_host_fallback_pair, try_cuda_or_rocm_special_binary,
};
use crate::rocm::ops_dispatch::RocmSpecialBinaryOp;
use crate::{
    cpu, cpu_pool, cuda, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_cuda_op, record_fallback_op, record_igpu_op, record_meta_op, require_igpu,
    StorageBuffer, TensorView, UnaryOp,
};

/// Dispatches elementwise broadcasted `atan2(y, x)` natively across CPU, iGPU, and Meta.
pub fn run_atan2(y: TensorView<'_>, x: TensorView<'_>) -> FireResult<StorageBuffer> {
    ensure_same_device(y.device(), x.device(), "atan2")?;
    if y.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "atan2 dtype mismatch: {} vs {}",
            y.dtype, x.dtype
        )));
    }
    cpu::ensure_float_dtype(y.dtype, "atan2")?;
    let out_shape = Shape::broadcast(y.shape, x.shape)?;

    match y.device() {
        Device::Cpu => {
            let out = cpu::elementwise::run_atan2(cpu_pool(), y, x)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float_or_fp8(y.dtype) {
                let (out, cu, hit) = ctx.run_atan2(y, x)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hy = host_copy_buffer(y)?;
            let hx = host_copy_buffer(x)?;
            let cpu_out =
                cpu::elementwise::run_atan2(cpu_pool(), rebind_view(y, &hy), rebind_view(x, &hx))?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let _ = y.strides.expand(y.shape, &out_shape)?;
            let _ = x.strides.expand(x.shape, &out_shape)?;
            record_meta_op();
            Ok(meta::empty_output(&out_shape, y.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if let Some(out) = try_cuda_or_rocm_special_binary(
                Some(CudaSpecialBinaryOp::Atan2),
                Some(RocmSpecialBinaryOp::Atan2),
                y,
                x,
                &out_shape,
            )? {
                return Ok(out);
            }
            run_discrete_gpu_host_fallback(dev, || {
                let hy = host_copy_buffer(y)?;
                let hx = host_copy_buffer(x)?;
                cpu::elementwise::run_atan2(cpu_pool(), rebind_view(y, &hy), rebind_view(x, &hx))
            })
        }
    }
}

/// Dispatches analytical `atan2(y, x)` backward returning `(grad_y, grad_x)`.
pub fn run_atan2_backward(
    grad_out: TensorView<'_>,
    y: TensorView<'_>,
    x: TensorView<'_>,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_same_device(grad_out.device(), y.device(), "atan2_backward")?;
    ensure_same_device(y.device(), x.device(), "atan2_backward")?;
    if y.dtype != x.dtype || grad_out.dtype != y.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "atan2_backward dtype mismatch: grad_out={}, y={}, x={}",
            grad_out.dtype, y.dtype, x.dtype
        )));
    }
    cpu::ensure_float_dtype(y.dtype, "atan2_backward")?;
    let out_shape = Shape::broadcast(y.shape, x.shape)?;
    if grad_out.shape != &out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "atan2_backward grad_out shape {} does not match broadcast shape {out_shape}",
            grad_out.shape
        )));
    }

    match y.device() {
        Device::Cpu => {
            let (gy, gx) = cpu::elementwise::run_atan2_backward(cpu_pool(), grad_out, y, x)?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(gy), StorageBuffer::Cpu(gx)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float_or_fp8(y.dtype) {
                let (gy, gx, cu, hit) = ctx.run_atan2_backward(grad_out, y, x)?;
                record_igpu_op(cu, hit);
                return Ok((StorageBuffer::Igpu(gy), StorageBuffer::Igpu(gx)));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hy = host_copy_buffer(y)?;
            let hx = host_copy_buffer(x)?;
            let (gy_cpu, gx_cpu) = cpu::elementwise::run_atan2_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(y, &hy),
                rebind_view(x, &hx),
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gy_cpu.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gx_cpu.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                meta::empty_output(y.shape, y.dtype),
                meta::empty_output(x.shape, x.dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_pair(dev, || {
                let hg = host_copy_buffer(grad_out)?;
                let hy = host_copy_buffer(y)?;
                let hx = host_copy_buffer(x)?;
                cpu::elementwise::run_atan2_backward(
                    cpu_pool(),
                    rebind_view(grad_out, &hg),
                    rebind_view(y, &hy),
                    rebind_view(x, &hx),
                )
            })
        }
    }
}

/// Dispatches elementwise broadcasted `fmod(a, b)` (truncated remainder).
pub fn run_fmod(a: TensorView<'_>, b: TensorView<'_>) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "fmod")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "fmod dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    if a.dtype == DType::Bool {
        return Err(FireError::DTypeMismatch(
            "fmod does not support Bool dtype".into(),
        ));
    }
    let out_shape = Shape::broadcast(a.shape, b.shape)?;

    match a.device() {
        Device::Cpu => {
            let out = cpu::elementwise::run_fmod(cpu_pool(), a, b)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float_or_fp8(a.dtype) || a.dtype.is_integer() {
                let (out, cu, hit) = ctx.run_fmod(a, b)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let cpu_out =
                cpu::elementwise::run_fmod(cpu_pool(), rebind_view(a, &ha), rebind_view(b, &hb))?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let _ = a.strides.expand(a.shape, &out_shape)?;
            let _ = b.strides.expand(b.shape, &out_shape)?;
            record_meta_op();
            Ok(meta::empty_output(&out_shape, a.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if let Some(out) = try_cuda_or_rocm_special_binary(
                Some(CudaSpecialBinaryOp::Fmod),
                Some(RocmSpecialBinaryOp::Fmod),
                a,
                b,
                &out_shape,
            )? {
                return Ok(out);
            }
            run_discrete_gpu_host_fallback(dev, || {
                let ha = host_copy_buffer(a)?;
                let hb = host_copy_buffer(b)?;
                cpu::elementwise::run_fmod(cpu_pool(), rebind_view(a, &ha), rebind_view(b, &hb))
            })
        }
    }
}

/// Dispatches elementwise broadcasted `remainder(a, b)` (floored remainder).
pub fn run_remainder(a: TensorView<'_>, b: TensorView<'_>) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "remainder")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "remainder dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    if a.dtype == DType::Bool {
        return Err(FireError::DTypeMismatch(
            "remainder does not support Bool dtype".into(),
        ));
    }
    let out_shape = Shape::broadcast(a.shape, b.shape)?;

    match a.device() {
        Device::Cpu => {
            let out = cpu::elementwise::run_remainder(cpu_pool(), a, b)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float_or_fp8(a.dtype) || a.dtype.is_integer() {
                let (out, cu, hit) = ctx.run_remainder(a, b)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let cpu_out = cpu::elementwise::run_remainder(
                cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let _ = a.strides.expand(a.shape, &out_shape)?;
            let _ = b.strides.expand(b.shape, &out_shape)?;
            record_meta_op();
            Ok(meta::empty_output(&out_shape, a.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            cpu::elementwise::run_remainder(cpu_pool(), rebind_view(a, &ha), rebind_view(b, &hb))
        }),
    }
}

/// Dispatches elementwise broadcasted `lerp(start, end, weight)` with a scalar `weight`.
pub fn run_lerp_scalar(
    start: TensorView<'_>,
    end: TensorView<'_>,
    weight: f64,
) -> FireResult<StorageBuffer> {
    ensure_same_device(start.device(), end.device(), "lerp")?;
    if start.dtype != end.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "lerp dtype mismatch: {} vs {}",
            start.dtype, end.dtype
        )));
    }
    cpu::ensure_float_dtype(start.dtype, "lerp")?;
    let out_shape = Shape::broadcast(start.shape, end.shape)?;

    match start.device() {
        Device::Cpu => {
            let out = cpu::elementwise::run_lerp_scalar(cpu_pool(), start, end, weight)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float_or_fp8(start.dtype) {
                let (out, cu, hit) = ctx.run_lerp_scalar(start, end, weight as f32)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hs = host_copy_buffer(start)?;
            let he = host_copy_buffer(end)?;
            let cpu_out = cpu::elementwise::run_lerp_scalar(
                cpu_pool(),
                rebind_view(start, &hs),
                rebind_view(end, &he),
                weight,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let _ = start.strides.expand(start.shape, &out_shape)?;
            let _ = end.strides.expand(end.shape, &out_shape)?;
            record_meta_op();
            Ok(meta::empty_output(&out_shape, start.dtype))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(start.dtype) && out_shape.rank() <= 8 => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_lerp_scalar(start, end, weight as f32)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hs = host_copy_buffer(start)?;
            let he = host_copy_buffer(end)?;
            cpu::elementwise::run_lerp_scalar(
                cpu_pool(),
                rebind_view(start, &hs),
                rebind_view(end, &he),
                weight,
            )
        }),
    }
}

/// Dispatches elementwise 3-way broadcasted `lerp(start, end, weight)` with a tensor `weight`.
pub fn run_lerp_tensor(
    start: TensorView<'_>,
    end: TensorView<'_>,
    weight: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(start.device(), end.device(), "lerp")?;
    ensure_same_device(start.device(), weight.device(), "lerp")?;
    if start.dtype != end.dtype || start.dtype != weight.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "lerp dtype mismatch: start={}, end={}, weight={}",
            start.dtype, end.dtype, weight.dtype
        )));
    }
    cpu::ensure_float_dtype(start.dtype, "lerp")?;
    let se_shape = Shape::broadcast(start.shape, end.shape)?;
    let out_shape = Shape::broadcast(&se_shape, weight.shape)?;

    match start.device() {
        Device::Cpu => {
            let out = cpu::elementwise::run_lerp_tensor(cpu_pool(), start, end, weight)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float_or_fp8(start.dtype) {
                let (out, cu, hit) = ctx.run_lerp_tensor(start, end, weight)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hs = host_copy_buffer(start)?;
            let he = host_copy_buffer(end)?;
            let hw = host_copy_buffer(weight)?;
            let cpu_out = cpu::elementwise::run_lerp_tensor(
                cpu_pool(),
                rebind_view(start, &hs),
                rebind_view(end, &he),
                rebind_view(weight, &hw),
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let _ = start.strides.expand(start.shape, &out_shape)?;
            let _ = end.strides.expand(end.shape, &out_shape)?;
            let _ = weight.strides.expand(weight.shape, &out_shape)?;
            record_meta_op();
            Ok(meta::empty_output(&out_shape, start.dtype))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(start.dtype) && out_shape.rank() <= 8 => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_lerp_tensor(start, end, weight)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hs = host_copy_buffer(start)?;
            let he = host_copy_buffer(end)?;
            let hw = host_copy_buffer(weight)?;
            cpu::elementwise::run_lerp_tensor(
                cpu_pool(),
                rebind_view(start, &hs),
                rebind_view(end, &he),
                rebind_view(weight, &hw),
            )
        }),
    }
}

/// Dispatches elementwise `nan_to_num(x, nan, posinf, neginf)`.
pub fn run_nan_to_num(
    x: TensorView<'_>,
    nan: f64,
    posinf: f64,
    neginf: f64,
) -> FireResult<StorageBuffer> {
    match x.device() {
        Device::Cpu => {
            let out = cpu::elementwise::run_nan_to_num(cpu_pool(), x, nan, posinf, neginf)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            if !x.dtype.is_floating_point() {
                return crate::materialize_contiguous(x);
            }
            let ctx = require_igpu()?;
            if is_igpu_native_float_or_fp8(x.dtype) {
                let (out, cu, hit) =
                    ctx.run_nan_to_num(x, nan as f32, posinf as f32, neginf as f32)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu::elementwise::run_nan_to_num(
                cpu_pool(),
                rebind_view(x, &hx),
                nan,
                posinf,
                neginf,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if let Some(res) = crate::dispatch_gpu_reduce_spatial::try_run_predicates_gpu(
                x, 5, nan, posinf, neginf,
            ) {
                return res;
            }
            if !x.dtype.is_floating_point() {
                return crate::materialize_contiguous(x);
            }
            run_discrete_gpu_host_fallback(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu::elementwise::run_nan_to_num(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    nan,
                    posinf,
                    neginf,
                )
            })
        }
    }
}

/// Dispatches Wave 7 analytical unary backwards (`Asin`..`Sign`, plus `Relu`/`Abs`/`Gelu`)
/// natively across CPU, iGPU, and Meta.
pub fn run_unary_backward_hp(
    op: UnaryOp,
    grad_out: TensorView<'_>,
    saved: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), saved.device(), "unary_backward_hp")?;
    cpu::ensure_float_dtype(saved.dtype, "unary_backward_hp")?;
    if grad_out.dtype != saved.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "unary_backward_hp dtype mismatch: grad_out={} vs saved={}",
            grad_out.dtype, saved.dtype
        )));
    }
    if grad_out.shape != saved.shape {
        return Err(FireError::ShapeMismatch(format!(
            "unary_backward_hp shape mismatch: grad_out={} vs saved={}",
            grad_out.shape, saved.shape
        )));
    }

    match saved.device() {
        Device::Cpu => {
            let out = cpu::elementwise::run_unary_backward(cpu_pool(), op, grad_out, saved)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float_or_fp8(saved.dtype) {
                let (out, cu, hit) = ctx.run_unary_backward_hp(op, grad_out, saved)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hs = host_copy_buffer(saved)?;
            let cpu_out = cpu::elementwise::run_unary_backward(
                cpu_pool(),
                op,
                rebind_view(grad_out, &hg),
                rebind_view(saved, &hs),
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(saved.shape, saved.dtype))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(saved.dtype) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_unary_backward(op, grad_out, saved)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            let hs = host_copy_buffer(saved)?;
            cpu::elementwise::run_unary_backward(
                cpu_pool(),
                op,
                rebind_view(grad_out, &hg),
                rebind_view(saved, &hs),
            )
        }),
    }
}

/// Dispatches cumulative sum `cumsum(x, dim)` natively across CPU, iGPU, and Meta.
pub fn run_cumsum(x: TensorView<'_>, dim: usize) -> FireResult<StorageBuffer> {
    validate_dim(x.shape, dim, "cumsum")?;
    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_cumsum(cpu_pool(), x, dim)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_non_f64(x.dtype) {
                let (out, cu, hit) = ctx.run_cumsum(x, dim)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu::scan_transform::run_cumsum(cpu_pool(), rebind_view(x, &hx), dim)?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(ord) => {
            let out =
                cuda::cuda_context_for_ordinal(ord)?.run_scan_axis_cuda(x, dim, false, false)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ Device::Rocm(_) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            cpu::scan_transform::run_cumsum(cpu_pool(), rebind_view(x, &hx), dim)
        }),
    }
}

/// Dispatches reverse cumulative sum `cumsum_backward(grad_out, dim)`.
pub fn run_cumsum_backward(grad_out: TensorView<'_>, dim: usize) -> FireResult<StorageBuffer> {
    validate_dim(grad_out.shape, dim, "cumsum_backward")?;
    match grad_out.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_cumsum_backward(cpu_pool(), grad_out, dim)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_non_f64(grad_out.dtype) {
                let (out, cu, hit) = ctx.run_cumsum_backward(grad_out, dim)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let cpu_out = cpu::scan_transform::run_cumsum_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                dim,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(grad_out.shape, grad_out.dtype))
        }
        Device::Cuda(ord) => {
            let out = cuda::cuda_context_for_ordinal(ord)?
                .run_scan_axis_cuda(grad_out, dim, true, false)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ Device::Rocm(_) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            cpu::scan_transform::run_cumsum_backward(cpu_pool(), rebind_view(grad_out, &hg), dim)
        }),
    }
}

/// Dispatches cumulative product `cumprod(x, dim)` natively across CPU, iGPU, and Meta.
pub fn run_cumprod(x: TensorView<'_>, dim: usize) -> FireResult<StorageBuffer> {
    validate_dim(x.shape, dim, "cumprod")?;
    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_cumprod(cpu_pool(), x, dim)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_non_f64(x.dtype) {
                let (out, cu, hit) = ctx.run_cumprod(x, dim)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu::scan_transform::run_cumprod(cpu_pool(), rebind_view(x, &hx), dim)?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(ord) => {
            let out =
                cuda::cuda_context_for_ordinal(ord)?.run_scan_axis_cuda(x, dim, false, true)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ Device::Rocm(_) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            cpu::scan_transform::run_cumprod(cpu_pool(), rebind_view(x, &hx), dim)
        }),
    }
}

/// Dispatches zero-safe `cumprod_backward(grad_out, x, y, dim)`.
pub fn run_cumprod_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    y: TensorView<'_>,
    dim: usize,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), x.device(), "cumprod_backward")?;
    ensure_same_device(x.device(), y.device(), "cumprod_backward")?;
    cpu::ensure_float_dtype(x.dtype, "cumprod_backward")?;
    if grad_out.dtype != x.dtype || y.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "cumprod_backward dtype mismatch: grad_out={}, x={}, y={}",
            grad_out.dtype, x.dtype, y.dtype
        )));
    }
    if grad_out.shape != x.shape || y.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "cumprod_backward shape mismatch: grad_out={}, x={}, y={}",
            grad_out.shape, x.shape, y.shape
        )));
    }
    validate_dim(x.shape, dim, "cumprod_backward")?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_cumprod_backward(cpu_pool(), grad_out, x, y, dim)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float_or_fp8(x.dtype) {
                let (out, cu, hit) = ctx.run_cumprod_backward(grad_out, x, y, dim)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hy = host_copy_buffer(y)?;
            let cpu_out = cpu::scan_transform::run_cumprod_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                rebind_view(y, &hy),
                dim,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hy = host_copy_buffer(y)?;
            cpu::scan_transform::run_cumprod_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                rebind_view(y, &hy),
                dim,
            )
        }),
    }
}

/// Dispatches circular shift `roll(x, shifts, dims)` natively across CPU, iGPU, and Meta.
pub fn run_roll(
    x: TensorView<'_>,
    shifts: &[isize],
    dims: Option<&[usize]>,
) -> FireResult<StorageBuffer> {
    if shifts.is_empty() {
        return Err(FireError::InvalidArgument(
            "roll: shifts cannot be empty".into(),
        ));
    }
    if let Some(dim_list) = dims {
        if shifts.len() != dim_list.len() {
            return Err(FireError::InvalidArgument(format!(
                "roll: shifts length ({}) must match dims length ({})",
                shifts.len(),
                dim_list.len()
            )));
        }
        for &d in dim_list {
            validate_dim(x.shape, d, "roll")?;
        }
    } else if shifts.len() != 1 {
        return Err(FireError::InvalidArgument(format!(
            "roll: dims must be specified when {} shifts are given",
            shifts.len()
        )));
    }

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_roll(cpu_pool(), x, shifts, dims)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_roll(x, shifts, dims)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            cpu::scan_transform::run_roll(cpu_pool(), rebind_view(x, &hx), shifts, dims)
        }),
    }
}

/// Dispatches axis reversal `flip(x, dims)` natively across CPU, iGPU, and Meta.
pub fn run_flip(x: TensorView<'_>, dims: &[usize]) -> FireResult<StorageBuffer> {
    let rank = x.shape.rank();
    let mut seen = vec![false; rank];
    for &d in dims {
        if d >= rank {
            return Err(FireError::InvalidArgument(format!(
                "flip: dimension {d} out of range for shape {}",
                x.shape
            )));
        }
        if seen[d] {
            return Err(FireError::InvalidArgument(format!(
                "flip: duplicate dimension {d}"
            )));
        }
        seen[d] = true;
    }

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_flip(cpu_pool(), x, dims)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_flip(x, dims)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            cpu::scan_transform::run_flip(cpu_pool(), rebind_view(x, &hx), dims)
        }),
    }
}

/// Dispatches tensor tiling `repeat(x, repeats)` natively across CPU, iGPU, and Meta.
pub fn run_repeat(x: TensorView<'_>, repeats: &[usize]) -> FireResult<StorageBuffer> {
    let in_rank = x.shape.rank();
    let out_rank = repeats.len();
    if out_rank < in_rank {
        return Err(FireError::InvalidArgument(format!(
            "repeat: number of repeat dimensions ({out_rank}) cannot be smaller than tensor rank ({in_rank})"
        )));
    }
    let pad = out_rank - in_rank;
    let in_dims = x.shape.dims();
    let mut out_numel = 1usize;
    for (d, &r) in repeats.iter().enumerate() {
        let sz = if d < pad {
            r
        } else {
            r.checked_mul(in_dims[d - pad]).ok_or_else(|| {
                FireError::InvalidArgument(format!("repeat: output dimension {d} overflows usize"))
            })?
        };
        out_numel = out_numel.checked_mul(sz).ok_or_else(|| {
            FireError::InvalidArgument("repeat: output numel overflows usize".into())
        })?;
    }

    let out_bytes = out_numel
        .checked_mul(x.dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("repeat: output byte size overflows usize".into()))?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_repeat(cpu_pool(), x, repeats)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_repeat(x, repeats)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            cpu::scan_transform::run_repeat(cpu_pool(), rebind_view(x, &hx), repeats)
        }),
    }
}

/// Dispatches `one_hot(indices, num_classes)` producing an `I64` buffer of shape `[...indices.shape, num_classes]`.
pub fn run_one_hot(indices: TensorView<'_>, num_classes: usize) -> FireResult<StorageBuffer> {
    validate_index_dtype(indices.dtype, "one_hot")?;
    let out_numel = indices
        .shape
        .numel()
        .checked_mul(num_classes)
        .ok_or_else(|| {
            FireError::InvalidArgument("one_hot: output numel overflows usize".into())
        })?;
    let out_bytes = out_numel
        .checked_mul(DType::I64.byte_size())
        .ok_or_else(|| {
            FireError::OutOfBounds("one_hot: output byte size overflows usize".into())
        })?;

    match indices.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_one_hot(cpu_pool(), indices, num_classes)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_one_hot(indices, num_classes)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hi = host_copy_buffer(indices)?;
            cpu::scan_transform::run_one_hot(cpu_pool(), rebind_view(indices, &hi), num_classes)
        }),
    }
}
