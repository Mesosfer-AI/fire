//! Wave 7 High-Priority backend dispatchers (`storage_buffer_from_external_cpu`, raw CPU pointers,
//! extended math, scans/transforms, `one_hot`, scatter/index ops, FP8 `scaled_mm`, extended unary
//! backward, and ROCm discovery re-exports).

use fire_alloc::{ExternalCpuBuffer, PooledCpuBuffer};
use fire_types::{DType, Device, FireError, FireResult, Shape};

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

pub use crate::rocm::{
    rocm_device_count, rocm_device_name, rocm_driver_version, rocm_is_available,
};

#[inline]
fn is_igpu_native_float_or_fp8(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2
    )
}

#[inline]
fn is_igpu_native_non_f64(dtype: DType) -> bool {
    dtype != DType::F64
}

#[inline]
fn validate_index_dtype(dtype: DType, op: &str) -> FireResult<()> {
    if matches!(dtype, DType::I32 | DType::I64) {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}: expected I32 or I64 index tensor, got {dtype}"
        )))
    }
}

#[inline]
fn validate_dim(shape: &Shape, dim: usize, op: &str) -> FireResult<()> {
    let rank = shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dimension {dim} out of range for 0-D scalar"
            )));
        }
    } else if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {shape}"
        )));
    }
    Ok(())
}

/// Device-agnostic validation for `scatter`, `scatter_scalar`, and `scatter_add` run BEFORE
/// device dispatch so `Device::Meta`, `Device::Cpu`, and `Device::Igpu` reject identical inputs.
fn validate_scatter_args(
    x: &TensorView<'_>,
    dim: usize,
    index: &TensorView<'_>,
    src: Option<&TensorView<'_>>,
    op: &str,
) -> FireResult<()> {
    validate_index_dtype(index.dtype, op)?;
    if let Some(sv) = src {
        if x.dtype != sv.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: dtype mismatch between self ({}) and src ({})",
                x.dtype, sv.dtype
            )));
        }
    }
    let rank = x.shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dimension {dim} out of range for 0-D scalar"
            )));
        }
        if index.shape.rank() != 0 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index rank {} must match self rank 0",
                index.shape.rank()
            )));
        }
        if let Some(sv) = src {
            if sv.shape.rank() != 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: src rank {} must match self rank 0",
                    sv.shape.rank()
                )));
            }
        }
        return Ok(());
    }
    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {}",
            x.shape
        )));
    }
    if index.shape.numel() == 0 {
        return Ok(());
    }
    if index.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: index rank {} must match self rank {rank}",
            index.shape.rank()
        )));
    }
    let x_dims = x.shape.dims();
    let idx_dims = index.shape.dims();
    for d in 0..rank {
        if d != dim && idx_dims[d] > x_dims[d] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index shape {} exceeds self shape {} at dim {d}",
                index.shape, x.shape
            )));
        }
    }
    if let Some(sv) = src {
        if sv.shape.rank() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: src rank {} must match self rank {rank}",
                sv.shape.rank()
            )));
        }
        let s_dims = sv.shape.dims();
        for d in 0..rank {
            if idx_dims[d] > s_dims[d] {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: index shape {} exceeds src shape {} at dim {d}",
                    index.shape, sv.shape
                )));
            }
        }
    }
    Ok(())
}

/// Device-agnostic validation for `index_add` and `index_copy` run BEFORE device dispatch.
fn validate_index_source_args(
    x: &TensorView<'_>,
    dim: usize,
    index: &TensorView<'_>,
    source: &TensorView<'_>,
    op: &str,
) -> FireResult<()> {
    validate_index_dtype(index.dtype, op)?;
    if index.shape.rank() > 1 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: index must be 0-D or 1-D, got {}",
            index.shape
        )));
    }
    if x.dtype != source.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: dtype mismatch between self ({}) and source ({})",
            x.dtype, source.dtype
        )));
    }
    let idx_len = index.shape.numel();
    let rank = x.shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dimension {dim} out of range for 0-D scalar"
            )));
        }
        if source.shape.rank() > 1 || source.shape.numel() != idx_len {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: source shape {} incompatible with 0-D self and index length {idx_len}",
                source.shape
            )));
        }
        return Ok(());
    }
    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {}",
            x.shape
        )));
    }
    if source.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: source rank {} must match self rank {rank}",
            source.shape.rank()
        )));
    }
    let x_dims = x.shape.dims();
    let s_dims = source.shape.dims();
    for d in 0..rank {
        let expected = if d == dim { idx_len } else { x_dims[d] };
        if s_dims[d] != expected {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: source shape {} must match expected size {expected} at dim {d} (self {})",
                source.shape, x.shape
            )));
        }
    }
    Ok(())
}

// ============================================================================
// Zero-Copy External CPU Buffer & Raw Pointer Interop (DLPack / NumPy)
// ============================================================================

/// Wraps an externally owned CPU byte buffer (`ExternalCpuBuffer`) as a zero-copy `StorageBuffer::Cpu`.
#[inline]
pub fn storage_buffer_from_external_cpu(ext: ExternalCpuBuffer) -> StorageBuffer {
    StorageBuffer::Cpu(PooledCpuBuffer::from_external(ext))
}

/// Returns the raw immutable byte pointer of a `StorageBuffer::Cpu` (zero-copy).
#[inline]
pub fn storage_buffer_cpu_ptr(buf: &StorageBuffer) -> FireResult<*const u8> {
    match buf {
        StorageBuffer::Cpu(b) => Ok(b.as_ptr()),
        other => Err(FireError::DeviceMismatch(format!(
            "storage_buffer_cpu_ptr requires CPU buffer, got {}",
            other.device()
        ))),
    }
}

/// Returns the raw mutable byte pointer of a `StorageBuffer::Cpu` (zero-copy).
#[inline]
pub fn storage_buffer_cpu_mut_ptr(buf: &mut StorageBuffer) -> FireResult<*mut u8> {
    match buf {
        StorageBuffer::Cpu(b) => Ok(b.as_mut_ptr()),
        other => Err(FireError::DeviceMismatch(format!(
            "storage_buffer_cpu_mut_ptr requires CPU buffer, got {}",
            other.device()
        ))),
    }
}

// ============================================================================
// Extended Elementwise Math & Analytical Backwards
// ============================================================================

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

// ============================================================================
// Scans & Tensor Transforms (`cumsum`, `cumprod`, `roll`, `flip`, `repeat`, `one_hot`)
// ============================================================================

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
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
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
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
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
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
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

// ============================================================================
// Scatter, Gather (`take_along_dim`), and 1-D Slice Indexing Ops
// ============================================================================

/// Dispatches out-of-place `scatter(x, dim, index, src)`.
pub fn run_scatter(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    src: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), index.device(), "scatter")?;
    ensure_same_device(x.device(), src.device(), "scatter")?;
    validate_scatter_args(&x, dim, &index, Some(&src), "scatter")?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_scatter(cpu_pool(), x, dim, index, src)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_scatter(x, dim, index, src)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(index)?;
            let hs = host_copy_buffer(src)?;
            cpu::scan_transform::run_scatter(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                rebind_view(index, &hi),
                rebind_view(src, &hs),
            )
        }),
    }
}

/// Dispatches out-of-place scalar `scatter(x, dim, index, value)`.
pub fn run_scatter_scalar(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    value: f64,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), index.device(), "scatter_scalar")?;
    validate_scatter_args(&x, dim, &index, None, "scatter_scalar")?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_scatter_scalar(cpu_pool(), x, dim, index, value)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            // Byte-generic `scatter_scalar_bytes` handles all 11 dtypes including F64 natively.
            let (out, cu, hit) = ctx.run_scatter_scalar(x, dim, index, value)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(index)?;
            cpu::scan_transform::run_scatter_scalar(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                rebind_view(index, &hi),
                value,
            )
        }),
    }
}

/// Dispatches out-of-place `scatter_add(x, dim, index, src)`.
pub fn run_scatter_add_hp(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    src: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), index.device(), "scatter_add")?;
    ensure_same_device(x.device(), src.device(), "scatter_add")?;
    validate_scatter_args(&x, dim, &index, Some(&src), "scatter_add")?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_scatter_add_hp(cpu_pool(), x, dim, index, src)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_non_f64(x.dtype) {
                let (out, cu, hit) = ctx.run_scatter_add_hp(x, dim, index, src)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(index)?;
            let hs = host_copy_buffer(src)?;
            let cpu_out = cpu::scan_transform::run_scatter_add_hp(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                rebind_view(index, &hi),
                rebind_view(src, &hs),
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
            let hi = host_copy_buffer(index)?;
            let hs = host_copy_buffer(src)?;
            cpu::scan_transform::run_scatter_add_hp(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                rebind_view(index, &hi),
                rebind_view(src, &hs),
            )
        }),
    }
}

/// Dispatches `take_along_dim(x, indices, dim)` with PyTorch non-`dim` broadcasting.
pub fn run_take_along_dim(
    x: TensorView<'_>,
    indices: TensorView<'_>,
    dim: usize,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), indices.device(), "take_along_dim")?;
    validate_index_dtype(indices.dtype, "take_along_dim")?;
    let rank = x.shape.rank();
    if indices.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "take_along_dim: input rank {rank} must match indices rank {}",
            indices.shape.rank()
        )));
    }
    validate_dim(x.shape, dim, "take_along_dim")?;

    let mut out_numel = 1usize;
    if rank > 0 {
        let x_dims = x.shape.dims();
        let idx_dims = indices.shape.dims();
        for d in 0..rank {
            let sz = if d == dim {
                idx_dims[d]
            } else if x_dims[d] == idx_dims[d] {
                x_dims[d]
            } else if x_dims[d] == 1 {
                idx_dims[d]
            } else if idx_dims[d] == 1 {
                x_dims[d]
            } else {
                return Err(FireError::ShapeMismatch(format!(
                    "take_along_dim: cannot broadcast input shape {} and indices shape {} at dim {d}",
                    x.shape, indices.shape
                )));
            };
            out_numel = out_numel.checked_mul(sz).ok_or_else(|| {
                FireError::InvalidArgument("take_along_dim: output numel overflow".into())
            })?;
        }
    }
    let out_bytes = out_numel.checked_mul(x.dtype.byte_size()).ok_or_else(|| {
        FireError::OutOfBounds("take_along_dim: output byte size overflows usize".into())
    })?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_take_along_dim(cpu_pool(), x, indices, dim)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_take_along_dim(x, indices, dim)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(indices)?;
            cpu::scan_transform::run_take_along_dim(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(indices, &hi),
                dim,
            )
        }),
    }
}

/// Dispatches out-of-place `index_add(x, dim, index, source, alpha)`.
pub fn run_index_add(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    source: TensorView<'_>,
    alpha: f64,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), index.device(), "index_add")?;
    ensure_same_device(x.device(), source.device(), "index_add")?;
    validate_index_source_args(&x, dim, &index, &source, "index_add")?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_index_add(cpu_pool(), x, dim, index, source, alpha)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_non_f64(x.dtype) {
                let (out, cu, hit) = ctx.run_index_add(x, dim, index, source, alpha)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(index)?;
            let hs = host_copy_buffer(source)?;
            let cpu_out = cpu::scan_transform::run_index_add(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                rebind_view(index, &hi),
                rebind_view(source, &hs),
                alpha,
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
            let hi = host_copy_buffer(index)?;
            let hs = host_copy_buffer(source)?;
            cpu::scan_transform::run_index_add(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                rebind_view(index, &hi),
                rebind_view(source, &hs),
                alpha,
            )
        }),
    }
}

/// Dispatches out-of-place `index_copy(x, dim, index, source)`.
pub fn run_index_copy(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    source: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), index.device(), "index_copy")?;
    ensure_same_device(x.device(), source.device(), "index_copy")?;
    validate_index_source_args(&x, dim, &index, &source, "index_copy")?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_index_copy(cpu_pool(), x, dim, index, source)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_index_copy(x, dim, index, source)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(index)?;
            let hs = host_copy_buffer(source)?;
            cpu::scan_transform::run_index_copy(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                rebind_view(index, &hi),
                rebind_view(source, &hs),
            )
        }),
    }
}

/// Dispatches out-of-place `index_fill(x, dim, index, value)`.
pub fn run_index_fill(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    value: f64,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), index.device(), "index_fill")?;
    validate_index_dtype(index.dtype, "index_fill")?;
    if index.shape.rank() > 1 {
        return Err(FireError::ShapeMismatch(format!(
            "index_fill: index must be 0-D or 1-D, got {}",
            index.shape
        )));
    }
    validate_dim(x.shape, dim, "index_fill")?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_index_fill(cpu_pool(), x, dim, index, value)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            // Byte-generic `index_fill_bytes` handles all 11 dtypes including F64 natively.
            let (out, cu, hit) = ctx.run_index_fill(x, dim, index, value)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(index)?;
            cpu::scan_transform::run_index_fill(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                rebind_view(index, &hi),
                value,
            )
        }),
    }
}

fn validate_scaled_mm_inputs(
    a: TensorView<'_>,
    b: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    out_dtype: DType,
) -> FireResult<usize> {
    ensure_same_device(a.device(), b.device(), "scaled_mm")?;
    if let Some(bv) = bias {
        ensure_same_device(a.device(), bv.device(), "scaled_mm")?;
    }
    if a.shape.rank() != 2 || b.shape.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "scaled_mm requires 2D inputs, got {} and {}",
            a.shape, b.shape
        )));
    }
    let m = a.shape.dims()[0];
    let k_a = a.shape.dims()[1];
    let k_b = b.shape.dims()[0];
    let n = b.shape.dims()[1];
    if k_a != k_b {
        return Err(FireError::ShapeMismatch(format!(
            "scaled_mm inner dimension mismatch: {} vs {}",
            a.shape, b.shape
        )));
    }
    if !matches!(a.dtype, DType::F8E4M3Fn | DType::F8E5M2)
        || !matches!(b.dtype, DType::F8E4M3Fn | DType::F8E5M2)
    {
        return Err(FireError::DTypeMismatch(format!(
            "scaled_mm requires FP8 inputs (F8E4M3Fn or F8E5M2), got {} and {}",
            a.dtype, b.dtype
        )));
    }
    if !matches!(out_dtype, DType::F32 | DType::BF16 | DType::F16) {
        return Err(FireError::DTypeMismatch(format!(
            "scaled_mm out_dtype must be F32, BF16, or F16, got {out_dtype}"
        )));
    }
    if let Some(bv) = bias {
        if bv.shape.rank() != 1 || bv.shape.dims()[0] != n {
            return Err(FireError::ShapeMismatch(format!(
                "scaled_mm bias must have shape [{n}], got {}",
                bv.shape
            )));
        }
        if !bv.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "scaled_mm bias must have a floating-point dtype, got {}",
                bv.dtype
            )));
        }
    }
    m.checked_mul(n)
        .and_then(|v| v.checked_mul(out_dtype.byte_size()))
        .ok_or_else(|| FireError::OutOfBounds("scaled_mm: output byte size overflows usize".into()))
}

fn validate_scale_view(scale: TensorView<'_>, label: &str) -> FireResult<()> {
    if scale.shape.checked_numel()? != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "scaled_mm: {label} must have 1 element, got shape {}",
            scale.shape
        )));
    }
    if !scale.dtype.is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "scaled_mm: {label} must have a floating-point dtype, got {}",
            scale.dtype
        )));
    }
    Ok(())
}

fn read_scale_view_f32(scale: TensorView<'_>, label: &str) -> FireResult<f32> {
    validate_scale_view(scale, label)?;
    match scale.buf {
        StorageBuffer::Cpu(b) => cpu::read_float_at(b.as_slice(), scale.dtype, scale.offset),
        _ => {
            let bytes = scale.buf.copy_to_host_bytes()?;
            cpu::read_float_at(&bytes, scale.dtype, scale.offset)
        }
    }
}

/// Dispatches 2D FP8 scaled GEMM `((a * scale_a) @ (b * scale_b)) + bias` natively across
/// CPU, CUDA, OpenCL iGPU (zero host fallback), and Meta.
#[allow(clippy::too_many_arguments)]
pub fn run_scaled_mm(
    a: TensorView<'_>,
    b: TensorView<'_>,
    scale_a: f32,
    scale_b: f32,
    bias: Option<TensorView<'_>>,
    out_dtype: DType,
    use_fast_accum: bool,
) -> FireResult<StorageBuffer> {
    let out_bytes = validate_scaled_mm_inputs(a, b, bias, out_dtype)?;

    match a.device() {
        Device::Cpu => {
            let out = cpu::fp8_gemm::run_scaled_mm(
                cpu_pool(),
                a,
                b,
                scale_a,
                scale_b,
                bias,
                out_dtype,
                use_fast_accum,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let bias_is_native = bias.is_none_or(|bv| is_igpu_native_float_or_fp8(bv.dtype));
            if bias_is_native {
                let (out, cu, hit) =
                    ctx.run_scaled_mm(a, b, scale_a, scale_b, bias, out_dtype, use_fast_accum)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let hbias = bias.map(host_copy_buffer).transpose()?;
            let bias_view = match (bias, hbias.as_ref()) {
                (Some(bv), Some(buf)) => Some(rebind_view(bv, buf)),
                _ => None,
            };
            let cpu_out = cpu::fp8_gemm::run_scaled_mm(
                cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                scale_a,
                scale_b,
                bias_view,
                out_dtype,
                use_fast_accum,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_scaled_mm(a, b, scale_a, scale_b, bias, out_dtype, use_fast_accum)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ Device::Rocm(_) => run_discrete_gpu_host_fallback(dev, || {
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let hbias = bias.map(host_copy_buffer).transpose()?;
            let bias_view = match (bias, hbias.as_ref()) {
                (Some(bv), Some(buf)) => Some(rebind_view(bv, buf)),
                _ => None,
            };
            cpu::fp8_gemm::run_scaled_mm(
                cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                scale_a,
                scale_b,
                bias_view,
                out_dtype,
                use_fast_accum,
            )
        }),
    }
}

/// Dispatches 2D FP8 scaled GEMM with 1-element tensor scales `scale_a` and `scale_b`.
///
/// On `Device::Cuda(ord)` when both scales are 1-element `F32` views on the same
/// `Device::Cuda(ord)`, executes natively via `CudaContext::run_scaled_mm_device_scales` with
/// zero `DtoH` sync; otherwise reads the 1-element scales and delegates to [`run_scaled_mm`].
#[allow(clippy::too_many_arguments)]
pub fn run_scaled_mm_device_scales(
    a: TensorView<'_>,
    b: TensorView<'_>,
    scale_a: TensorView<'_>,
    scale_b: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    out_dtype: DType,
    use_fast_accum: bool,
) -> FireResult<StorageBuffer> {
    let out_bytes = validate_scaled_mm_inputs(a, b, bias, out_dtype)?;
    validate_scale_view(scale_a, "scale_a")?;
    validate_scale_view(scale_b, "scale_b")?;

    if a.device() == Device::Meta {
        record_meta_op();
        return Ok(meta::alloc_zeroed(out_bytes));
    }

    if let Device::Cuda(ord) = a.device() {
        if scale_a.device() == Device::Cuda(ord)
            && scale_b.device() == Device::Cuda(ord)
            && scale_a.dtype == DType::F32
            && scale_b.dtype == DType::F32
        {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_scaled_mm_device_scales(
                a,
                b,
                scale_a,
                scale_b,
                bias,
                out_dtype,
                use_fast_accum,
            )?;
            record_cuda_op(ord);
            return Ok(StorageBuffer::Cuda(out));
        }
    }

    let sa = read_scale_view_f32(scale_a, "scale_a")?;
    let sb = read_scale_view_f32(scale_b, "scale_b")?;
    run_scaled_mm(a, b, sa, sb, bias, out_dtype, use_fast_accum)
}

/// Returns `(q_row_major [rows, cols], q_transposed_row_major [cols, rows], inv_scale [1] F32)`.
pub fn run_fp8_quantize_dual_cuda(
    x: TensorView<'_>,
    fp8_dtype: DType,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer)> {
    let Device::Cuda(ordinal) = x.device() else {
        return Err(FireError::DeviceMismatch(
            "fp8_quantize_dual expects CUDA".into(),
        ));
    };
    let (q, qt, inv_scale) =
        cuda::cuda_context_for_ordinal(ordinal)?.run_fp8_quantize_dual(x, fp8_dtype)?;
    record_cuda_op(ordinal);
    Ok((
        StorageBuffer::Cuda(q),
        StorageBuffer::Cuda(qt),
        StorageBuffer::Cuda(inv_scale),
    ))
}

/// Output tuple for [`run_fp8_quantize_pair_cuda`]:
/// `(a_q, a_qt_opt, a_inv, b_q, b_qt_opt, b_inv)`.
pub type Fp8QuantizePairOut = (
    StorageBuffer,
    Option<StorageBuffer>,
    StorageBuffer,
    StorageBuffer,
    Option<StorageBuffer>,
    StorageBuffer,
);

/// Quantizes `a` and `b` on the same CUDA device into `fp8_dtype` using 1 shared 8-byte zeroed
/// amax buffer and 1 `fire_cuda_fp8_amax_pair` launch.
/// Returns `(a_q, a_qt_opt, a_inv, b_q, b_qt_opt, b_inv)`.
pub fn run_fp8_quantize_pair_cuda(
    a: TensorView<'_>,
    b: TensorView<'_>,
    fp8_dtype: DType,
    need_a_t: bool,
    need_b_t: bool,
) -> FireResult<Fp8QuantizePairOut> {
    ensure_same_device(a.device(), b.device(), "fp8_quantize_pair")?;
    let Device::Cuda(ordinal) = a.device() else {
        return Err(FireError::DeviceMismatch(
            "fp8_quantize_pair expects CUDA".into(),
        ));
    };
    let (a_q, a_qt, a_inv, b_q, b_qt, b_inv) = cuda::cuda_context_for_ordinal(ordinal)?
        .run_fp8_quantize_pair(a, b, fp8_dtype, need_a_t, need_b_t)?;
    record_cuda_op(ordinal);
    Ok((
        StorageBuffer::Cuda(a_q),
        a_qt.map(StorageBuffer::Cuda),
        StorageBuffer::Cuda(a_inv),
        StorageBuffer::Cuda(b_q),
        b_qt.map(StorageBuffer::Cuda),
        StorageBuffer::Cuda(b_inv),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct ExternalCtx {
        buf: Box<[u8]>,
        dropped: &'static AtomicBool,
    }

    unsafe extern "C" fn test_external_deleter(ctx: *mut c_void) {
        if !ctx.is_null() {
            // SAFETY: `ctx` was created via `Box::into_raw(Box::new(ExternalCtx { .. }))` once.
            let boxed = unsafe { Box::from_raw(ctx.cast::<ExternalCtx>()) };
            boxed.dropped.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn external_cpu_storage_buffer_preserves_pointer_and_runs_deleter() {
        static DROPPED: AtomicBool = AtomicBool::new(false);
        DROPPED.store(false, Ordering::SeqCst);

        let mut owner = Box::new(ExternalCtx {
            buf: vec![1u8, 2, 3, 4, 5, 6, 7, 8].into_boxed_slice(),
            dropped: &DROPPED,
        });
        let expected_ptr = owner.buf.as_mut_ptr();
        let len = owner.buf.len();
        let ctx_ptr = Box::into_raw(owner).cast::<c_void>();

        // SAFETY: `expected_ptr` stays valid for `len` bytes until `test_external_deleter` frees `owner`.
        let ext = unsafe {
            ExternalCpuBuffer::from_raw(expected_ptr, len, ctx_ptr, Some(test_external_deleter))
        };
        let mut storage = storage_buffer_from_external_cpu(ext);
        assert_eq!(storage.device(), Device::Cpu);
        assert_eq!(storage.byte_len(), 8);
        assert_eq!(storage_buffer_cpu_ptr(&storage).unwrap(), expected_ptr);
        assert_eq!(
            storage_buffer_cpu_mut_ptr(&mut storage).unwrap(),
            expected_ptr
        );
        assert!(!DROPPED.load(Ordering::SeqCst));

        drop(storage);
        assert!(
            DROPPED.load(Ordering::SeqCst),
            "dropping external CPU StorageBuffer must invoke its custom deleter"
        );

        let mut meta_buf = meta::alloc_zeroed(16);
        assert!(matches!(
            storage_buffer_cpu_ptr(&meta_buf),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            storage_buffer_cpu_mut_ptr(&mut meta_buf),
            Err(FireError::DeviceMismatch(_))
        ));
    }

    #[test]
    fn rocm_reexports_are_callable_at_crate_root() {
        let count = crate::rocm_device_count();
        assert_eq!(crate::rocm_is_available(), count > 0);
        let _ver = crate::rocm_driver_version();
        assert!(!crate::rocm_device_name(0).is_empty());
    }

    #[test]
    fn wave7_dispatch_cpu_and_meta_smoke_checks() {
        use fire_types::Strides;

        let shape = Shape::new(&[4]);
        let strides = Strides::contiguous(&shape);
        let f32_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let cpu_buf = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes).expect("cpu buf");
        let vx = TensorView {
            buf: &cpu_buf,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::F32,
        };

        let cs = run_cumsum(vx, 0).expect("cpu cumsum");
        assert_eq!(cs.copy_to_host_f32().unwrap(), vec![1.0, 3.0, 6.0, 10.0]);

        let cp = run_cumprod(vx, 0).expect("cpu cumprod");
        assert_eq!(cp.copy_to_host_f32().unwrap(), vec![1.0, 2.0, 6.0, 24.0]);

        let fl = run_flip(vx, &[0]).expect("cpu flip");
        assert_eq!(fl.copy_to_host_f32().unwrap(), vec![4.0, 3.0, 2.0, 1.0]);

        let rl = run_roll(vx, &[1], Some(&[0])).expect("cpu roll");
        assert_eq!(rl.copy_to_host_f32().unwrap(), vec![4.0, 1.0, 2.0, 3.0]);

        // Meta dry-run returns exact logical byte sizes with zero allocation.
        let meta_a = meta::empty_output(&Shape::new(&[2, 3]), DType::F8E4M3Fn);
        let meta_b = meta::empty_output(&Shape::new(&[3, 4]), DType::F8E4M3Fn);
        let sa = Shape::new(&[2, 3]);
        let sb = Shape::new(&[3, 4]);
        let sta = Strides::contiguous(&sa);
        let stb = Strides::contiguous(&sb);
        let va = TensorView {
            buf: &meta_a,
            shape: &sa,
            strides: &sta,
            offset: 0,
            dtype: DType::F8E4M3Fn,
        };
        let vb = TensorView {
            buf: &meta_b,
            shape: &sb,
            strides: &stb,
            offset: 0,
            dtype: DType::F8E4M3Fn,
        };
        let mm = run_scaled_mm(va, vb, 1.0, 1.0, None, DType::BF16, false).expect("meta scaled_mm");
        assert_eq!(mm.device(), Device::Meta);
        assert_eq!(mm.byte_len(), 2 * 4 * 2);
    }

    #[test]
    fn f64_scalar_exact_integer_preservation_cpu_and_igpu() {
        use fire_types::Strides;

        let devices: Vec<Device> = if crate::igpu_is_available() {
            vec![Device::Cpu, Device::Igpu]
        } else {
            vec![Device::Cpu]
        };

        let i32_big: i32 = 16_777_217; // 2^24 + 1 (not exactly representable in f32!)
        let i64_big: i64 = 1_000_000_000_003; // > 2^39 (heavily truncated if cast to f32!)

        let shape = Shape::new(&[4]);
        let strides = Strides::contiguous(&shape);
        let idx_shape = Shape::new(&[1]);
        let idx_strides = Strides::contiguous(&idx_shape);
        let idx_bytes: Vec<u8> = 2i64.to_le_bytes().to_vec();

        for dev in devices {
            let idx_buf = StorageBuffer::from_bytes(dev, &idx_bytes).expect("idx buf");
            let v_idx = TensorView {
                buf: &idx_buf,
                shape: &idx_shape,
                strides: &idx_strides,
                offset: 0,
                dtype: DType::I64,
            };

            // --- I32: 16_777_217 ---
            let x32_buf = StorageBuffer::alloc_zeroed(dev, 4 * 4).expect("x32");
            let vx32 = TensorView {
                buf: &x32_buf,
                shape: &shape,
                strides: &strides,
                offset: 0,
                dtype: DType::I32,
            };

            let sc32 = run_scatter_scalar(vx32, 0, v_idx, f64::from(i32_big))
                .expect("scatter_scalar i32")
                .copy_to_host_i32()
                .expect("d2h");
            assert_eq!(sc32, vec![0, 0, i32_big, 0], "dev={dev}");

            let fl32 = run_index_fill(vx32, 0, v_idx, f64::from(i32_big))
                .expect("index_fill i32")
                .copy_to_host_i32()
                .expect("d2h");
            assert_eq!(fl32, vec![0, 0, i32_big, 0], "dev={dev}");

            let src32_one = StorageBuffer::from_bytes(dev, &1i32.to_le_bytes()).expect("src32 1");
            let v_src32_one = TensorView {
                buf: &src32_one,
                shape: &idx_shape,
                strides: &idx_strides,
                offset: 0,
                dtype: DType::I32,
            };
            let ia32 = run_index_add(vx32, 0, v_idx, v_src32_one, f64::from(i32_big))
                .expect("index_add i32 alpha=2^24+1")
                .copy_to_host_i32()
                .expect("d2h");
            assert_eq!(ia32, vec![0, 0, i32_big, 0], "dev={dev}");

            // --- I64: 1_000_000_000_003 ---
            let x64_buf = StorageBuffer::alloc_zeroed(dev, 4 * 8).expect("x64");
            let vx64 = TensorView {
                buf: &x64_buf,
                shape: &shape,
                strides: &strides,
                offset: 0,
                dtype: DType::I64,
            };

            let sc64 = run_scatter_scalar(vx64, 0, v_idx, i64_big as f64)
                .expect("scatter_scalar i64")
                .copy_to_host_i64()
                .expect("d2h");
            assert_eq!(sc64, vec![0, 0, i64_big, 0], "dev={dev}");

            let fl64 = run_index_fill(vx64, 0, v_idx, i64_big as f64)
                .expect("index_fill i64")
                .copy_to_host_i64()
                .expect("d2h");
            assert_eq!(fl64, vec![0, 0, i64_big, 0], "dev={dev}");

            let src64_one = StorageBuffer::from_bytes(dev, &1i64.to_le_bytes()).expect("src64 1");
            let v_src64_one = TensorView {
                buf: &src64_one,
                shape: &idx_shape,
                strides: &idx_strides,
                offset: 0,
                dtype: DType::I64,
            };
            let ia64 = run_index_add(vx64, 0, v_idx, v_src64_one, i64_big as f64)
                .expect("index_add i64 alpha=1e12+3")
                .copy_to_host_i64()
                .expect("d2h");
            assert_eq!(ia64, vec![0, 0, i64_big, 0], "dev={dev}");
        }
    }

    #[test]
    fn igpu_zero_fallback_for_ints_fp8_and_f64_scatter_fill() {
        use fire_types::Strides;

        if !crate::igpu_is_available() {
            return;
        }

        let fb_before = crate::execution_stats().cpu_fallback_ops;
        let igpu_before = crate::execution_stats().igpu_ops;

        let shape = Shape::new(&[4]);
        let strides = Strides::contiguous(&shape);
        let idx_shape = Shape::new(&[2]);
        let idx_strides = Strides::contiguous(&idx_shape);
        let idx_bytes: Vec<u8> = [0i64, 2i64].iter().flat_map(|v| v.to_le_bytes()).collect();
        let idx_buf = StorageBuffer::from_bytes(Device::Igpu, &idx_bytes).expect("idx");
        let v_idx = TensorView {
            buf: &idx_buf,
            shape: &idx_shape,
            strides: &idx_strides,
            offset: 0,
            dtype: DType::I64,
        };

        // 1) I32 scatter_add & index_add
        let x32 = StorageBuffer::alloc_zeroed(Device::Igpu, 16).expect("x32");
        let src32_bytes: Vec<u8> = [5i32, 7i32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let s32 = StorageBuffer::from_bytes(Device::Igpu, &src32_bytes).expect("s32");
        let vx32 = TensorView {
            buf: &x32,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::I32,
        };
        let vs32 = TensorView {
            buf: &s32,
            shape: &idx_shape,
            strides: &idx_strides,
            offset: 0,
            dtype: DType::I32,
        };
        assert_eq!(
            run_scatter_add_hp(vx32, 0, v_idx, vs32)
                .expect("i32 scatter_add")
                .copy_to_host_i32()
                .unwrap(),
            vec![5, 0, 7, 0]
        );
        assert_eq!(
            run_index_add(vx32, 0, v_idx, vs32, 2.0)
                .expect("i32 index_add")
                .copy_to_host_i32()
                .unwrap(),
            vec![10, 0, 14, 0]
        );

        // 2) I64 scatter_add & index_add
        let x64 = StorageBuffer::alloc_zeroed(Device::Igpu, 32).expect("x64");
        let src64_bytes: Vec<u8> = [100i64, 200i64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let s64 = StorageBuffer::from_bytes(Device::Igpu, &src64_bytes).expect("s64");
        let vx64 = TensorView {
            buf: &x64,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::I64,
        };
        let vs64 = TensorView {
            buf: &s64,
            shape: &idx_shape,
            strides: &idx_strides,
            offset: 0,
            dtype: DType::I64,
        };
        assert_eq!(
            run_scatter_add_hp(vx64, 0, v_idx, vs64)
                .expect("i64 scatter_add")
                .copy_to_host_i64()
                .unwrap(),
            vec![100, 0, 200, 0]
        );
        assert_eq!(
            run_index_add(vx64, 0, v_idx, vs64, 3.0)
                .expect("i64 index_add")
                .copy_to_host_i64()
                .unwrap(),
            vec![300, 0, 600, 0]
        );

        // 3) F8E4M3Fn cumsum, scatter_add, index_add, and FP8-bias scaled_mm
        let fp8_vals = [
            DType::f32_to_f8e4m3fn_bits(1.0),
            DType::f32_to_f8e4m3fn_bits(2.0),
            DType::f32_to_f8e4m3fn_bits(3.0),
            DType::f32_to_f8e4m3fn_bits(4.0),
        ];
        let x_fp8 = StorageBuffer::from_bytes(Device::Igpu, &fp8_vals).expect("x_fp8");
        let vx_fp8 = TensorView {
            buf: &x_fp8,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::F8E4M3Fn,
        };
        let cs_fp8 = run_cumsum(vx_fp8, 0)
            .expect("fp8 cumsum")
            .copy_to_host_bytes()
            .unwrap();
        let cs_f32: Vec<f32> = cs_fp8
            .into_iter()
            .map(DType::f8e4m3fn_bits_to_f32)
            .collect();
        assert_eq!(cs_f32, vec![1.0, 3.0, 6.0, 10.0]);

        let s_fp8 = StorageBuffer::from_bytes(Device::Igpu, &fp8_vals[..2]).expect("s_fp8");
        let vs_fp8 = TensorView {
            buf: &s_fp8,
            shape: &idx_shape,
            strides: &idx_strides,
            offset: 0,
            dtype: DType::F8E4M3Fn,
        };
        let _ = run_scatter_add_hp(vx_fp8, 0, v_idx, vs_fp8).expect("fp8 scatter_add");
        let _ = run_index_add(vx_fp8, 0, v_idx, vs_fp8, 1.0).expect("fp8 index_add");

        // 4) F64 scatter_scalar & index_fill natively on iGPU
        let x_f64 = StorageBuffer::alloc_zeroed(Device::Igpu, 32).expect("x_f64");
        let vx_f64 = TensorView {
            buf: &x_f64,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::F64,
        };
        let pi = std::f64::consts::PI;
        assert_eq!(
            run_scatter_scalar(vx_f64, 0, v_idx, pi)
                .expect("f64 scatter_scalar")
                .copy_to_host_f64()
                .unwrap(),
            vec![pi, 0.0, pi, 0.0]
        );
        assert_eq!(
            run_index_fill(vx_f64, 0, v_idx, pi)
                .expect("f64 index_fill")
                .copy_to_host_f64()
                .unwrap(),
            vec![pi, 0.0, pi, 0.0]
        );

        let fb_after = crate::execution_stats().cpu_fallback_ops;
        let igpu_after = crate::execution_stats().igpu_ops;
        assert_eq!(
            fb_after - fb_before,
            0,
            "all I32/I64/F8E4M3Fn/F64 native ops must have ZERO CPU fallbacks"
        );
        assert!(igpu_after >= igpu_before + 9);
    }

    #[test]
    fn meta_scatter_and_index_ops_validate_shapes_and_overflow() {
        use fire_types::Strides;

        let s_2x3 = Shape::new(&[2, 3]);
        let st_2x3 = Strides::contiguous(&s_2x3);
        let meta_x = meta::empty_output(&s_2x3, DType::F32);
        let vx = TensorView {
            buf: &meta_x,
            shape: &s_2x3,
            strides: &st_2x3,
            offset: 0,
            dtype: DType::F32,
        };

        // Wrong rank index for scatter/scatter_scalar/scatter_add (1-D index vs 2-D self)
        let s_2 = Shape::new(&[2]);
        let st_2 = Strides::contiguous(&s_2);
        let meta_idx_1d = meta::empty_output(&s_2, DType::I64);
        let v_idx_1d = TensorView {
            buf: &meta_idx_1d,
            shape: &s_2,
            strides: &st_2,
            offset: 0,
            dtype: DType::I64,
        };
        assert!(matches!(
            run_scatter(vx, 0, v_idx_1d, vx),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            run_scatter_scalar(vx, 0, v_idx_1d, 1.0),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            run_scatter_add_hp(vx, 0, v_idx_1d, vx),
            Err(FireError::ShapeMismatch(_))
        ));

        // 2-D index must be rejected by index_add, index_copy, index_fill on Meta
        let meta_idx_2d = meta::empty_output(&s_2x3, DType::I64);
        let v_idx_2d = TensorView {
            buf: &meta_idx_2d,
            shape: &s_2x3,
            strides: &st_2x3,
            offset: 0,
            dtype: DType::I64,
        };
        assert!(matches!(
            run_index_add(vx, 0, v_idx_2d, vx, 1.0),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            run_index_copy(vx, 0, v_idx_2d, vx),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            run_index_fill(vx, 0, v_idx_2d, 1.0),
            Err(FireError::ShapeMismatch(_))
        ));

        // Valid 1-D index length 2 with mismatched source shape [1, 3] for dim 0
        let s_1x3 = Shape::new(&[1, 3]);
        let st_1x3 = Strides::contiguous(&s_1x3);
        let meta_bad_src = meta::empty_output(&s_1x3, DType::F32);
        let v_bad_src = TensorView {
            buf: &meta_bad_src,
            shape: &s_1x3,
            strides: &st_1x3,
            offset: 0,
            dtype: DType::F32,
        };
        assert!(matches!(
            run_index_add(vx, 0, v_idx_1d, v_bad_src, 1.0),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            run_index_copy(vx, 0, v_idx_1d, v_bad_src),
            Err(FireError::ShapeMismatch(_))
        ));

        // Overflowing byte sizes on Meta must return Err (never silently saturate).
        let huge_classes = (usize::MAX / 8) + 1;
        assert!(run_one_hot(v_idx_1d, huge_classes).is_err());
        assert!(run_repeat(vx, &[usize::MAX / 4, 1]).is_err());
    }

    #[test]
    fn scaled_mm_k_zero_nan_and_inf_scale_parity_cpu_and_igpu() {
        use fire_types::Strides;

        let devices: Vec<Device> = if crate::igpu_is_available() {
            vec![Device::Cpu, Device::Igpu]
        } else {
            vec![Device::Cpu]
        };

        let sa = Shape::new(&[2, 0]);
        let sb = Shape::new(&[0, 3]);
        let sta = Strides::contiguous(&sa);
        let stb = Strides::contiguous(&sb);

        for dev in devices {
            let a = StorageBuffer::alloc_zeroed(dev, 0).expect("a");
            let b = StorageBuffer::alloc_zeroed(dev, 0).expect("b");
            let va = TensorView {
                buf: &a,
                shape: &sa,
                strides: &sta,
                offset: 0,
                dtype: DType::F8E4M3Fn,
            };
            let vb = TensorView {
                buf: &b,
                shape: &sb,
                strides: &stb,
                offset: 0,
                dtype: DType::F8E4M3Fn,
            };

            let out_nan = run_scaled_mm(va, vb, f32::NAN, 1.0, None, DType::F32, false)
                .expect("k=0 nan scale")
                .copy_to_host_f32()
                .expect("d2h");
            assert!(
                out_nan.iter().all(|v| v.is_nan()),
                "k=0 with NaN scale must yield NaN on {dev}, got {out_nan:?}"
            );

            let out_inf = run_scaled_mm(va, vb, f32::INFINITY, 1.0, None, DType::F32, false)
                .expect("k=0 inf scale")
                .copy_to_host_f32()
                .expect("d2h");
            assert!(
                out_inf.iter().all(|v| v.is_nan()),
                "k=0 with Inf scale must yield 0.0*Inf = NaN on {dev}, got {out_inf:?}"
            );
        }
    }

    #[test]
    fn fp8_quantize_dual_and_pair_cuda_dispatch_validation_and_mock_parity() {
        use crate::cuda::ops_dispatch::{new_mock_cuda_context, MockCudaContextGuard};
        use fire_types::Strides;

        let ord = 971usize;
        let ord_other = 972usize;
        let ctx = new_mock_cuda_context(ord).expect("mock cuda 971");
        let _guard = MockCudaContextGuard::install(ord, ctx.clone());
        let ctx_other = new_mock_cuda_context(ord_other).expect("mock cuda 972");
        let _guard_other = MockCudaContextGuard::install(ord_other, ctx_other.clone());

        let shape = Shape::new(&[4, 6]);
        let strides = Strides::contiguous(&shape);
        let a_bytes: Vec<u8> = (0..24)
            .flat_map(|i| ((i as f32) * 0.5 - 5.0).to_le_bytes())
            .collect();
        let b_bytes: Vec<u8> = (0..24)
            .flat_map(|i| ((i as f32) * -0.75 + 4.0).to_le_bytes())
            .collect();

        let cpu_buf = StorageBuffer::from_bytes(Device::Cpu, &a_bytes).expect("cpu");
        let cuda_a = StorageBuffer::Cuda(ctx.alloc_from_bytes(&a_bytes).expect("cuda a"));
        let cuda_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&b_bytes).expect("cuda b"));
        let cuda_other =
            StorageBuffer::Cuda(ctx_other.alloc_from_bytes(&b_bytes).expect("cuda other"));

        let v_cpu = TensorView {
            buf: &cpu_buf,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::F32,
        };
        let v_a = TensorView {
            buf: &cuda_a,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::F32,
        };
        let v_b = TensorView {
            buf: &cuda_b,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::F32,
        };
        let v_other = TensorView {
            buf: &cuda_other,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::F32,
        };

        assert!(matches!(
            run_fp8_quantize_dual_cuda(v_cpu, DType::F8E4M3Fn),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            run_fp8_quantize_pair_cuda(v_cpu, v_cpu, DType::F8E4M3Fn, false, false),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            run_fp8_quantize_pair_cuda(v_a, v_other, DType::F8E4M3Fn, false, false),
            Err(FireError::DeviceMismatch(_))
        ));

        let (ref_aq, ref_ainv) =
            crate::run_fp8_quantize_cuda(v_a, DType::F8E4M3Fn, false).expect("ref aq");
        let (ref_aqt, _) =
            crate::run_fp8_quantize_cuda(v_a, DType::F8E4M3Fn, true).expect("ref aqt");
        let (ref_bq, ref_binv) =
            crate::run_fp8_quantize_cuda(v_b, DType::F8E4M3Fn, false).expect("ref bq");
        let (ref_bqt, _) =
            crate::run_fp8_quantize_cuda(v_b, DType::F8E4M3Fn, true).expect("ref bqt");

        let ops_before = crate::execution_stats().cuda_ops;
        let (dq, dqt, dinv) =
            run_fp8_quantize_dual_cuda(v_a, DType::F8E4M3Fn).expect("dual dispatch");
        assert_eq!(dq.device(), Device::Cuda(ord));
        assert_eq!(dqt.device(), Device::Cuda(ord));
        assert_eq!(dinv.device(), Device::Cuda(ord));
        assert_eq!(
            dq.copy_to_host_bytes().expect("dq"),
            ref_aq.copy_to_host_bytes().expect("ref aq")
        );
        assert_eq!(
            dqt.copy_to_host_bytes().expect("dqt"),
            ref_aqt.copy_to_host_bytes().expect("ref aqt")
        );
        assert_eq!(
            dinv.copy_to_host_bytes().expect("dinv"),
            ref_ainv.copy_to_host_bytes().expect("ref ainv")
        );

        let (aq, aqt, ainv, bq, bqt, binv) =
            run_fp8_quantize_pair_cuda(v_a, v_b, DType::F8E4M3Fn, true, true)
                .expect("pair dispatch");
        assert_eq!(aq.device(), Device::Cuda(ord));
        assert_eq!(bq.device(), Device::Cuda(ord));
        assert_eq!(
            aq.copy_to_host_bytes().expect("aq"),
            ref_aq.copy_to_host_bytes().expect("ref aq")
        );
        assert_eq!(
            aqt.expect("aqt").copy_to_host_bytes().expect("aqt d2h"),
            ref_aqt.copy_to_host_bytes().expect("ref aqt")
        );
        assert_eq!(
            ainv.copy_to_host_bytes().expect("ainv"),
            ref_ainv.copy_to_host_bytes().expect("ref ainv")
        );
        assert_eq!(
            bq.copy_to_host_bytes().expect("bq"),
            ref_bq.copy_to_host_bytes().expect("ref bq")
        );
        assert_eq!(
            bqt.expect("bqt").copy_to_host_bytes().expect("bqt d2h"),
            ref_bqt.copy_to_host_bytes().expect("ref bqt")
        );
        assert_eq!(
            binv.copy_to_host_bytes().expect("binv"),
            ref_binv.copy_to_host_bytes().expect("ref binv")
        );
        assert!(crate::execution_stats().cuda_ops >= ops_before + 2);
    }
}
