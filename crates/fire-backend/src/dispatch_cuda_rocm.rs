//! Wave 11 Group 25 end-to-end `Device::Cuda` and `Device::Rocm` backend dispatch helpers.
//!
//! Routes dense supported-dtype operations directly to native `CudaContext` / `RocmContext`
//! kernels (`cublas_sgemm_row_major` / `hipblas_sgemm_row_major` and compiled PTX / HSACO
//! kernels), and routes strided, broadcasted, `F64`/`FP8`, or uncovered operations cleanly
//! through explicit host fallbacks that always validate discrete GPU context availability
//! first and account for every host transfer via `record_fallback_op()`.

use fire_alloc::PooledCpuBuffer;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::cuda::kernels_wave10::{
    CudaBitwiseOp, CudaReduceOp, CudaSpecialBinaryOp, CudaSpecialUnaryOp,
};
use crate::cuda::pool::CudaBuffer;
use crate::dispatch_comp_special::{SpecialBinaryOp, SpecialUnaryOp};
use crate::dispatch_comp_tensor::{CompFloatBinaryOp, CompIntBinaryOp};
use crate::dispatch_cuda_rocm_wave13;
use crate::rocm::ops_dispatch::{
    rocm_dispatch_context, RocmBitwiseOp, RocmSpecialBinaryOp, RocmSpecialUnaryOp,
};
use crate::rocm::pool::RocmBuffer;
use crate::{
    cpu, cpu_pool, cuda, host_copy_buffer, rebind_view, record_cuda_op, record_fallback_op,
    record_rocm_op, unsupported_device_err, BinaryOp, FusedStep, ReduceOp, StorageBuffer,
    TensorView, UnaryOp,
};

// ============================================================================
// Discrete GPU Readiness, Buffer Extraction, & Reusable Host-Fallback Helpers
// ============================================================================

/// Returns `true` for floating-point dtypes supported natively by CUDA PTX and ROCm HIP kernels.
#[inline]
pub(crate) fn is_discrete_gpu_native_float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
}

/// Returns `true` for floating-point and FP8 dtypes supported natively by Wave 12 CUDA/ROCm kernels.
#[inline]
pub(crate) fn is_discrete_gpu_wave12_float(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2
    )
}

/// Returns `true` for real floating-point, FP8, integer, and boolean dtypes supported natively
/// by Wave 12 CUDA/ROCm scalar kernels.
#[inline]
pub(crate) fn is_discrete_gpu_wave12_scalar(dtype: DType) -> bool {
    is_discrete_gpu_wave12_float(dtype)
        || matches!(
            dtype,
            DType::I32 | DType::I64 | DType::I8 | DType::U8 | DType::Bool
        )
}

/// Returns `true` for all 8 signed/unsigned integer dtypes supported natively by Wave 13
/// CUDA/ROCm 17-dtype kernels (`I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`).
#[inline]
pub(crate) fn is_discrete_gpu_wave13_int(dtype: DType) -> bool {
    dtype.is_integer()
}

/// Validates that a live or test-injected CUDA/ROCm context is available for `device`.
///
/// Must be called BEFORE executing any CPU fallback or incrementing `CPU_FALLBACK_OPS`,
/// guaranteeing unavailable discrete GPU hosts return `Err(FireError::BackendUnavailable(_))`
/// without triggering hidden CPU execution or mutating fallback counters.
pub(crate) fn ensure_discrete_gpu_ready(device: Device) -> FireResult<()> {
    match device {
        Device::Cuda(ord) => {
            let _ = cuda::cuda_context_for_ordinal(ord)?;
            Ok(())
        }
        Device::Rocm(ord) => {
            let _ = rocm_dispatch_context(ord)?;
            Ok(())
        }
        other => Err(unsupported_device_err(other)),
    }
}

/// Uploads raw host bytes into a newly allocated buffer on `Device::Cuda(ord)` or `Device::Rocm(ord)`.
pub(crate) fn upload_to_discrete_gpu(device: Device, bytes: &[u8]) -> FireResult<StorageBuffer> {
    match device {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            Ok(StorageBuffer::Cuda(ctx.alloc_from_bytes(bytes)?))
        }
        Device::Rocm(ord) => {
            let ctx = rocm_dispatch_context(ord)?;
            Ok(StorageBuffer::Rocm(ctx.alloc_from_bytes(bytes)?))
        }
        other => Err(unsupported_device_err(other)),
    }
}

#[inline]
fn as_cuda_buf<'a>(buf: &'a StorageBuffer, op: &str) -> FireResult<&'a CudaBuffer> {
    match buf {
        StorageBuffer::Cuda(b) => Ok(b),
        other => Err(FireError::DeviceMismatch(format!(
            "{op}: expected Device::Cuda storage, got {}",
            other.device()
        ))),
    }
}

#[inline]
fn as_rocm_buf<'a>(buf: &'a StorageBuffer, op: &str) -> FireResult<&'a RocmBuffer> {
    match buf {
        StorageBuffer::Rocm(b) => Ok(b),
        other => Err(FireError::DeviceMismatch(format!(
            "{op}: expected Device::Rocm storage, got {}",
            other.device()
        ))),
    }
}

#[inline]
fn checked_byte_len(elems: usize, dtype: DType, op: &str) -> FireResult<usize> {
    elems
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: byte size overflows usize")))
}

/// Runs a single-buffer CPU fallback for `Device::Cuda` / `Device::Rocm`, checking device
/// context availability first, recording the fallback, and uploading bytes back to the device.
pub(crate) fn run_discrete_gpu_host_fallback<F>(
    device: Device,
    cpu_fn: F,
) -> FireResult<StorageBuffer>
where
    F: FnOnce() -> FireResult<PooledCpuBuffer>,
{
    ensure_discrete_gpu_ready(device)?;
    let cpu_out = cpu_fn()?;
    let gpu = upload_to_discrete_gpu(device, cpu_out.as_slice())?;
    record_fallback_op();
    Ok(gpu)
}

/// Runs a `(Shape, PooledCpuBuffer)` CPU fallback for `Device::Cuda` / `Device::Rocm`.
pub(crate) fn run_discrete_gpu_host_fallback_shaped<F>(
    device: Device,
    cpu_fn: F,
) -> FireResult<(Shape, StorageBuffer)>
where
    F: FnOnce() -> FireResult<(Shape, PooledCpuBuffer)>,
{
    ensure_discrete_gpu_ready(device)?;
    let (shape, cpu_out) = cpu_fn()?;
    let gpu = upload_to_discrete_gpu(device, cpu_out.as_slice())?;
    record_fallback_op();
    Ok((shape, gpu))
}

/// Runs a `(PooledCpuBuffer, PooledCpuBuffer)` CPU fallback for `Device::Cuda` / `Device::Rocm`.
pub(crate) fn run_discrete_gpu_host_fallback_pair<F>(
    device: Device,
    cpu_fn: F,
) -> FireResult<(StorageBuffer, StorageBuffer)>
where
    F: FnOnce() -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)>,
{
    ensure_discrete_gpu_ready(device)?;
    let (a, b) = cpu_fn()?;
    let ga = upload_to_discrete_gpu(device, a.as_slice())?;
    let gb = upload_to_discrete_gpu(device, b.as_slice())?;
    record_fallback_op();
    Ok((ga, gb))
}

/// Runs an `(Option<PooledCpuBuffer>, Option<PooledCpuBuffer>)` CPU fallback for `Device::Cuda` / `Device::Rocm`.
pub(crate) fn run_discrete_gpu_host_fallback_opt_pair<F>(
    device: Device,
    cpu_fn: F,
) -> FireResult<(Option<StorageBuffer>, Option<StorageBuffer>)>
where
    F: FnOnce() -> FireResult<(Option<PooledCpuBuffer>, Option<PooledCpuBuffer>)>,
{
    ensure_discrete_gpu_ready(device)?;
    let (a, b) = cpu_fn()?;
    let ga = a
        .as_ref()
        .map(|buf| upload_to_discrete_gpu(device, buf.as_slice()))
        .transpose()?;
    let gb = b
        .as_ref()
        .map(|buf| upload_to_discrete_gpu(device, buf.as_slice()))
        .transpose()?;
    record_fallback_op();
    Ok((ga, gb))
}

/// Runs a `(Shape, PooledCpuBuffer, PooledCpuBuffer)` CPU fallback for `Device::Cuda` / `Device::Rocm`.
pub(crate) fn run_discrete_gpu_host_fallback_shaped_pair<F>(
    device: Device,
    cpu_fn: F,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)>
where
    F: FnOnce() -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)>,
{
    ensure_discrete_gpu_ready(device)?;
    let (shape, a, b) = cpu_fn()?;
    let ga = upload_to_discrete_gpu(device, a.as_slice())?;
    let gb = upload_to_discrete_gpu(device, b.as_slice())?;
    record_fallback_op();
    Ok((shape, ga, gb))
}

/// Runs a `(PooledCpuBuffer, PooledCpuBuffer, PooledCpuBuffer)` CPU fallback for `Device::Cuda` / `Device::Rocm`.
pub(crate) fn run_discrete_gpu_host_fallback_triple<F>(
    device: Device,
    cpu_fn: F,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer)>
where
    F: FnOnce() -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, PooledCpuBuffer)>,
{
    ensure_discrete_gpu_ready(device)?;
    let (a, b, c) = cpu_fn()?;
    let ga = upload_to_discrete_gpu(device, a.as_slice())?;
    let gb = upload_to_discrete_gpu(device, b.as_slice())?;
    let gc = upload_to_discrete_gpu(device, c.as_slice())?;
    record_fallback_op();
    Ok((ga, gb, gc))
}

/// Runs a `(PooledCpuBuffer, PooledCpuBuffer, Option<PooledCpuBuffer>)` CPU fallback for
/// `Device::Cuda` / `Device::Rocm`.
pub(crate) fn run_discrete_gpu_host_fallback_pair_opt<F>(
    device: Device,
    cpu_fn: F,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)>
where
    F: FnOnce() -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, Option<PooledCpuBuffer>)>,
{
    ensure_discrete_gpu_ready(device)?;
    let (a, b, c) = cpu_fn()?;
    let ga = upload_to_discrete_gpu(device, a.as_slice())?;
    let gb = upload_to_discrete_gpu(device, b.as_slice())?;
    let gc = c
        .as_ref()
        .map(|buf| upload_to_discrete_gpu(device, buf.as_slice()))
        .transpose()?;
    record_fallback_op();
    Ok((ga, gb, gc))
}

/// Runs a scalar-returning CPU fallback (e.g., `f32`, `usize`) for `Device::Cuda` / `Device::Rocm`.
pub(crate) fn run_discrete_gpu_host_fallback_scalar<T, F>(
    device: Device,
    cpu_fn: F,
) -> FireResult<T>
where
    F: FnOnce() -> FireResult<T>,
{
    ensure_discrete_gpu_ready(device)?;
    let val = cpu_fn()?;
    record_fallback_op();
    Ok(val)
}

/// Runs a custom-tuple CPU fallback for `Device::Cuda` / `Device::Rocm` with caller-provided
/// upload mapping closure `map_fn(cpu_result, device) -> FireResult<R>`.
pub(crate) fn run_discrete_gpu_host_fallback_with<T, R, F, M>(
    device: Device,
    cpu_fn: F,
    map_fn: M,
) -> FireResult<R>
where
    F: FnOnce() -> FireResult<T>,
    M: FnOnce(T, Device) -> FireResult<R>,
{
    ensure_discrete_gpu_ready(device)?;
    let cpu_res = cpu_fn()?;
    let out = map_fn(cpu_res, device)?;
    record_fallback_op();
    Ok(out)
}

// ============================================================================
// Core 16 `lib.rs` Dispatchers
// ============================================================================

pub(crate) fn run_cuda_or_rocm_materialize(view: TensorView<'_>) -> FireResult<StorageBuffer> {
    let dev = view.device();
    ensure_discrete_gpu_ready(dev)?;
    let need_bytes = checked_byte_len(view.numel(), view.dtype, "materialize_contiguous")?;
    if view.is_dense_zero_offset() && view.buf.byte_len() == need_bytes {
        match dev {
            Device::Cuda(ord) => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let src = as_cuda_buf(view.buf, "materialize_contiguous")?;
                let mut out = ctx.alloc_zeroed(need_bytes)?;
                ctx.copy_device_to_device(src, &mut out)?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord) => {
                let ctx = rocm_dispatch_context(ord)?;
                let src = as_rocm_buf(view.buf, "materialize_contiguous")?;
                let mut out = ctx.alloc_zeroed(need_bytes)?;
                ctx.copy_device_to_device(&mut out, src)?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            other => return Err(unsupported_device_err(other)),
        }
    }
    dispatch_cuda_rocm_wave13::run_contiguous_copy_gpu(view)
}

pub(crate) fn run_cuda_or_rocm_unary(op: UnaryOp, x: TensorView<'_>) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let native_ok = is_discrete_gpu_native_float(x.dtype)
        || (x.dtype == DType::I16 && matches!(op, UnaryOp::Neg | UnaryOp::Abs | UnaryOp::Sign));
    if x.is_contiguous() && native_ok {
        let n = x.numel();
        let bytes = checked_byte_len(n, x.dtype, "unary")?;
        match dev {
            Device::Cuda(ord) => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let x_buf = as_cuda_buf(x.buf, "unary")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_unary(x_buf, &mut out, x.offset, n, op, x.dtype)?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord) => {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "unary")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_unary(x_buf, &mut out, x.offset, n, op, x.dtype)?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::elementwise::run_unary(cpu_pool(), op, rebind_view(x, &hx))
    })
}

pub(crate) fn run_cuda_or_rocm_binary(
    op: BinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    let dev = a.device();
    ensure_discrete_gpu_ready(dev)?;
    let native_ok = is_discrete_gpu_native_float(a.dtype)
        || (a.dtype == DType::I16
            && matches!(
                op,
                BinaryOp::Add
                    | BinaryOp::Sub
                    | BinaryOp::Mul
                    | BinaryOp::Maximum
                    | BinaryOp::Minimum
            ));
    if a.shape == out_shape
        && b.shape == out_shape
        && a.is_contiguous()
        && b.is_contiguous()
        && a.dtype == b.dtype
        && native_ok
    {
        let n = out_shape.numel();
        let bytes = checked_byte_len(n, a.dtype, "binary")?;
        match dev {
            Device::Cuda(ord) => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let a_buf = as_cuda_buf(a.buf, "binary")?;
                let b_buf = as_cuda_buf(b.buf, "binary")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_binary_dense(
                    a_buf, b_buf, &mut out, a.offset, b.offset, n, op, a.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord) => {
                let ctx = rocm_dispatch_context(ord)?;
                let a_buf = as_rocm_buf(a.buf, "binary")?;
                let b_buf = as_rocm_buf(b.buf, "binary")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_binary_dense(
                    a_buf, b_buf, &mut out, a.offset, b.offset, n, op, a.dtype,
                )?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let ha = host_copy_buffer(a)?;
        let hb = host_copy_buffer(b)?;
        cpu::elementwise::run_binary(
            cpu_pool(),
            op,
            rebind_view(a, &ha),
            rebind_view(b, &hb),
            out_shape,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_reduce(
    op: ReduceOp,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let out_shape = cpu::reduce::reduce_output_shape(x.shape, dim, keepdim)?;
    let dims = x.shape.dims();
    let axis = dims[dim];
    if x.dtype == DType::I16 && matches!(op, ReduceOp::Sum | ReduceOp::Max) && axis > 0 {
        let op_code = match op {
            ReduceOp::Sum => 0u32,
            ReduceOp::Max => 2u32,
            ReduceOp::Mean | ReduceOp::Var => 0u32,
        };
        return dispatch_cuda_rocm_wave13::run_int_reduce17_gpu(
            x,
            dim,
            keepdim,
            op_code,
            DType::I16,
        );
    }
    if x.is_contiguous() && is_discrete_gpu_native_float(x.dtype) && axis > 0 {
        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let out_bytes = checked_byte_len(out_shape.numel(), x.dtype, "reduce")?;
        match dev {
            Device::Cuda(ord) => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let x_buf = as_cuda_buf(x.buf, "reduce")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                let cu_op = match op {
                    ReduceOp::Sum => CudaReduceOp::Sum,
                    ReduceOp::Mean => CudaReduceOp::Mean,
                    ReduceOp::Var => CudaReduceOp::Var,
                    ReduceOp::Max => CudaReduceOp::Max,
                };
                ctx.launch_reduce_axis(
                    x_buf, &mut out, x.offset, outer, axis, inner, cu_op, x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok((out_shape, StorageBuffer::Cuda(out)));
            }
            Device::Rocm(ord) => {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "reduce")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_reduce_axis(x_buf, &mut out, x.offset, outer, axis, inner, op, x.dtype)?;
                record_rocm_op(ord);
                return Ok((out_shape, StorageBuffer::Rocm(out)));
            }
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback_shaped(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::reduce::run_reduce(cpu_pool(), op, rebind_view(x, &hx), dim, keepdim)
    })
}

pub(crate) fn run_cuda_or_rocm_argmax(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    run_discrete_gpu_host_fallback_shaped(x.device(), || {
        let hx = host_copy_buffer(x)?;
        cpu::reduce::run_argmax(cpu_pool(), rebind_view(x, &hx), dim, keepdim)
    })
}

pub(crate) fn run_cuda_or_rocm_softmax(
    x: TensorView<'_>,
    dim: usize,
    log: bool,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    if x.is_contiguous() && is_discrete_gpu_native_float(x.dtype) {
        let dims = x.shape.dims();
        let outer: usize = dims[..dim].iter().product();
        let axis = dims[dim];
        let inner: usize = dims[dim + 1..].iter().product();
        let bytes = checked_byte_len(x.numel(), x.dtype, "softmax")?;
        match dev {
            Device::Cuda(ord) => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let x_buf = as_cuda_buf(x.buf, "softmax")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_softmax(x_buf, &mut out, x.offset, outer, axis, inner, log, x.dtype)?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord) => {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "softmax")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_softmax(x_buf, &mut out, x.offset, outer, axis, inner, log, x.dtype)?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::reduce::run_softmax(cpu_pool(), rebind_view(x, &hx), dim, log)
    })
}

pub(crate) fn run_cuda_or_rocm_matmul(
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = a.device();
    ensure_discrete_gpu_ready(dev)?;
    let out_shape = Shape::matmul_output(a.shape, b.shape)?;
    let a_dims = a.shape.dims();
    let b_dims = b.shape.dims();
    let native_dims = if a_dims.len() == 2 && b_dims.len() == 2 {
        Some((1usize, a_dims[0], a_dims[1], b_dims[1], true))
    } else if a_dims.len() == 3 && b_dims.len() == 3 && a_dims[0] == b_dims[0] {
        Some((a_dims[0], a_dims[1], a_dims[2], b_dims[2], false))
    } else {
        None
    };

    if let Some((batch, m, k, n, is_2d)) = native_dims {
        if a.is_contiguous() && b.is_contiguous() && is_discrete_gpu_native_float(a.dtype) {
            let out_bytes = checked_byte_len(out_shape.numel(), a.dtype, "matmul")?;
            match dev {
                Device::Cuda(ord) => {
                    let ctx = cuda::cuda_context_for_ordinal(ord)?;
                    let a_buf = as_cuda_buf(a.buf, "matmul")?;
                    let b_buf = as_cuda_buf(b.buf, "matmul")?;
                    let mut out = ctx.alloc_zeroed(out_bytes)?;
                    if is_2d
                        && a.dtype == DType::F32
                        && a.offset == 0
                        && b.offset == 0
                        && ctx.has_cublas()
                    {
                        ctx.cublas_sgemm_row_major(a_buf, b_buf, &mut out, m, n, k, 1.0, 0.0)?;
                    } else {
                        ctx.launch_matmul_tiled(
                            a_buf, b_buf, &mut out, a.offset, b.offset, batch, m, k, n, a.dtype,
                        )?;
                    }
                    record_cuda_op(ord);
                    return Ok((out_shape, StorageBuffer::Cuda(out)));
                }
                Device::Rocm(ord) => {
                    let ctx = rocm_dispatch_context(ord)?;
                    let a_buf = as_rocm_buf(a.buf, "matmul")?;
                    let b_buf = as_rocm_buf(b.buf, "matmul")?;
                    let mut out = ctx.alloc_zeroed(out_bytes)?;
                    if is_2d
                        && a.dtype == DType::F32
                        && a.offset == 0
                        && b.offset == 0
                        && ctx.has_hipblas()
                    {
                        ctx.hipblas_sgemm_row_major(a_buf, b_buf, &mut out, m, n, k, 1.0, 0.0)?;
                    } else {
                        ctx.launch_matmul_tiled(
                            a_buf, b_buf, &mut out, a.offset, b.offset, batch, m, k, n, a.dtype,
                        )?;
                    }
                    record_rocm_op(ord);
                    return Ok((out_shape, StorageBuffer::Rocm(out)));
                }
                other => return Err(unsupported_device_err(other)),
            }
        }
    }

    run_discrete_gpu_host_fallback_shaped(dev, || {
        let ha = host_copy_buffer(a)?;
        let hb = host_copy_buffer(b)?;
        cpu::matmul::run_matmul(cpu_pool(), rebind_view(a, &ha), rebind_view(b, &hb))
    })
}

pub(crate) fn run_cuda_or_rocm_rms_norm_opt(
    x: TensorView<'_>,
    weight: Option<TensorView<'_>>,
    eps: f32,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let Some(&dim) = x.shape.dims().last() else {
        return Err(FireError::ShapeMismatch(
            "RMSNorm requires input rank >= 1".into(),
        ));
    };
    if let Some(w) = weight {
        if w.shape.dims() != [dim] {
            return Err(FireError::ShapeMismatch(format!(
                "RMSNorm weight shape {} must match last dim [{dim}]",
                w.shape
            )));
        }
    }
    if x.is_contiguous()
        && weight.is_none_or(|w| w.is_contiguous())
        && is_discrete_gpu_native_float(x.dtype)
    {
        let rows = x.numel().checked_div(dim).unwrap_or(0);
        let bytes = checked_byte_len(x.numel(), x.dtype, "rms_norm")?;
        let w_off = weight.map_or(0, |w| w.offset);
        match dev {
            Device::Cuda(ord) => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let x_buf = as_cuda_buf(x.buf, "rms_norm")?;
                let w_buf = weight.map(|w| as_cuda_buf(w.buf, "rms_norm")).transpose()?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_rms_norm(
                    x_buf, w_buf, &mut out, x.offset, w_off, rows, dim, eps, x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord) => {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "rms_norm")?;
                let w_buf = weight.map(|w| as_rocm_buf(w.buf, "rms_norm")).transpose()?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_rms_norm(
                    x_buf, w_buf, &mut out, x.offset, w_off, rows, dim, eps, x.dtype,
                )?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        let hw = weight.map(host_copy_buffer).transpose()?;
        let wv = match (weight, hw.as_ref()) {
            (Some(w), Some(buf)) => Some(rebind_view(w, buf)),
            _ => None,
        };
        cpu::fused::run_rms_norm_opt(cpu_pool(), rebind_view(x, &hx), wv, eps)
    })
}

pub(crate) fn run_cuda_or_rocm_rms_norm(
    x: TensorView<'_>,
    weight: TensorView<'_>,
    eps: f32,
) -> FireResult<StorageBuffer> {
    run_cuda_or_rocm_rms_norm_opt(x, Some(weight), eps)
}

pub(crate) fn run_cuda_or_rocm_layer_norm(
    x: TensorView<'_>,
    weight: TensorView<'_>,
    bias: TensorView<'_>,
    eps: f32,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let Some(&dim) = x.shape.dims().last() else {
        return Err(FireError::ShapeMismatch(
            "LayerNorm requires input rank >= 1".into(),
        ));
    };
    if weight.shape.dims() != [dim] || bias.shape.dims() != [dim] {
        return Err(FireError::ShapeMismatch(format!(
            "LayerNorm weight {} and bias {} must match last dim [{dim}]",
            weight.shape, bias.shape
        )));
    }
    if is_discrete_gpu_native_float(x.dtype) {
        let rows = x.numel().checked_div(dim).unwrap_or(0);
        let bytes = checked_byte_len(x.numel(), x.dtype, "layer_norm")?;
        match dev {
            Device::Cuda(ord)
                if x.is_contiguous() && weight.is_contiguous() && bias.is_contiguous() =>
            {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let x_buf = as_cuda_buf(x.buf, "layer_norm")?;
                let w_buf = as_cuda_buf(weight.buf, "layer_norm")?;
                let b_buf = as_cuda_buf(bias.buf, "layer_norm")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_layer_norm(
                    x_buf,
                    Some(w_buf),
                    Some(b_buf),
                    &mut out,
                    None,
                    None,
                    x.offset,
                    weight.offset,
                    bias.offset,
                    rows,
                    dim,
                    eps,
                    x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord)
                if x.is_dense_zero_offset()
                    && weight.is_dense_zero_offset()
                    && bias.is_dense_zero_offset() =>
            {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "layer_norm")?;
                let w_buf = as_rocm_buf(weight.buf, "layer_norm")?;
                let b_buf = as_rocm_buf(bias.buf, "layer_norm")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_layer_norm(
                    x_buf,
                    Some(w_buf),
                    Some(b_buf),
                    &mut out,
                    None,
                    None,
                    rows,
                    dim,
                    eps,
                    x.dtype,
                )?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        let hw = host_copy_buffer(weight)?;
        let hb = host_copy_buffer(bias)?;
        cpu::fused::run_layer_norm(
            cpu_pool(),
            rebind_view(x, &hx),
            rebind_view(weight, &hw),
            rebind_view(bias, &hb),
            eps,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_cross_entropy(
    logits: TensorView<'_>,
    targets: TensorView<'_>,
) -> FireResult<f32> {
    run_discrete_gpu_host_fallback_scalar(logits.device(), || {
        let hl = host_copy_buffer(logits)?;
        let ht = host_copy_buffer(targets)?;
        cpu::fused::run_cross_entropy(rebind_view(logits, &hl), rebind_view(targets, &ht))
    })
}

pub(crate) fn run_cuda_or_rocm_cross_entropy_backward(
    logits: TensorView<'_>,
    targets: TensorView<'_>,
    grad_loss: f32,
) -> FireResult<StorageBuffer> {
    run_discrete_gpu_host_fallback(logits.device(), || {
        let hl = host_copy_buffer(logits)?;
        let ht = host_copy_buffer(targets)?;
        cpu::fused::run_cross_entropy_backward(
            cpu_pool(),
            rebind_view(logits, &hl),
            rebind_view(targets, &ht),
            grad_loss,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_sdpa(
    q: TensorView<'_>,
    k: TensorView<'_>,
    v: TensorView<'_>,
    is_causal: bool,
) -> FireResult<StorageBuffer> {
    run_discrete_gpu_host_fallback(q.device(), || {
        let hq = host_copy_buffer(q)?;
        let hk = host_copy_buffer(k)?;
        let hv = host_copy_buffer(v)?;
        cpu::fused::run_sdpa(
            cpu_pool(),
            rebind_view(q, &hq),
            rebind_view(k, &hk),
            rebind_view(v, &hv),
            is_causal,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_embedding(
    weight: TensorView<'_>,
    indices: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    run_discrete_gpu_host_fallback_shaped(weight.device(), || {
        let hw = host_copy_buffer(weight)?;
        let hi = host_copy_buffer(indices)?;
        cpu::fused::run_embedding(
            cpu_pool(),
            rebind_view(weight, &hw),
            rebind_view(indices, &hi),
        )
    })
}

pub(crate) fn run_cuda_or_rocm_int8_linear(
    x: TensorView<'_>,
    w_q: TensorView<'_>,
    scales: TensorView<'_>,
    bias: Option<TensorView<'_>>,
) -> FireResult<(Shape, StorageBuffer)> {
    run_discrete_gpu_host_fallback_shaped(x.device(), || {
        let hx = host_copy_buffer(x)?;
        let hw = host_copy_buffer(w_q)?;
        let hs = host_copy_buffer(scales)?;
        let hb = bias.map(host_copy_buffer).transpose()?;
        let bias_view = match (bias, hb.as_ref()) {
            (Some(bv), Some(buf)) => Some(rebind_view(bv, buf)),
            _ => None,
        };
        cpu::fused::run_int8_linear(
            cpu_pool(),
            rebind_view(x, &hx),
            rebind_view(w_q, &hw),
            rebind_view(scales, &hs),
            bias_view,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_precompile_fused(
    _steps: &[FusedStep],
    _num_inputs: usize,
    device: Device,
) -> FireResult<(u64, bool)> {
    ensure_discrete_gpu_ready(device)?;
    Ok((0, true))
}

pub(crate) fn run_cuda_or_rocm_fused_pointwise(
    steps: &[FusedStep],
    inputs: &[TensorView<'_>],
    out_shape: &Shape,
    device: Device,
) -> FireResult<(StorageBuffer, u64, bool)> {
    let out = run_discrete_gpu_host_fallback(device, || {
        let host_bufs: Vec<StorageBuffer> = inputs
            .iter()
            .map(|&v| host_copy_buffer(v))
            .collect::<FireResult<Vec<_>>>()?;
        let host_views: Vec<TensorView<'_>> = inputs
            .iter()
            .zip(&host_bufs)
            .map(|(&v, b)| rebind_view(v, b))
            .collect();
        cpu::elementwise::run_fused_pointwise(cpu_pool(), steps, &host_views, out_shape)
    })?;
    Ok((out, 0, true))
}

// ============================================================================
// Extended Native Discrete GPU Dispatchers (Quant, Special, Cdist, Search, Bitwise)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_cuda_or_rocm_int4_linear(
    x: TensorView<'_>,
    w_packed: TensorView<'_>,
    scales: TensorView<'_>,
    zeros: Option<TensorView<'_>>,
    bias: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    group_size: usize,
    out_shape: &Shape,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let m = x.numel().checked_div(in_features).unwrap_or(0);
    if is_discrete_gpu_native_float(x.dtype) {
        let out_bytes = checked_byte_len(out_shape.numel(), x.dtype, "int4_linear")?;
        match dev {
            Device::Cuda(ord)
                if x.is_contiguous()
                    && w_packed.is_contiguous()
                    && scales.is_contiguous()
                    && zeros.is_none_or(|z| z.is_contiguous())
                    && bias.is_none_or(|b| b.is_contiguous()) =>
            {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let x_buf = as_cuda_buf(x.buf, "int4_linear")?;
                let w_buf = as_cuda_buf(w_packed.buf, "int4_linear")?;
                let s_buf = as_cuda_buf(scales.buf, "int4_linear")?;
                let z_buf = zeros
                    .map(|z| as_cuda_buf(z.buf, "int4_linear"))
                    .transpose()?;
                let b_buf = bias
                    .map(|b| as_cuda_buf(b.buf, "int4_linear"))
                    .transpose()?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_int4_linear(
                    x_buf,
                    w_buf,
                    s_buf,
                    z_buf,
                    b_buf,
                    &mut out,
                    x.offset,
                    w_packed.offset,
                    scales.offset,
                    zeros.map_or(0, |z| z.offset),
                    bias.map_or(0, |b| b.offset),
                    m,
                    out_features,
                    in_features,
                    group_size,
                    x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok((out_shape.clone(), StorageBuffer::Cuda(out)));
            }
            Device::Rocm(ord)
                if zeros.is_none()
                    && x.is_dense_zero_offset()
                    && w_packed.is_dense_zero_offset()
                    && scales.is_dense_zero_offset()
                    && bias.is_none_or(|b| b.is_dense_zero_offset()) =>
            {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "int4_linear")?;
                let w_buf = as_rocm_buf(w_packed.buf, "int4_linear")?;
                let s_buf = as_rocm_buf(scales.buf, "int4_linear")?;
                let b_buf = bias
                    .map(|b| as_rocm_buf(b.buf, "int4_linear"))
                    .transpose()?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_int4_linear(
                    x_buf,
                    w_buf,
                    s_buf,
                    None,
                    b_buf,
                    &mut out,
                    m,
                    in_features,
                    out_features,
                    group_size,
                    x.dtype,
                )?;
                record_rocm_op(ord);
                return Ok((out_shape.clone(), StorageBuffer::Rocm(out)));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback_shaped(dev, || {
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
        cpu::quant_adv::run_int4_linear(
            cpu_pool(),
            rebind_view(x, &hx),
            rebind_view(w_packed, &hw),
            rebind_view(scales, &hs),
            z_view,
            b_view,
            out_features,
            in_features,
            group_size,
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_cuda_or_rocm_nf4_linear(
    x: TensorView<'_>,
    w_packed: TensorView<'_>,
    absmax: TensorView<'_>,
    dq_scales: Option<TensorView<'_>>,
    bias: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    block_size: usize,
    dq_block_size: usize,
    out_shape: &Shape,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let m = x.numel().checked_div(in_features).unwrap_or(0);
    if is_discrete_gpu_native_float(x.dtype) {
        let out_bytes = checked_byte_len(out_shape.numel(), x.dtype, "nf4_linear")?;
        match dev {
            Device::Cuda(ord)
                if x.is_contiguous()
                    && w_packed.is_contiguous()
                    && absmax.is_contiguous()
                    && dq_scales.is_none_or(|d| d.is_contiguous())
                    && bias.is_none_or(|b| b.is_contiguous()) =>
            {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let x_buf = as_cuda_buf(x.buf, "nf4_linear")?;
                let w_buf = as_cuda_buf(w_packed.buf, "nf4_linear")?;
                let abs_buf = as_cuda_buf(absmax.buf, "nf4_linear")?;
                let dq_buf = dq_scales
                    .map(|d| as_cuda_buf(d.buf, "nf4_linear"))
                    .transpose()?;
                let b_buf = bias.map(|b| as_cuda_buf(b.buf, "nf4_linear")).transpose()?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_nf4_linear(
                    x_buf,
                    w_buf,
                    abs_buf,
                    dq_buf,
                    b_buf,
                    &mut out,
                    x.offset,
                    w_packed.offset,
                    absmax.offset,
                    dq_scales.map_or(0, |d| d.offset),
                    bias.map_or(0, |b| b.offset),
                    m,
                    out_features,
                    in_features,
                    block_size,
                    dq_block_size,
                    x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok((out_shape.clone(), StorageBuffer::Cuda(out)));
            }
            Device::Rocm(ord)
                if dq_scales.is_none()
                    && in_features.is_multiple_of(2)
                    && block_size > 0
                    && in_features.is_multiple_of(block_size)
                    && x.is_dense_zero_offset()
                    && w_packed.is_dense_zero_offset()
                    && absmax.is_dense_zero_offset()
                    && bias.is_none_or(|b| b.is_dense_zero_offset()) =>
            {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "nf4_linear")?;
                let w_buf = as_rocm_buf(w_packed.buf, "nf4_linear")?;
                let abs_buf = as_rocm_buf(absmax.buf, "nf4_linear")?;
                let b_buf = bias.map(|b| as_rocm_buf(b.buf, "nf4_linear")).transpose()?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_nf4_linear(
                    x_buf,
                    w_buf,
                    abs_buf,
                    b_buf,
                    &mut out,
                    m,
                    in_features,
                    out_features,
                    block_size,
                    x.dtype,
                )?;
                record_rocm_op(ord);
                return Ok((out_shape.clone(), StorageBuffer::Rocm(out)));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback_shaped(dev, || {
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
        cpu::quant_adv::run_nf4_linear(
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
        )
    })
}

pub(crate) fn run_cuda_or_rocm_fake_quantize_per_tensor(
    x: TensorView<'_>,
    scale: f64,
    zero_point: i32,
    quant_min: i32,
    quant_max: i32,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let scale_f32 = scale as f32;
    if is_discrete_gpu_native_float(x.dtype) && scale_f32.is_finite() && scale_f32 > 0.0 {
        let n = x.numel();
        let bytes = checked_byte_len(n, x.dtype, "fake_quantize_per_tensor")?;
        match dev {
            Device::Cuda(ord) if x.is_contiguous() => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let x_buf = as_cuda_buf(x.buf, "fake_quantize_per_tensor")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_fake_quantize_per_tensor(
                    x_buf, &mut out, None, x.offset, n, scale_f32, zero_point, quant_min,
                    quant_max, x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord) if x.is_dense_zero_offset() => {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "fake_quantize_per_tensor")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_fake_quantize_per_tensor(
                    x_buf, &mut out, n, scale_f32, zero_point, quant_min, quant_max, x.dtype,
                )?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::quant_adv::run_fake_quantize_per_tensor(
            cpu_pool(),
            rebind_view(x, &hx),
            scale,
            zero_point,
            quant_min,
            quant_max,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_cdist(
    x1: TensorView<'_>,
    x2: TensorView<'_>,
    p: f64,
    spec: &cpu::comp_tensor_ops::CdistSpec,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = x1.device();
    ensure_discrete_gpu_ready(dev)?;
    let p_f32 = p as f32;
    let p_f32_valid = !p_f32.is_nan()
        && p_f32 >= 0.0
        && (p.is_infinite() == p_f32.is_infinite())
        && (p == 0.0 || p_f32 > 0.0);
    let no_batch_broadcast = spec.b1_shape == spec.out_batch && spec.b2_shape == spec.out_batch;
    if is_discrete_gpu_native_float(x1.dtype) && p_f32_valid && no_batch_broadcast {
        let out_bytes = checked_byte_len(spec.out_shape.numel(), x1.dtype, "cdist")?;
        match dev {
            Device::Cuda(ord) if x1.is_contiguous() && x2.is_contiguous() => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let x1_buf = as_cuda_buf(x1.buf, "cdist")?;
                let x2_buf = as_cuda_buf(x2.buf, "cdist")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_cdist(
                    x1_buf,
                    x2_buf,
                    &mut out,
                    x1.offset,
                    x2.offset,
                    spec.batch_numel,
                    spec.p_rows,
                    spec.r_rows,
                    spec.m_cols,
                    p_f32,
                    x1.dtype,
                )?;
                record_cuda_op(ord);
                return Ok((spec.out_shape.clone(), StorageBuffer::Cuda(out)));
            }
            Device::Rocm(ord) if x1.is_dense_zero_offset() && x2.is_dense_zero_offset() => {
                let ctx = rocm_dispatch_context(ord)?;
                let x1_buf = as_rocm_buf(x1.buf, "cdist")?;
                let x2_buf = as_rocm_buf(x2.buf, "cdist")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_cdist(
                    x1_buf,
                    x2_buf,
                    &mut out,
                    spec.batch_numel,
                    spec.p_rows,
                    spec.r_rows,
                    spec.m_cols,
                    p_f32,
                    x1.dtype,
                )?;
                record_rocm_op(ord);
                return Ok((spec.out_shape.clone(), StorageBuffer::Rocm(out)));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback_shaped(dev, || {
        let h1 = host_copy_buffer(x1)?;
        let h2 = host_copy_buffer(x2)?;
        cpu::comp_tensor_ops::run_cdist(cpu_pool(), rebind_view(x1, &h1), rebind_view(x2, &h2), p)
    })
}

pub(crate) fn run_cuda_or_rocm_searchsorted(
    boundaries: TensorView<'_>,
    values: TensorView<'_>,
    right: bool,
    out_int32: bool,
    spec: &cpu::comp_tensor_ops::SearchsortedSpec,
) -> FireResult<StorageBuffer> {
    let dev = boundaries.device();
    ensure_discrete_gpu_ready(dev)?;
    if out_int32
        && boundaries.dtype == values.dtype
        && is_discrete_gpu_native_float(boundaries.dtype)
    {
        let out_bytes = checked_byte_len(values.numel(), DType::I32, "searchsorted")?;
        let sorted_rows = if spec.boundaries_is_1d {
            1
        } else {
            spec.num_rows
        };
        match dev {
            Device::Cuda(ord) if boundaries.is_contiguous() && values.is_contiguous() => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let s_buf = as_cuda_buf(boundaries.buf, "searchsorted")?;
                let v_buf = as_cuda_buf(values.buf, "searchsorted")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_searchsorted(
                    s_buf,
                    v_buf,
                    &mut out,
                    boundaries.offset,
                    values.offset,
                    spec.num_rows,
                    sorted_rows,
                    spec.seq_len,
                    spec.vals_per_row,
                    right,
                    boundaries.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord)
                if boundaries.is_dense_zero_offset() && values.is_dense_zero_offset() =>
            {
                let ctx = rocm_dispatch_context(ord)?;
                let s_buf = as_rocm_buf(boundaries.buf, "searchsorted")?;
                let v_buf = as_rocm_buf(values.buf, "searchsorted")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_searchsorted(
                    s_buf,
                    v_buf,
                    &mut out,
                    spec.num_rows,
                    spec.seq_len,
                    spec.vals_per_row,
                    spec.boundaries_is_1d,
                    right,
                    boundaries.dtype,
                )?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hb = host_copy_buffer(boundaries)?;
        let hv = host_copy_buffer(values)?;
        cpu::comp_tensor_ops::run_searchsorted(
            cpu_pool(),
            rebind_view(boundaries, &hb),
            rebind_view(values, &hv),
            right,
            out_int32,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_special_unary(
    op: SpecialUnaryOp,
    x: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    if is_discrete_gpu_native_float(x.dtype) {
        let n = x.numel();
        let bytes = checked_byte_len(n, x.dtype, "special_unary")?;
        match dev {
            Device::Cuda(ord) if x.is_contiguous() => {
                let cu_op = match op {
                    SpecialUnaryOp::Entr => Some(CudaSpecialUnaryOp::Entr),
                    SpecialUnaryOp::Expit => Some(CudaSpecialUnaryOp::Expit),
                    SpecialUnaryOp::Exp2 => Some(CudaSpecialUnaryOp::Exp2),
                    SpecialUnaryOp::Ndtr => Some(CudaSpecialUnaryOp::Ndtr),
                    SpecialUnaryOp::Sinc => Some(CudaSpecialUnaryOp::Sinc),
                    SpecialUnaryOp::I0 => Some(CudaSpecialUnaryOp::BesselI0),
                    SpecialUnaryOp::I1 => Some(CudaSpecialUnaryOp::BesselI1),
                    SpecialUnaryOp::BesselJ0 => Some(CudaSpecialUnaryOp::BesselJ0),
                    SpecialUnaryOp::BesselJ1 => Some(CudaSpecialUnaryOp::BesselJ1),
                    _ => None,
                };
                if let Some(cu_op) = cu_op {
                    let ctx = cuda::cuda_context_for_ordinal(ord)?;
                    let x_buf = as_cuda_buf(x.buf, "special_unary")?;
                    let mut out = ctx.alloc_zeroed(bytes)?;
                    ctx.launch_special_unary(x_buf, &mut out, x.offset, n, cu_op, 0.0, x.dtype)?;
                    record_cuda_op(ord);
                    return Ok(StorageBuffer::Cuda(out));
                }
            }
            Device::Rocm(ord) if x.is_dense_zero_offset() => {
                let rocm_op = match op {
                    SpecialUnaryOp::Entr => Some(RocmSpecialUnaryOp::Entr),
                    SpecialUnaryOp::Exp2 => Some(RocmSpecialUnaryOp::Exp2),
                    SpecialUnaryOp::Ndtr => Some(RocmSpecialUnaryOp::Ndtr),
                    SpecialUnaryOp::Sinc => Some(RocmSpecialUnaryOp::Sinc),
                    SpecialUnaryOp::I0 => Some(RocmSpecialUnaryOp::I0),
                    _ => None,
                };
                if let Some(rocm_op) = rocm_op {
                    let ctx = rocm_dispatch_context(ord)?;
                    let x_buf = as_rocm_buf(x.buf, "special_unary")?;
                    let mut out = ctx.alloc_zeroed(bytes)?;
                    ctx.launch_special_unary(x_buf, &mut out, n, rocm_op, x.dtype)?;
                    record_rocm_op(ord);
                    return Ok(StorageBuffer::Rocm(out));
                }
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::special_ops::run_special_unary(cpu_pool(), op, rebind_view(x, &hx))
    })
}

pub(crate) fn run_cuda_or_rocm_special_logit(
    x: TensorView<'_>,
    eps: Option<f64>,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    if is_discrete_gpu_native_float(x.dtype) {
        let n = x.numel();
        let bytes = checked_byte_len(n, x.dtype, "special_logit")?;
        match dev {
            Device::Cuda(ord) if x.is_contiguous() => {
                let param_opt = match eps {
                    None => Some(-1.0f32),
                    Some(e) => {
                        let e32 = e as f32;
                        (e32.is_finite() && (0.0..=0.5).contains(&e32) && (e == 0.0 || e32 > 0.0))
                            .then_some(e32)
                    }
                };
                if let Some(param) = param_opt {
                    let ctx = cuda::cuda_context_for_ordinal(ord)?;
                    let x_buf = as_cuda_buf(x.buf, "special_logit")?;
                    let mut out = ctx.alloc_zeroed(bytes)?;
                    ctx.launch_special_unary(
                        x_buf,
                        &mut out,
                        x.offset,
                        n,
                        CudaSpecialUnaryOp::Logit,
                        param,
                        x.dtype,
                    )?;
                    record_cuda_op(ord);
                    return Ok(StorageBuffer::Cuda(out));
                }
            }
            Device::Rocm(ord) if eps.is_none() && x.is_dense_zero_offset() => {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "special_logit")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_special_unary(x_buf, &mut out, n, RocmSpecialUnaryOp::Logit, x.dtype)?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::special_ops::run_special_logit(cpu_pool(), rebind_view(x, &hx), eps)
    })
}

/// Attempts a native discrete GPU `launch_special_binary` for dense same-shape `F32`/`F16`/`BF16`.
/// Returns `Ok(Some(buf))` on native execution, `Ok(None)` when caller should fall back to CPU.
pub(crate) fn try_cuda_or_rocm_special_binary(
    cu_op: Option<CudaSpecialBinaryOp>,
    rocm_op: Option<RocmSpecialBinaryOp>,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<Option<StorageBuffer>> {
    let dev = a.device();
    ensure_discrete_gpu_ready(dev)?;
    if a.shape != out_shape || b.shape != out_shape || !is_discrete_gpu_native_float(a.dtype) {
        return Ok(None);
    }
    let n = out_shape.numel();
    let bytes = checked_byte_len(n, a.dtype, "special_binary")?;
    match dev {
        Device::Cuda(ord) if a.is_contiguous() && b.is_contiguous() => {
            if let Some(op) = cu_op {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let a_buf = as_cuda_buf(a.buf, "special_binary")?;
                let b_buf = as_cuda_buf(b.buf, "special_binary")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_special_binary(
                    a_buf, b_buf, &mut out, a.offset, b.offset, n, op, a.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(Some(StorageBuffer::Cuda(out)));
            }
            Ok(None)
        }
        Device::Rocm(ord) if a.is_dense_zero_offset() && b.is_dense_zero_offset() => {
            if let Some(op) = rocm_op {
                let ctx = rocm_dispatch_context(ord)?;
                let a_buf = as_rocm_buf(a.buf, "special_binary")?;
                let b_buf = as_rocm_buf(b.buf, "special_binary")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_special_binary(a_buf, b_buf, &mut out, n, op, a.dtype)?;
                record_rocm_op(ord);
                return Ok(Some(StorageBuffer::Rocm(out)));
            }
            Ok(None)
        }
        Device::Cuda(_) | Device::Rocm(_) => Ok(None),
        other => Err(unsupported_device_err(other)),
    }
}

pub(crate) fn run_cuda_or_rocm_special_binary(
    op: SpecialBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    let (cu_op, rocm_op) = match op {
        SpecialBinaryOp::Xlogy => (
            Some(CudaSpecialBinaryOp::Xlogy),
            Some(RocmSpecialBinaryOp::Xlogy),
        ),
        SpecialBinaryOp::Xlog1py => (
            Some(CudaSpecialBinaryOp::Xlog1py),
            Some(RocmSpecialBinaryOp::Xlog1py),
        ),
        SpecialBinaryOp::Gammainc | SpecialBinaryOp::Gammaincc | SpecialBinaryOp::Zeta => {
            (None, None)
        }
    };
    if let Some(out) = try_cuda_or_rocm_special_binary(cu_op, rocm_op, a, b, out_shape)? {
        return Ok(out);
    }
    run_discrete_gpu_host_fallback(a.device(), || {
        let ha = host_copy_buffer(a)?;
        let hb = host_copy_buffer(b)?;
        cpu::special_ops::run_special_binary(
            cpu_pool(),
            op,
            rebind_view(a, &ha),
            rebind_view(b, &hb),
            out_shape,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_comp_float_binary(
    op: CompFloatBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<(Shape, StorageBuffer)> {
    let (cu_op, rocm_op) = match op {
        CompFloatBinaryOp::Hypot => (
            Some(CudaSpecialBinaryOp::Hypot),
            Some(RocmSpecialBinaryOp::Hypot),
        ),
        CompFloatBinaryOp::Copysign => (
            Some(CudaSpecialBinaryOp::Copysign),
            Some(RocmSpecialBinaryOp::Copysign),
        ),
        CompFloatBinaryOp::Nextafter | CompFloatBinaryOp::Heaviside => (None, None),
    };
    if let Some(out) = try_cuda_or_rocm_special_binary(cu_op, rocm_op, a, b, out_shape)? {
        return Ok((out_shape.clone(), out));
    }
    run_discrete_gpu_host_fallback_shaped(a.device(), || {
        let ha = host_copy_buffer(a)?;
        let hb = host_copy_buffer(b)?;
        cpu::comp_tensor_ops::run_comp_float_binary(
            cpu_pool(),
            op,
            rebind_view(a, &ha),
            rebind_view(b, &hb),
        )
    })
}

pub(crate) fn run_cuda_or_rocm_comp_int_binary(
    op: CompIntBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = a.device();
    ensure_discrete_gpu_ready(dev)?;
    if a.shape == out_shape && b.shape == out_shape {
        let n = out_shape.numel();
        let bytes = checked_byte_len(n, a.dtype, "comp_int_binary")?;
        match dev {
            Device::Cuda(ord) if a.is_contiguous() && b.is_contiguous() && a.dtype == b.dtype => {
                let cu_op = match op {
                    CompIntBinaryOp::BitwiseAnd => Some(CudaBitwiseOp::And),
                    CompIntBinaryOp::BitwiseOr => Some(CudaBitwiseOp::Or),
                    CompIntBinaryOp::BitwiseXor => Some(CudaBitwiseOp::Xor),
                    CompIntBinaryOp::BitwiseLeftShift => Some(CudaBitwiseOp::LeftShift),
                    CompIntBinaryOp::BitwiseRightShift => Some(CudaBitwiseOp::RightShift),
                    CompIntBinaryOp::Gcd | CompIntBinaryOp::Lcm => None,
                };
                let dtype_ok = match op {
                    CompIntBinaryOp::BitwiseAnd
                    | CompIntBinaryOp::BitwiseOr
                    | CompIntBinaryOp::BitwiseXor => {
                        is_discrete_gpu_wave13_int(a.dtype) || a.dtype == DType::Bool
                    }
                    CompIntBinaryOp::BitwiseLeftShift | CompIntBinaryOp::BitwiseRightShift => {
                        is_discrete_gpu_wave13_int(a.dtype)
                    }
                    CompIntBinaryOp::Gcd | CompIntBinaryOp::Lcm => false,
                };
                if let (Some(cu_op), true) = (cu_op, dtype_ok) {
                    let ctx = cuda::cuda_context_for_ordinal(ord)?;
                    let a_buf = as_cuda_buf(a.buf, "comp_int_binary")?;
                    let b_buf = as_cuda_buf(b.buf, "comp_int_binary")?;
                    let mut out = ctx.alloc_zeroed(bytes)?;
                    ctx.launch_bitwise_int(
                        a_buf,
                        Some(b_buf),
                        &mut out,
                        a.offset,
                        b.offset,
                        n,
                        cu_op,
                        a.dtype,
                    )?;
                    record_cuda_op(ord);
                    return Ok((out_shape.clone(), StorageBuffer::Cuda(out)));
                }
            }
            Device::Rocm(ord) if a.dtype == b.dtype => {
                let rocm_op = match op {
                    CompIntBinaryOp::BitwiseAnd => Some(RocmBitwiseOp::And),
                    CompIntBinaryOp::BitwiseOr => Some(RocmBitwiseOp::Or),
                    CompIntBinaryOp::BitwiseXor => Some(RocmBitwiseOp::Xor),
                    CompIntBinaryOp::BitwiseLeftShift => Some(RocmBitwiseOp::LeftShift),
                    CompIntBinaryOp::BitwiseRightShift => Some(RocmBitwiseOp::RightShift),
                    CompIntBinaryOp::Gcd | CompIntBinaryOp::Lcm => None,
                };
                let dtype_ok = match op {
                    CompIntBinaryOp::BitwiseAnd
                    | CompIntBinaryOp::BitwiseOr
                    | CompIntBinaryOp::BitwiseXor => {
                        is_discrete_gpu_wave13_int(a.dtype) || a.dtype == DType::Bool
                    }
                    CompIntBinaryOp::BitwiseLeftShift | CompIntBinaryOp::BitwiseRightShift => {
                        is_discrete_gpu_wave13_int(a.dtype)
                    }
                    CompIntBinaryOp::Gcd | CompIntBinaryOp::Lcm => false,
                };
                if let (Some(rocm_op), true) = (rocm_op, dtype_ok) {
                    let ctx = rocm_dispatch_context(ord)?;
                    let a_owned = (!a.is_dense_zero_offset())
                        .then(|| ctx.run_contiguous_copy(a))
                        .transpose()?;
                    let b_owned = (!b.is_dense_zero_offset())
                        .then(|| ctx.run_contiguous_copy(b))
                        .transpose()?;
                    let a_buf = match a_owned.as_ref() {
                        Some(buf) => buf,
                        None => as_rocm_buf(a.buf, "comp_int_binary")?,
                    };
                    let b_buf = match b_owned.as_ref() {
                        Some(buf) => buf,
                        None => as_rocm_buf(b.buf, "comp_int_binary")?,
                    };
                    let mut out = ctx.alloc_zeroed(bytes)?;
                    ctx.launch_bitwise_int(a_buf, Some(b_buf), &mut out, n, rocm_op, a.dtype)?;
                    record_rocm_op(ord);
                    return Ok((out_shape.clone(), StorageBuffer::Rocm(out)));
                }
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback_shaped(dev, || {
        let ha = host_copy_buffer(a)?;
        let hb = host_copy_buffer(b)?;
        cpu::comp_tensor_ops::run_comp_int_binary(
            cpu_pool(),
            op,
            rebind_view(a, &ha),
            rebind_view(b, &hb),
        )
    })
}

pub(crate) fn run_cuda_or_rocm_bitwise_not(a: TensorView<'_>) -> FireResult<StorageBuffer> {
    let dev = a.device();
    ensure_discrete_gpu_ready(dev)?;
    let n = a.numel();
    let bytes = checked_byte_len(n, a.dtype, "bitwise_not")?;
    match dev {
        Device::Cuda(ord)
            if a.is_contiguous()
                && (is_discrete_gpu_wave13_int(a.dtype) || a.dtype == DType::Bool) =>
        {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let a_buf = as_cuda_buf(a.buf, "bitwise_not")?;
            let mut out = ctx.alloc_zeroed(bytes)?;
            ctx.launch_bitwise_int(
                a_buf,
                None,
                &mut out,
                a.offset,
                0,
                n,
                CudaBitwiseOp::Not,
                a.dtype,
            )?;
            record_cuda_op(ord);
            return Ok(StorageBuffer::Cuda(out));
        }
        Device::Rocm(ord) if is_discrete_gpu_wave13_int(a.dtype) || a.dtype == DType::Bool => {
            let ctx = rocm_dispatch_context(ord)?;
            let a_owned = (!a.is_dense_zero_offset())
                .then(|| ctx.run_contiguous_copy(a))
                .transpose()?;
            let a_buf = match a_owned.as_ref() {
                Some(buf) => buf,
                None => as_rocm_buf(a.buf, "bitwise_not")?,
            };
            let mut out = ctx.alloc_zeroed(bytes)?;
            ctx.launch_bitwise_int(a_buf, None, &mut out, n, RocmBitwiseOp::Not, a.dtype)?;
            record_rocm_op(ord);
            return Ok(StorageBuffer::Rocm(out));
        }
        Device::Cuda(_) | Device::Rocm(_) => {}
        other => return Err(unsupported_device_err(other)),
    }
    run_discrete_gpu_host_fallback(dev, || {
        let ha = host_copy_buffer(a)?;
        cpu::comp_tensor_ops::run_bitwise_not(cpu_pool(), rebind_view(a, &ha))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ops_dispatch::{new_mock_cuda_context, MockCudaContextGuard};
    use crate::rocm::ops_dispatch::{new_mock_rocm_context, MockRocmContextGuard};
    use crate::{execution_stats, run_binary, run_matmul, run_reduce, run_softmax, run_unary};
    use fire_types::Strides;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn read_f32s(buf: &StorageBuffer) -> Vec<f32> {
        buf.copy_to_host_bytes()
            .expect("d2h")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    #[test]
    fn unavailable_discrete_gpu_returns_err_without_fallback() {
        assert!(matches!(
            ensure_discrete_gpu_ready(Device::Cuda(usize::MAX)),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            ensure_discrete_gpu_ready(Device::Rocm(usize::MAX)),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            run_cuda_or_rocm_precompile_fused(&[], 0, Device::Cuda(usize::MAX)),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            run_cuda_or_rocm_precompile_fused(&[], 0, Device::Rocm(usize::MAX)),
            Err(FireError::BackendUnavailable(_))
        ));
    }

    #[test]
    fn mock_cuda_and_rocm_core_ops_dispatch_natively_without_fallback() {
        let cuda_ord = 778usize;
        let rocm_ord = 779usize;
        let cuda_ctx = new_mock_cuda_context(cuda_ord).expect("mock cuda");
        let rocm_ctx = new_mock_rocm_context(rocm_ord).expect("mock rocm");
        let _cuda_guard = MockCudaContextGuard::install(cuda_ord, cuda_ctx);
        let _rocm_guard = MockRocmContextGuard::install(rocm_ord, rocm_ctx);

        let before = execution_stats();
        for dev in [Device::Cuda(cuda_ord), Device::Rocm(rocm_ord)] {
            let s22 = Shape::new(&[2, 2]);
            let st22 = Strides::contiguous(&s22);
            let a_buf = upload_to_discrete_gpu(dev, &f32_bytes(&[1.0, -2.0, 3.0, 4.0])).expect("a");
            let b_buf = upload_to_discrete_gpu(dev, &f32_bytes(&[5.0, 6.0, 7.0, 8.0])).expect("b");
            let a = TensorView {
                buf: &a_buf,
                shape: &s22,
                strides: &st22,
                offset: 0,
                dtype: DType::F32,
            };
            let b = TensorView {
                buf: &b_buf,
                shape: &s22,
                strides: &st22,
                offset: 0,
                dtype: DType::F32,
            };

            let u = run_unary(UnaryOp::Relu, a).expect("unary relu");
            assert_eq!(u.device(), dev);
            assert_eq!(read_f32s(&u), vec![1.0, 0.0, 3.0, 4.0]);

            let add = run_binary(BinaryOp::Add, a, b, &s22).expect("binary add");
            assert_eq!(add.device(), dev);
            assert_eq!(read_f32s(&add), vec![6.0, 4.0, 10.0, 12.0]);

            let (mm_shape, mm) = run_matmul(a, b).expect("matmul");
            assert_eq!(mm_shape, s22);
            assert_eq!(mm.device(), dev);
            assert_eq!(read_f32s(&mm), vec![-9.0, -10.0, 43.0, 50.0]);

            let (r_shape, red) = run_reduce(ReduceOp::Sum, b, 1, false).expect("reduce sum");
            assert_eq!(r_shape, Shape::new(&[2]));
            assert_eq!(read_f32s(&red), vec![11.0, 15.0]);

            let sm = run_softmax(b, 1, false).expect("softmax");
            let sm_vals = read_f32s(&sm);
            assert!((sm_vals[0] + sm_vals[1] - 1.0).abs() < 1e-5);
            assert!((sm_vals[2] + sm_vals[3] - 1.0).abs() < 1e-5);
        }

        let after = execution_stats();
        assert!(after.cuda_ops >= before.cuda_ops + 5);
        assert!(after.rocm_ops >= before.rocm_ops + 5);
        assert_eq!(
            after.cpu_fallback_ops, before.cpu_fallback_ops,
            "Discrete-GPU core op routing must incur zero CPU fallbacks"
        );
    }

    #[test]
    fn mock_cuda_and_rocm_wave13_i16_and_strided_materialize_zero_fallback() {
        let cuda_ord = 780usize;
        let rocm_ord = 781usize;
        let _cuda_guard = MockCudaContextGuard::install(
            cuda_ord,
            new_mock_cuda_context(cuda_ord).expect("mock cuda"),
        );
        let _rocm_guard = MockRocmContextGuard::install(
            rocm_ord,
            new_mock_rocm_context(rocm_ord).expect("mock rocm"),
        );

        let i16_bytes =
            |vals: &[i16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let read_i16s = |buf: &StorageBuffer| -> Vec<i16> {
            let bytes = buf.copy_to_host_bytes().expect("d2h");
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(i16::from_le_bytes)
                .collect()
        };

        let before = execution_stats();
        for dev in [Device::Cuda(cuda_ord), Device::Rocm(rocm_ord)] {
            let s22 = Shape::new(&[2, 2]);
            let st22 = Strides::contiguous(&s22);
            let a_buf = upload_to_discrete_gpu(dev, &i16_bytes(&[-3, 4, -5, 6])).expect("a");
            let b_buf = upload_to_discrete_gpu(dev, &i16_bytes(&[10, 2, 3, -1])).expect("b");
            let a = TensorView {
                buf: &a_buf,
                shape: &s22,
                strides: &st22,
                offset: 0,
                dtype: DType::I16,
            };
            let b = TensorView {
                buf: &b_buf,
                shape: &s22,
                strides: &st22,
                offset: 0,
                dtype: DType::I16,
            };

            let neg = run_unary(UnaryOp::Neg, a).expect("i16 neg");
            assert_eq!(read_i16s(&neg), vec![3, -4, 5, -6]);

            let add = run_binary(BinaryOp::Add, a, b, &s22).expect("i16 add");
            assert_eq!(read_i16s(&add), vec![7, 6, -2, 5]);

            let (rsh, sum) = run_reduce(ReduceOp::Sum, b, 1, false).expect("i16 sum");
            assert_eq!(rsh, Shape::new(&[2]));
            assert_eq!(read_i16s(&sum), vec![12, 2]);

            let (_, band) =
                run_cuda_or_rocm_comp_int_binary(CompIntBinaryOp::BitwiseAnd, a, b, &s22)
                    .expect("i16 bitwise_and");
            assert_eq!(read_i16s(&band), vec![-3 & 10, 4 & 2, -5 & 3, 6]);

            let bnot = run_cuda_or_rocm_bitwise_not(b).expect("i16 bitwise_not");
            assert_eq!(read_i16s(&bnot), vec![!10i16, !2i16, !3i16, !-1i16]);

            // Transposed strided materialize_contiguous (2x2 with strides [1, 2])
            let st_t = Strides::new(&[1, 2]);
            let transposed = TensorView {
                buf: &b_buf,
                shape: &s22,
                strides: &st_t,
                offset: 0,
                dtype: DType::I16,
            };
            let mat = run_cuda_or_rocm_materialize(transposed).expect("strided materialize");
            assert_eq!(read_i16s(&mat), vec![10, 3, 2, -1]);
        }

        let after = execution_stats();
        assert_eq!(
            after.cpu_fallback_ops, before.cpu_fallback_ops,
            "Wave 13 I16 & strided materialize routing must incur zero CPU fallbacks"
        );
    }
}
