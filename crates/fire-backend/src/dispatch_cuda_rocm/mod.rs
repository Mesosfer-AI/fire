#![forbid(unsafe_code)]
//! End-to-end `Device::Cuda` and `Device::Rocm` backend dispatch helpers.
//!
//! Routes dense supported-dtype operations directly to native `CudaContext` / `RocmContext`
//! kernels (`cublas_sgemm_row_major` / `hipblas_sgemm_row_major` and compiled PTX / HSACO
//! kernels), and routes strided, broadcasted, `F64`/`FP8`, or uncovered operations cleanly
//! through explicit host fallbacks that always validate discrete GPU context availability
//! first and account for every host transfer via `record_fallback_op()`.

mod matmul_reduce;
mod ops_router;
#[cfg(test)]
mod tests;

pub use matmul_reduce::run_matmul_fp32_out;
pub(crate) use matmul_reduce::{
    run_cuda_addmm, run_cuda_cat, run_cuda_lp_norm, run_cuda_matmul_nd, run_cuda_outer,
    run_cuda_pad, run_cuda_reduce_dims,
};
pub(crate) use ops_router::*;

use fire_alloc::PooledCpuBuffer;
use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::rocm::ops_dispatch::rocm_dispatch_context;
use crate::rocm::pool::RocmBuffer;
use crate::{cuda, record_fallback_op, unsupported_device_err, StorageBuffer, TensorView};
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

enum CudaBufView<'a> {
    Borrowed(&'a CudaBuffer),
    Owned(CudaBuffer),
}

impl CudaBufView<'_> {
    #[inline]
    fn as_buf(&self) -> &CudaBuffer {
        match self {
            Self::Borrowed(b) => b,
            Self::Owned(b) => b,
        }
    }
}

fn materialize_cuda_if_needed<'a>(
    ctx: &CudaContext,
    view: TensorView<'a>,
    op: &str,
) -> FireResult<(CudaBufView<'a>, usize)> {
    let buf = as_cuda_buf(view.buf, op)?;
    if view.is_contiguous() {
        Ok((CudaBufView::Borrowed(buf), view.offset))
    } else {
        Ok((CudaBufView::Owned(ctx.run_contiguous_copy(view)?), 0))
    }
}

fn materialize_cuda_expanded<'a>(
    ctx: &CudaContext,
    view: TensorView<'a>,
    target_shape: &Shape,
    target_strides: &Strides,
    op: &str,
) -> FireResult<(CudaBufView<'a>, usize)> {
    let buf = as_cuda_buf(view.buf, op)?;
    if view.shape == target_shape && view.is_contiguous() {
        return Ok((CudaBufView::Borrowed(buf), view.offset));
    }
    let expanded = TensorView {
        buf: view.buf,
        shape: target_shape,
        strides: target_strides,
        offset: view.offset,
        dtype: view.dtype,
    };
    Ok((CudaBufView::Owned(ctx.run_contiguous_copy(expanded)?), 0))
}

/// Classifies a 2D matrix slice `(rows, cols)` with non-negative strides `(s_row, s_col)` for
/// zero-copy row-major cuBLAS GEMM, returning `Some((trans, ld))` or `None` if materialization is
/// required.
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
