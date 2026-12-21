//! High-priority backend dispatchers (`storage_buffer_from_external_cpu`, raw CPU pointers,
//! extended math, scans/transforms, `one_hot`, scatter/index ops, FP8 `scaled_mm`, extended unary
//! backward, and ROCm discovery re-exports).

mod math_scan_transform;
mod scatter_fp8_ops;
#[cfg(test)]
mod tests;

pub use crate::rocm::{
    rocm_device_count, rocm_device_name, rocm_driver_version, rocm_is_available,
};
pub use math_scan_transform::*;
pub use scatter_fp8_ops::*;

use fire_alloc::{ExternalCpuBuffer, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::StorageBuffer;

#[inline]
pub(super) fn is_igpu_native_float_or_fp8(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2
    )
}

#[inline]
pub(super) fn is_igpu_native_non_f64(dtype: DType) -> bool {
    dtype != DType::F64
}

#[inline]
pub(super) fn validate_index_dtype(dtype: DType, op: &str) -> FireResult<()> {
    if matches!(dtype, DType::I32 | DType::I64) {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}: expected I32 or I64 index tensor, got {dtype}"
        )))
    }
}

#[inline]
pub(super) fn validate_dim(shape: &Shape, dim: usize, op: &str) -> FireResult<()> {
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
