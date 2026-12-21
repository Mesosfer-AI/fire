//! Reductions (`logsumexp`, `amax`/`amin`, `nan_reduce`, `prod`), fused `addcmul`/`addcdiv`,
//! elementwise predicates, `scatter_reduce`, `segment_reduce`, and order-statistics CUDA dispatch.

mod reduce_arith_pred;
mod scatter_segment_stats;

use fire_types::{DType, FireError, FireResult, Shape};

use super::{checked_range_bytes, ensure_buf_capacity, CudaBufRef};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{StorageBuffer, TensorView};

#[inline]
pub(super) fn index_is_i64(dtype: DType, op: &str, label: &str) -> FireResult<i32> {
    match dtype {
        DType::I32 => Ok(0),
        DType::I64 => Ok(1),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: '{label}' must have dtype I32 or I64, got {other}"
        ))),
    }
}

#[inline]
pub(super) fn axis_layout(
    shape: &Shape,
    dim: usize,
    op: &str,
) -> FireResult<(usize, usize, usize)> {
    let dims = shape.dims();
    if dims.is_empty() {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dimension {dim} out of range for 0-D scalar"
            )));
        }
        return Ok((1, 1, 1));
    }
    if dim >= dims.len() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {shape}"
        )));
    }
    let outer = dims[..dim]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: outer dimension overflow")))?;
    let axis_len = dims[dim];
    let inner = dims[dim + 1..]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: inner dimension overflow")))?;
    Ok((outer, axis_len, inner))
}

pub(super) fn read_host_i64_indices(
    buf: &CudaBuffer,
    offset: usize,
    count: usize,
    dtype: DType,
    op: &str,
    label: &str,
) -> FireResult<Vec<i64>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let bytes = buf.read_to_host_bytes()?;
    let elem_bytes = dtype.byte_size();
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let elem_idx = offset.checked_add(i).ok_or_else(|| {
            FireError::OutOfBounds(format!("{op}: {label} index overflow at {i}"))
        })?;
        let start = elem_idx.checked_mul(elem_bytes).ok_or_else(|| {
            FireError::OutOfBounds(format!("{op}: {label} byte offset overflow at {i}"))
        })?;
        let end = start.checked_add(elem_bytes).ok_or_else(|| {
            FireError::OutOfBounds(format!("{op}: {label} byte end overflow at {i}"))
        })?;
        let sl = bytes.get(start..end).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "{op}: {label} element {i} ({start}..{end}) out of bounds for {} bytes",
                bytes.len()
            ))
        })?;
        let raw = match dtype {
            DType::I32 => i64::from(i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
            DType::I64 => {
                i64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]])
            }
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "{op}: {label} must have dtype I32 or I64, got {other}"
                )));
            }
        };
        out.push(raw);
    }
    Ok(out)
}

impl CudaContext {
    #[inline]
    pub(super) fn require_cuda_buf<'a>(
        &self,
        view: &TensorView<'a>,
        op: &str,
        label: &str,
    ) -> FireResult<&'a CudaBuffer> {
        let StorageBuffer::Cuda(buf) = view.buf else {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: expected Device::Cuda storage for '{label}', got {}",
                view.buf.device()
            )));
        };
        if !buf.belongs_to_pool(&self.pool) {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: buffer '{label}' (cuda:{}) does not belong to cuda:{}'s pool/context",
                buf.ordinal(),
                self.ordinal
            )));
        }
        Ok(buf)
    }

    pub(super) fn ensure_contiguous_cuda<'a>(
        &self,
        view: TensorView<'a>,
        op: &str,
        label: &str,
    ) -> FireResult<(CudaBufRef<'a>, usize)> {
        let buf = self.require_cuda_buf(&view, op, label)?;
        let numel = view.shape.checked_numel()?;
        let elem_bytes = view.dtype.byte_size();
        if view.is_contiguous() {
            if numel > 0 {
                let req = checked_range_bytes(view.offset, numel, elem_bytes, op, label)?;
                ensure_buf_capacity(buf, req, op, label)?;
            }
            return Ok((CudaBufRef::Borrowed(buf), view.offset));
        }
        if numel == 0 {
            return Ok((CudaBufRef::Owned(self.pool.alloc_zeroed(0)?), 0));
        }
        let owned = self.run_contiguous_copy(view)?;
        Ok((CudaBufRef::Owned(owned), 0))
    }

    pub(super) fn check_oob_flag(
        &self,
        oob_flag: &CudaBuffer,
        op: &str,
        dim_size: usize,
    ) -> FireResult<()> {
        let raw = oob_flag.read_to_host_bytes()?;
        if raw.len() >= 4 && u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) != 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op}: index out of bounds for dimension size {dim_size}"
            )));
        }
        Ok(())
    }
}
