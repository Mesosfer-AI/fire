#![forbid(unsafe_code)]
//! Portable OpenCL 1.2/3.0 iGPU host wrappers (`cpu_fallback_ops == 0`
//! across `F32`, `F16`, `BF16`, `F8E4M3Fn`, `F8E5M2`, and `F64` on both Intel UHD NEO and
//! Linux `pocl`, plus all 17 dtypes for strided scatter/permute).
//!
//! Zero `unsafe` code and zero panics in production paths.

mod attention;
mod conv_pool_sparse;
#[cfg(test)]
mod tests;

use fire_types::{FireError, FireResult};

use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{require_igpu_buf, validate_view_bounds};
use crate::TensorView;

#[inline]
pub(super) fn validate_igpu_view<'a>(
    view: &TensorView<'a>,
    op: &str,
) -> FireResult<&'a IgpuBuffer> {
    if view.strides.as_slice().len() != view.shape.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: stride rank {} does not match shape rank {}",
            view.strides.as_slice().len(),
            view.shape.rank()
        )));
    }
    let buf = require_igpu_buf(view)?;
    validate_view_bounds(
        view.offset,
        view.shape,
        view.strides,
        view.dtype.byte_size(),
        buf.len(),
    )?;
    Ok(buf)
}

#[inline]
pub(super) fn pack_u32_meta(vals: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}
