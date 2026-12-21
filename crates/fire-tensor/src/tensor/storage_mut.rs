//! Memory-format conversions (`is_contiguous_format`, `to_memory_format`), strided/permuted
//! factories (`empty_strided`, `new_empty_strided`, `empty_permuted`), untyped storage inspection
//! (`UntypedStorageInfo`, `untyped_storage_info`), strided scatter (`as_strided_scatter`), and
//! dynamic in-place layout/storage mutators (`as_strided_`, `resize_`, `resize_as_`, `set_storage_`).

mod resize_set_storage;
mod strided_memory_format;

#[cfg(test)]
mod tests;

use fire_types::{Device, FireError, FireResult, Shape};

use crate::tensor::Tensor;

/// Snapshot of a tensor's underlying untyped storage metadata (matching
/// `torch.Tensor.untyped_storage()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UntypedStorageInfo {
    pub nbytes: usize,
    pub device: Device,
    pub data_ptr: usize,
    pub is_pinned: bool,
}

/// Computes the minimum number of storage elements required to index `(dims, strides)` starting at
/// `storage_offset` (`0` when `dims` has zero elements; `storage_offset + 1 + sum((d_i - 1) * s_i)`
/// otherwise), with checked arithmetic.
pub(super) fn required_storage_elems(
    dims: &[usize],
    strides: &[usize],
    storage_offset: usize,
    op: &str,
) -> FireResult<usize> {
    if dims.len() != strides.len() {
        return Err(FireError::InvalidArgument(format!(
            "{op}(): dims length ({}) must match strides length ({})",
            dims.len(),
            strides.len()
        )));
    }
    let shape = Shape::try_new(dims)?;
    let numel = shape.checked_numel()?;
    if numel == 0 {
        return Ok(0);
    }
    let mut max_idx = storage_offset;
    for (&d, &s) in dims.iter().zip(strides.iter()) {
        let span = d.saturating_sub(1).checked_mul(s).ok_or_else(|| {
            FireError::InvalidArgument(format!("{op}(): stride span overflow for dims {dims:?}"))
        })?;
        max_idx = max_idx.checked_add(span).ok_or_else(|| {
            FireError::InvalidArgument(format!("{op}(): storage index overflow for dims {dims:?}"))
        })?;
    }
    max_idx.checked_add(1).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{op}(): storage element count overflow for dims {dims:?}"
        ))
    })
}

impl Tensor {
    /// Clears a leaf tensor's stale `.grad` when an in-place metadata or storage mutation changes
    /// `self.shape()` so `.grad` no longer matches `self.shape()`.
    pub(super) fn clear_mismatched_leaf_grad(&self) {
        if self.is_leaf() && self.grad().is_some_and(|g| g.shape() != self.shape()) {
            self.zero_grad();
        }
    }
}
