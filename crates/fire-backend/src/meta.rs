//! Zero-byte `Device::Meta` backend for dry-run shape, stride, and memory-plan execution.

use fire_types::{DType, Shape};

use crate::StorageBuffer;

/// Allocates a logical zero-byte `Meta` buffer tracking only its byte size.
#[inline]
pub fn alloc_zeroed(byte_len: usize) -> StorageBuffer {
    StorageBuffer::Meta { byte_len }
}

/// Computes the logical byte size for `(shape, dtype)` and returns a zero-byte `Meta` buffer.
#[inline]
pub fn empty_output(shape: &Shape, dtype: DType) -> StorageBuffer {
    StorageBuffer::Meta {
        byte_len: shape.numel().saturating_mul(dtype.byte_size()),
    }
}
