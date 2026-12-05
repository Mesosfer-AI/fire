//! 64-byte aligned heap buffer for SIMD and OpenCL-compatible CPU storage.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::fmt;
use std::ptr::NonNull;

use fire_types::{FireError, FireResult};

/// Default byte alignment for all Fire CPU buffers (matches AVX-512 / cache-line / OpenCL host alignment).
pub const ALIGNMENT: usize = 64;

/// Zero-sized marker with 64-byte alignment so zero-length buffers hold a 64-byte aligned dangling pointer.
#[repr(align(64))]
struct Align64;

/// Owned 64-byte aligned byte buffer backed by the global Rust allocator.
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    capacity: usize,
}

// SAFETY: AlignedBuf uniquely owns its heap allocation (identical ownership semantics to Vec<u8>).
unsafe impl Send for AlignedBuf {}
// SAFETY: Shared references (&AlignedBuf) only expose immutable byte slices with no interior mutability.
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    /// Allocates a 64-byte aligned, zero-initialized buffer of `len` bytes.
    ///
    /// Zero-length allocations do not call the system allocator and return a 64-byte aligned dangling pointer.
    pub fn new_zeroed(len: usize) -> FireResult<Self> {
        if len == 0 {
            return Ok(Self {
                ptr: NonNull::<Align64>::dangling().cast::<u8>(),
                len: 0,
                capacity: 0,
            });
        }

        let layout = Layout::from_size_align(len, ALIGNMENT).map_err(|e| {
            FireError::InvalidArgument(format!("Invalid allocation layout for {len} bytes: {e}"))
        })?;

        // SAFETY: `layout` has non-zero size (`len > 0`) and valid power-of-two alignment (64).
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or_else(|| {
            FireError::BackendError(format!(
                "CPU allocation of {len} bytes (align {ALIGNMENT}) failed (out of memory)"
            ))
        })?;

        Ok(Self {
            ptr,
            len,
            capacity: len,
        })
    }

    /// Returns the initialized byte length of this buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if this buffer has zero length.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the allocated capacity in bytes.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns a shared byte slice covering `0..self.len()`.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `self.ptr` is non-null, 64-byte aligned, and points to `self.len` initialized bytes
        // uniquely owned by `self` for the lifetime of `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Returns a mutable byte slice covering `0..self.len()`.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: `self.ptr` is non-null, 64-byte aligned, and points to `self.len` initialized bytes
        // exclusively borrowed via `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.capacity == 0 {
            return;
        }
        if let Ok(layout) = Layout::from_size_align(self.capacity, ALIGNMENT) {
            // SAFETY: `self.ptr` was allocated via `std::alloc::alloc_zeroed` with this exact
            // `(self.capacity, ALIGNMENT)` layout and has not been deallocated previously.
            unsafe {
                dealloc(self.ptr.as_ptr(), layout);
            }
        }
    }
}

impl fmt::Debug for AlignedBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedBuf")
            .field("len", &self.len)
            .field("capacity", &self.capacity)
            .finish()
    }
}
