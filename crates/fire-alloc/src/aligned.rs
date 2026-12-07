//! Aligned heap buffers (64-byte SIMD/cache-line default and 4096-byte page-aligned pinned host
//! storage) backed by the global Rust allocator.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::fmt;
use std::ptr::NonNull;

use fire_types::{FireError, FireResult};

/// Default byte alignment for all Fire CPU buffers (matches AVX-512 / cache-line / OpenCL host alignment).
pub const ALIGNMENT: usize = 64;

/// Page alignment (4 KiB) used for pinned host CPU buffers.
pub const PINNED_ALIGNMENT: usize = 4096;

/// Zero-sized marker with 64-byte alignment fallback for zero-length dangling pointers.
#[repr(align(64))]
struct Align64;

/// Owned aligned byte buffer backed by the global Rust allocator.
///
/// Tracks its exact allocation `align` so [`Drop`] always deallocates with the identical [`Layout`].
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    capacity: usize,
    align: usize,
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
        Self::alloc_zeroed_aligned(len, ALIGNMENT)
    }

    /// Allocates a page-aligned (`PINNED_ALIGNMENT == 4096`), zero-initialized buffer of `len` bytes.
    pub fn alloc_page_aligned_zeroed(len: usize) -> FireResult<Self> {
        Self::alloc_zeroed_aligned(len, PINNED_ALIGNMENT)
    }

    /// Allocates an `align`-byte aligned, zero-initialized buffer of `len` bytes.
    ///
    /// Validates `(len, align)` via [`Layout::from_size_align`]. Zero-length allocations do not
    /// call the system allocator and return an `align`-aligned dangling pointer.
    pub fn alloc_zeroed_aligned(len: usize, align: usize) -> FireResult<Self> {
        let layout = Layout::from_size_align(len, align).map_err(|e| {
            FireError::InvalidArgument(format!(
                "Invalid allocation layout for {len} bytes (align {align}): {e}"
            ))
        })?;

        if len == 0 {
            let ptr = NonNull::new(std::ptr::without_provenance_mut(align))
                .unwrap_or_else(|| NonNull::<Align64>::dangling().cast::<u8>());
            return Ok(Self {
                ptr,
                len: 0,
                capacity: 0,
                align,
            });
        }

        // SAFETY: `layout` has non-zero size (`len > 0`) and validated power-of-two alignment `align`.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or_else(|| {
            FireError::BackendError(format!(
                "CPU allocation of {len} bytes (align {align}) failed (out of memory)"
            ))
        })?;

        Ok(Self {
            ptr,
            len,
            capacity: len,
            align,
        })
    }

    /// Returns the alignment in bytes used when allocating this buffer.
    #[inline]
    pub fn align(&self) -> usize {
        self.align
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
        // SAFETY: `self.ptr` is non-null, aligned to `self.align`, and points to `self.len`
        // initialized bytes uniquely owned by `self` for the lifetime of `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Returns a mutable byte slice covering `0..self.len()`.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: `self.ptr` is non-null, aligned to `self.align`, and points to `self.len`
        // initialized bytes exclusively borrowed via `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.capacity == 0 {
            return;
        }
        if let Ok(layout) = Layout::from_size_align(self.capacity, self.align) {
            // SAFETY: `self.ptr` was allocated via `std::alloc::alloc_zeroed` with this exact
            // `(self.capacity, self.align)` layout and has not been deallocated previously.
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
            .field("align", &self.align)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_aligned_and_custom_aligned_allocations() {
        let mut page_buf =
            AlignedBuf::alloc_page_aligned_zeroed(137).expect("alloc page-aligned 137B");
        assert_eq!(page_buf.len(), 137);
        assert_eq!(page_buf.capacity(), 137);
        assert_eq!(page_buf.align(), PINNED_ALIGNMENT);
        assert_eq!(page_buf.as_slice().as_ptr() as usize % PINNED_ALIGNMENT, 0);
        assert!(page_buf.as_slice().iter().all(|&b| b == 0));
        page_buf.as_mut_slice()[0] = 0x5A;
        page_buf.as_mut_slice()[136] = 0xA5;
        assert_eq!(page_buf.as_slice()[0], 0x5A);
        assert_eq!(page_buf.as_slice()[136], 0xA5);

        let empty_page = AlignedBuf::alloc_page_aligned_zeroed(0).expect("empty page-aligned");
        assert!(empty_page.is_empty());
        assert_eq!(empty_page.capacity(), 0);
        assert_eq!(empty_page.align(), PINNED_ALIGNMENT);
        assert!(empty_page.as_slice().is_empty());

        let invalid = AlignedBuf::alloc_zeroed_aligned(64, 3);
        assert!(matches!(invalid, Err(FireError::InvalidArgument(_))));
        let zero_align = AlignedBuf::alloc_zeroed_aligned(0, 0);
        assert!(matches!(zero_align, Err(FireError::InvalidArgument(_))));
    }
}
