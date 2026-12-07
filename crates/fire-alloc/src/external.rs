//! Zero-copy externally owned CPU buffer wrapper (DLPack / NumPy / driver-pinned host interop).

use fire_types::{FireError, FireResult};

/// Externally owned byte buffer with a custom destructor callback.
#[derive(Debug)]
pub struct ExternalCpuBuffer {
    ptr: *mut u8,
    len: usize,
    ctx: *mut core::ffi::c_void,
    deleter: Option<unsafe extern "C" fn(*mut core::ffi::c_void)>,
    pinned: bool,
}

// SAFETY: Ownership of the external memory region is transferred exclusively to this wrapper
// until `Drop` invokes `deleter(ctx)`.
unsafe impl Send for ExternalCpuBuffer {}
// SAFETY: Shared references (`&ExternalCpuBuffer`) only expose immutable byte slices with no
// interior mutability while ownership remains exclusively held by this wrapper.
unsafe impl Sync for ExternalCpuBuffer {}

impl ExternalCpuBuffer {
    /// Creates an externally owned CPU buffer from a raw pointer, byte length, and deleter.
    ///
    /// # Safety
    /// - When `len > 0`, `ptr` must be non-null and valid for reads/writes of `len` bytes
    ///   until `deleter(ctx)` is invoked.
    /// - No other mutable alias may access `ptr..ptr+len` concurrently while borrowed via
    ///   `as_slice` / `as_mut_slice`.
    pub unsafe fn from_raw(
        ptr: *mut u8,
        len: usize,
        ctx: *mut core::ffi::c_void,
        deleter: Option<unsafe extern "C" fn(*mut core::ffi::c_void)>,
    ) -> Self {
        debug_assert!(
            len == 0 || !ptr.is_null(),
            "ExternalCpuBuffer::from_raw called with null pointer and non-zero length {len}"
        );
        Self {
            ptr,
            len,
            ctx,
            deleter,
            pinned: false,
        }
    }

    /// Creates an externally owned pinned host CPU buffer (e.g. `cuMemAllocHost_v2` /
    /// `hipHostMalloc`) from a raw pointer, byte length, and destructor callback.
    ///
    /// Returns [`FireError::InvalidArgument`] when `len > 0` and `ptr` is null.
    ///
    /// # Safety
    /// - When `len > 0`, `ptr` must be non-null and valid for reads/writes of `len` bytes
    ///   until `deleter(ctx)` is invoked.
    /// - No other mutable alias may access `ptr..ptr+len` concurrently while borrowed via
    ///   `as_slice` / `as_mut_slice`.
    pub unsafe fn new_pinned(
        ptr: *mut u8,
        len: usize,
        ctx: *mut core::ffi::c_void,
        deleter: Option<unsafe extern "C" fn(*mut core::ffi::c_void)>,
    ) -> FireResult<Self> {
        if len > 0 && ptr.is_null() {
            return Err(FireError::InvalidArgument(format!(
                "ExternalCpuBuffer::new_pinned called with null pointer and non-zero length {len}"
            )));
        }
        Ok(Self {
            ptr,
            len,
            ctx,
            deleter,
            pinned: true,
        })
    }

    /// Returns `true` if this external buffer is marked as pinned (page-locked) host memory.
    #[inline]
    pub fn is_pinned(&self) -> bool {
        self.pinned
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: Constructor guarantees `ptr` is valid for `len` bytes for `&self` lifetime.
            unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: Constructor guarantees `ptr` is valid for `len` mutable bytes.
            unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }
}

impl Drop for ExternalCpuBuffer {
    fn drop(&mut self) {
        if let Some(deleter) = self.deleter.take() {
            // SAFETY: Called at most once during drop with the original opaque context pointer.
            unsafe { deleter(self.ctx) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ExternalCpuBuffer;
    use fire_types::FireError;
    use std::sync::atomic::{AtomicUsize, Ordering};

    unsafe extern "C" fn count_deleter(ctx: *mut core::ffi::c_void) {
        // SAFETY: Test passes a valid pointer to a live `AtomicUsize` that outlives the buffer.
        let counter = unsafe { &*(ctx as *const AtomicUsize) };
        counter.fetch_add(1, Ordering::SeqCst);
    }

    #[test]
    fn external_buffer_pointer_identity_mutation_and_single_drop() {
        let mut backing = vec![10u8, 20, 30, 40];
        let raw_ptr = backing.as_mut_ptr();
        let drops = AtomicUsize::new(0);
        let ctx = (&drops as *const AtomicUsize) as *mut core::ffi::c_void;

        {
            // SAFETY: `backing` and `drops` strictly outlive `ext` in this test block.
            let mut ext = unsafe {
                ExternalCpuBuffer::from_raw(raw_ptr, backing.len(), ctx, Some(count_deleter))
            };
            assert_eq!(ext.len(), 4);
            assert!(!ext.is_empty());
            assert_eq!(ext.as_ptr(), raw_ptr as *const u8);
            assert_eq!(ext.as_mut_ptr(), raw_ptr);
            assert_eq!(ext.as_slice(), &[10, 20, 30, 40]);

            ext.as_mut_slice()[2] = 99;
            assert_eq!(drops.load(Ordering::SeqCst), 0);
        }

        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(backing, vec![10, 20, 99, 40]);
    }

    #[test]
    fn empty_external_buffer_allows_null_ptr_and_invokes_deleter_once() {
        let drops = AtomicUsize::new(0);
        let ctx = (&drops as *const AtomicUsize) as *mut core::ffi::c_void;

        {
            // SAFETY: Zero-length buffer never dereferences `ptr`; `drops` outlives `ext`.
            let mut ext = unsafe {
                ExternalCpuBuffer::from_raw(core::ptr::null_mut(), 0, ctx, Some(count_deleter))
            };
            assert_eq!(ext.len(), 0);
            assert!(ext.is_empty());
            assert!(ext.as_ptr().is_null());
            assert!(ext.as_mut_ptr().is_null());
            assert!(ext.as_slice().is_empty());
            assert!(ext.as_mut_slice().is_empty());
        }

        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn external_buffer_with_no_deleter_drops_cleanly() {
        let mut backing = [1u8, 2, 3];
        // SAFETY: `backing` outlives `ext` and has no deleter.
        let ext = unsafe {
            ExternalCpuBuffer::from_raw(
                backing.as_mut_ptr(),
                backing.len(),
                core::ptr::null_mut(),
                None,
            )
        };
        assert_eq!(ext.as_slice(), &[1, 2, 3]);
        assert!(!ext.is_pinned());
        drop(ext);
        assert_eq!(backing, [1, 2, 3]);
    }

    #[test]
    fn external_pinned_buffer_flags_validation_and_deleter() {
        let mut backing = vec![11u8, 22, 33, 44];
        let raw_ptr = backing.as_mut_ptr();
        let drops = AtomicUsize::new(0);
        let ctx = (&drops as *const AtomicUsize) as *mut core::ffi::c_void;

        // Non-zero length with null pointer must fail cleanly without invoking deleter.
        // SAFETY: Testing null-pointer validation path; no memory is dereferenced.
        let err = unsafe {
            ExternalCpuBuffer::new_pinned(core::ptr::null_mut(), 16, ctx, Some(count_deleter))
        };
        assert!(matches!(err, Err(FireError::InvalidArgument(_))));
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        {
            // SAFETY: `backing` and `drops` strictly outlive `ext` in this scope.
            let mut ext = unsafe {
                ExternalCpuBuffer::new_pinned(raw_ptr, backing.len(), ctx, Some(count_deleter))
            }
            .expect("new_pinned valid");
            assert!(ext.is_pinned());
            assert_eq!(ext.len(), 4);
            assert_eq!(ext.as_ptr(), raw_ptr as *const u8);
            assert_eq!(ext.as_slice(), &[11, 22, 33, 44]);
            ext.as_mut_slice()[1] = 77;
            assert_eq!(drops.load(Ordering::SeqCst), 0);
        }
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(backing, vec![11, 77, 33, 44]);

        // Zero-length pinned buffer permits null pointer and still invokes deleter on drop.
        {
            // SAFETY: Zero-length buffer never dereferences `ptr`; `drops` outlives `ext`.
            let ext = unsafe {
                ExternalCpuBuffer::new_pinned(core::ptr::null_mut(), 0, ctx, Some(count_deleter))
            }
            .expect("empty new_pinned");
            assert!(ext.is_pinned());
            assert!(ext.is_empty());
        }
        assert_eq!(drops.load(Ordering::SeqCst), 2);
    }
}
