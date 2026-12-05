//! Core strided `Tensor` handle with zero-copy storage sharing and dynamic autograd metadata.

mod convert;
pub(crate) mod factories;
mod inplace;
mod shape_ops;
mod views;

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use fire_backend::{StorageBuffer, TensorView};
use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::autograd::GradNode;
use crate::storage::Storage;

static NEXT_TENSOR_ID: AtomicU64 = AtomicU64::new(1);

struct TensorInner {
    id: u64,
    storage: Storage,
    shape: Shape,
    strides: Strides,
    storage_offset: usize,
    is_view: bool,
    dtype: DType,
    requires_grad: bool,
    grad: Mutex<Option<Tensor>>,
    grad_fn: Option<Arc<dyn GradNode>>,
}

/// Cheaply cloneable (`Arc`-backed) n-dimensional tensor supporting zero-copy strided views
/// and dynamic reverse-mode automatic differentiation.
#[derive(Clone)]
pub struct Tensor {
    inner: Arc<TensorInner>,
}

impl Tensor {
    /// Wraps a backend `StorageBuffer` as a contiguous, non-view tensor.
    pub fn from_storage_buffer(buf: StorageBuffer, shape: Shape, dtype: DType) -> Self {
        Self::from_buffer_with_grad(buf, shape, dtype, None)
    }

    /// Unique identifier for this tensor node in the autograd graph.
    #[inline]
    pub fn id(&self) -> u64 {
        self.inner.id
    }

    /// Logical shape of this tensor.
    #[inline]
    pub fn shape(&self) -> &Shape {
        &self.inner.shape
    }

    /// Logical dimension sizes as a slice.
    #[inline]
    pub fn dims(&self) -> &[usize] {
        self.inner.shape.dims()
    }

    /// Number of dimensions (rank) of this tensor.
    #[inline]
    pub fn rank(&self) -> usize {
        self.inner.shape.rank()
    }

    /// Total number of logical elements (`1` for a 0-D scalar).
    #[inline]
    pub fn numel(&self) -> usize {
        self.inner.shape.numel()
    }

    /// Element strides along each dimension.
    #[inline]
    pub fn strides(&self) -> &Strides {
        &self.inner.strides
    }

    /// Element offset from the beginning of the backing storage.
    #[inline]
    pub fn storage_offset(&self) -> usize {
        self.inner.storage_offset
    }

    /// Unique identifier of the underlying shared `Storage`.
    #[inline]
    pub fn storage_id(&self) -> u64 {
        self.inner.storage.storage_id()
    }

    /// Total element capacity of the underlying shared `Storage` for this tensor's dtype.
    #[inline]
    pub fn storage_numel(&self) -> usize {
        self.inner.storage.numel_for_dtype(self.inner.dtype)
    }

    /// Current mutation version of the underlying shared `Storage`.
    #[inline]
    pub fn storage_version(&self) -> usize {
        self.inner.storage.version()
    }

    /// Returns `true` if this tensor was constructed as a zero-copy view of another tensor.
    #[inline]
    pub fn is_view(&self) -> bool {
        self.inner.is_view
    }

    /// Returns `true` if the tensor has standard dense row-major C-contiguous strides.
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        self.inner.strides.is_contiguous(&self.inner.shape)
    }

    /// Scalar element data type.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.inner.dtype
    }

    /// Device on which the backing storage resides.
    #[inline]
    pub fn device(&self) -> Device {
        self.inner.storage.device()
    }

    /// Returns `true` if gradients are tracked for this tensor.
    #[inline]
    pub fn requires_grad(&self) -> bool {
        self.inner.requires_grad
    }

    /// Creates a new leaf tensor sharing the same `Storage` with `requires_grad` set to `req`.
    pub fn with_requires_grad(&self, req: bool) -> Self {
        Self {
            inner: Arc::new(TensorInner {
                id: next_tensor_id(),
                storage: self.inner.storage.clone(),
                shape: self.inner.shape.clone(),
                strides: self.inner.strides.clone(),
                storage_offset: self.inner.storage_offset,
                is_view: self.inner.is_view,
                dtype: self.inner.dtype,
                requires_grad: req,
                grad: Mutex::new(None),
                grad_fn: None,
            }),
        }
    }

    /// Creates a new leaf tensor sharing the same `Storage` with `requires_grad` set to `req`,
    /// rejecting `req == true` for non-floating-point tensors.
    pub fn with_requires_grad_checked(&self, req: bool) -> FireResult<Self> {
        if req && !self.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(
                "Only floating-point tensors can require gradients".into(),
            ));
        }
        Ok(self.with_requires_grad(req))
    }

    /// Returns a zero-copy tensor sharing the same `Storage` detached from the autograd graph.
    pub fn detach(&self) -> Self {
        self.with_requires_grad(false)
    }

    /// Returns a cloned handle to the accumulated gradient, if present.
    pub fn grad(&self) -> Option<Tensor> {
        let guard = self.inner.grad.lock().unwrap_or_else(|e| e.into_inner());
        guard.clone()
    }

    /// Replaces the accumulated gradient slot for this tensor.
    pub fn set_grad(&self, g: Option<Tensor>) {
        let mut guard = self.inner.grad.lock().unwrap_or_else(|e| e.into_inner());
        *guard = g;
    }

    /// Clears the accumulated gradient (sets `.grad` to `None`).
    pub fn zero_grad(&self) {
        self.set_grad(None);
    }

    /// Exposes a read-only `TensorView` for backend or compiler kernel execution.
    pub fn with_view<F, R>(&self, f: F) -> FireResult<R>
    where
        F: FnOnce(TensorView<'_>) -> FireResult<R>,
    {
        self.inner.storage.with_buffer(|buf| f(self.make_view(buf)))
    }

    /// Borrows two tensors as `TensorView`s while acquiring only one read lock if they alias.
    pub(crate) fn with_two_views<F, R>(a: &Tensor, b: &Tensor, f: F) -> FireResult<R>
    where
        F: for<'a> FnOnce(TensorView<'a>, TensorView<'a>) -> FireResult<R>,
    {
        if a.storage_id() == b.storage_id() {
            a.inner
                .storage
                .with_buffer(|buf| f(a.make_view(buf), b.make_view(buf)))
        } else {
            a.with_view(|va| b.with_view(|vb| f(va, vb)))
        }
    }

    /// Borrows three tensors as `TensorView`s without acquiring duplicate locks on aliased storage.
    pub(crate) fn with_three_views<F, R>(a: &Tensor, b: &Tensor, c: &Tensor, f: F) -> FireResult<R>
    where
        F: for<'a> FnOnce(TensorView<'a>, TensorView<'a>, TensorView<'a>) -> FireResult<R>,
    {
        let (sa, sb, sc) = (a.storage_id(), b.storage_id(), c.storage_id());
        if sa == sb && sb == sc {
            a.inner
                .storage
                .with_buffer(|buf| f(a.make_view(buf), b.make_view(buf), c.make_view(buf)))
        } else if sa == sb {
            a.inner
                .storage
                .with_buffer(|ba| c.with_view(|vc| f(a.make_view(ba), b.make_view(ba), vc)))
        } else if sa == sc {
            a.inner
                .storage
                .with_buffer(|ba| b.with_view(|vb| f(a.make_view(ba), vb, c.make_view(ba))))
        } else if sb == sc {
            a.with_view(|va| {
                b.inner
                    .storage
                    .with_buffer(|bb| f(va, b.make_view(bb), c.make_view(bb)))
            })
        } else {
            a.with_view(|va| b.with_view(|vb| c.with_view(|vc| f(va, vb, vc))))
        }
    }

    pub(crate) fn make_view<'a>(&'a self, buf: &'a StorageBuffer) -> TensorView<'a> {
        TensorView {
            buf,
            shape: &self.inner.shape,
            strides: &self.inner.strides,
            offset: self.inner.storage_offset,
            dtype: self.inner.dtype,
        }
    }

    pub(crate) fn storage(&self) -> &Storage {
        &self.inner.storage
    }

    pub(crate) fn grad_fn(&self) -> Option<Arc<dyn GradNode>> {
        self.inner.grad_fn.clone()
    }

    pub(crate) fn is_leaf(&self) -> bool {
        self.inner.grad_fn.is_none()
    }

    pub(crate) fn is_dense_packed(&self) -> bool {
        self.is_contiguous() && self.storage_offset() == 0 && self.storage_numel() == self.numel()
    }

    pub(crate) fn from_buffer_with_grad(
        buf: StorageBuffer,
        shape: Shape,
        dtype: DType,
        grad_fn: Option<Arc<dyn GradNode>>,
    ) -> Self {
        let strides = Strides::contiguous(&shape);
        let requires_grad = grad_fn.is_some();
        Self {
            inner: Arc::new(TensorInner {
                id: next_tensor_id(),
                storage: Storage::from_buffer(buf),
                shape,
                strides,
                storage_offset: 0,
                is_view: false,
                dtype,
                requires_grad,
                grad: Mutex::new(None),
                grad_fn,
            }),
        }
    }

    pub(crate) fn from_buffer_leaf(
        buf: StorageBuffer,
        shape: Shape,
        dtype: DType,
        requires_grad: bool,
    ) -> Self {
        let strides = Strides::contiguous(&shape);
        Self {
            inner: Arc::new(TensorInner {
                id: next_tensor_id(),
                storage: Storage::from_buffer(buf),
                shape,
                strides,
                storage_offset: 0,
                is_view: false,
                dtype,
                requires_grad,
                grad: Mutex::new(None),
                grad_fn: None,
            }),
        }
    }

    pub(crate) fn make_view_tensor(
        &self,
        shape: Shape,
        strides: Strides,
        storage_offset: usize,
        grad_fn: Option<Arc<dyn GradNode>>,
    ) -> Self {
        let requires_grad = grad_fn.is_some();
        Self {
            inner: Arc::new(TensorInner {
                id: next_tensor_id(),
                storage: self.inner.storage.clone(),
                shape,
                strides,
                storage_offset,
                is_view: true,
                dtype: self.inner.dtype,
                requires_grad,
                grad: Mutex::new(None),
                grad_fn,
            }),
        }
    }

    pub(crate) fn attach_grad_fn(&self, grad_fn: Arc<dyn GradNode>) -> Self {
        Self {
            inner: Arc::new(TensorInner {
                id: next_tensor_id(),
                storage: self.inner.storage.clone(),
                shape: self.inner.shape.clone(),
                strides: self.inner.strides.clone(),
                storage_offset: self.inner.storage_offset,
                is_view: self.inner.is_view,
                dtype: self.inner.dtype,
                requires_grad: true,
                grad: Mutex::new(None),
                grad_fn: Some(grad_fn),
            }),
        }
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("id", &self.inner.id)
            .field("shape", &self.inner.shape)
            .field("strides", &self.inner.strides)
            .field("offset", &self.inner.storage_offset)
            .field("dtype", &self.inner.dtype)
            .field("device", &self.device())
            .field("is_view", &self.inner.is_view)
            .field("requires_grad", &self.inner.requires_grad)
            .finish()
    }
}

pub(crate) fn next_tensor_id() -> u64 {
    NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed)
}

pub(crate) fn checked_byte_len(numel: usize, dtype: DType) -> FireResult<usize> {
    numel.checked_mul(dtype.byte_size()).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "Byte size overflow for {numel} elements of {dtype}"
        ))
    })
}
