//! Core strided `Tensor` handle with zero-copy storage sharing and dynamic autograd metadata.

mod convert;
pub(crate) mod factories;
mod inplace;
mod inplace_longtail;
mod inplace_surface;
mod shape_ops;
mod storage_mut;
mod views;

pub use storage_mut::UntypedStorageInfo;

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use fire_backend::{StorageBuffer, TensorView};
use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::autograd::GradNode;
use crate::hooks::{HookHandle, PostAccumulateGradHookFn};
use crate::storage::{Storage, WeakStorage};

static NEXT_TENSOR_ID: AtomicU64 = AtomicU64::new(1);

struct LeafGradOwner {
    inner: Weak<TensorInner>,
}

impl Drop for LeafGradOwner {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.upgrade() {
            let taken = {
                let mut guard = inner.grad.lock().unwrap_or_else(|e| e.into_inner());
                inner.grad_owner_alive.store(false, Ordering::Release);
                guard.take()
            };
            drop(taken);
        }
    }
}

pub(crate) struct TensorStorageOwner {
    storage: Storage,
}

#[inline]
pub(crate) fn make_storage_owner(storage: Storage) -> Arc<TensorStorageOwner> {
    Arc::new(TensorStorageOwner { storage })
}

pub(crate) struct TensorInner {
    id: u64,
    storage: WeakStorage,
    shape: Shape,
    strides: Strides,
    storage_offset: usize,
    is_view: bool,
    pub(crate) view_base_is_leaf_req_grad: bool,
    is_inference: bool,
    dtype: DType,
    requires_grad: bool,
    retains_grad: AtomicBool,
    has_hooks: AtomicBool,
    grad_owner_alive: AtomicBool,
    grad: Mutex<Option<Tensor>>,
    grad_fn: Option<Arc<dyn GradNode>>,
}

#[inline]
fn make_grad_owner(inner: &Arc<TensorInner>, requires_grad: bool) -> Option<Arc<LeafGradOwner>> {
    requires_grad.then(|| {
        Arc::new(LeafGradOwner {
            inner: Arc::downgrade(inner),
        })
    })
}

impl Drop for TensorInner {
    fn drop(&mut self) {
        if self.has_hooks.load(Ordering::Acquire) {
            crate::hooks::unregister_tensor_hooks(self.id);
        }
    }
}

/// Cheaply cloneable (`Arc`-backed) n-dimensional tensor supporting zero-copy strided views
/// and dynamic reverse-mode automatic differentiation.
#[derive(Clone)]
pub struct Tensor {
    inner: Arc<TensorInner>,
    /// Strong handle keeping physical storage alive for live tensors and `SavedTensor`s.
    /// Stripped to `None` on autograd graph edges so edges never pin intermediate VRAM/RAM,
    /// while wrapping in `Arc<TensorStorageOwner>` ensures `Tensor::clone()` never increments
    /// `Storage`'s strong count (`is_shared()` stays accurate for `resize_`).
    storage_owner: Option<Arc<TensorStorageOwner>>,
    /// Held solely for its RAII `Drop` impl so dropping the last user handle to a leaf clears
    /// `inner.grad` and breaks any `create_graph = true` reference cycle.
    #[allow(dead_code)]
    leaf_grad_owner: Option<Arc<LeafGradOwner>>,
}

#[cfg(test)]
pub(crate) struct TensorWeakHandle(Weak<TensorInner>);

#[cfg(test)]
impl TensorWeakHandle {
    pub(crate) fn strong_count(&self) -> usize {
        self.0.strong_count()
    }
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
        self.try_storage_version().unwrap_or(0)
    }

    /// Returns the live storage mutation version, or `None` if this edge handle's storage was freed.
    #[inline]
    pub(crate) fn try_storage_version(&self) -> Option<usize> {
        self.storage_owner
            .as_ref()
            .map(|o| o.storage.version())
            .or_else(|| self.inner.storage.try_version())
    }

    /// Returns `true` if this tensor was constructed as a zero-copy view of another tensor.
    #[inline]
    pub fn is_view(&self) -> bool {
        self.inner.is_view
    }

    /// Returns `true` if this view originates from a leaf tensor with `requires_grad == true`.
    #[inline]
    pub(crate) fn view_base_is_leaf_req_grad(&self) -> bool {
        self.inner.view_base_is_leaf_req_grad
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
        self.storage_owner
            .as_ref()
            .map_or_else(|| self.inner.storage.device(), |o| o.storage.device())
    }

    /// Returns `true` if gradients are tracked for this tensor.
    #[inline]
    pub fn requires_grad(&self) -> bool {
        self.inner.requires_grad
    }

    /// Returns `true` if this tensor was produced by a differentiable operation (`grad_fn` is set).
    #[inline]
    pub fn has_grad_fn(&self) -> bool {
        self.inner.grad_fn.is_some()
    }

    /// Returns `true` if this tensor is a leaf node in the autograd graph (matches PyTorch `Tensor.is_leaf`).
    #[inline]
    pub fn is_leaf(&self) -> bool {
        !self.inner.requires_grad || self.inner.grad_fn.is_none()
    }

    /// Returns `true` if this tensor was created inside `inference_mode()`.
    #[inline]
    pub fn is_inference(&self) -> bool {
        self.inner.is_inference
    }

    /// Returns `true` if the backing storage is a read-only external buffer.
    #[inline]
    pub fn is_read_only(&self) -> bool {
        self.inner.storage.is_read_only()
    }

    /// Returns `true` if this tensor resides in page-locked (pinned) CPU host memory.
    #[inline]
    pub fn is_pinned(&self) -> bool {
        self.device() == Device::Cpu
            && self
                .storage_owner
                .as_ref()
                .map_or_else(|| self.inner.storage.is_pinned(), |o| o.storage.is_pinned())
    }

    /// Returns `true` if `self` and `other` have identical dimension sizes (matching
    /// `torch.Tensor.is_same_size`).
    #[inline]
    pub fn is_same_size(&self, other: &Self) -> bool {
        self.dims() == other.dims()
    }

    /// Enables retaining `.grad` for this non-leaf tensor during `backward*()`
    /// (matching PyTorch `Tensor.retain_grad()`).
    ///
    /// Returns `FireError::InvalidArgument` if `!self.requires_grad()`, and is a no-op on
    /// leaf tensors (`retains_grad()` remains `false`).
    pub fn retain_grad(&self) -> FireResult<()> {
        if !self.requires_grad() {
            return Err(FireError::InvalidArgument(
                "can't retain_grad on Tensor that has requires_grad=False".into(),
            ));
        }
        if self.is_leaf() {
            return Ok(());
        }
        self.inner.retains_grad.store(true, Ordering::Release);
        Ok(())
    }

    /// Returns `true` if this non-leaf tensor retains its gradient during `backward*()`
    /// (matching PyTorch `Tensor.retains_grad`).
    #[inline]
    pub fn retains_grad(&self) -> bool {
        !self.is_leaf() && self.inner.retains_grad.load(Ordering::Acquire)
    }

    /// Registers a hook executed on this leaf tensor immediately after its `.grad` is
    /// accumulated during `backward*()` (matching PyTorch
    /// `Tensor.register_post_accumulate_grad_hook`).
    pub fn register_post_accumulate_grad_hook(
        &self,
        hook: PostAccumulateGradHookFn,
    ) -> FireResult<HookHandle> {
        crate::hooks::register_post_accumulate_grad_hook(self, hook)
    }

    /// Creates a new leaf tensor sharing the same `Storage` with `requires_grad` set to `req`
    /// (clamped to `false` for non-floating-point or inference tensors; use
    /// [`Self::with_requires_grad_checked`] when invalid requests should return `Err`).
    pub fn with_requires_grad(&self, req: bool) -> Self {
        let is_inf = self.inner.is_inference || crate::autograd::is_inference_mode();
        let effective_req = req && !is_inf && self.inner.dtype.supports_autograd();
        let inner = Arc::new(TensorInner {
            id: next_tensor_id(),
            storage: self.inner.storage.clone(),
            shape: self.inner.shape.clone(),
            strides: self.inner.strides.clone(),
            storage_offset: self.inner.storage_offset,
            is_view: self.inner.is_view,
            view_base_is_leaf_req_grad: false,
            is_inference: is_inf,
            dtype: self.inner.dtype,
            requires_grad: effective_req,
            retains_grad: AtomicBool::new(false),
            has_hooks: AtomicBool::new(false),
            grad_owner_alive: AtomicBool::new(true),
            grad: Mutex::new(None),
            grad_fn: None,
        });
        let storage_owner = self.try_storage().map(make_storage_owner);
        let leaf_grad_owner = make_grad_owner(&inner, effective_req);
        Self {
            inner,
            storage_owner,
            leaf_grad_owner,
        }
    }

    /// Creates a new leaf tensor sharing the same `Storage` with `requires_grad` set to `req`,
    /// rejecting `req == true` for inference tensors or non-floating-point tensors.
    pub fn with_requires_grad_checked(&self, req: bool) -> FireResult<Self> {
        if req {
            if self.is_inference() {
                return Err(FireError::InvalidArgument(
                    "Cannot set requires_grad=true on an inference tensor; call clone_tensor() outside inference_mode first".into(),
                ));
            }
            if !self.dtype().supports_autograd() {
                return Err(FireError::DTypeMismatch(
                    "Only floating-point or complex tensors can require gradients".into(),
                ));
            }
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
        let stored = g.map(|t| {
            if !self.inner.requires_grad {
                t.detach()
            } else if t.id() <= self.inner.id {
                t.strip_grad_owner()
            } else {
                t
            }
        });
        let to_drop = {
            let mut guard = self.inner.grad.lock().unwrap_or_else(|e| e.into_inner());
            match stored {
                Some(t)
                    if self.inner.requires_grad
                        && !self.inner.grad_owner_alive.load(Ordering::Acquire) =>
                {
                    Some(t)
                }
                next => std::mem::replace(&mut *guard, next),
            }
        };
        drop(to_drop);
    }

    /// Atomically stores `g` into `.grad` only if this tensor's `LeafGradOwner` is still alive
    /// under the `.grad` mutex, enforcing strict monotonic ID DAG ordering on `LeafGradOwner`
    /// edges and dropping any displaced or rejected tensor outside the lock.
    pub(crate) fn set_grad_if_owner_alive(&self, g: Tensor) -> bool {
        let stored = if g.id() <= self.inner.id {
            g.strip_grad_owner()
        } else {
            g
        };
        let (stored_ok, to_drop) = {
            let mut guard = self.inner.grad.lock().unwrap_or_else(|e| e.into_inner());
            if !self.inner.grad_owner_alive.load(Ordering::Acquire) {
                (false, Some(stored))
            } else {
                let old = guard.replace(stored);
                (true, old)
            }
        };
        drop(to_drop);
        stored_ok
    }

    /// Clears the accumulated gradient (sets `.grad` to `None`).
    pub fn zero_grad(&self) {
        self.set_grad(None);
    }

    /// Releases this tensor's backing storage allocation to a zero-byte `Device::Meta` buffer,
    /// freeing physical host or device memory while preserving shape, dtype, `requires_grad`, and
    /// `storage_id` (matching PyTorch FSDP `untyped_storage().resize_(0)`).
    ///
    /// Rejects read-only external storage and bumps `storage_version` so any live autograd
    /// `SavedTensor` referencing this storage detects the mutation.
    pub fn release_to_meta_(&self) -> FireResult<()> {
        self.with_storage(Storage::release_to_meta)
    }

    /// Materializes this tensor's backing storage in place from `src` (moving `self` from
    /// `Device::Meta` or another device onto `src.device()`), preserving `requires_grad`,
    /// `storage_id`, and shared handles (such as tied parameters).
    ///
    /// Validates writable dense-packed destination storage, matching `dtype` and `numel`/byte
    /// length, and non-`Meta` source storage, and bumps `storage_version`.
    pub fn materialize_from_(&self, src: &Tensor) -> FireResult<()> {
        self.ensure_writable()?;
        if !self.is_dense_packed() {
            return Err(FireError::InvalidArgument(
                "materialize_from_: destination tensor must be contiguous and dense-packed".into(),
            ));
        }
        if self.dtype() != src.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "materialize_from_: dtype mismatch ({} vs {})",
                self.dtype(),
                src.dtype()
            )));
        }
        if self.numel() != src.numel() {
            return Err(FireError::ShapeMismatch(format!(
                "materialize_from_: numel mismatch ({} for {} vs {} for {})",
                self.numel(),
                self.shape(),
                src.numel(),
                src.shape()
            )));
        }
        let expected_bytes = checked_byte_len(self.numel(), self.dtype())?;
        if expected_bytes != self.inner.storage.byte_len() {
            return Err(FireError::ShapeMismatch(format!(
                "materialize_from_: storage byte length mismatch (expected {expected_bytes}, got {})",
                self.inner.storage.byte_len()
            )));
        }
        if src.device() == Device::Meta {
            return Err(FireError::InvalidArgument(
                "materialize_from_: cannot materialize from a Meta tensor".into(),
            ));
        }
        if self.storage_id() == src.storage_id() && src.is_dense_packed() {
            self.with_storage(|s| {
                s.bump_version();
                Ok(())
            })?;
            return Ok(());
        }
        let new_buf = src.with_view(fire_backend::materialize_contiguous)?;
        if new_buf.device() == Device::Meta {
            return Err(FireError::InvalidArgument(
                "materialize_from_: cannot materialize from a Meta tensor".into(),
            ));
        }
        self.with_storage(|s| s.replace_buffer(new_buf))
    }

    /// Resolves a strong `Storage` handle if this tensor or another owner still keeps it alive.
    #[inline]
    pub(crate) fn try_storage(&self) -> Option<Storage> {
        self.storage_owner
            .as_ref()
            .map(|o| o.storage.clone())
            .or_else(|| self.inner.storage.upgrade())
    }

    /// Borrows this tensor's live `Storage`, upgrading weak graph-edge storage when still alive.
    #[inline]
    pub(crate) fn with_storage<R>(
        &self,
        f: impl FnOnce(&Storage) -> FireResult<R>,
    ) -> FireResult<R> {
        if let Some(ref owner) = self.storage_owner {
            return f(&owner.storage);
        }
        let upgraded = self.inner.storage.upgrade().ok_or_else(|| {
            FireError::InvalidArgument(
                "Autograd edge tensor backing storage has already been released; \
                 operations that read forward values in backward must save tensors via SavedTensor::save"
                    .into(),
            )
        })?;
        f(&upgraded)
    }

    /// Exposes a read-only `TensorView` for backend or compiler kernel execution.
    pub fn with_view<F, R>(&self, f: F) -> FireResult<R>
    where
        F: FnOnce(TensorView<'_>) -> FireResult<R>,
    {
        self.with_storage(|s| s.with_buffer(|buf| f(self.make_view(buf))))
    }

    /// Borrows two tensors as `TensorView`s in ascending `storage_id` order while acquiring only
    /// one read lock if they alias (eliminating writer-preferring AB-BA deadlocks).
    pub(crate) fn with_two_views<F, R>(a: &Tensor, b: &Tensor, f: F) -> FireResult<R>
    where
        F: for<'a> FnOnce(TensorView<'a>, TensorView<'a>) -> FireResult<R>,
    {
        let (sa, sb) = (a.storage_id(), b.storage_id());
        if sa == sb {
            a.with_storage(|s| s.with_buffer(|buf| f(a.make_view(buf), b.make_view(buf))))
        } else if sa < sb {
            a.with_view(|va| b.with_view(|vb| f(va, vb)))
        } else {
            b.with_view(|vb| a.with_view(|va| f(va, vb)))
        }
    }

    /// Borrows three tensors as `TensorView`s in ascending `storage_id` order without acquiring
    /// duplicate locks on aliased storage (eliminating writer-preferring AB-BA deadlocks).
    pub(crate) fn with_three_views<F, R>(a: &Tensor, b: &Tensor, c: &Tensor, f: F) -> FireResult<R>
    where
        F: for<'a> FnOnce(TensorView<'a>, TensorView<'a>, TensorView<'a>) -> FireResult<R>,
    {
        let (sa, sb, sc) = (a.storage_id(), b.storage_id(), c.storage_id());
        if sa == sb && sb == sc {
            a.with_storage(|s| {
                s.with_buffer(|buf| f(a.make_view(buf), b.make_view(buf), c.make_view(buf)))
            })
        } else if sa == sb {
            if sa < sc {
                a.with_storage(|s| {
                    s.with_buffer(|ba| c.with_view(|vc| f(a.make_view(ba), b.make_view(ba), vc)))
                })
            } else {
                c.with_view(|vc| {
                    a.with_storage(|s| s.with_buffer(|ba| f(a.make_view(ba), b.make_view(ba), vc)))
                })
            }
        } else if sa == sc {
            if sa < sb {
                a.with_storage(|s| {
                    s.with_buffer(|ba| b.with_view(|vb| f(a.make_view(ba), vb, c.make_view(ba))))
                })
            } else {
                b.with_view(|vb| {
                    a.with_storage(|s| s.with_buffer(|ba| f(a.make_view(ba), vb, c.make_view(ba))))
                })
            }
        } else if sb == sc {
            if sa < sb {
                a.with_view(|va| {
                    b.with_storage(|s| s.with_buffer(|bb| f(va, b.make_view(bb), c.make_view(bb))))
                })
            } else {
                b.with_storage(|s| {
                    s.with_buffer(|bb| a.with_view(|va| f(va, b.make_view(bb), c.make_view(bb))))
                })
            }
        } else if sa < sb && sb < sc {
            a.with_view(|va| b.with_view(|vb| c.with_view(|vc| f(va, vb, vc))))
        } else if sa < sc && sc < sb {
            a.with_view(|va| c.with_view(|vc| b.with_view(|vb| f(va, vb, vc))))
        } else if sb < sa && sa < sc {
            b.with_view(|vb| a.with_view(|va| c.with_view(|vc| f(va, vb, vc))))
        } else if sb < sc && sc < sa {
            b.with_view(|vb| c.with_view(|vc| a.with_view(|va| f(va, vb, vc))))
        } else if sc < sa && sa < sb {
            c.with_view(|vc| a.with_view(|va| b.with_view(|vb| f(va, vb, vc))))
        } else {
            c.with_view(|vc| b.with_view(|vb| a.with_view(|va| f(va, vb, vc))))
        }
    }

    /// Borrows an arbitrary slice of tensors as `TensorView`s in ascending `storage_id` lock order,
    /// acquiring each unique backing storage lock at most once (deadlock-free for aliased views).
    pub(crate) fn with_views<F, R>(tensors: &[&Tensor], f: F) -> FireResult<R>
    where
        F: FnOnce(&[TensorView<'_>]) -> FireResult<R>,
    {
        let mut unique: Vec<&Tensor> = Vec::with_capacity(tensors.len());
        for &t in tensors {
            if !unique.iter().any(|u| u.storage_id() == t.storage_id()) {
                unique.push(t);
            }
        }
        unique.sort_by_key(|t| t.storage_id());

        fn recurse<F, R>(
            tensors: &[&Tensor],
            unique: &[&Tensor],
            locked: &[(u64, &StorageBuffer)],
            f: F,
        ) -> FireResult<R>
        where
            F: FnOnce(&[TensorView<'_>]) -> FireResult<R>,
        {
            let Some((first, rest)) = unique.split_first() else {
                let mut views = Vec::with_capacity(tensors.len());
                for &t in tensors {
                    let sid = t.storage_id();
                    let buf = locked
                        .iter()
                        .find(|(id, _)| *id == sid)
                        .map(|(_, b)| *b)
                        .ok_or_else(|| {
                            FireError::BackendError("Missing locked storage in with_views".into())
                        })?;
                    views.push(t.make_view(buf));
                }
                return f(&views);
            };
            let sid = first.storage_id();
            first.with_storage(|s| {
                s.with_buffer(|buf| {
                    let mut next = Vec::with_capacity(locked.len() + 1);
                    next.extend_from_slice(locked);
                    next.push((sid, buf));
                    recurse(tensors, rest, &next, f)
                })
            })
        }

        recurse(tensors, &unique, &[], f)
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
        &self
            .storage_owner
            .as_ref()
            .expect("live tensor must hold storage_owner")
            .storage
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn storage_ref(&self) -> &Storage {
        self.storage()
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn bump_storage_version(&self) -> usize {
        self.storage().bump_version()
    }

    pub(crate) fn grad_fn(&self) -> Option<Arc<dyn GradNode>> {
        self.inner.grad_fn.clone()
    }

    #[inline]
    pub(crate) fn mark_has_hooks(&self) {
        self.inner.has_hooks.store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn has_hooks(&self) -> bool {
        self.inner.has_hooks.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn ensure_writable(&self) -> FireResult<()> {
        self.inner.storage.ensure_writable()
    }

    /// Returns a handle to the same underlying tensor without participating in leaf `.grad`
    /// lifetime ownership, preventing `Arc` cycles when `create_graph = true` stores a
    /// differentiable `.grad` referencing this leaf while keeping storage alive.
    #[inline]
    pub(crate) fn strip_grad_owner(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            storage_owner: self.storage_owner.clone(),
            leaf_grad_owner: None,
        }
    }

    /// Returns a metadata/autograd-graph-only edge handle that retains neither `leaf_grad_owner`
    /// nor strong backing storage ownership, allowing intermediate buffers to drop during forward.
    #[inline]
    pub(crate) fn strip_edge_storage(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            storage_owner: None,
            leaf_grad_owner: None,
        }
    }

    /// Returns a handle guaranteed to carry a strong `storage_owner`, upgrading weak edge storage
    /// if still alive or returning `InvalidArgument` if already released.
    #[inline]
    pub(crate) fn ensure_storage_owner(&self) -> FireResult<Self> {
        if self.storage_owner.is_some() {
            return Ok(self.clone());
        }
        let upgraded = self.inner.storage.upgrade().ok_or_else(|| {
            FireError::InvalidArgument(
                "Autograd edge tensor backing storage has already been released; \
                 operations that read forward values in backward must save tensors via SavedTensor::save"
                    .into(),
            )
        })?;
        Ok(Self {
            inner: Arc::clone(&self.inner),
            storage_owner: Some(make_storage_owner(upgraded)),
            leaf_grad_owner: self.leaf_grad_owner.clone(),
        })
    }

    #[inline]
    pub(crate) fn is_grad_owner_alive(&self) -> bool {
        self.inner.grad_owner_alive.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn debug_weak_handle(&self) -> TensorWeakHandle {
        TensorWeakHandle(Arc::downgrade(&self.inner))
    }

    pub(crate) fn is_dense_packed(&self) -> bool {
        self.is_contiguous()
            && self.storage_offset() == 0
            && self
                .inner
                .shape
                .numel()
                .checked_mul(self.inner.dtype.byte_size())
                == Some(self.inner.storage.byte_len())
    }

    /// Returns `true` if more than one logical element of `self` maps to the same physical
    /// storage slot (e.g. an expanded zero-stride view or overlapping `unfold` / `as_strided`).
    #[inline]
    pub(crate) fn has_internal_overlap(&self) -> bool {
        crate::ops::dropin_stats_math::layout_has_overlap(
            self.shape(),
            self.strides(),
            self.storage_offset(),
        )
    }

    /// Updates `self`'s shape and strides in place for view mutators (`squeeze_`, `unsqueeze_`,
    /// `transpose_`, `t_`, `swapaxes_`, `swapdims_`) while preserving `is_view`,
    /// `view_base_is_leaf_req_grad`, `is_inference`, and `retains_grad`, and bumping the shared
    /// storage version.
    pub(crate) fn apply_inplace_view_metadata(
        &mut self,
        shape: Shape,
        strides: Strides,
        new_grad_fn: Option<Arc<dyn GradNode>>,
    ) -> FireResult<()> {
        self.apply_inplace_view_metadata_with_offset(
            shape,
            strides,
            self.inner.storage_offset,
            new_grad_fn,
        )
    }

    /// Updates `self`'s shape, strides, and `storage_offset` in place for view mutators
    /// (`squeeze_`..`swapdims_`, `as_strided_`) while preserving view/inference/retain_grad
    /// metadata and bumping the shared storage version.
    pub(crate) fn apply_inplace_view_metadata_with_offset(
        &mut self,
        shape: Shape,
        strides: Strides,
        storage_offset: usize,
        new_grad_fn: Option<Arc<dyn GradNode>>,
    ) -> FireResult<()> {
        let (inner, leaf_grad_owner) = if crate::autograd::is_grad_enabled() && self.requires_grad()
        {
            let grad_fn = new_grad_fn.ok_or_else(|| {
                FireError::BackendError(
                    "apply_inplace_view_metadata: missing grad_fn for requires_grad tensor".into(),
                )
            })?;
            let retains = if self
                .leaf_grad_owner
                .as_ref()
                .is_some_and(|o| Arc::strong_count(o) == 1)
            {
                self.inner.retains_grad.swap(false, Ordering::AcqRel)
            } else {
                self.inner.retains_grad.load(Ordering::Acquire)
            };
            let inner = Arc::new(TensorInner {
                id: next_tensor_id(),
                storage: self.inner.storage.clone(),
                shape,
                strides,
                storage_offset,
                is_view: self.inner.is_view,
                view_base_is_leaf_req_grad: self.inner.view_base_is_leaf_req_grad,
                is_inference: self.inner.is_inference,
                dtype: self.inner.dtype,
                requires_grad: true,
                retains_grad: AtomicBool::new(retains),
                has_hooks: AtomicBool::new(false),
                grad_owner_alive: AtomicBool::new(true),
                grad: Mutex::new(None),
                grad_fn: Some(grad_fn),
            });
            let owner = make_grad_owner(&inner, true);
            (inner, owner)
        } else {
            let retains = self.inner.retains_grad.load(Ordering::Acquire);
            let (id, had_hooks) = if Arc::strong_count(&self.inner) == 1 {
                (
                    self.inner.id,
                    self.inner.has_hooks.swap(false, Ordering::AcqRel),
                )
            } else {
                (next_tensor_id(), false)
            };
            let create_owner = self.inner.requires_grad
                && (self.leaf_grad_owner.is_some()
                    || self.inner.grad_owner_alive.load(Ordering::Acquire));
            let existing_grad = if create_owner {
                self.grad().map(|g| {
                    if g.id() <= id {
                        g.strip_grad_owner()
                    } else {
                        g
                    }
                })
            } else if !self.inner.requires_grad {
                self.grad().map(|g| g.detach())
            } else {
                None
            };
            let inner = Arc::new(TensorInner {
                id,
                storage: self.inner.storage.clone(),
                shape,
                strides,
                storage_offset,
                is_view: self.inner.is_view,
                view_base_is_leaf_req_grad: self.inner.view_base_is_leaf_req_grad,
                is_inference: self.inner.is_inference,
                dtype: self.inner.dtype,
                requires_grad: self.inner.requires_grad,
                retains_grad: AtomicBool::new(retains),
                has_hooks: AtomicBool::new(had_hooks),
                grad_owner_alive: AtomicBool::new(create_owner),
                grad: Mutex::new(existing_grad),
                grad_fn: self.inner.grad_fn.clone(),
            });
            let owner = make_grad_owner(&inner, create_owner);
            (inner, owner)
        };
        let storage_owner = self.try_storage().map(|storage| {
            storage.bump_version();
            make_storage_owner(storage)
        });
        *self = Self {
            inner,
            storage_owner,
            leaf_grad_owner,
        };
        Ok(())
    }

    /// Rebinds `self`'s storage and layout metadata in place (used by `resize_` and `set_storage_`),
    /// preserving `dtype`, `requires_grad`, `retains_grad`, `is_inference`, and leaf `.grad`
    /// ownership invariants. Caller is responsible for bumping storage version(s).
    pub(crate) fn apply_inplace_storage_and_layout(
        &mut self,
        storage: Storage,
        shape: Shape,
        strides: Strides,
        storage_offset: usize,
        is_view: bool,
        view_base_is_leaf_req_grad: bool,
    ) {
        let retains = self.inner.retains_grad.load(Ordering::Acquire);
        let (id, had_hooks) = if Arc::strong_count(&self.inner) == 1 {
            (
                self.inner.id,
                self.inner.has_hooks.swap(false, Ordering::AcqRel),
            )
        } else {
            (next_tensor_id(), false)
        };
        let create_owner = self.inner.requires_grad
            && (self.leaf_grad_owner.is_some()
                || self.inner.grad_owner_alive.load(Ordering::Acquire));
        let existing_grad = if create_owner {
            self.grad().map(|g| {
                if g.id() <= id {
                    g.strip_grad_owner()
                } else {
                    g
                }
            })
        } else if !self.inner.requires_grad {
            self.grad().map(|g| g.detach())
        } else {
            None
        };
        let weak_storage = storage.downgrade();
        let storage_owner = Some(make_storage_owner(storage));
        let inner = Arc::new(TensorInner {
            id,
            storage: weak_storage,
            shape,
            strides,
            storage_offset,
            is_view,
            view_base_is_leaf_req_grad,
            is_inference: self.inner.is_inference,
            dtype: self.inner.dtype,
            requires_grad: self.inner.requires_grad,
            retains_grad: AtomicBool::new(retains),
            has_hooks: AtomicBool::new(had_hooks),
            grad_owner_alive: AtomicBool::new(create_owner),
            grad: Mutex::new(existing_grad),
            grad_fn: self.inner.grad_fn.clone(),
        });
        let leaf_grad_owner = make_grad_owner(&inner, create_owner);
        *self = Self {
            inner,
            storage_owner,
            leaf_grad_owner,
        };
    }

    pub(crate) fn from_buffer_with_grad(
        buf: StorageBuffer,
        shape: Shape,
        dtype: DType,
        grad_fn: Option<Arc<dyn GradNode>>,
    ) -> Self {
        let strides = Strides::contiguous(&shape);
        Self::from_buffer_with_layout_and_grad(buf, shape, strides, 0, dtype, grad_fn)
    }

    pub(crate) fn from_buffer_with_layout_and_grad(
        buf: StorageBuffer,
        shape: Shape,
        strides: Strides,
        storage_offset: usize,
        dtype: DType,
        grad_fn: Option<Arc<dyn GradNode>>,
    ) -> Self {
        let requires_grad = grad_fn.is_some();
        let storage = Storage::from_buffer(buf);
        let weak_storage = storage.downgrade();
        let storage_owner = Some(make_storage_owner(storage));
        let inner = Arc::new(TensorInner {
            id: next_tensor_id(),
            storage: weak_storage,
            shape,
            strides,
            storage_offset,
            is_view: false,
            view_base_is_leaf_req_grad: false,
            is_inference: crate::autograd::is_inference_mode(),
            dtype,
            requires_grad,
            retains_grad: AtomicBool::new(false),
            has_hooks: AtomicBool::new(false),
            grad_owner_alive: AtomicBool::new(true),
            grad: Mutex::new(None),
            grad_fn,
        });
        let leaf_grad_owner = make_grad_owner(&inner, requires_grad);
        Self {
            inner,
            storage_owner,
            leaf_grad_owner,
        }
    }

    pub(crate) fn make_view_tensor(
        &self,
        shape: Shape,
        strides: Strides,
        storage_offset: usize,
        grad_fn: Option<Arc<dyn GradNode>>,
    ) -> Self {
        self.make_view_tensor_with_dtype(shape, strides, storage_offset, self.inner.dtype, grad_fn)
    }

    pub(crate) fn make_view_tensor_with_dtype(
        &self,
        shape: Shape,
        strides: Strides,
        storage_offset: usize,
        dtype: DType,
        grad_fn: Option<Arc<dyn GradNode>>,
    ) -> Self {
        let requires_grad = grad_fn.is_some();
        let inner = Arc::new(TensorInner {
            id: next_tensor_id(),
            storage: self.inner.storage.clone(),
            shape,
            strides,
            storage_offset,
            is_view: true,
            view_base_is_leaf_req_grad: if self.inner.is_view {
                self.inner.view_base_is_leaf_req_grad
                    || (self.inner.requires_grad && self.inner.grad_fn.is_none())
            } else {
                self.inner.requires_grad && self.inner.grad_fn.is_none()
            },
            is_inference: self.inner.is_inference || crate::autograd::is_inference_mode(),
            dtype,
            requires_grad,
            retains_grad: AtomicBool::new(false),
            has_hooks: AtomicBool::new(false),
            grad_owner_alive: AtomicBool::new(true),
            grad: Mutex::new(None),
            grad_fn,
        });
        let storage_owner = self.try_storage().map(make_storage_owner);
        let leaf_grad_owner = make_grad_owner(&inner, requires_grad);
        Self {
            inner,
            storage_owner,
            leaf_grad_owner,
        }
    }

    pub(crate) fn attach_grad_fn(&self, grad_fn: Arc<dyn GradNode>) -> Self {
        let storage_owner = self.try_storage().map(make_storage_owner);
        let inner = Arc::new(TensorInner {
            id: next_tensor_id(),
            storage: self.inner.storage.clone(),
            shape: self.inner.shape.clone(),
            strides: self.inner.strides.clone(),
            storage_offset: self.inner.storage_offset,
            is_view: self.inner.is_view,
            view_base_is_leaf_req_grad: self.inner.view_base_is_leaf_req_grad,
            is_inference: self.inner.is_inference || crate::autograd::is_inference_mode(),
            dtype: self.inner.dtype,
            requires_grad: true,
            retains_grad: AtomicBool::new(false),
            has_hooks: AtomicBool::new(false),
            grad_owner_alive: AtomicBool::new(true),
            grad: Mutex::new(None),
            grad_fn: Some(grad_fn),
        });
        let leaf_grad_owner = make_grad_owner(&inner, true);
        Self {
            inner,
            storage_owner,
            leaf_grad_owner,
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
            .field("is_inference", &self.inner.is_inference)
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
