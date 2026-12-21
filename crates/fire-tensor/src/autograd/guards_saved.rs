use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, Weak};

use fire_types::{FireError, FireResult, Shape};

use crate::tensor::Tensor;

static NEXT_MULTI_OUT_GROUP_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_multi_output_group_id() -> u64 {
    NEXT_MULTI_OUT_GROUP_ID.fetch_add(1, Ordering::Relaxed)
}

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
    static INFERENCE_MODE: Cell<bool> = const { Cell::new(false) };
    static ANOMALY_ENABLED: Cell<bool> = const { Cell::new(false) };
    static ANOMALY_CHECK_NAN: Cell<bool> = const { Cell::new(true) };
}

/// Returns `true` if autograd anomaly detection is active on the current thread.
#[inline]
pub fn is_anomaly_enabled() -> bool {
    ANOMALY_ENABLED.with(Cell::get)
}

/// Returns `true` if NaN anomaly checking is enabled while anomaly detection is active.
#[inline]
pub fn is_anomaly_check_nan_enabled() -> bool {
    ANOMALY_CHECK_NAN.with(Cell::get)
}

/// Sets thread-local autograd anomaly detection flags (`torch.autograd.set_detect_anomaly`).
pub fn set_detect_anomaly(mode: bool, check_nan: bool) {
    ANOMALY_ENABLED.with(|f| f.set(mode));
    ANOMALY_CHECK_NAN.with(|f| f.set(check_nan));
}

/// RAII guard that enables autograd anomaly detection and restores previous settings on drop.
pub struct AnomalyModeGuard {
    prev_mode: bool,
    prev_check_nan: bool,
}

impl AnomalyModeGuard {
    /// Activates anomaly detection on the current thread until dropped.
    pub fn new(mode: bool, check_nan: bool) -> Self {
        let prev_mode = ANOMALY_ENABLED.with(|f| {
            let old = f.get();
            f.set(mode);
            old
        });
        let prev_check_nan = ANOMALY_CHECK_NAN.with(|f| {
            let old = f.get();
            f.set(check_nan);
            old
        });
        Self {
            prev_mode,
            prev_check_nan,
        }
    }
}

impl Drop for AnomalyModeGuard {
    fn drop(&mut self) {
        ANOMALY_ENABLED.with(|f| f.set(self.prev_mode));
        ANOMALY_CHECK_NAN.with(|f| f.set(self.prev_check_nan));
    }
}

/// Runs `f` with thread-local autograd anomaly detection enabled (`torch.autograd.detect_anomaly`).
pub fn detect_anomaly<F, R>(check_nan: bool, f: F) -> R
where
    F: FnOnce() -> R,
{
    let _guard = AnomalyModeGuard::new(true, check_nan);
    f()
}

/// Sets thread-local gradient recording state (`torch.set_grad_enabled`), returning the prior value.
pub fn set_grad_enabled(mode: bool) -> bool {
    GRAD_ENABLED.with(|f| {
        let old = f.get();
        f.set(mode);
        old
    })
}

/// Public RAII guard that sets thread-local gradient tracking to `mode` and restores it on drop.
pub struct SetGradEnabledGuard {
    prev: bool,
}

impl SetGradEnabledGuard {
    /// Sets gradient tracking to `mode` until this guard is dropped.
    pub fn new(mode: bool) -> Self {
        Self {
            prev: set_grad_enabled(mode),
        }
    }
}

impl Drop for SetGradEnabledGuard {
    fn drop(&mut self) {
        GRAD_ENABLED.with(|f| f.set(self.prev));
    }
}

/// Runs `f` with autograd recording explicitly enabled on the current thread (`torch.enable_grad`).
pub fn enable_grad<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    let _guard = SetGradEnabledGuard::new(true);
    f()
}

pub(super) fn check_grad_anomaly(g: &Tensor, node_id: u64) -> FireResult<()> {
    if !is_anomaly_enabled() || !is_anomaly_check_nan_enabled() {
        return Ok(());
    }
    if g.device() == fire_types::Device::Meta || g.numel() == 0 {
        return Ok(());
    }
    let has_nan = if g.dtype().is_floating_point() {
        g.isnan()?.to_bool_vec()?.into_iter().any(|b| b)
    } else if g.dtype().is_complex() {
        no_grad(|| -> FireResult<bool> {
            Ok(g.real()?.isnan()?.to_bool_vec()?.into_iter().any(|b| b)
                || g.imag()?.isnan()?.to_bool_vec()?.into_iter().any(|b| b))
        })?
    } else {
        false
    };
    if has_nan {
        return Err(FireError::InvalidArgument(format!(
            "Function backward (node_id={node_id}) returned nan values in its gradient."
        )));
    }
    Ok(())
}

/// Returns `true` if autograd graph recording is enabled on the current thread.
///
/// Always returns `false` while inside [`inference_mode`] (even if nested inside
/// `with_grad_enabled(true)`), matching PyTorch `torch.inference_mode()`.
#[inline]
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(Cell::get) && !INFERENCE_MODE.with(Cell::get)
}

/// Returns `true` if inference mode is active on the current thread.
#[inline]
pub fn is_inference_mode() -> bool {
    INFERENCE_MODE.with(Cell::get)
}

/// RAII guard that temporarily enables inference mode and restores the prior state on drop.
///
/// While active, [`is_grad_enabled`] returns `false` even inside nested `with_grad_enabled(true)`
/// scopes, matching PyTorch `torch.inference_mode()`.
pub struct InferenceModeGuard {
    prev: bool,
}

impl InferenceModeGuard {
    /// Activates inference mode until this guard is dropped.
    pub fn new() -> Self {
        let prev = INFERENCE_MODE.with(|flag| {
            let old = flag.get();
            flag.set(true);
            old
        });
        Self { prev }
    }
}

impl Default for InferenceModeGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for InferenceModeGuard {
    fn drop(&mut self) {
        INFERENCE_MODE.with(|flag| flag.set(self.prev));
    }
}

/// Runs `f` with inference mode enabled on the current thread.
pub fn inference_mode<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    let _guard = InferenceModeGuard::new();
    f()
}

/// RAII guard that temporarily disables autograd recording and restores the prior state on drop.
pub struct NoGradGuard {
    prev: bool,
}

impl NoGradGuard {
    /// Disables gradient tracking until this guard is dropped.
    pub fn new() -> Self {
        let prev = GRAD_ENABLED.with(|flag| {
            let old = flag.get();
            flag.set(false);
            old
        });
        Self { prev }
    }
}

impl Default for NoGradGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        GRAD_ENABLED.with(|flag| flag.set(self.prev));
    }
}

/// Runs `f` with autograd recording disabled on the current thread.
pub fn no_grad<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    let _guard = NoGradGuard::new();
    f()
}

/// Internal RAII guard that sets grad mode to an explicit value (used by checkpoint recomputation).
struct GradModeGuard {
    prev: bool,
}

impl GradModeGuard {
    fn set(enabled: bool) -> Self {
        let prev = GRAD_ENABLED.with(|flag| {
            let old = flag.get();
            flag.set(enabled);
            old
        });
        Self { prev }
    }
}

impl Drop for GradModeGuard {
    fn drop(&mut self) {
        GRAD_ENABLED.with(|flag| flag.set(self.prev));
    }
}

/// Runs `f` with gradient tracking explicitly set to `enabled` on the current thread.
pub(crate) fn with_grad_enabled<F, R>(enabled: bool, f: F) -> R
where
    F: FnOnce() -> R,
{
    let _guard = GradModeGuard::set(enabled);
    f()
}

/// Tensor snapshot captured during the forward pass with its storage version counter.
///
/// Checking before backward detects any in-place mutation on the tensor or any aliased view.
/// When gradient recording is enabled during backward (`create_graph = true`), unpacking
/// preserves the saved tensor's autograd graph (`requires_grad` / `grad_fn`) so higher-order
/// derivatives differentiate through saved activations.
#[derive(Clone)]
pub struct SavedTensor {
    tensor: Tensor,
    detached: Tensor,
    saved_version: usize,
}

impl SavedTensor {
    /// Captures a snapshot of `tensor` along with its current `storage_version()`,
    /// rejecting tensors created inside [`inference_mode`].
    pub fn save(tensor: &Tensor) -> FireResult<Self> {
        if tensor.is_inference() {
            return Err(FireError::InvalidArgument(
                "Inference tensors cannot be saved for backward; call clone_tensor() outside inference_mode first".into(),
            ));
        }
        let stripped = tensor.ensure_storage_owner()?.strip_grad_owner();
        let detached = if stripped.requires_grad() {
            stripped.detach()
        } else {
            stripped.clone()
        };
        Ok(Self {
            tensor: stripped,
            detached,
            saved_version: tensor.storage_version(),
        })
    }

    /// Validates that the underlying storage has not been mutated in place since saving.
    ///
    /// Returns the graph-connected tensor when `is_grad_enabled()` is `true` (e.g. inside
    /// `create_graph = true`), or a detached handle when gradient tracking is disabled.
    pub fn check_and_get(&self) -> FireResult<&Tensor> {
        let current = self.tensor.storage_version();
        if current != self.saved_version {
            return Err(FireError::VersionMismatch(format!(
                "Tensor saved for backward was modified in place (saved version {}, current version {})",
                self.saved_version, current
            )));
        }
        if is_grad_enabled() {
            Ok(&self.tensor)
        } else {
            Ok(&self.detached)
        }
    }

    /// Validates storage version and returns a cloned [`Tensor`], preserving `grad_fn` and
    /// `requires_grad` when `is_grad_enabled()` is `true`.
    pub fn unpack(&self) -> FireResult<Tensor> {
        Ok(self.check_and_get()?.clone())
    }
}

/// Strips `leaf_grad_owner` and backing `storage_owner` from bare graph-edge [`Tensor`]s stored
/// inside a [`SavedSlot`] so autograd graph edges cannot keep a leaf `.grad` cycle or intermediate
/// forward storage buffers alive, while [`SavedTensor`] preserves storage for backward.
pub(crate) trait StripSavedSlot {
    fn strip_saved_slot(self) -> Self;
}

impl StripSavedSlot for Tensor {
    #[inline]
    fn strip_saved_slot(self) -> Self {
        Tensor::strip_edge_storage(&self)
    }
}

impl StripSavedSlot for SavedTensor {
    #[inline]
    fn strip_saved_slot(self) -> Self {
        self
    }
}

impl<T: StripSavedSlot> StripSavedSlot for Option<T> {
    #[inline]
    fn strip_saved_slot(self) -> Self {
        self.map(StripSavedSlot::strip_saved_slot)
    }
}

impl<T: StripSavedSlot> StripSavedSlot for Vec<T> {
    #[inline]
    fn strip_saved_slot(self) -> Self {
        self.into_iter()
            .map(StripSavedSlot::strip_saved_slot)
            .collect()
    }
}

macro_rules! impl_strip_saved_slot_tuple {
    ($($name:ident : $idx:tt),+) => {
        impl<$($name: StripSavedSlot),+> StripSavedSlot for ($($name,)+) {
            #[inline]
            fn strip_saved_slot(self) -> Self {
                ($(self.$idx.strip_saved_slot(),)+)
            }
        }
    };
}

impl_strip_saved_slot_tuple!(A: 0, B: 1);
impl_strip_saved_slot_tuple!(A: 0, B: 1, C: 2);
impl_strip_saved_slot_tuple!(A: 0, B: 1, C: 2, D: 3);
impl_strip_saved_slot_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4);
impl_strip_saved_slot_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, F: 5);
impl_strip_saved_slot_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, F: 5, G: 6);
impl_strip_saved_slot_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, F: 5, G: 6, H: 7);
impl_strip_saved_slot_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, F: 5, G: 6, H: 7, I: 8);
impl_strip_saved_slot_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, F: 5, G: 6, H: 7, I: 8, J: 9);

/// Thread-safe releasable container for saved forward activations (and optional graph edge
/// handles) owned by a [`GradNode`], freed immediately after backward when `retain_graph == false`.
pub(crate) struct SavedSlot<T>(Mutex<Option<T>>);

impl<T> SavedSlot<T> {
    #[inline]
    pub(crate) fn new(val: T) -> Self
    where
        T: StripSavedSlot,
    {
        Self(Mutex::new(Some(val.strip_saved_slot())))
    }

    /// Clones the saved payload out while immediately dropping the lock so kernel execution
    /// never holds the slot mutex.
    #[inline]
    pub(crate) fn get(&self) -> FireResult<T>
    where
        T: Clone,
    {
        let guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        guard.clone().ok_or_else(|| {
            FireError::InvalidArgument(
                "Saved tensors for this operation have already been freed; \
                 specify retain_graph=true if you need to backward a second time."
                    .into(),
            )
        })
    }

    /// Borrows the saved payload under the slot lock without cloning the entire tuple.
    #[inline]
    pub(crate) fn with_ref<R>(&self, f: impl FnOnce(&T) -> R) -> Option<R> {
        let guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().map(f)
    }

    /// Drops the saved payload immediately to reclaim intermediate activation storage.
    #[inline]
    pub(crate) fn release(&self) {
        let taken = {
            let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        drop(taken);
    }
}

/// Node in the dynamic reverse-mode autograd graph representing one differentiable operation.
pub trait GradNode: Send + Sync {
    /// Returns the upstream input tensors connected to this operation.
    fn inputs(&self) -> Vec<Tensor>;

    /// Computes vector-Jacobian products for each input returned by [`Self::inputs`].
    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>>;

    /// Releases saved forward activations held by this node when `retain_graph == false`.
    ///
    /// Called immediately after [`Self::backward`] completes so intermediate activation memory
    /// is reclaimed as the reverse pass unwinds rather than waiting until the entire graph drops.
    fn release_variables(&self) {}

    /// If this node belongs to a multi-output operation, returns
    /// `Some((group_id, output_index, total_outputs))` so the autograd engine batches all
    /// reachable output gradients and invokes [`Self::backward_multi`] exactly once.
    fn multi_output_info(&self) -> Option<(u64, usize, usize)> {
        None
    }

    /// For multi-output operations, returns a weak liveness handle tied to the shared state so
    /// consumed-group tracking stays active while any sibling output remains alive and is
    /// reclaimed automatically once all sibling outputs drop.
    fn multi_output_liveness(&self) -> Option<Weak<()>> {
        None
    }

    /// Computes vector-Jacobian products for a multi-output operation once all reachable output
    /// gradients have been collected (unused or non-differentiable outputs receive `None`).
    fn backward_multi(&self, _grad_outputs: &[Option<Tensor>]) -> FireResult<Vec<Option<Tensor>>> {
        Err(FireError::BackendError(
            "backward_multi not implemented".into(),
        ))
    }

    /// If this node is `Softcap15Backward` (or a zero-offset contiguous shape-only view of one
    /// without retained grads or hooks on the intermediate tensor), returns `(raw_fp16_edge, saved_raw_fp16)`
    /// so `cross_entropy_ext` can fuse backward directly to FP16 logits without saving FP32 logits.
    fn softcap15_source(&self) -> Option<(Tensor, SavedTensor)> {
        None
    }
}

/// Reduces a broadcasted gradient tensor back to `target_shape` by summing extra leading
/// dimensions and size-1 broadcasted dimensions.
pub fn reduce_grad_to_shape(grad: &Tensor, target_shape: &Shape) -> FireResult<Tensor> {
    if grad.shape() == target_shape {
        return Ok(grad.clone());
    }
    if grad.dtype().is_complex() {
        return grad.sum_to_size(target_shape.dims());
    }
    let target_dims = target_shape.dims();
    if grad.rank() < target_dims.len() {
        return Err(FireError::ShapeMismatch(format!(
            "Cannot reduce gradient shape {} to higher-rank target {}",
            grad.shape(),
            target_shape
        )));
    }

    let mut cur = grad.clone();
    while cur.rank() > target_dims.len() {
        cur = cur.sum_dim(0, false)?;
    }

    for (dim, &target_size) in target_dims.iter().enumerate() {
        let cur_size = cur.dims()[dim];
        if target_size == 1 && cur_size != 1 {
            cur = cur.sum_dim(dim as isize, true)?;
        } else if target_size != cur_size {
            return Err(FireError::ShapeMismatch(format!(
                "Cannot reduce gradient shape {} to target {}",
                grad.shape(),
                target_shape
            )));
        }
    }

    Ok(cur)
}
