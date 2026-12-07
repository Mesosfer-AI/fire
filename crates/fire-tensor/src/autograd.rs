//! Reverse-mode automatic differentiation engine, version-checked saved tensors, and grad-mode guards.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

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

fn check_grad_anomaly(g: &Tensor, node_id: u64) -> FireResult<()> {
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
        let stripped = tensor.strip_grad_owner();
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

/// Strips `leaf_grad_owner` from any [`Tensor`] stored inside a [`SavedSlot`] so autograd graph
/// edges and saved activations cannot keep a leaf tensor's `.grad` slot alive in an `Arc` cycle.
pub(crate) trait StripGradOwner {
    fn strip_grad_owner(self) -> Self;
}

impl StripGradOwner for Tensor {
    #[inline]
    fn strip_grad_owner(self) -> Self {
        Tensor::strip_grad_owner(&self)
    }
}

impl StripGradOwner for SavedTensor {
    #[inline]
    fn strip_grad_owner(self) -> Self {
        self
    }
}

impl<T: StripGradOwner> StripGradOwner for Option<T> {
    #[inline]
    fn strip_grad_owner(self) -> Self {
        self.map(StripGradOwner::strip_grad_owner)
    }
}

impl<T: StripGradOwner> StripGradOwner for Vec<T> {
    #[inline]
    fn strip_grad_owner(self) -> Self {
        self.into_iter()
            .map(StripGradOwner::strip_grad_owner)
            .collect()
    }
}

macro_rules! impl_strip_grad_owner_tuple {
    ($($name:ident : $idx:tt),+) => {
        impl<$($name: StripGradOwner),+> StripGradOwner for ($($name,)+) {
            #[inline]
            fn strip_grad_owner(self) -> Self {
                ($(self.$idx.strip_grad_owner(),)+)
            }
        }
    };
}

impl_strip_grad_owner_tuple!(A: 0, B: 1);
impl_strip_grad_owner_tuple!(A: 0, B: 1, C: 2);
impl_strip_grad_owner_tuple!(A: 0, B: 1, C: 2, D: 3);
impl_strip_grad_owner_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4);
impl_strip_grad_owner_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, F: 5);
impl_strip_grad_owner_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, F: 5, G: 6);
impl_strip_grad_owner_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, F: 5, G: 6, H: 7);

/// Thread-safe releasable container for saved forward activations (and optional graph edge
/// handles) owned by a [`GradNode`], freed immediately after backward when `retain_graph == false`.
pub(crate) struct SavedSlot<T>(Mutex<Option<T>>);

impl<T> SavedSlot<T> {
    #[inline]
    pub(crate) fn new(val: T) -> Self
    where
        T: StripGradOwner,
    {
        Self(Mutex::new(Some(val.strip_grad_owner())))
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
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        *guard = None;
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
}

/// Reduces a broadcasted gradient tensor back to `target_shape` by summing extra leading
/// dimensions and size-1 broadcasted dimensions.
pub fn reduce_grad_to_shape(grad: &Tensor, target_shape: &Shape) -> FireResult<Tensor> {
    if grad.shape() == target_shape {
        return Ok(grad.clone());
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

/// Consumed single-node record using a weak `GradNode` handle and sorted ancestor tensor IDs
/// (pure `u64`s — zero strong `Arc` pinning of upstream nodes or storage).
struct ConsumedEntry {
    weak: Weak<dyn GradNode>,
    ancestor_ids: Vec<u64>,
}

/// Consumed multi-output group record keyed by `group_id`, kept alive only while at least one
/// sibling output holds the shared liveness token (`Weak<()>`).
struct ConsumedGroupEntry {
    liveness: Weak<()>,
    ancestor_ids: Vec<u64>,
}

struct ExecutedConsumedNode {
    id: u64,
    weak: Weak<dyn GradNode>,
    ancestor_ids: Vec<u64>,
}

struct ExecutedConsumedGroup {
    group_id: u64,
    liveness: Weak<()>,
    ancestor_ids: Vec<u64>,
}

fn merge_sorted_ids(dst: &mut Vec<u64>, src: Vec<u64>) {
    if src.is_empty() {
        return;
    }
    dst.extend(src);
    dst.sort_unstable();
    dst.dedup();
}

fn any_id_matches(sorted_ancestors: &[u64], target_ids: &HashSet<u64>) -> bool {
    if target_ids.len() < sorted_ancestors.len() {
        target_ids
            .iter()
            .any(|id| sorted_ancestors.binary_search(id).is_ok())
    } else {
        sorted_ancestors.iter().any(|id| target_ids.contains(id))
    }
}

/// Tracks non-leaf tensor IDs and multi-output groups whose backward graphs were consumed
/// (`retain_graph = false`), using weak handles so entries from dropped graphs are pruned.
struct ConsumedGraphTracker {
    nodes: HashMap<u64, ConsumedEntry>,
    groups: HashMap<u64, ConsumedGroupEntry>,
    gc_threshold: usize,
}

impl ConsumedGraphTracker {
    fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            groups: HashMap::new(),
            gc_threshold: 4096,
        }
    }

    fn contains_node(&self, id: u64) -> bool {
        self.nodes
            .get(&id)
            .is_some_and(|entry| entry.weak.strong_count() > 0)
    }

    fn contains_group(&self, gid: u64) -> bool {
        self.groups
            .get(&gid)
            .is_some_and(|entry| entry.liveness.strong_count() > 0)
    }

    fn live_node_ancestors(&self, id: u64) -> Option<&[u64]> {
        self.nodes
            .get(&id)
            .filter(|entry| entry.weak.strong_count() > 0)
            .map(|entry| entry.ancestor_ids.as_slice())
    }

    fn live_group_ancestors(&self, gid: u64) -> Option<&[u64]> {
        self.groups
            .get(&gid)
            .filter(|entry| entry.liveness.strong_count() > 0)
            .map(|entry| entry.ancestor_ids.as_slice())
    }

    fn gc_dead(&mut self) -> (Vec<ConsumedEntry>, Vec<ConsumedGroupEntry>) {
        let dead_node_ids: Vec<u64> = self
            .nodes
            .iter()
            .filter_map(|(&id, entry)| (entry.weak.strong_count() == 0).then_some(id))
            .collect();
        let mut removed_nodes = Vec::with_capacity(dead_node_ids.len());
        for id in dead_node_ids {
            if let Some(entry) = self.nodes.remove(&id) {
                removed_nodes.push(entry);
            }
        }

        let dead_group_ids: Vec<u64> = self
            .groups
            .iter()
            .filter_map(|(&gid, entry)| (entry.liveness.strong_count() == 0).then_some(gid))
            .collect();
        let mut removed_groups = Vec::with_capacity(dead_group_ids.len());
        for gid in dead_group_ids {
            if let Some(entry) = self.groups.remove(&gid) {
                removed_groups.push(entry);
            }
        }

        (removed_nodes, removed_groups)
    }

    fn mark_consumed(
        &mut self,
        executed_nodes: Vec<ExecutedConsumedNode>,
        executed_groups: Vec<ExecutedConsumedGroup>,
    ) -> (Vec<ConsumedEntry>, Vec<ConsumedGroupEntry>) {
        for node in executed_nodes {
            match self.nodes.get_mut(&node.id) {
                Some(existing) if existing.weak.strong_count() > 0 => {
                    existing.weak = node.weak;
                    merge_sorted_ids(&mut existing.ancestor_ids, node.ancestor_ids);
                }
                _ => {
                    self.nodes.insert(
                        node.id,
                        ConsumedEntry {
                            weak: node.weak,
                            ancestor_ids: node.ancestor_ids,
                        },
                    );
                }
            }
        }
        for group in executed_groups {
            match self.groups.get_mut(&group.group_id) {
                Some(existing) if existing.liveness.strong_count() > 0 => {
                    existing.liveness = group.liveness;
                    merge_sorted_ids(&mut existing.ancestor_ids, group.ancestor_ids);
                }
                _ => {
                    self.groups.insert(
                        group.group_id,
                        ConsumedGroupEntry {
                            liveness: group.liveness,
                            ancestor_ids: group.ancestor_ids,
                        },
                    );
                }
            }
        }
        let total = self.nodes.len() + self.groups.len();
        if total >= self.gc_threshold {
            let removed = self.gc_dead();
            let remaining = self.nodes.len() + self.groups.len();
            self.gc_threshold = remaining.saturating_mul(2).max(4096);
            removed
        } else {
            (Vec::new(), Vec::new())
        }
    }
}

static CONSUMED_GRAPHS: OnceLock<Mutex<ConsumedGraphTracker>> = OnceLock::new();

fn consumed_graphs() -> &'static Mutex<ConsumedGraphTracker> {
    CONSUMED_GRAPHS.get_or_init(|| Mutex::new(ConsumedGraphTracker::new()))
}

#[allow(dead_code)]
pub(crate) fn gc_dead_consumed_graphs() {
    let removed = if let Some(lock) = CONSUMED_GRAPHS.get() {
        let mut tracker = lock.lock().unwrap_or_else(|e| e.into_inner());
        tracker.gc_dead()
    } else {
        (Vec::new(), Vec::new())
    };
    drop(removed);
}

#[cfg(test)]
pub(crate) fn debug_force_consumed_gc_and_len() -> usize {
    let (removed, len) = {
        let mut tracker = consumed_graphs().lock().unwrap_or_else(|e| e.into_inner());
        let removed = tracker.gc_dead();
        (removed, tracker.nodes.len() + tracker.groups.len())
    };
    drop(removed);
    len
}

#[cfg(test)]
pub(crate) fn debug_consumed_tracker_has_id(id: u64) -> bool {
    let tracker = consumed_graphs().lock().unwrap_or_else(|e| e.into_inner());
    tracker.nodes.contains_key(&id)
}

#[cfg(test)]
pub(crate) fn debug_consumed_tracker_has_group(group_id: u64) -> bool {
    let tracker = consumed_graphs().lock().unwrap_or_else(|e| e.into_inner());
    tracker.groups.contains_key(&group_id)
}

fn check_nodes_not_consumed(nodes: impl IntoIterator<Item = (u64, Option<u64>)>) -> FireResult<()> {
    let tracker = consumed_graphs().lock().unwrap_or_else(|e| e.into_inner());
    for (id, group_id) in nodes {
        let consumed =
            tracker.contains_node(id) || group_id.is_some_and(|gid| tracker.contains_group(gid));
        if consumed {
            return Err(FireError::InvalidArgument(
                "Trying to backward through the graph a second time (or directly access saved \
                 tensors after they have already been freed). Specify retain_graph=true if \
                 you need to backward through the graph a second time."
                    .into(),
            ));
        }
    }
    Ok(())
}

fn mark_nodes_consumed(
    executed_nodes: Vec<ExecutedConsumedNode>,
    executed_groups: Vec<ExecutedConsumedGroup>,
) {
    if executed_nodes.is_empty() && executed_groups.is_empty() {
        return;
    }
    let removed = {
        let mut tracker = consumed_graphs().lock().unwrap_or_else(|e| e.into_inner());
        tracker.mark_consumed(executed_nodes, executed_groups)
    };
    drop(removed);
}

/// Checks whether a previously consumed node or multi-output group had any tensor in
/// `target_ids` as an ancestor in the original autograd graph.
fn consumed_node_reaches_any(
    node_id: u64,
    group_id: Option<u64>,
    target_ids: &HashSet<u64>,
) -> bool {
    let tracker = consumed_graphs().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(ancestors) = tracker.live_node_ancestors(node_id) {
        if any_id_matches(ancestors, target_ids) {
            return true;
        }
    }
    if let Some(gid) = group_id {
        if let Some(ancestors) = tracker.live_group_ancestors(gid) {
            if any_id_matches(ancestors, target_ids) {
                return true;
            }
        }
    }
    false
}

/// Precomputes sorted `requires_grad` ancestor tensor IDs for every non-leaf node in `topo`
/// before any `release_variables()` calls mutate `GradNode::inputs()`.
///
/// Combines live `grad_fn.inputs()` edges with any already-recorded consumed node/group
/// ancestor IDs so transitive reachability survives even after unconsumed intermediates drop.
fn precompute_topo_ancestors(topo: &[Tensor]) -> HashMap<u64, Vec<u64>> {
    let mut live_edges: Vec<(u64, Option<u64>, Vec<u64>)> = Vec::with_capacity(topo.len());
    for node in topo {
        let Some(grad_fn) = node.grad_fn() else {
            continue;
        };
        let gid = grad_fn.multi_output_info().map(|(g, _, _)| g);
        let inp_ids: Vec<u64> = grad_fn
            .inputs()
            .into_iter()
            .filter(Tensor::requires_grad)
            .map(|t| t.id())
            .collect();
        live_edges.push((node.id(), gid, inp_ids));
    }

    let consumed_seeds: HashMap<u64, Vec<u64>> = {
        let tracker = consumed_graphs().lock().unwrap_or_else(|e| e.into_inner());
        let mut seeds = HashMap::new();
        for &(id, gid, _) in &live_edges {
            let mut merged = Vec::new();
            if let Some(anc) = tracker.live_node_ancestors(id) {
                merged.extend_from_slice(anc);
            }
            if let Some(g) = gid {
                if let Some(anc) = tracker.live_group_ancestors(g) {
                    merged.extend_from_slice(anc);
                }
            }
            if !merged.is_empty() {
                seeds.insert(id, merged);
            }
        }
        seeds
    };

    let mut ancestors: HashMap<u64, Vec<u64>> = HashMap::with_capacity(live_edges.len());
    for (id, _, inp_ids) in live_edges {
        let mut set: HashSet<u64> = HashSet::new();
        if let Some(seed) = consumed_seeds.get(&id) {
            set.extend(seed.iter().copied());
        }
        for inp_id in inp_ids {
            set.insert(inp_id);
            if let Some(inp_anc) = ancestors.get(&inp_id) {
                set.extend(inp_anc.iter().copied());
            }
        }
        if !set.is_empty() {
            let mut vec: Vec<u64> = set.into_iter().collect();
            vec.sort_unstable();
            ancestors.insert(id, vec);
        }
    }
    ancestors
}

/// Builds a post-order topological sort of all `requires_grad` ancestors reachable from `roots`.
fn build_topo_order_multi(roots: &[&Tensor]) -> Vec<Tensor> {
    let mut visited: HashSet<u64> = HashSet::new();
    let mut order: Vec<Tensor> = Vec::new();
    let mut stack: Vec<(Tensor, bool)> = Vec::with_capacity(roots.len() * 2);

    for &root in roots.iter().rev() {
        if !visited.contains(&root.id()) {
            stack.push((root.clone(), false));
        }
    }

    while let Some((node, expanded)) = stack.pop() {
        if expanded {
            order.push(node);
            continue;
        }
        if !visited.insert(node.id()) {
            continue;
        }
        stack.push((node.clone(), true));
        if let Some(grad_fn) = node.grad_fn() {
            for inp in grad_fn.inputs() {
                if inp.requires_grad() && !visited.contains(&inp.id()) {
                    stack.push((inp, false));
                }
            }
        }
    }

    order
}

/// Per-group accumulator batching reachable output gradients of a multi-output [`GradNode`].
struct MultiOutputGroupAcc {
    remaining: usize,
    any_grad: bool,
    slots: Vec<Option<Tensor>>,
    participating_nodes: Vec<(u64, Arc<dyn GradNode>)>,
}

fn init_multi_output_accs(
    topo: &[Tensor],
    filter: Option<&HashSet<u64>>,
) -> FireResult<HashMap<u64, MultiOutputGroupAcc>> {
    let mut accs: HashMap<u64, MultiOutputGroupAcc> = HashMap::new();
    for node in topo {
        if let Some(active) = filter {
            if !active.contains(&node.id()) {
                continue;
            }
        }
        let Some(grad_fn) = node.grad_fn() else {
            continue;
        };
        let Some((gid, out_idx, total_outs)) = grad_fn.multi_output_info() else {
            continue;
        };
        if out_idx >= total_outs {
            return Err(FireError::BackendError(format!(
                "GradNode multi_output_info out_idx ({out_idx}) >= total_outs ({total_outs})"
            )));
        }
        let entry = accs.entry(gid).or_insert_with(|| MultiOutputGroupAcc {
            remaining: 0,
            any_grad: false,
            slots: vec![None; total_outs],
            participating_nodes: Vec::new(),
        });
        if entry.slots.len() != total_outs {
            return Err(FireError::BackendError(format!(
                "GradNode multi_output_info total_outs mismatch for group {gid}: {} vs {total_outs}",
                entry.slots.len()
            )));
        }
        entry.remaining += 1;
    }
    Ok(accs)
}

/// Accumulates a gradient into a leaf tensor's `.grad` slot while a live user handle exists.
fn accumulate_leaf_grad(leaf: &Tensor, grad: Tensor) -> FireResult<()> {
    if !leaf.is_grad_owner_alive() {
        return Ok(());
    }
    let next = match leaf.grad() {
        Some(prev) => prev.add(&grad)?,
        None => grad,
    };
    leaf.set_grad(Some(next));
    Ok(())
}

/// Computes and returns the sum of gradients of `outputs` with respect to `inputs` without
/// mutating `.grad` on any tensor (matching PyTorch `torch.autograd.grad`), supporting
/// higher-order differentiation via `create_graph`.
///
/// When `create_graph` is `true`, gradient recording stays enabled during backward (including
/// gradient accumulation and tensor hooks) so returned gradient tensors carry `grad_fn` and
/// `requires_grad() == true` for higher-order differentiation, and `retain_graph` is treated as
/// `true` automatically so forward activations remain alive for subsequent passes.
pub fn grad_ext(
    outputs: &[Tensor],
    inputs: &[Tensor],
    grad_outputs: Option<&[Tensor]>,
    retain_graph: bool,
    create_graph: bool,
    allow_unused: bool,
) -> FireResult<Vec<Option<Tensor>>> {
    let out_refs: Vec<&Tensor> = outputs.iter().collect();
    let in_refs: Vec<&Tensor> = inputs.iter().collect();
    grad_impl(
        &out_refs,
        &in_refs,
        grad_outputs,
        retain_graph,
        create_graph,
        allow_unused,
    )
}

/// Computes and returns the sum of gradients of `outputs` with respect to `inputs` without
/// mutating `.grad` on any tensor (matching PyTorch `torch.autograd.grad` with
/// `create_graph = false`).
///
/// Supports multiple outputs and both leaf and intermediate non-leaf inputs. When `grad_outputs`
/// is `None`, every output must be a 1-element scalar tensor (seeded with `ones_like`).
/// If an input is unused in the graph, returns `FireError::InvalidArgument` when
/// `allow_unused == false`, or `None` in its slot when `allow_unused == true`.
pub fn grad(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    grad_outputs: Option<&[Tensor]>,
    retain_graph: bool,
    allow_unused: bool,
) -> FireResult<Vec<Option<Tensor>>> {
    grad_impl(
        outputs,
        inputs,
        grad_outputs,
        retain_graph,
        false,
        allow_unused,
    )
}

fn grad_impl(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    grad_outputs: Option<&[Tensor]>,
    retain_graph: bool,
    create_graph: bool,
    allow_unused: bool,
) -> FireResult<Vec<Option<Tensor>>> {
    if create_graph && is_inference_mode() {
        return Err(FireError::InvalidArgument(
            "Cannot use create_graph=true while inference_mode is active".into(),
        ));
    }
    if outputs.is_empty() {
        return Err(FireError::InvalidArgument(
            "grad(): outputs cannot be empty".into(),
        ));
    }
    if inputs.is_empty() {
        return Err(FireError::InvalidArgument(
            "grad(): inputs cannot be empty".into(),
        ));
    }

    for (i, out) in outputs.iter().enumerate() {
        if !out.requires_grad() {
            return Err(FireError::InvalidArgument(format!(
                "grad(): element {i} of outputs does not require grad and does not have a grad_fn"
            )));
        }
        if !out.dtype().supports_autograd() {
            return Err(FireError::DTypeMismatch(format!(
                "grad(): element {i} of outputs must be floating-point or complex, got {}",
                out.dtype()
            )));
        }
    }

    for (i, inp) in inputs.iter().enumerate() {
        if !inp.requires_grad() {
            return Err(FireError::InvalidArgument(format!(
                "One of the differentiated Tensors does not require grad (input {i})"
            )));
        }
    }

    let effective_retain = retain_graph || create_graph;

    let seeds: Vec<Tensor> = match grad_outputs {
        None => {
            let mut v = Vec::with_capacity(outputs.len());
            for (i, out) in outputs.iter().enumerate() {
                if out.numel() != 1 || out.dtype().is_complex() {
                    return Err(FireError::InvalidArgument(format!(
                        "grad can be implicitly created only for real scalar outputs \
                         (output {i} has shape {} and dtype {})",
                        out.shape(),
                        out.dtype()
                    )));
                }
                v.push(Tensor::ones(out.dims(), out.dtype(), out.device())?);
            }
            v
        }
        Some(gs) => {
            if gs.len() != outputs.len() {
                return Err(FireError::InvalidArgument(format!(
                    "grad(): expected {} grad_outputs for {} outputs, got {}",
                    outputs.len(),
                    outputs.len(),
                    gs.len()
                )));
            }
            let mut v = Vec::with_capacity(gs.len());
            for (i, (out, g)) in outputs.iter().zip(gs).enumerate() {
                if g.shape() != out.shape() {
                    return Err(FireError::ShapeMismatch(format!(
                        "grad(): grad_outputs[{i}] shape {} does not match output shape {}",
                        g.shape(),
                        out.shape()
                    )));
                }
                if g.dtype() != out.dtype() {
                    return Err(FireError::DTypeMismatch(format!(
                        "grad(): grad_outputs[{i}] dtype {} does not match output dtype {}",
                        g.dtype(),
                        out.dtype()
                    )));
                }
                if g.device() != out.device() {
                    return Err(FireError::DeviceMismatch(format!(
                        "grad(): grad_outputs[{i}] device {} does not match output device {}",
                        g.device(),
                        out.device()
                    )));
                }
                if create_graph {
                    v.push(g.strip_grad_owner());
                } else {
                    v.push(g.detach());
                }
            }
            v
        }
    };

    let topo = build_topo_order_multi(outputs);
    let input_ids: HashSet<u64> = inputs.iter().map(|t| t.id()).collect();

    // Only execute nodes that have at least one requested input among their strict ancestors
    // (including paths through previously consumed nodes or multi-output groups whose saved
    // activations were released).
    let mut node_groups: HashMap<u64, u64> = HashMap::new();
    let mut has_target_ancestor: HashSet<u64> = HashSet::new();
    for node in &topo {
        if let Some(grad_fn) = node.grad_fn() {
            let group_id = grad_fn.multi_output_info().map(|(gid, _, _)| gid);
            if let Some(gid) = group_id {
                node_groups.insert(node.id(), gid);
            }
            let reaches_live = grad_fn.inputs().iter().any(|inp| {
                inp.requires_grad()
                    && (input_ids.contains(&inp.id()) || has_target_ancestor.contains(&inp.id()))
            });
            if reaches_live || consumed_node_reaches_any(node.id(), group_id, &input_ids) {
                has_target_ancestor.insert(node.id());
            }
        }
    }

    check_nodes_not_consumed(
        has_target_ancestor
            .iter()
            .map(|&id| (id, node_groups.get(&id).copied())),
    )?;

    let topo_ancestors = if effective_retain {
        HashMap::new()
    } else {
        precompute_topo_ancestors(&topo)
    };
    let mut multi_acc = init_multi_output_accs(&topo, Some(&has_target_ancestor))?;
    let mut captured: HashMap<u64, Tensor> = HashMap::with_capacity(input_ids.len());
    let mut executed_nodes: Vec<ExecutedConsumedNode> = Vec::new();
    let mut executed_groups: Vec<ExecutedConsumedGroup> = Vec::new();

    let run_res = with_grad_enabled(create_graph, || -> FireResult<()> {
        let _amp_guard = crate::ops::amp::AutocastGuard::disabled();
        let mut grads: HashMap<u64, Tensor> = HashMap::with_capacity(outputs.len());
        for (out, seed) in outputs.iter().zip(seeds) {
            let id = out.id();
            let next = match grads.remove(&id) {
                Some(existing) => existing.add(&seed)?,
                None => seed,
            };
            grads.insert(id, next);
        }

        for tensor in topo.into_iter().rev() {
            let tensor_id = tensor.id();
            let maybe_grad = match grads.remove(&tensor_id) {
                Some(g) => Some(crate::hooks::run_tensor_hooks(tensor_id, g)?),
                None => None,
            };

            let is_target = input_ids.contains(&tensor_id);
            let needs_backward = has_target_ancestor.contains(&tensor_id);

            if is_target && !needs_backward {
                if let Some(g) = maybe_grad {
                    captured.insert(tensor_id, g);
                }
                continue;
            }
            if is_target {
                if let Some(ref g) = maybe_grad {
                    captured.insert(tensor_id, g.clone());
                }
            }

            if !needs_backward {
                continue;
            }

            let Some(grad_fn) = tensor.grad_fn() else {
                continue;
            };

            let (node_inputs, input_grads, consumed_targets) =
                if let Some((gid, out_idx, _)) = grad_fn.multi_output_info() {
                    let ready = {
                        let acc = multi_acc.get_mut(&gid).ok_or_else(|| {
                            FireError::BackendError(format!(
                                "Missing multi-output accumulator for group {gid}"
                            ))
                        })?;
                        if let Some(g) = maybe_grad {
                            acc.slots[out_idx] = Some(g);
                            acc.any_grad = true;
                        }
                        acc.participating_nodes
                            .push((tensor_id, Arc::clone(&grad_fn)));
                        acc.remaining -= 1;
                        acc.remaining == 0
                    };
                    if !ready {
                        continue;
                    }
                    let Some(acc) = multi_acc.remove(&gid) else {
                        continue;
                    };
                    if !acc.any_grad {
                        continue;
                    }
                    let node_inputs = grad_fn.inputs();
                    let input_grads = grad_fn.backward_multi(&acc.slots)?;
                    drop(acc.slots);
                    (node_inputs, input_grads, acc.participating_nodes)
                } else {
                    let Some(grad_output) = maybe_grad else {
                        continue;
                    };
                    let node_inputs = grad_fn.inputs();
                    let input_grads = grad_fn.backward(&grad_output)?;
                    drop(grad_output);
                    (
                        node_inputs,
                        input_grads,
                        vec![(tensor_id, Arc::clone(&grad_fn))],
                    )
                };

            if !effective_retain {
                let group_ancestors = topo_ancestors.get(&tensor_id).cloned().unwrap_or_default();
                let multi_group = grad_fn
                    .multi_output_info()
                    .and_then(|(gid, _, _)| grad_fn.multi_output_liveness().map(|l| (gid, l)));
                grad_fn.release_variables();
                for (tid, gf) in consumed_targets {
                    let node_ancestors = topo_ancestors.get(&tid).cloned().unwrap_or_default();
                    executed_nodes.push(ExecutedConsumedNode {
                        id: tid,
                        weak: Arc::downgrade(&gf),
                        ancestor_ids: node_ancestors,
                    });
                }
                if let Some((group_id, liveness)) = multi_group {
                    executed_groups.push(ExecutedConsumedGroup {
                        group_id,
                        liveness,
                        ancestor_ids: group_ancestors,
                    });
                }
            }

            if node_inputs.len() != input_grads.len() {
                return Err(FireError::BackendError(format!(
                    "GradNode returned {} gradients for {} inputs",
                    input_grads.len(),
                    node_inputs.len()
                )));
            }

            for (inp, maybe_g) in node_inputs.into_iter().zip(input_grads) {
                let Some(g) = maybe_g else {
                    continue;
                };
                check_grad_anomaly(&g, tensor_id)?;
                if !inp.requires_grad() {
                    continue;
                }
                let inp_id = inp.id();
                if !input_ids.contains(&inp_id) && !has_target_ancestor.contains(&inp_id) {
                    continue;
                }
                let next = match grads.remove(&inp_id) {
                    Some(existing) => existing.add(&g)?,
                    None => g,
                };
                grads.insert(inp_id, next);
            }
        }
        Ok(())
    });

    if !effective_retain {
        mark_nodes_consumed(executed_nodes, executed_groups);
    }
    run_res?;

    let mut results: Vec<Option<Tensor>> = Vec::with_capacity(inputs.len());
    for inp in inputs {
        match captured.get(&inp.id()) {
            Some(g) => results.push(Some(g.clone())),
            None => {
                if allow_unused {
                    results.push(None);
                } else {
                    return Err(FireError::InvalidArgument(
                        "One of the differentiated Tensors appears to not have been used in the graph"
                            .into(),
                    ));
                }
            }
        }
    }

    Ok(results)
}

impl Tensor {
    /// Runs reverse-mode automatic differentiation from a scalar (`numel() == 1`) float tensor,
    /// consuming the backward graph (`retain_graph = false`, `create_graph = false`).
    pub fn backward(&self) -> FireResult<()> {
        self.backward_ext(false)
    }

    /// Runs reverse-mode automatic differentiation from a scalar (`numel() == 1`) float tensor.
    ///
    /// When `retain_graph` is `false`, traversed non-leaf graph nodes are marked consumed so
    /// calling backward a second time returns an error (matching PyTorch). Pass
    /// `retain_graph = true` to run multiple backward passes through the same graph.
    pub fn backward_ext(&self, retain_graph: bool) -> FireResult<()> {
        self.backward_with_options(None, retain_graph, false)
    }

    /// Runs reverse-mode automatic differentiation seeded with an explicit `grad_output` tensor,
    /// consuming the backward graph (`retain_graph = false`, `create_graph = false`).
    pub fn backward_with_grad(&self, grad_output: Tensor) -> FireResult<()> {
        self.backward_with_options(Some(grad_output), false, false)
    }

    /// Runs reverse-mode automatic differentiation seeded with an explicit `grad_out` tensor
    /// and configurable `retain_graph` semantics.
    pub fn backward_with_grad_ext(&self, grad_out: Tensor, retain_graph: bool) -> FireResult<()> {
        self.backward_with_options(Some(grad_out), retain_graph, false)
    }

    /// Runs reverse-mode automatic differentiation with optional seed `grad_output`,
    /// `retain_graph`, and higher-order `create_graph` support (matching PyTorch
    /// `Tensor.backward(gradient, retain_graph, create_graph)`).
    ///
    /// Intermediate gradient buffers are popped and dropped immediately after each node's
    /// backward pass finishes to minimize peak memory footprint. Registered tensor hooks are
    /// executed once per tensor on its complete accumulated gradient before passing upstream
    /// or accumulating into `.grad`.
    pub fn backward_with_options(
        &self,
        grad_output: Option<Tensor>,
        retain_graph: bool,
        create_graph: bool,
    ) -> FireResult<()> {
        if create_graph && is_inference_mode() {
            return Err(FireError::InvalidArgument(
                "Cannot use create_graph=true while inference_mode is active".into(),
            ));
        }

        let seed = match grad_output {
            None => {
                if self.numel() != 1 {
                    return Err(FireError::InvalidArgument(format!(
                        "backward() requires a scalar (1-element) tensor, got shape {}",
                        self.shape()
                    )));
                }
                if self.dtype().is_complex() {
                    return Err(FireError::InvalidArgument(
                        "grad can be implicitly created only for real scalar outputs".into(),
                    ));
                }
                if !self.dtype().is_floating_point() {
                    return Err(FireError::DTypeMismatch(format!(
                        "backward() requires a floating-point tensor, got {}",
                        self.dtype()
                    )));
                }
                Tensor::ones(self.dims(), self.dtype(), self.device())?
            }
            Some(g) => g,
        };

        if !self.requires_grad() {
            return Err(FireError::InvalidArgument(
                "Cannot call backward() on a tensor that does not require grad".into(),
            ));
        }
        if seed.shape() != self.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "Seed gradient shape {} does not match tensor shape {}",
                seed.shape(),
                self.shape()
            )));
        }
        if seed.dtype() != self.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "Seed gradient dtype {} does not match tensor dtype {}",
                seed.dtype(),
                self.dtype()
            )));
        }
        if seed.device() != self.device() {
            return Err(FireError::DeviceMismatch(format!(
                "Seed gradient device {} does not match tensor device {}",
                seed.device(),
                self.device()
            )));
        }

        let effective_retain = retain_graph || create_graph;
        let topo = build_topo_order_multi(&[self]);
        let check_targets: Vec<(u64, Option<u64>)> = topo
            .iter()
            .filter_map(|t| {
                let gf = t.grad_fn()?;
                let gid = gf.multi_output_info().map(|(gid, _, _)| gid);
                Some((t.id(), gid))
            })
            .collect();
        check_nodes_not_consumed(check_targets)?;

        let topo_ancestors = if effective_retain {
            HashMap::new()
        } else {
            precompute_topo_ancestors(&topo)
        };
        let mut multi_acc = init_multi_output_accs(&topo, None)?;
        let mut grads: HashMap<u64, Tensor> = HashMap::new();
        grads.insert(
            self.id(),
            if create_graph {
                seed.strip_grad_owner()
            } else {
                seed.detach()
            },
        );
        let mut executed_nodes: Vec<ExecutedConsumedNode> = Vec::new();
        let mut executed_groups: Vec<ExecutedConsumedGroup> = Vec::new();

        let run_res = with_grad_enabled(create_graph, || -> FireResult<()> {
            let _amp_guard = crate::ops::amp::AutocastGuard::disabled();
            for tensor in topo.into_iter().rev() {
                let tensor_id = tensor.id();
                let maybe_grad = match grads.remove(&tensor_id) {
                    Some(g) => Some(crate::hooks::run_tensor_hooks(tensor_id, g)?),
                    None => None,
                };

                if let Some(grad_fn) = tensor.grad_fn() {
                    let (inputs, input_grads, consumed_targets) =
                        if let Some((gid, out_idx, _)) = grad_fn.multi_output_info() {
                            let ready = {
                                let acc = multi_acc.get_mut(&gid).ok_or_else(|| {
                                    FireError::BackendError(format!(
                                        "Missing multi-output accumulator for group {gid}"
                                    ))
                                })?;
                                if let Some(g) = maybe_grad {
                                    acc.slots[out_idx] = Some(g);
                                    acc.any_grad = true;
                                }
                                acc.participating_nodes
                                    .push((tensor_id, Arc::clone(&grad_fn)));
                                acc.remaining -= 1;
                                acc.remaining == 0
                            };
                            if !ready {
                                continue;
                            }
                            let Some(acc) = multi_acc.remove(&gid) else {
                                continue;
                            };
                            if !acc.any_grad {
                                continue;
                            }
                            let inputs = grad_fn.inputs();
                            let input_grads = grad_fn.backward_multi(&acc.slots)?;
                            drop(acc.slots);
                            (inputs, input_grads, acc.participating_nodes)
                        } else {
                            let Some(grad_output) = maybe_grad else {
                                continue;
                            };
                            let inputs = grad_fn.inputs();
                            let input_grads = grad_fn.backward(&grad_output)?;
                            // Eagerly release this node's incoming gradient buffer and saved activations.
                            drop(grad_output);
                            (inputs, input_grads, vec![(tensor_id, Arc::clone(&grad_fn))])
                        };

                    if !effective_retain {
                        let group_ancestors =
                            topo_ancestors.get(&tensor_id).cloned().unwrap_or_default();
                        let multi_group = grad_fn.multi_output_info().and_then(|(gid, _, _)| {
                            grad_fn.multi_output_liveness().map(|l| (gid, l))
                        });
                        grad_fn.release_variables();
                        for (tid, gf) in consumed_targets {
                            let node_ancestors =
                                topo_ancestors.get(&tid).cloned().unwrap_or_default();
                            executed_nodes.push(ExecutedConsumedNode {
                                id: tid,
                                weak: Arc::downgrade(&gf),
                                ancestor_ids: node_ancestors,
                            });
                        }
                        if let Some((group_id, liveness)) = multi_group {
                            executed_groups.push(ExecutedConsumedGroup {
                                group_id,
                                liveness,
                                ancestor_ids: group_ancestors,
                            });
                        }
                    }

                    if inputs.len() != input_grads.len() {
                        return Err(FireError::BackendError(format!(
                            "GradNode returned {} gradients for {} inputs",
                            input_grads.len(),
                            inputs.len()
                        )));
                    }

                    for (inp, maybe_g) in inputs.into_iter().zip(input_grads) {
                        let Some(g) = maybe_g else {
                            continue;
                        };
                        check_grad_anomaly(&g, tensor_id)?;
                        if !inp.requires_grad() {
                            continue;
                        }
                        let inp_id = inp.id();
                        let next = match grads.remove(&inp_id) {
                            Some(existing) => existing.add(&g)?,
                            None => g,
                        };
                        grads.insert(inp_id, next);
                    }
                } else if tensor.requires_grad() {
                    if let Some(grad_output) = maybe_grad {
                        accumulate_leaf_grad(&tensor, grad_output)?;
                    }
                }
            }
            Ok(())
        });

        if !effective_retain {
            mark_nodes_consumed(executed_nodes, executed_groups);
        }
        run_res?;

        Ok(())
    }
}

#[cfg(test)]
mod higher_order_tests {
    use fire_types::{DType, Device, FireError, FireResult};

    use super::*;

    fn deterministic_sin_weight(
        shape: &[usize],
        dtype: DType,
        device: Device,
    ) -> FireResult<Tensor> {
        let numel: usize = shape.iter().product();
        let vals: Vec<f32> = (0..numel)
            .map(|i| (((i + 1) as f64) * 0.37 + 77.0 * 1.13).sin() as f32)
            .collect();
        Tensor::from_f32(&vals, shape, device)?.to_dtype(dtype)
    }

    fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn create_graph_cubic_matches_pytorch_baseline_and_third_order() -> FireResult<()> {
        // Matches `hp_autograd_create_graph_cubic` (seed=450, scale=1.2).
        let x =
            Tensor::deterministic_sin(&[2, 3], 450.0, 1.2, Device::Cpu)?.with_requires_grad(true);
        let y = x.mul(&x)?.mul(&x)?.sum_dims(&[], false)?;
        let g1_list = grad_ext(
            std::slice::from_ref(&y),
            std::slice::from_ref(&x),
            None,
            false,
            true,
            false,
        )?;
        let g1 = g1_list[0].as_ref().expect("g1");
        assert!(g1.requires_grad());

        let wg = deterministic_sin_weight(g1.dims(), g1.dtype(), g1.device())?;
        let g2_list = grad_ext(
            &[g1.mul(&wg)?.sum_dims(&[], false)?],
            std::slice::from_ref(&x),
            None,
            false,
            false,
            false,
        )?;
        let g2 = g2_list[0].as_ref().expect("g2");
        assert!(!g2.requires_grad());

        assert!((y.item_f32()? - 4.853).abs() < 2e-3);
        assert_close(
            "cubic.grad1",
            &g1.to_f32_vec()?,
            &[0.02, 0.382, 1.674, 3.22, 4.212, 4.13],
            2e-3,
        );
        assert_close(
            "cubic.grad2",
            &g2.to_f32_vec()?,
            &[0.27, -0.456, 0.694, 3.118, 5.549, 6.714],
            2e-3,
        );

        // 3rd-order derivative of sum(x^3) is constant 6.0 everywhere.
        let x3 = Tensor::from_f32(&[1.5, -2.0, 0.5], &[3], Device::Cpu)?.with_requires_grad(true);
        let y3 = x3.mul(&x3)?.mul(&x3)?.sum_dims(&[], false)?;
        let d1 = grad_ext(&[y3], std::slice::from_ref(&x3), None, false, true, false)?[0]
            .clone()
            .expect("d1");
        let d2 = grad_ext(
            &[d1.sum_dims(&[], false)?],
            std::slice::from_ref(&x3),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("d2");
        let d3 = grad_ext(
            &[d2.sum_dims(&[], false)?],
            std::slice::from_ref(&x3),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("d3");
        assert_close("cubic.grad3", &d3.to_f32_vec()?, &[6.0, 6.0, 6.0], 1e-4);
        Ok(())
    }

    #[test]
    fn create_graph_sin_sq_matches_pytorch_baseline() -> FireResult<()> {
        // Matches `hp_autograd_create_graph_sin_sq` (seed=451, scale=1.1).
        let x =
            Tensor::deterministic_sin(&[2, 3], 451.0, 1.1, Device::Cpu)?.with_requires_grad(true);
        let s = x.sin()?;
        let y = s.mul(&s)?.sum_dims(&[], false)?;
        let g1 = grad_ext(
            std::slice::from_ref(&y),
            std::slice::from_ref(&x),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("g1");
        assert!(g1.requires_grad());

        let wg = deterministic_sin_weight(g1.dims(), g1.dtype(), g1.device())?;
        let g2 = grad_ext(
            &[g1.mul(&wg)?.sum_dims(&[], false)?],
            std::slice::from_ref(&x),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("g2");

        assert!((y.item_f32()? - 3.248).abs() < 2e-3);
        assert_close(
            "sin_sq.grad1",
            &g1.to_f32_vec()?,
            &[0.939, 0.821, 0.842, 0.971, 0.946, 0.48],
            2e-3,
        );
        assert_close(
            "sin_sq.grad2",
            &g2.to_f32_vec()?,
            &[0.379, 0.243, -0.167, -0.242, 0.505, 1.673],
            2e-3,
        );
        Ok(())
    }

    #[test]
    fn create_graph_quadratic_mm_matches_pytorch_baseline() -> FireResult<()> {
        // Matches `hp_autograd_create_graph_mm` (x seed=452 scale=0.8, w seed=453 scale=0.7).
        let x =
            Tensor::deterministic_sin(&[2, 3], 452.0, 0.8, Device::Cpu)?.with_requires_grad(true);
        let w = Tensor::deterministic_sin(&[3, 4], 453.0, 0.7, Device::Cpu)?;
        let proj = x.matmul(&w)?;
        let y = proj.mul(&proj)?.sum_dims(&[], false)?;
        let g1 = grad_ext(
            std::slice::from_ref(&y),
            std::slice::from_ref(&x),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("g1");
        assert!(g1.requires_grad());

        let wg = deterministic_sin_weight(g1.dims(), g1.dtype(), g1.device())?;
        let g2 = grad_ext(
            &[g1.mul(&wg)?.sum_dims(&[], false)?],
            std::slice::from_ref(&x),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("g2");

        assert!((y.item_f32()? - 0.963).abs() < 2e-3);
        assert_close(
            "quadratic_mm.grad1",
            &g1.to_f32_vec()?,
            &[1.587, 1.821, -1.257, 0.132, -0.46, -0.216],
            2e-3,
        );
        assert_close(
            "quadratic_mm.grad2",
            &g2.to_f32_vec()?,
            &[-1.568, -1.494, 1.297, 0.607, 1.547, -0.327],
            2e-3,
        );
        Ok(())
    }

    #[test]
    fn backward_with_options_create_graph_jvp_hooks_and_guards() -> FireResult<()> {
        // 1. Tensor::backward_with_options with create_graph=true populates differentiable .grad
        let x = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let y = x.mul(&x)?.mul(&x)?.sum_dims(&[], false)?;
        y.backward_with_options(None, false, true)?;
        let g1 = x.grad().expect("g1");
        assert!(g1.requires_grad());
        assert_close("bwd_opts.g1", &g1.to_f32_vec()?, &[12.0, 27.0], 1e-5);
        x.zero_grad();
        g1.sum_dims(&[], false)?.backward()?;
        let g2 = x.grad().expect("g2");
        assert!(!g2.requires_grad());
        assert_close("bwd_opts.g2", &g2.to_f32_vec()?, &[12.0, -18.0], 1e-5);

        // 2. Forward-over-reverse JVP via grad_outputs requiring grad with create_graph=true
        let xj = Tensor::from_f32(&[2.0, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let yj = xj.mul(&xj)?; // y = [4, 9], J = diag(2*x) = diag(4, 6)
        let v = Tensor::from_f32(&[1.0, 1.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let u = Tensor::from_f32(&[0.5, -2.0], &[2], Device::Cpu)?;
        let vjp = grad_ext(
            &[yj],
            &[xj],
            Some(std::slice::from_ref(&v)),
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("vjp");
        assert!(vjp.requires_grad());
        let jvp = grad_ext(&[vjp], &[v], Some(&[u]), false, false, false)?[0]
            .clone()
            .expect("jvp");
        // J * u = [4 * 0.5, 6 * -2.0] = [2.0, -12.0]
        assert_close("jvp", &jvp.to_f32_vec()?, &[2.0, -12.0], 1e-5);

        // 3. create_graph=true inside no_grad() still builds higher-order graph (PyTorch parity)
        let xn = Tensor::from_f32(&[3.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let yn = xn.mul(&xn)?.mul(&xn)?.sum_dims(&[], false)?;
        let gn1 = no_grad(|| grad_ext(&[yn], std::slice::from_ref(&xn), None, false, true, false))?
            [0]
        .clone()
        .expect("gn1");
        assert!(gn1.requires_grad());
        let gn2 = grad_ext(&[gn1], &[xn], None, false, false, false)?[0]
            .clone()
            .expect("gn2");
        assert_close("no_grad_create_graph", &gn2.to_f32_vec()?, &[18.0], 1e-5);

        // 4. create_graph=true inside inference_mode() returns InvalidArgument
        let xi = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let yi = xi.mul(&xi)?.sum_dims(&[], false)?;
        let err = inference_mode(|| grad_ext(&[yi], &[xi], None, false, true, false))
            .expect_err("create_graph inside inference_mode must fail");
        assert!(matches!(err, FireError::InvalidArgument(_)));

        // 5. Tensor hook transforms recorded inside create_graph=true
        let xh = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let _hh = xh.register_hook(|g| {
            let three = Tensor::full(&[1], 3.0, g.device())?;
            Ok(Some(g.mul(&three)?))
        })?;
        // y = x^2 -> raw g1 = 2x -> hooked g1 = 6x -> d(6x)/dx = 6 -> hooked g2 = 18!
        let yh = xh.mul(&xh)?.sum_dims(&[], false)?;
        let gh1 = grad_ext(&[yh], std::slice::from_ref(&xh), None, false, true, false)?[0]
            .clone()
            .expect("gh1");
        assert_close("hooked.g1", &gh1.to_f32_vec()?, &[12.0], 1e-5);
        let gh2 = grad_ext(&[gh1], std::slice::from_ref(&xh), None, false, false, false)?[0]
            .clone()
            .expect("gh2");
        assert_close("hooked.g2", &gh2.to_f32_vec()?, &[18.0], 1e-5);
        crate::hooks::unregister_tensor_hooks(xh.id());

        // 6. ConsumedGraphTracker: create_graph=true implies retain_graph=true, and a subsequent
        //    retain_graph=false, create_graph=false pass drains cleanly on GC.
        let xc = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let mid_id;
        {
            let mid = xc.mul(&xc)?;
            mid_id = mid.id();
            let loss = mid.mul(&xc)?.sum_dims(&[], false)?;
            let gc1 = grad_ext(&[loss], std::slice::from_ref(&xc), None, false, true, false)?[0]
                .clone()
                .expect("gc1");
            assert!(!debug_consumed_tracker_has_id(mid_id));
            let _gc2 = grad_ext(&[gc1], &[xc], None, false, false, false)?;
        }
        let _ = debug_force_consumed_gc_and_len();
        assert!(
            !debug_consumed_tracker_has_id(mid_id),
            "consumed node from higher-order pass leaked after drop + GC"
        );
        Ok(())
    }

    #[test]
    fn backward_with_options_create_graph_breaks_leaf_grad_arc_cycle() -> FireResult<()> {
        let x_weak;
        {
            let x = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
            x_weak = x.debug_weak_handle();
            let y = x.mul(&x)?.mul(&x)?.sum_dims(&[], false)?;
            y.backward_with_options(None, true, true)?;

            // Cloned user handle keeps `.grad()` alive after original handle drops.
            let x_clone = x.clone();
            drop(x);
            let g1 = x_clone.grad().expect("grad should stay alive for clone");
            assert!(g1.requires_grad());
            assert_close("cycle_test.g1", &g1.to_f32_vec()?, &[12.0, 27.0], 1e-5);
            drop(g1);
            // Intentionally drop `y` and `x_clone` WITHOUT calling `zero_grad()`.
        }
        assert_eq!(
            x_weak.strong_count(),
            0,
            "leaf TensorInner leaked via backward_with_options(create_graph=true) .grad cycle"
        );

        // Even if user keeps `g1` after dropping `x` and runs a 2nd create_graph backward on `g1`,
        // dropping `g1` still frees `x`'s TensorInner with zero leak.
        let x2_weak;
        {
            let g1 = {
                let x2 =
                    Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
                x2_weak = x2.debug_weak_handle();
                let y2 = x2.mul(&x2)?.mul(&x2)?.sum_dims(&[], false)?;
                y2.backward_with_options(None, true, true)?;
                x2.grad().expect("g1")
            };
            g1.sum_dims(&[], false)?
                .backward_with_options(None, true, true)?;
        }
        assert_eq!(
            x2_weak.strong_count(),
            0,
            "leaf TensorInner leaked after second backward on detached-leaf grad"
        );
        Ok(())
    }

    #[test]
    fn consumed_graph_tracker_does_not_pin_unconsumed_ancestors() -> FireResult<()> {
        let x = Tensor::from_f32(&[2.0, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let one = Tensor::from_f32(&[1.0, 1.0], &[2], Device::Cpu)?;
        let u_weak;
        let mid_weak;
        {
            let u = x.mul(&x)?;
            let mid = u.add(&one)?;
            let h = mid.mul(&mid)?.sum_dims(&[], false)?;
            u_weak = u.debug_weak_handle();
            mid_weak = mid.debug_weak_handle();
            // Partial `grad` consumes `h` and stops at `mid`; `u` and `mid` remain unconsumed.
            let g = grad(&[&h], &[&mid], None, false, false)?;
            assert!(g[0].is_some());
        }
        // Without even triggering ConsumedGraphTracker GC, unconsumed ancestors are already freed.
        assert_eq!(
            u_weak.strong_count(),
            0,
            "ConsumedGraphTracker strongly pinned unconsumed ancestor `u`"
        );
        assert_eq!(
            mid_weak.strong_count(),
            0,
            "ConsumedGraphTracker strongly pinned unconsumed ancestor `mid`"
        );
        Ok(())
    }

    #[test]
    fn consumed_graph_tracker_catches_double_backward_after_unconsumed_intermediates_dropped(
    ) -> FireResult<()> {
        let x = Tensor::from_f32(&[2.0, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let one = Tensor::from_f32(&[1.0, 1.0], &[2], Device::Cpu)?;
        let a_weak;
        let b_weak;
        let c = {
            let a = x.mul(&x)?;
            let b = a.add(&one)?;
            let c = b.mul(&b)?;
            a_weak = a.debug_weak_handle();
            b_weak = b.debug_weak_handle();
            // Partial `grad` consumes `c` and stops at unconsumed `b`.
            let g = grad(&[&c.sum_dims(&[], false)?], &[&b], None, false, false)?;
            assert!(g[0].is_some());
            c
        };
        // Unconsumed intermediates `a` and `b` must drop immediately (zero strong pinning).
        assert_eq!(
            a_weak.strong_count(),
            0,
            "ConsumedGraphTracker strongly pinned dropped unconsumed ancestor `a`"
        );
        assert_eq!(
            b_weak.strong_count(),
            0,
            "ConsumedGraphTracker strongly pinned dropped unconsumed ancestor `b`"
        );

        // Even after `a` and `b` are dropped, `c + x` must detect that `c` was consumed on a
        // path from `x` and fail with the double-backward error instead of silently returning 1.
        let loss = c.add(&x)?.sum_dims(&[], false)?;
        let err = grad(&[&loss], &[&x], None, false, false).expect_err(
            "expected second-time backward error after dropping unconsumed intermediates",
        );
        assert!(
            matches!(err, FireError::InvalidArgument(ref msg) if msg.contains("second time")),
            "expected InvalidArgument containing 'second time', got {err:?}"
        );

        let err_unused = grad_ext(&[c.sum_dims(&[], false)?], &[x], None, false, false, true)
            .expect_err("expected second-time backward error even with allow_unused=true");
        assert!(
            matches!(err_unused, FireError::InvalidArgument(ref msg) if msg.contains("second time")),
            "expected InvalidArgument containing 'second time', got {err_unused:?}"
        );
        Ok(())
    }
}
