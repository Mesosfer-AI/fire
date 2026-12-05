//! Reverse-mode automatic differentiation engine, version-checked saved tensors, and grad-mode guards.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use fire_types::{FireError, FireResult, Shape};

use crate::tensor::Tensor;

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
    static INFERENCE_MODE: Cell<bool> = const { Cell::new(false) };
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
#[derive(Clone)]
pub struct SavedTensor {
    tensor: Tensor,
    saved_version: usize,
}

impl SavedTensor {
    /// Captures a detached handle to `tensor` along with its current `storage_version()`,
    /// rejecting tensors created inside [`inference_mode`].
    pub fn save(tensor: &Tensor) -> FireResult<Self> {
        if tensor.is_inference() {
            return Err(FireError::InvalidArgument(
                "Inference tensors cannot be saved for backward; call clone_tensor() outside inference_mode first".into(),
            ));
        }
        Ok(Self {
            tensor: tensor.detach(),
            saved_version: tensor.storage_version(),
        })
    }

    /// Validates that the underlying storage has not been mutated in place since saving.
    pub fn check_and_get(&self) -> FireResult<&Tensor> {
        let current = self.tensor.storage_version();
        if current != self.saved_version {
            return Err(FireError::VersionMismatch(format!(
                "Tensor saved for backward was modified in place (saved version {}, current version {})",
                self.saved_version, current
            )));
        }
        Ok(&self.tensor)
    }
}

/// Thread-safe releasable container for saved forward activations (and optional graph edge
/// handles) owned by a [`GradNode`], freed immediately after backward when `retain_graph == false`.
pub(crate) struct SavedSlot<T>(Mutex<Option<T>>);

impl<T> SavedSlot<T> {
    #[inline]
    pub(crate) fn new(val: T) -> Self {
        Self(Mutex::new(Some(val)))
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

/// Lightweight graph parent edge preserved after a node releases its saved activations,
/// allowing `autograd::grad` to accurately detect consumed ancestor paths without retaining `Storage`.
#[derive(Clone)]
struct ConsumedParent {
    id: u64,
    grad_fn: Option<Arc<dyn GradNode>>,
}

struct ConsumedEntry {
    weak: Weak<dyn GradNode>,
    parents: Vec<ConsumedParent>,
}

/// Tracks non-leaf tensor IDs whose backward graphs were consumed (`retain_graph = false`),
/// using weak `GradNode` handles so entries from dropped graphs are automatically pruned.
struct ConsumedGraphTracker {
    nodes: HashMap<u64, ConsumedEntry>,
    gc_threshold: usize,
}

impl ConsumedGraphTracker {
    fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            gc_threshold: 4096,
        }
    }

    fn contains(&self, id: u64) -> bool {
        self.nodes
            .get(&id)
            .is_some_and(|entry| entry.weak.strong_count() > 0)
    }

    fn live_parents(&self, id: u64) -> Option<Vec<ConsumedParent>> {
        self.nodes
            .get(&id)
            .filter(|entry| entry.weak.strong_count() > 0)
            .map(|entry| entry.parents.clone())
    }

    fn gc_dead(&mut self) {
        let mut ids: Vec<u64> = self.nodes.keys().copied().collect();
        // Autograd tensor IDs increase monotonically along topological edges, so descending
        // order drops children before their ancestors (even across unconsumed GradNode bridges)
        // in a single pass; the outer fixed-point loop guarantees completeness for any ID order.
        ids.sort_unstable_by(|a, b| b.cmp(a));
        loop {
            let before = self.nodes.len();
            for &id in &ids {
                if self
                    .nodes
                    .get(&id)
                    .is_some_and(|entry| entry.weak.strong_count() == 0)
                {
                    self.nodes.remove(&id);
                }
            }
            if self.nodes.len() == before {
                break;
            }
        }
    }

    fn mark_consumed(&mut self, executed: Vec<(u64, Weak<dyn GradNode>, Vec<ConsumedParent>)>) {
        for (id, weak, parents) in executed {
            self.nodes.insert(id, ConsumedEntry { weak, parents });
        }
        if self.nodes.len() >= self.gc_threshold {
            self.gc_dead();
            self.gc_threshold = self.nodes.len().saturating_mul(2).max(4096);
        }
    }
}

static CONSUMED_GRAPHS: OnceLock<Mutex<ConsumedGraphTracker>> = OnceLock::new();

fn consumed_graphs() -> &'static Mutex<ConsumedGraphTracker> {
    CONSUMED_GRAPHS.get_or_init(|| Mutex::new(ConsumedGraphTracker::new()))
}

#[cfg(test)]
pub(crate) fn debug_force_consumed_gc_and_len() -> usize {
    let mut tracker = consumed_graphs().lock().unwrap_or_else(|e| e.into_inner());
    tracker.gc_dead();
    tracker.nodes.len()
}

#[cfg(test)]
pub(crate) fn debug_consumed_tracker_has_id(id: u64) -> bool {
    let tracker = consumed_graphs().lock().unwrap_or_else(|e| e.into_inner());
    tracker.nodes.contains_key(&id)
}

fn check_nodes_not_consumed(ids: impl IntoIterator<Item = u64>) -> FireResult<()> {
    let tracker = consumed_graphs().lock().unwrap_or_else(|e| e.into_inner());
    for id in ids {
        if tracker.contains(id) {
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

fn mark_nodes_consumed(executed: Vec<(u64, Weak<dyn GradNode>, Vec<ConsumedParent>)>) {
    if executed.is_empty() {
        return;
    }
    let mut tracker = consumed_graphs().lock().unwrap_or_else(|e| e.into_inner());
    tracker.mark_consumed(executed);
}

/// Checks whether a previously consumed node had any tensor in `target_ids` as an ancestor
/// in the original autograd graph (traversing both consumed parent edges and any unconsumed
/// ancestor `GradNode`s stopped at by an earlier `autograd::grad` call).
fn consumed_node_reaches_any(node_id: u64, target_ids: &HashSet<u64>) -> bool {
    let initial_parents = {
        let tracker = consumed_graphs().lock().unwrap_or_else(|e| e.into_inner());
        tracker.live_parents(node_id)
    };
    let Some(initial_parents) = initial_parents else {
        return false;
    };

    let mut visited: HashSet<u64> = HashSet::new();
    visited.insert(node_id);
    let mut stack: Vec<(u64, Option<Arc<dyn GradNode>>)> = Vec::new();
    for p in initial_parents {
        if target_ids.contains(&p.id) {
            return true;
        }
        if visited.insert(p.id) {
            stack.push((p.id, p.grad_fn));
        }
    }

    while let Some((cur_id, cur_grad_fn)) = stack.pop() {
        let maybe_consumed = {
            let tracker = consumed_graphs().lock().unwrap_or_else(|e| e.into_inner());
            tracker.live_parents(cur_id)
        };
        if let Some(parents) = maybe_consumed {
            for p in parents {
                if target_ids.contains(&p.id) {
                    return true;
                }
                if visited.insert(p.id) {
                    stack.push((p.id, p.grad_fn));
                }
            }
        } else if let Some(gf) = cur_grad_fn {
            for inp in gf.inputs() {
                if !inp.requires_grad() {
                    continue;
                }
                let inp_id = inp.id();
                if target_ids.contains(&inp_id) {
                    return true;
                }
                if visited.insert(inp_id) {
                    stack.push((inp_id, inp.grad_fn()));
                }
            }
        }
    }
    false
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

/// Accumulates a gradient into a leaf tensor's `.grad` slot.
fn accumulate_leaf_grad(leaf: &Tensor, grad: Tensor) -> FireResult<()> {
    let next = match leaf.grad() {
        Some(prev) => prev.add(&grad)?,
        None => grad,
    };
    leaf.set_grad(Some(next));
    Ok(())
}

/// Computes and returns the sum of gradients of `outputs` with respect to `inputs` without
/// mutating `.grad` on any tensor (matching PyTorch `torch.autograd.grad`).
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
        if !out.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "grad(): element {i} of outputs must be floating-point, got {}",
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

    let seeds: Vec<Tensor> = match grad_outputs {
        None => {
            let mut v = Vec::with_capacity(outputs.len());
            for (i, out) in outputs.iter().enumerate() {
                if out.numel() != 1 {
                    return Err(FireError::InvalidArgument(format!(
                        "grad can be implicitly created only for scalar outputs \
                         (output {i} has shape {})",
                        out.shape()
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
                v.push(g.detach());
            }
            v
        }
    };

    let topo = build_topo_order_multi(outputs);
    let input_ids: HashSet<u64> = inputs.iter().map(|t| t.id()).collect();

    // Only execute nodes that have at least one requested input among their strict ancestors
    // (including paths through previously consumed nodes whose saved activations were released).
    let mut has_target_ancestor: HashSet<u64> = HashSet::new();
    for node in &topo {
        if let Some(grad_fn) = node.grad_fn() {
            let reaches_live = grad_fn.inputs().iter().any(|inp| {
                inp.requires_grad()
                    && (input_ids.contains(&inp.id()) || has_target_ancestor.contains(&inp.id()))
            });
            if reaches_live || consumed_node_reaches_any(node.id(), &input_ids) {
                has_target_ancestor.insert(node.id());
            }
        }
    }

    check_nodes_not_consumed(has_target_ancestor.iter().copied())?;

    let mut captured: HashMap<u64, Tensor> = HashMap::with_capacity(input_ids.len());
    let mut executed_nodes: Vec<(u64, Weak<dyn GradNode>, Vec<ConsumedParent>)> = Vec::new();

    let run_res = no_grad(|| -> FireResult<()> {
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
            let Some(grad_output) = grads.remove(&tensor_id) else {
                continue;
            };

            let is_target = input_ids.contains(&tensor_id);
            let needs_backward = has_target_ancestor.contains(&tensor_id);

            if is_target {
                if needs_backward {
                    captured.insert(tensor_id, grad_output.clone());
                } else {
                    captured.insert(tensor_id, grad_output);
                    continue;
                }
            }

            if !needs_backward {
                continue;
            }

            if let Some(grad_fn) = tensor.grad_fn() {
                let node_inputs = grad_fn.inputs();
                let input_grads = grad_fn.backward(&grad_output)?;
                drop(grad_output);

                if !retain_graph {
                    let parents: Vec<ConsumedParent> = node_inputs
                        .iter()
                        .filter(|inp| inp.requires_grad())
                        .map(|inp| ConsumedParent {
                            id: inp.id(),
                            grad_fn: inp.grad_fn(),
                        })
                        .collect();
                    grad_fn.release_variables();
                    executed_nodes.push((tensor_id, Arc::downgrade(&grad_fn), parents));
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
        }
        Ok(())
    });

    if !retain_graph {
        mark_nodes_consumed(executed_nodes);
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
    /// consuming the backward graph (`retain_graph = false`).
    pub fn backward(&self) -> FireResult<()> {
        self.backward_ext(false)
    }

    /// Runs reverse-mode automatic differentiation from a scalar (`numel() == 1`) float tensor.
    ///
    /// When `retain_graph` is `false`, traversed non-leaf graph nodes are marked consumed so
    /// calling backward a second time returns an error (matching PyTorch). Pass
    /// `retain_graph = true` to run multiple backward passes through the same graph.
    pub fn backward_ext(&self, retain_graph: bool) -> FireResult<()> {
        if self.numel() != 1 {
            return Err(FireError::InvalidArgument(format!(
                "backward() requires a scalar (1-element) tensor, got shape {}",
                self.shape()
            )));
        }
        if !self.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "backward() requires a floating-point tensor, got {}",
                self.dtype()
            )));
        }
        let seed = Tensor::ones(self.dims(), self.dtype(), self.device())?;
        self.backward_with_grad_ext(seed, retain_graph)
    }

    /// Runs reverse-mode automatic differentiation seeded with an explicit `grad_out` tensor
    /// and configurable `retain_graph` semantics.
    ///
    /// Intermediate gradient buffers are popped and dropped immediately after each node's
    /// backward pass finishes to minimize peak memory footprint.
    pub(crate) fn backward_with_grad_ext(
        &self,
        grad_out: Tensor,
        retain_graph: bool,
    ) -> FireResult<()> {
        if !self.requires_grad() {
            return Err(FireError::InvalidArgument(
                "Cannot call backward() on a tensor that does not require grad".into(),
            ));
        }
        if grad_out.shape() != self.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "Seed gradient shape {} does not match tensor shape {}",
                grad_out.shape(),
                self.shape()
            )));
        }
        if grad_out.dtype() != self.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "Seed gradient dtype {} does not match tensor dtype {}",
                grad_out.dtype(),
                self.dtype()
            )));
        }
        if grad_out.device() != self.device() {
            return Err(FireError::DeviceMismatch(format!(
                "Seed gradient device {} does not match tensor device {}",
                grad_out.device(),
                self.device()
            )));
        }

        let topo = build_topo_order_multi(&[self]);
        check_nodes_not_consumed(
            topo.iter()
                .filter(|t| t.grad_fn().is_some())
                .map(Tensor::id),
        )?;

        let mut grads: HashMap<u64, Tensor> = HashMap::new();
        grads.insert(self.id(), grad_out.detach());
        let mut executed_nodes: Vec<(u64, Weak<dyn GradNode>, Vec<ConsumedParent>)> = Vec::new();

        let run_res = no_grad(|| -> FireResult<()> {
            let _amp_guard = crate::ops::amp::AutocastGuard::disabled();
            for tensor in topo.into_iter().rev() {
                let tensor_id = tensor.id();
                let Some(grad_output) = grads.remove(&tensor_id) else {
                    continue;
                };

                if let Some(grad_fn) = tensor.grad_fn() {
                    let inputs = grad_fn.inputs();
                    let input_grads = grad_fn.backward(&grad_output)?;
                    // Eagerly release this node's incoming gradient buffer and saved activations.
                    drop(grad_output);

                    if !retain_graph {
                        let parents: Vec<ConsumedParent> = inputs
                            .iter()
                            .filter(|inp| inp.requires_grad())
                            .map(|inp| ConsumedParent {
                                id: inp.id(),
                                grad_fn: inp.grad_fn(),
                            })
                            .collect();
                        grad_fn.release_variables();
                        executed_nodes.push((tensor_id, Arc::downgrade(&grad_fn), parents));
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
                        if !inp.requires_grad() {
                            continue;
                        }
                        if inp.is_leaf() {
                            accumulate_leaf_grad(&inp, g)?;
                        } else {
                            let inp_id = inp.id();
                            let next = match grads.remove(&inp_id) {
                                Some(existing) => existing.add(&g)?,
                                None => g,
                            };
                            grads.insert(inp_id, next);
                        }
                    }
                } else if tensor.requires_grad() {
                    accumulate_leaf_grad(&tensor, grad_output)?;
                }
            }
            Ok(())
        });

        if !retain_graph {
            mark_nodes_consumed(executed_nodes);
        }
        run_res?;

        Ok(())
    }
}
