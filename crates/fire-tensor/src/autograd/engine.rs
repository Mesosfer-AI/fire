use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use fire_types::{FireError, FireResult};

use super::guards_saved::{check_grad_anomaly, is_inference_mode, with_grad_enabled, GradNode};
use crate::tensor::Tensor;

/// Consumed single-node record using a weak `GradNode` handle and shared ancestor tensor IDs
/// (pure `u64`s — zero strong `Arc` pinning of upstream nodes or storage).
struct ConsumedEntry {
    weak: Weak<dyn GradNode>,
    ancestor_ids: AncestorIds,
}

/// Consumed multi-output group record keyed by `group_id`, kept alive only while at least one
/// sibling output holds the shared liveness token (`Weak<()>`).
struct ConsumedGroupEntry {
    liveness: Weak<()>,
    ancestor_ids: AncestorIds,
}

struct ExecutedConsumedNode {
    id: u64,
    weak: Weak<dyn GradNode>,
    ancestor_ids: AncestorIds,
}

struct ExecutedConsumedGroup {
    group_id: u64,
    liveness: Weak<()>,
    ancestor_ids: AncestorIds,
}

/// Immutable adjacency snapshot. Edges contain only IDs, so holding a consumed
/// output never pins its inputs or their buffers. Traversal is deferred to
/// partial grad() queries through already-consumed graphs.
#[derive(Default)]
pub(super) struct AncestorGraph {
    pub(super) inputs: HashMap<u64, Vec<u64>>,
    // IDs from older snapshots are terminals, not edges in this graph.
    pub(super) inherited: HashMap<u64, Vec<u64>>,
}

#[derive(Clone)]
pub(super) struct AncestorIds {
    root: u64,
    graph: Arc<AncestorGraph>,
}

impl AncestorGraph {
    pub(super) fn at(self: &Arc<Self>, root: u64) -> AncestorIds {
        AncestorIds {
            root,
            graph: Arc::clone(self),
        }
    }
}

impl AncestorIds {
    /// Visit strict ancestors iteratively, expanding each live node at most once.
    pub(super) fn any(&self, mut matches: impl FnMut(&u64) -> bool) -> bool {
        let mut stack = vec![self.root];
        let mut seen = HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            if let Some(old) = self.graph.inherited.get(&id) {
                if old.iter().any(&mut matches) {
                    return true;
                }
            }
            if let Some(inputs) = self.graph.inputs.get(&id) {
                if inputs.iter().any(&mut matches) {
                    return true;
                }
                stack.extend(inputs);
            }
        }
        false
    }

    pub(super) fn extend_set(&self, ids: &mut HashSet<u64>) {
        self.any(|id| {
            ids.insert(*id);
            false
        });
    }

    pub(super) fn merge(&mut self, other: Self) {
        // Rare collision (e.g. a shared output group). Flatten to avoid
        // retaining an unbounded chain of previous snapshots.
        let mut ids = HashSet::new();
        self.extend_set(&mut ids);
        other.extend_set(&mut ids);
        self.graph = Arc::new(AncestorGraph {
            inputs: HashMap::new(),
            inherited: HashMap::from([(self.root, ids.into_iter().collect())]),
        });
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

    fn live_node_ancestors(&self, id: u64) -> Option<&AncestorIds> {
        self.nodes
            .get(&id)
            .filter(|entry| entry.weak.strong_count() > 0)
            .map(|entry| &entry.ancestor_ids)
    }

    fn live_group_ancestors(&self, gid: u64) -> Option<&AncestorIds> {
        self.groups
            .get(&gid)
            .filter(|entry| entry.liveness.strong_count() > 0)
            .map(|entry| &entry.ancestor_ids)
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
                    existing.ancestor_ids.merge(node.ancestor_ids);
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
                    existing.ancestor_ids.merge(group.ancestor_ids);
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
    let node = tracker.live_node_ancestors(node_id).cloned();
    let group = group_id.and_then(|gid| tracker.live_group_ancestors(gid).cloned());
    drop(tracker);
    node.iter()
        .chain(group.iter())
        .any(|ids| ids.any(|id| target_ids.contains(id)))
}

/// Capture direct edges before release_variables() mutates GradNode::inputs().
/// For a fresh graph this takes O(nodes + edges) time and space. Only partial
/// gradients through older consumed branches need to import historical IDs.
pub(super) fn precompute_topo_ancestors(topo: &[Tensor]) -> Arc<AncestorGraph> {
    let mut inputs = HashMap::with_capacity(topo.len());
    let mut groups = Vec::new();
    for node in topo {
        let Some(grad_fn) = node.grad_fn() else {
            continue;
        };
        if let Some((gid, _, _)) = grad_fn.multi_output_info() {
            groups.push((node.id(), gid));
        }
        let inp_ids = grad_fn
            .inputs()
            .into_iter()
            .filter(Tensor::requires_grad)
            .map(|t| t.id())
            .collect();
        inputs.insert(node.id(), inp_ids);
    }

    let mut seeds = Vec::new();
    {
        let tracker = consumed_graphs().lock().unwrap_or_else(|e| e.into_inner());
        for &id in inputs.keys() {
            if let Some(anc) = tracker.live_node_ancestors(id) {
                seeds.push((id, anc.clone()));
            }
        }
        for (id, gid) in groups {
            if let Some(anc) = tracker.live_group_ancestors(gid) {
                seeds.push((id, anc.clone()));
            }
        }
    }

    let mut merged = HashMap::new();
    for (id, anc) in seeds {
        anc.extend_set(merged.entry(id).or_default());
    }
    let inherited = merged
        .into_iter()
        .map(|(id, ids)| (id, ids.into_iter().collect()))
        .collect();
    Arc::new(AncestorGraph { inputs, inherited })
}

/// Builds a post-order topological sort of all `requires_grad` ancestors reachable from `roots`.
pub(super) fn build_topo_order_multi(roots: &[&Tensor]) -> Vec<Tensor> {
    let mut visited: HashSet<u64> = HashSet::new();
    let mut order: Vec<Tensor> = Vec::new();
    let mut stack: Vec<(Tensor, bool)> = Vec::with_capacity(roots.len() * 2);

    for &root in roots.iter().rev() {
        if !visited.contains(&root.id()) {
            stack.push((root.strip_edge_storage(), false));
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
                    stack.push((inp.strip_edge_storage(), false));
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

/// Accumulates a gradient into a leaf tensor's `.grad` slot while a live user handle exists,
/// then invokes any registered post-accumulate grad hooks.
pub(super) fn accumulate_leaf_grad(leaf: &Tensor, grad: Tensor) -> FireResult<()> {
    if !leaf.is_grad_owner_alive() {
        return Ok(());
    }
    let next = match leaf.grad() {
        Some(prev) => prev.add(&grad)?,
        None => grad,
    };
    if leaf.set_grad_if_owner_alive(next) {
        crate::hooks::run_post_accumulate_grad_hooks(leaf)?;
    }
    Ok(())
}

/// Accumulates a gradient into a non-leaf tensor's retained `.grad` slot while a live user
/// handle exists.
fn accumulate_retained_grad(tensor: &Tensor, grad: Tensor) -> FireResult<()> {
    if !tensor.is_grad_owner_alive() {
        return Ok(());
    }
    let next = match tensor.grad() {
        Some(prev) => prev.add(&grad)?,
        None => grad,
    };
    let _ = tensor.set_grad_if_owner_alive(next);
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
        Arc::default()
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
                        if !effective_retain {
                            grad_fn.release_variables();
                        }
                        continue;
                    }
                    let node_inputs = grad_fn.inputs();
                    let input_grads = grad_fn.backward_multi(&acc.slots)?;
                    drop(acc.slots);
                    (node_inputs, input_grads, acc.participating_nodes)
                } else {
                    let Some(grad_output) = maybe_grad else {
                        if !effective_retain {
                            grad_fn.release_variables();
                        }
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
                let group_ancestors = topo_ancestors.at(tensor_id);
                let multi_group = grad_fn
                    .multi_output_info()
                    .and_then(|(gid, _, _)| grad_fn.multi_output_liveness().map(|l| (gid, l)));
                grad_fn.release_variables();
                for (tid, gf) in consumed_targets {
                    let node_ancestors = topo_ancestors.at(tid);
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
            Arc::default()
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
                    if tensor.retains_grad() {
                        if let Some(ref g) = maybe_grad {
                            accumulate_retained_grad(&tensor, g.clone())?;
                        }
                    }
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
                                if !effective_retain {
                                    grad_fn.release_variables();
                                }
                                continue;
                            }
                            let inputs = grad_fn.inputs();
                            let input_grads = grad_fn.backward_multi(&acc.slots)?;
                            drop(acc.slots);
                            (inputs, input_grads, acc.participating_nodes)
                        } else {
                            let Some(grad_output) = maybe_grad else {
                                if !effective_retain {
                                    grad_fn.release_variables();
                                }
                                continue;
                            };
                            let inputs = grad_fn.inputs();
                            let input_grads = grad_fn.backward(&grad_output)?;
                            // Eagerly release this node's incoming gradient buffer and saved activations.
                            drop(grad_output);
                            (inputs, input_grads, vec![(tensor_id, Arc::clone(&grad_fn))])
                        };

                    if !effective_retain {
                        let group_ancestors = topo_ancestors.at(tensor_id);
                        let multi_group = grad_fn.multi_output_info().and_then(|(gid, _, _)| {
                            grad_fn.multi_output_liveness().map(|l| (gid, l))
                        });
                        grad_fn.release_variables();
                        for (tid, gf) in consumed_targets {
                            let node_ancestors = topo_ancestors.at(tid);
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
