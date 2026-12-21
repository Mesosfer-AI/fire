//! Joint forward+backward schedule compilation, differentiability propagation,
//! minimal activation-saving analysis, and linear-scan memory planning.

use fire_backend::{BinaryOp, ReduceOp, UnaryOp};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::fusion::optimize_graph;
use crate::ir::{norm_acc_dtype, IrGraph, IrNode, IrOp, ValueId};
use crate::ir_wave14::{FLEX_SCORE_MOD_CAUSAL, FLEX_SCORE_MOD_NOOP, FLEX_SCORE_MOD_SLIDING_WINDOW};
use crate::liveness::{plan_joint_intervals, JointInterval};

/// Compilation and joint forward+backward memory telemetry for [`CompiledTrainingGraph`].
#[derive(Debug, Clone)]
pub struct TrainingStepReport {
    pub fwd_nodes: usize,
    pub bwd_nodes: usize,
    pub fused_ops: usize,
    pub peak_planned_bytes: usize,
    pub naive_bytes: usize,
    pub saved_activation_count: usize,
}

/// One lowered reverse-mode step in the AOT backward schedule.
#[derive(Debug, Clone)]
pub(super) struct BwdStep {
    /// Forward SSA node being differentiated in this step.
    pub(super) fwd_id: ValueId,
    /// Saved forward SSA value ids whose final backward consumer is this step
    /// (dropped immediately after this step completes).
    pub(super) release_fwd_ids: Vec<ValueId>,
}

/// Precompiled joint forward+backward training graph with minimal activation saving and
/// eager liveness-driven release of dead activations and intermediate gradients.
#[derive(Debug, Clone)]
pub struct CompiledTrainingGraph {
    pub(super) fwd_graph: IrGraph,
    /// Boolean mask of length `fwd_graph.num_inputs()` marking requested parameter/input gradients.
    pub(super) needs_input_grad: Vec<bool>,
    /// Boolean mask of length `fwd_graph.nodes.len()` marking values that depend on any grad input.
    pub(super) val_needs_grad: Vec<bool>,
    /// Boolean mask of length `fwd_graph.nodes.len()` marking nodes that must save an auxiliary
    /// forward buffer (`z` pre-activation for `MatmulEpilogue`, or `lse` for `Sdpa`).
    pub(super) save_aux: Vec<bool>,
    /// Ordered list of non-input forward SSA value ids retained across the fwd->bwd boundary.
    saved_activation_ids: Vec<ValueId>,
    /// Forward intermediates released immediately after forward step `i` (never saved for bwd).
    pub(super) fwd_release_after_step: Vec<Vec<ValueId>>,
    /// Reverse-topological backward steps lowered from active differentiable forward nodes.
    pub(super) bwd_steps: Vec<BwdStep>,
    pub(super) report: TrainingStepReport,
}

/// Compiles a forward [`IrGraph`] and list of differentiable positional input indices
/// (`grad_input_indices`) into an optimized joint forward+backward [`CompiledTrainingGraph`].
pub fn compile_training_graph(
    fwd_graph: IrGraph,
    grad_input_indices: Vec<usize>,
) -> FireResult<CompiledTrainingGraph> {
    CompiledTrainingGraph::compile(fwd_graph, grad_input_indices)
}

impl CompiledTrainingGraph {
    /// Compiles a forward [`IrGraph`] and `grad_input_indices` into an AOT training plan.
    pub fn compile(fwd_graph: IrGraph, grad_input_indices: Vec<usize>) -> FireResult<Self> {
        let num_inputs = fwd_graph.num_inputs();
        let mut needs_input_grad = vec![false; num_inputs];
        for &idx in &grad_input_indices {
            if idx >= num_inputs {
                return Err(FireError::OutOfBounds(format!(
                    "grad_input_indices contains {idx}, but graph only has {num_inputs} inputs"
                )));
            }
            needs_input_grad[idx] = true;
        }

        // 1. Run full forward fusion (`MatmulEpilogue` + `FusedChain`).
        let (opt_graph, fused_ops) = optimize_graph(fwd_graph);
        let fwd_n = opt_graph.nodes.len();
        let loss_id = opt_graph.output();
        let loss_node = opt_graph.node(loss_id).ok_or_else(|| {
            FireError::InvalidArgument(format!("Loss ValueId {loss_id} out of bounds"))
        })?;
        if loss_node.shape.numel() != 1 {
            return Err(FireError::InvalidArgument(format!(
                "compile_training_graph requires a scalar (1-element) loss output, got shape {}",
                loss_node.shape
            )));
        }
        if !loss_node.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "compile_training_graph requires a floating-point loss output, got {}",
                loss_node.dtype
            )));
        }

        // Precompile any FusedChain kernels eagerly if input device metadata was recorded.
        if let Some(dev) = opt_graph.input_device(0) {
            for node in &opt_graph.nodes {
                if let IrOp::FusedChain { steps, inputs } = &node.op {
                    let _ = fire_backend::precompile_fused_pointwise(steps, inputs.len(), dev)?;
                }
            }
        }

        // 2. Forward differentiability propagation (`val_needs_grad`).
        let mut val_needs_grad = vec![false; fwd_n];
        for node in &opt_graph.nodes {
            val_needs_grad[node.id] = match &node.op {
                IrOp::Input(slot) => needs_input_grad[*slot] && node.dtype.is_floating_point(),
                IrOp::Embedding { weight, .. } => {
                    val_needs_grad[*weight] && node.dtype.is_floating_point()
                }
                IrOp::CrossEntropy { logits, .. } => {
                    val_needs_grad[*logits] && node.dtype.is_floating_point()
                }
                IrOp::BatchNorm2d {
                    input,
                    weight,
                    bias,
                    ..
                } => {
                    (val_needs_grad[*input]
                        || weight.is_some_and(|w| val_needs_grad[w])
                        || bias.is_some_and(|b| val_needs_grad[b]))
                        && node.dtype.is_floating_point()
                }
                IrOp::Where { x, y, .. } => {
                    (val_needs_grad[*x] || val_needs_grad[*y]) && node.dtype.is_floating_point()
                }
                IrOp::Gather { input, .. } | IrOp::IndexSelect { input, .. } => {
                    val_needs_grad[*input] && node.dtype.is_floating_point()
                }
                _ => {
                    if let Some(wave14_need) = val_needs_grad_override(node, &val_needs_grad) {
                        wave14_need
                    } else {
                        let mut any_diff = false;
                        node.for_each_operand(|dep| {
                            if dep < fwd_n && val_needs_grad[dep] {
                                any_diff = true;
                            }
                        });
                        any_diff && node.dtype.is_floating_point()
                    }
                }
            };
        }

        // 3. Backward reachability from `loss_id` to find active backward nodes.
        let mut reaches_loss = vec![false; fwd_n];
        reaches_loss[loss_id] = true;
        for id in (0..fwd_n).rev() {
            if !reaches_loss[id] {
                continue;
            }
            opt_graph.nodes[id].for_each_operand(|dep| {
                if dep < fwd_n {
                    reaches_loss[dep] = true;
                }
            });
        }

        // Collect lowered backward steps in reverse topological order (excluding leaf inputs).
        let mut bwd_fwd_ids: Vec<ValueId> = Vec::new();
        let mut bwd_step_of: Vec<Option<usize>> = vec![None; fwd_n];
        for id in (0..fwd_n).rev() {
            if reaches_loss[id] && val_needs_grad[id] && !opt_graph.nodes[id].is_input() {
                let bwd_idx = bwd_fwd_ids.len();
                bwd_step_of[id] = Some(bwd_idx);
                bwd_fwd_ids.push(id);
            }
        }
        let bwd_n = bwd_fwd_ids.len();

        // 4. Determine minimal saved forward activations and auxiliary buffers per backward step.
        let mut save_aux = vec![false; fwd_n];
        let mut bwd_reads: Vec<Vec<ValueId>> = Vec::with_capacity(bwd_n);
        let mut is_saved_for_bwd = vec![false; fwd_n];

        for &fwd_id in &bwd_fwd_ids {
            let (reads, needs_aux) =
                required_saved_for_op(fwd_id, &opt_graph.nodes[fwd_id].op, &val_needs_grad);
            if needs_aux {
                save_aux[fwd_id] = true;
            }
            for &r in &reads {
                if r < fwd_n {
                    is_saved_for_bwd[r] = true;
                }
            }
            bwd_reads.push(reads);
        }

        // 5. Compute unified forward+backward last-use timeline (`0..fwd_n` forward, `fwd_n..fwd_n+bwd_n` bwd).
        let total_steps = fwd_n + bwd_n;
        let mut last_use = vec![0usize; fwd_n];
        for node in &opt_graph.nodes {
            last_use[node.id] = node.id;
        }
        for node in &opt_graph.nodes {
            let step = node.id;
            node.for_each_operand(|dep| {
                if dep < fwd_n && step > last_use[dep] {
                    last_use[dep] = step;
                }
            });
        }
        for (bwd_idx, reads) in bwd_reads.iter().enumerate() {
            let step = fwd_n + bwd_idx;
            for &dep in reads {
                if dep < fwd_n && step > last_use[dep] {
                    last_use[dep] = step;
                }
            }
        }
        // Keep scalar loss alive until the end so `run_step` returns it.
        last_use[loss_id] = total_steps;

        // Partition releases into forward-only early drops vs backward post-step drops.
        let mut fwd_release_after_step = vec![Vec::new(); fwd_n];
        let mut bwd_release_lists = vec![Vec::new(); bwd_n];
        let mut saved_activation_ids = Vec::new();
        let mut saved_aux_count = 0usize;

        for node in &opt_graph.nodes {
            if save_aux[node.id] {
                saved_aux_count += 1;
            }
            if node.is_input() {
                continue;
            }
            if is_saved_for_bwd[node.id] {
                saved_activation_ids.push(node.id);
            }
            let end = last_use[node.id];
            if node.id != loss_id {
                if end < fwd_n {
                    fwd_release_after_step[end].push(node.id);
                } else if end < total_steps {
                    bwd_release_lists[end - fwd_n].push(node.id);
                }
            }
        }

        let bwd_steps: Vec<BwdStep> = bwd_fwd_ids
            .iter()
            .zip(bwd_release_lists)
            .map(|(&fwd_id, release_fwd_ids)| BwdStep {
                fwd_id,
                release_fwd_ids,
            })
            .collect();

        // 6. Joint forward+backward linear-scan memory planning over exact activation + grad intervals.
        let mut joint_intervals = Vec::new();

        // Forward non-input intermediate intervals + saved aux buffers (`z` or `lse`).
        for node in &opt_graph.nodes {
            if !node.is_input() {
                joint_intervals.push(JointInterval {
                    birth_idx: node.id,
                    last_use_idx: last_use[node.id],
                    shape: node.shape.clone(),
                    dtype: node.dtype,
                });
            }
            if save_aux[node.id] {
                let aux_end = bwd_step_of[node.id].map_or(total_steps, |b_idx| fwd_n + b_idx);
                let (aux_shape, aux_dtype) = aux_buffer_spec(node);
                joint_intervals.push(JointInterval {
                    birth_idx: node.id,
                    last_use_idx: aux_end,
                    shape: aux_shape,
                    dtype: aux_dtype,
                });
            }
        }

        // Backward gradient intervals: for every differentiable forward node `dep`, its gradient
        // is born at the earliest backward step that writes into `grad_env[dep]` and lives until
        // either `bwd_step_of[dep]` consumes it (intermediate) or `total_steps` (input leaf).
        let mut grad_birth: Vec<Option<usize>> = vec![None; fwd_n];
        if val_needs_grad[loss_id] {
            grad_birth[loss_id] = Some(fwd_n);
        }
        for (bwd_idx, &fwd_id) in bwd_fwd_ids.iter().enumerate() {
            let step = fwd_n + bwd_idx;
            opt_graph.nodes[fwd_id].for_each_operand(|dep| {
                if dep < fwd_n && val_needs_grad[dep] {
                    match grad_birth[dep] {
                        Some(prev) if prev <= step => {}
                        _ => grad_birth[dep] = Some(step),
                    }
                }
            });
        }
        for (id, &maybe_birth) in grad_birth.iter().enumerate() {
            let Some(birth) = maybe_birth else {
                continue;
            };
            let end = if opt_graph.nodes[id].is_input() {
                total_steps
            } else {
                bwd_step_of[id].map_or(total_steps, |b_idx| fwd_n + b_idx)
            };
            joint_intervals.push(JointInterval {
                birth_idx: birth,
                last_use_idx: end.max(birth),
                shape: opt_graph.nodes[id].shape.clone(),
                dtype: opt_graph.nodes[id].dtype,
            });
        }

        let mem_stats = plan_joint_intervals(&joint_intervals);
        let fwd_op_count = opt_graph.nodes.iter().filter(|n| !n.is_input()).count();
        let report = TrainingStepReport {
            fwd_nodes: fwd_op_count,
            bwd_nodes: bwd_n,
            fused_ops,
            peak_planned_bytes: mem_stats.planned_peak_bytes,
            naive_bytes: mem_stats.unplanned_bytes,
            saved_activation_count: saved_activation_ids.len() + saved_aux_count,
        };

        Ok(Self {
            fwd_graph: opt_graph,
            needs_input_grad,
            val_needs_grad,
            save_aux,
            saved_activation_ids,
            fwd_release_after_step,
            bwd_steps,
            report,
        })
    }

    /// Returns static compilation, fusion, saved-activation, and joint memory planning telemetry.
    #[inline]
    pub fn report(&self) -> &TrainingStepReport {
        &self.report
    }

    /// Returns the optimized forward SSA graph executed during training steps.
    #[inline]
    pub fn forward_graph(&self) -> &IrGraph {
        &self.fwd_graph
    }

    /// Returns non-input forward SSA value ids retained across the forward-to-backward boundary.
    #[inline]
    pub fn saved_activation_ids(&self) -> &[ValueId] {
        &self.saved_activation_ids
    }
}

/// Returns `(forward_ids_to_save, needs_auxiliary_saved_tensor)` for one active backward node.
fn required_saved_for_op(
    node_id: ValueId,
    op: &IrOp,
    val_needs_grad: &[bool],
) -> (Vec<ValueId>, bool) {
    match op {
        IrOp::Input(_)
        | IrOp::Reshape { .. }
        | IrOp::Transpose { .. }
        | IrOp::Permute { .. }
        | IrOp::Slice { .. }
        | IrOp::Select { .. }
        | IrOp::Unsqueeze { .. }
        | IrOp::Squeeze { .. }
        | IrOp::Cat { .. }
        | IrOp::Stack { .. }
        | IrOp::Interpolate { .. } => (Vec::new(), false),
        IrOp::Unary { op, x } => {
            if unary_saves_output(*op) {
                (vec![node_id], false)
            } else if unary_saves_input(*op) {
                (vec![*x], false)
            } else {
                (Vec::new(), false)
            }
        }
        IrOp::Binary { op, a, b } => {
            let need_a = val_needs_grad[*a];
            let need_b = val_needs_grad[*b];
            let mut saved = Vec::new();
            if binary_needs_a(*op, need_a, need_b) {
                saved.push(*a);
            }
            if binary_needs_b(*op, need_a, need_b) && !saved.contains(b) {
                saved.push(*b);
            }
            (saved, false)
        }
        IrOp::FusedChain { inputs, .. } => {
            let mut saved = Vec::with_capacity(inputs.len());
            for &id in inputs {
                if !saved.contains(&id) {
                    saved.push(id);
                }
            }
            (saved, false)
        }
        IrOp::Matmul { a, b } => {
            let mut saved = Vec::new();
            if val_needs_grad[*b] {
                saved.push(*a);
            }
            if val_needs_grad[*a] && !saved.contains(b) {
                saved.push(*b);
            }
            (saved, false)
        }
        IrOp::MatmulEpilogue {
            lhs,
            rhs,
            activation,
            ..
        } => {
            let mut saved = Vec::new();
            if val_needs_grad[*rhs] {
                saved.push(*lhs);
            }
            if val_needs_grad[*lhs] && !saved.contains(rhs) {
                saved.push(*rhs);
            }
            let mut need_aux = false;
            if let Some(act) = activation {
                if unary_saves_output(*act) {
                    saved.push(node_id);
                } else if unary_saves_input(*act) {
                    need_aux = true;
                }
            }
            (saved, need_aux)
        }
        IrOp::RmsNorm { x, weight, .. } => {
            let mut saved = vec![*x];
            if !saved.contains(weight) {
                saved.push(*weight);
            }
            (saved, false)
        }
        IrOp::LayerNorm { input, weight, .. } => {
            let mut saved = vec![*input];
            if !saved.contains(weight) {
                saved.push(*weight);
            }
            (saved, false)
        }
        IrOp::Softmax { .. } => (vec![node_id], false),
        IrOp::Reduce { op, input, .. } => match op {
            ReduceOp::Sum | ReduceOp::Mean => (Vec::new(), false),
            ReduceOp::Var => (vec![*input], false),
            ReduceOp::Max => (vec![*input, node_id], false),
        },
        IrOp::Embedding { indices, .. } => (vec![*indices], false),
        IrOp::Sdpa { q, k, v, .. } => {
            let mut saved = vec![*q];
            for &id in &[*k, *v, node_id] {
                if !saved.contains(&id) {
                    saved.push(id);
                }
            }
            (saved, true)
        }
        IrOp::CrossEntropy { logits, targets } => {
            let mut saved = vec![*logits];
            if !saved.contains(targets) {
                saved.push(*targets);
            }
            (saved, false)
        }
        IrOp::Conv1d { input, weight, .. }
        | IrOp::Conv2d { input, weight, .. }
        | IrOp::Conv3d { input, weight, .. } => {
            let mut saved = vec![*input];
            if !saved.contains(weight) {
                saved.push(*weight);
            }
            (saved, false)
        }
        IrOp::MaxPool2d { .. } => (Vec::new(), true),
        IrOp::AvgPool2d { .. } | IrOp::AdaptiveAvgPool2d { .. } | IrOp::Pad { .. } => {
            (Vec::new(), false)
        }
        IrOp::BatchNorm2d {
            input,
            weight,
            running_mean,
            running_var,
            training,
            ..
        } => {
            let need_x = val_needs_grad[*input];
            let need_w = weight.is_some_and(|w| val_needs_grad[w]);
            let mut saved = Vec::new();
            if need_x || need_w {
                saved.push(*input);
                if need_x {
                    if let Some(w) = *weight {
                        if !saved.contains(&w) {
                            saved.push(w);
                        }
                    }
                }
                if !*training {
                    if let Some(rm) = *running_mean {
                        if !saved.contains(&rm) {
                            saved.push(rm);
                        }
                    }
                    if let Some(rv) = *running_var {
                        if !saved.contains(&rv) {
                            saved.push(rv);
                        }
                    }
                }
            }
            (saved, false)
        }
        IrOp::GroupNorm { input, weight, .. } => {
            let need_x = val_needs_grad[*input];
            let need_w = weight.is_some_and(|w| val_needs_grad[w]);
            let mut saved = Vec::new();
            if need_x || need_w {
                saved.push(*input);
                if need_x {
                    if let Some(w) = *weight {
                        if !saved.contains(&w) {
                            saved.push(w);
                        }
                    }
                }
            }
            (saved, false)
        }
        IrOp::Clamp { input, .. } => (vec![*input], false),
        IrOp::Where { condition, .. } => (vec![*condition], false),
        IrOp::Gather { index, .. } | IrOp::IndexSelect { index, .. } => (vec![*index], false),
        IrOp::LeakyRelu { x, .. }
        | IrOp::Elu { x, .. }
        | IrOp::Selu { x }
        | IrOp::Mish { x }
        | IrOp::Hardswish { x }
        | IrOp::Hardsigmoid { x }
        | IrOp::Softplus { x, .. } => (vec![*x], false),
        IrOp::MseLoss { input, target } => {
            let mut saved = vec![*input];
            if !saved.contains(target) {
                saved.push(*target);
            }
            (saved, false)
        }
        IrOp::BceWithLogitsLoss { input, target } => {
            let mut saved = vec![*input];
            if val_needs_grad[*input] && !saved.contains(target) {
                saved.push(*target);
            }
            (saved, false)
        }
        IrOp::KlDivLoss { input, target, .. } => {
            let mut saved = vec![*target];
            if val_needs_grad[*target] && !saved.contains(input) {
                saved.push(*input);
            }
            (saved, false)
        }
        IrOp::LogSoftmax { .. } => (vec![node_id], false),
        IrOp::LogSumExp { input, .. } | IrOp::Amax { input, .. } | IrOp::Amin { input, .. } => {
            (vec![*input, node_id], false)
        }
        IrOp::GridSample { input, grid, .. } => {
            let mut saved = vec![*input];
            if !saved.contains(grid) {
                saved.push(*grid);
            }
            (saved, false)
        }
        IrOp::Addcmul {
            tensor1, tensor2, ..
        } => {
            let mut saved = Vec::new();
            if val_needs_grad[*tensor2] {
                saved.push(*tensor1);
            }
            if val_needs_grad[*tensor1] && !saved.contains(tensor2) {
                saved.push(*tensor2);
            }
            (saved, false)
        }
        other => required_saved_for_ext_op(node_id, other, val_needs_grad)
            .unwrap_or_else(|| (Vec::new(), false)),
    }
}

/// Computes `(shape, dtype)` for an auxiliary forward buffer saved for backward.
fn aux_buffer_spec(node: &IrNode) -> (Shape, DType) {
    if let Some(spec) = ext_aux_buffer_spec(node) {
        return spec;
    }
    match &node.op {
        IrOp::Sdpa { .. } if node.shape.rank() == 4 => (
            Shape::new(&[
                node.shape.dims()[0],
                node.shape.dims()[1],
                node.shape.dims()[2],
            ]),
            DType::F32,
        ),
        IrOp::MaxPool2d { .. } => (node.shape.clone(), DType::I32),
        _ => (node.shape.clone(), node.dtype),
    }
}

#[inline]
pub(super) fn unary_saves_output(op: UnaryOp) -> bool {
    matches!(
        op,
        UnaryOp::Exp
            | UnaryOp::Sqrt
            | UnaryOp::Rsqrt
            | UnaryOp::Tanh
            | UnaryOp::Sigmoid
            | UnaryOp::Reciprocal
            | UnaryOp::Relu
    )
}

#[inline]
pub(super) fn unary_saves_input(op: UnaryOp) -> bool {
    matches!(
        op,
        UnaryOp::Abs
            | UnaryOp::Log
            | UnaryOp::Silu
            | UnaryOp::Gelu
            | UnaryOp::Sin
            | UnaryOp::Cos
            | UnaryOp::Square
            | UnaryOp::Asin
            | UnaryOp::Acos
            | UnaryOp::Atan
            | UnaryOp::Sinh
            | UnaryOp::Cosh
            | UnaryOp::Erf
            | UnaryOp::Erfc
            | UnaryOp::Expm1
            | UnaryOp::Log1p
            | UnaryOp::Acosh
            | UnaryOp::Asinh
            | UnaryOp::Atanh
    )
}

#[inline]
pub(super) fn binary_needs_a(op: BinaryOp, _need_a: bool, need_b: bool) -> bool {
    match op {
        BinaryOp::Add | BinaryOp::Sub => false,
        BinaryOp::Mul | BinaryOp::Div => need_b,
        BinaryOp::Maximum | BinaryOp::Minimum => true,
    }
}

#[inline]
pub(super) fn binary_needs_b(op: BinaryOp, need_a: bool, need_b: bool) -> bool {
    match op {
        BinaryOp::Add | BinaryOp::Sub => false,
        BinaryOp::Mul => need_a,
        BinaryOp::Div => need_a || need_b,
        BinaryOp::Maximum | BinaryOp::Minimum => true,
    }
}

#[inline]
fn push_unique(vec: &mut Vec<ValueId>, id: ValueId) {
    if !vec.contains(&id) {
        vec.push(id);
    }
}

/// Forward differentiability override for Wave 14 ops that accept non-differentiable
/// index/offset/target/mask operands (`GroupedMm`, `ScaledGroupedMm`, `LinearCrossEntropy`,
/// `ScatterAdd`, `MaskedFill`). Returns `None` for all other ops.
fn val_needs_grad_override(node: &IrNode, val_needs_grad: &[bool]) -> Option<bool> {
    let float_out = node.dtype.is_floating_point();
    match &node.op {
        IrOp::GroupedMm { a, b, bias, .. } => Some(
            (val_needs_grad[*a] || val_needs_grad[*b] || bias.is_some_and(|bi| val_needs_grad[bi]))
                && float_out,
        ),
        IrOp::ScaledGroupedMm {
            a,
            b,
            scale_a,
            scale_b,
            bias,
            ..
        } => Some(
            (val_needs_grad[*a]
                || val_needs_grad[*b]
                || val_needs_grad[*scale_a]
                || val_needs_grad[*scale_b]
                || bias.is_some_and(|bi| val_needs_grad[bi]))
                && float_out,
        ),
        IrOp::LinearCrossEntropy {
            hidden,
            weight,
            bias,
            ..
        } => Some(
            (val_needs_grad[*hidden]
                || val_needs_grad[*weight]
                || bias.is_some_and(|bi| val_needs_grad[bi]))
                && float_out,
        ),
        IrOp::ScatterAdd { input, src, .. } => {
            Some((val_needs_grad[*input] || val_needs_grad[*src]) && float_out)
        }
        IrOp::MaskedFill { input, .. } => Some(val_needs_grad[*input] && float_out),
        _ => None,
    }
}

/// Returns `(forward_ids_to_save, needs_auxiliary_saved_tensor)` for any Wave 14 [`IrOp`],
/// or `None` if `op` is not a Wave 14 op.
fn required_saved_for_ext_op(
    node_id: ValueId,
    op: &IrOp,
    val_needs_grad: &[bool],
) -> Option<(Vec<ValueId>, bool)> {
    let spec = match op {
        IrOp::GroupedMm { a, b, offs, .. } => {
            let mut saved = vec![*a];
            push_unique(&mut saved, *b);
            if let Some(o) = *offs {
                push_unique(&mut saved, o);
            }
            (saved, false)
        }
        IrOp::ScaledGroupedMm {
            a,
            b,
            scale_a,
            scale_b,
            offs,
            bias,
        } => {
            let mut saved = vec![*a];
            push_unique(&mut saved, *b);
            push_unique(&mut saved, *scale_a);
            push_unique(&mut saved, *scale_b);
            if let Some(o) = *offs {
                push_unique(&mut saved, o);
            }
            if let Some(bi) = *bias {
                push_unique(&mut saved, bi);
            }
            (saved, false)
        }
        IrOp::RoPE { x, cos, sin } => {
            let mut saved = Vec::new();
            if val_needs_grad[*x] {
                push_unique(&mut saved, *cos);
                push_unique(&mut saved, *sin);
            }
            if val_needs_grad[*cos] || val_needs_grad[*sin] {
                push_unique(&mut saved, *x);
            }
            (saved, false)
        }
        IrOp::LinearCrossEntropy {
            hidden,
            weight,
            bias,
            targets,
            ..
        } => {
            let mut saved = vec![*hidden];
            push_unique(&mut saved, *weight);
            if let Some(bi) = *bias {
                push_unique(&mut saved, bi);
            }
            push_unique(&mut saved, *targets);
            (saved, false)
        }
        IrOp::FlexAttention {
            q,
            k,
            v,
            score_mod_code,
            ..
        } => {
            let uses_sdpa_aux = matches!(
                *score_mod_code,
                FLEX_SCORE_MOD_NOOP | FLEX_SCORE_MOD_CAUSAL | FLEX_SCORE_MOD_SLIDING_WINDOW
            );
            let mut saved = vec![*q];
            push_unique(&mut saved, *k);
            push_unique(&mut saved, *v);
            if uses_sdpa_aux {
                push_unique(&mut saved, node_id);
            }
            (saved, uses_sdpa_aux)
        }
        IrOp::ConvTranspose1d { input, weight, .. }
        | IrOp::ConvTranspose2d { input, weight, .. }
        | IrOp::ConvTranspose3d { input, weight, .. } => {
            let mut saved = vec![*input];
            push_unique(&mut saved, *weight);
            (saved, false)
        }
        IrOp::InstanceNorm { input, weight, .. } => {
            let need_x = val_needs_grad[*input];
            let need_w = weight.is_some_and(|w| val_needs_grad[w]);
            let mut saved = Vec::new();
            if need_x || need_w {
                saved.push(*input);
                if need_x {
                    if let Some(w) = *weight {
                        push_unique(&mut saved, w);
                    }
                }
            }
            (saved, false)
        }
        IrOp::AdaptiveMaxPool2d { .. } | IrOp::Topk { .. } => (Vec::new(), true),
        IrOp::AffineGrid { .. }
        | IrOp::Unfold { .. }
        | IrOp::Cumsum { .. }
        | IrOp::Triu { .. }
        | IrOp::Tril { .. }
        | IrOp::Roll { .. }
        | IrOp::Flip { .. }
        | IrOp::RepeatInterleave { .. } => (Vec::new(), false),
        IrOp::Cdist { x1, x2, .. } => {
            let mut saved = vec![*x1];
            push_unique(&mut saved, *x2);
            push_unique(&mut saved, node_id);
            (saved, false)
        }
        IrOp::Kron { a, b } => {
            let mut saved = Vec::new();
            if val_needs_grad[*a] {
                push_unique(&mut saved, *b);
            }
            if val_needs_grad[*b] {
                push_unique(&mut saved, *a);
            }
            (saved, false)
        }
        IrOp::ScatterAdd { index, src, .. } => {
            if val_needs_grad[*src] {
                (vec![*index], false)
            } else {
                (Vec::new(), false)
            }
        }
        IrOp::MaskedFill { mask, .. } => (vec![*mask], false),
        IrOp::Addcdiv {
            tensor1, tensor2, ..
        } => {
            let mut saved = Vec::new();
            if val_needs_grad[*tensor2] {
                push_unique(&mut saved, *tensor1);
                push_unique(&mut saved, *tensor2);
            } else if val_needs_grad[*tensor1] {
                push_unique(&mut saved, *tensor2);
            }
            (saved, false)
        }
        _ => return None,
    };
    Some(spec)
}

/// Computes `(shape, dtype)` for auxiliary forward buffers saved by Wave 14 ops
/// (`FlexAttention` LSE, `AdaptiveMaxPool2d` argmax indices, `Topk` indices).
pub(super) fn ext_aux_buffer_spec(node: &IrNode) -> Option<(Shape, DType)> {
    match &node.op {
        IrOp::FlexAttention { .. } if node.shape.rank() == 4 => Some((
            Shape::new(&[
                node.shape.dims()[0],
                node.shape.dims()[1],
                node.shape.dims()[2],
            ]),
            norm_acc_dtype(node.dtype),
        )),
        IrOp::AdaptiveMaxPool2d { .. } | IrOp::Topk { .. } => {
            Some((node.shape.clone(), DType::I32))
        }
        _ => None,
    }
}
