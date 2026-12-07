//! Graph operator fusion passes: Matmul Epilogue Fusion and Pointwise Chain Fusion.
//!
//! 1. **Matmul Epilogue Fusion** collapses `Matmul(lhs, rhs) -> Add(_, bias) -> optional Unary(act)`
//!    (and `Matmul(lhs, rhs) -> Unary(act)`) single-consumer sequences into a single
//!    `IrOp::MatmulEpilogue` node.
//! 2. **Pointwise Chain Fusion** collapses linear chains of single-consumer same-shape `F32`
//!    `IrOp::Unary` and `IrOp::Binary` nodes into a single `IrOp::FusedChain`, eliminating
//!    intermediate tensor allocations and memory round-trips.

use fire_backend::{BinaryOp, FusedStep};
use fire_types::{DType, Shape};

use crate::ir::{IrGraph, IrNode, IrOp, ValueId};

/// In-flight pointwise chain buffered until consumed by a non-fusible op or fan-out boundary.
struct PendingChain {
    steps: Vec<FusedStep>,
    /// External inputs already mapped to new [`ValueId`]s in the optimized graph.
    inputs: Vec<ValueId>,
    /// Number of pointwise ops folded into this chain.
    op_count: usize,
    /// Single-op fallback if the chain never fuses with a second op.
    single_op: Option<IrOp>,
    shape: Shape,
    dtype: DType,
}

impl PendingChain {
    fn intern_input(&mut self, new_val: ValueId) -> usize {
        if let Some(pos) = self.inputs.iter().position(|&id| id == new_val) {
            pos
        } else {
            let pos = self.inputs.len();
            self.inputs.push(new_val);
            pos
        }
    }
}

/// Optimizes an [`IrGraph`] by running Matmul Epilogue Fusion followed by Pointwise Chain Fusion.
///
/// Returns `(optimized_graph, fused_ops_count)` where `fused_ops_count` counts both fused
/// `IrOp::MatmulEpilogue` nodes and multi-op `IrOp::FusedChain` nodes.
pub fn optimize_graph(graph: IrGraph) -> (IrGraph, usize) {
    let (after_epilogue, epilogue_fusions) = fuse_matmul_epilogues(graph);
    let (after_pointwise, pointwise_fusions) = fuse_pointwise_chains(after_epilogue);
    (after_pointwise, epilogue_fusions + pointwise_fusions)
}

/// Pass 1: Fuses `Matmul -> single-use Add(bias) -> optional single-use Unary(act)` and
/// `Matmul -> single-use Unary(act)` into `IrOp::MatmulEpilogue`.
fn fuse_matmul_epilogues(graph: IrGraph) -> (IrGraph, usize) {
    let n = graph.nodes.len();
    let mut use_count = vec![0usize; n];
    for node in &graph.nodes {
        node.for_each_operand(|dep| {
            if dep < n {
                use_count[dep] += 1;
            }
        });
    }

    let mut is_output = vec![false; n];
    for &out_id in graph.outputs() {
        if out_id < n {
            is_output[out_id] = true;
        }
    }

    let mut sole_consumer: Vec<Option<usize>> = vec![None; n];
    for node in &graph.nodes {
        node.for_each_operand(|dep| {
            if dep < n && use_count[dep] == 1 && !is_output[dep] {
                sole_consumer[dep] = Some(node.id);
            }
        });
    }

    let mut skip = vec![false; n];
    let mut replace: Vec<Option<IrOp>> = vec![None; n];
    let mut epilogue_fusions = 0usize;

    for m in 0..n {
        if skip[m] || replace[m].is_some() {
            continue;
        }
        match &graph.nodes[m].op {
            IrOp::MatmulEpilogue {
                bias, activation, ..
            } => {
                if bias.is_some() || activation.is_some() {
                    epilogue_fusions += 1;
                }
            }
            IrOp::Matmul { a, b } => {
                let (lhs, rhs) = (*a, *b);
                if use_count[m] != 1 || is_output[m] {
                    continue;
                }
                let Some(c1) = sole_consumer[m] else {
                    continue;
                };
                if skip[c1] || replace[c1].is_some() {
                    continue;
                }

                let m_node = &graph.nodes[m];
                let c1_node = &graph.nodes[c1];

                match &c1_node.op {
                    IrOp::Binary {
                        op: BinaryOp::Add,
                        a: ba,
                        b: bb,
                    } if *ba == m || *bb == m => {
                        let bias_id = if *ba == m { *bb } else { *ba };
                        if bias_id == m
                            || skip[bias_id]
                            || c1_node.shape != m_node.shape
                            || c1_node.dtype != m_node.dtype
                            || graph.nodes[bias_id].dtype != m_node.dtype
                        {
                            continue;
                        }

                        // Check for trailing single-consumer activation: Matmul -> Add -> Unary.
                        let trailing_act = if use_count[c1] == 1 && !is_output[c1] {
                            sole_consumer[c1].and_then(|c2| {
                                if skip[c2] || replace[c2].is_some() {
                                    return None;
                                }
                                let c2_node = &graph.nodes[c2];
                                match &c2_node.op {
                                    IrOp::Unary { op: act, x }
                                        if *x == c1
                                            && c2_node.shape == c1_node.shape
                                            && c2_node.dtype == c1_node.dtype =>
                                    {
                                        Some((c2, *act))
                                    }
                                    _ => None,
                                }
                            })
                        } else {
                            None
                        };

                        if let Some((c2, act)) = trailing_act {
                            skip[m] = true;
                            skip[c1] = true;
                            replace[c2] = Some(IrOp::MatmulEpilogue {
                                lhs,
                                rhs,
                                bias: Some(bias_id),
                                activation: Some(act),
                            });
                            epilogue_fusions += 1;
                        } else {
                            skip[m] = true;
                            replace[c1] = Some(IrOp::MatmulEpilogue {
                                lhs,
                                rhs,
                                bias: Some(bias_id),
                                activation: None,
                            });
                            epilogue_fusions += 1;
                        }
                    }
                    IrOp::Unary { op: act, x } if *x == m => {
                        if c1_node.shape != m_node.shape || c1_node.dtype != m_node.dtype {
                            continue;
                        }
                        skip[m] = true;
                        replace[c1] = Some(IrOp::MatmulEpilogue {
                            lhs,
                            rhs,
                            bias: None,
                            activation: Some(*act),
                        });
                        epilogue_fusions += 1;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    // Fast path when no nodes were absorbed into a new MatmulEpilogue.
    if !skip.iter().any(|&s| s) {
        return (graph, epilogue_fusions);
    }

    let mut new_nodes = Vec::with_capacity(n);
    let mut new_input_ids = Vec::with_capacity(graph.input_ids.len());
    let mut remap = vec![0usize; n];

    for (old_id, node) in graph.nodes.iter().enumerate() {
        if skip[old_id] {
            continue;
        }
        let op_src = replace[old_id].as_ref().unwrap_or(&node.op);
        let mapped_op = remap_ir_op(op_src, |dep| remap[dep]);
        let new_id = new_nodes.len();
        if matches!(mapped_op, IrOp::Input(_)) {
            new_input_ids.push(new_id);
        }
        new_nodes.push(IrNode {
            id: new_id,
            op: mapped_op,
            shape: node.shape.clone(),
            dtype: node.dtype,
        });
        remap[old_id] = new_id;
    }

    let new_outputs: Vec<ValueId> = graph.outputs().iter().map(|&id| remap[id]).collect();
    let new_output = new_outputs
        .first()
        .copied()
        .unwrap_or_else(|| remap[graph.output]);

    let optimized = IrGraph {
        nodes: new_nodes,
        input_ids: new_input_ids,
        input_sym_shapes: graph.input_sym_shapes,
        input_devices: graph.input_devices,
        output: new_output,
        outputs: new_outputs,
    };
    (optimized, epilogue_fusions)
}

/// Pass 2: Fuses consecutive single-consumer same-shape `F32` pointwise ops into `FusedChain`.
fn fuse_pointwise_chains(graph: IrGraph) -> (IrGraph, usize) {
    let n = graph.nodes.len();
    let mut use_count = vec![0usize; n];
    for node in &graph.nodes {
        node.for_each_operand(|dep| {
            if dep < n {
                use_count[dep] += 1;
            }
        });
    }

    let mut is_output = vec![false; n];
    for &out_id in graph.outputs() {
        if out_id < n {
            is_output[out_id] = true;
        }
    }

    let mut emitter = FusionEmitter::new(n);

    for node in &graph.nodes {
        let id = node.id;
        let can_defer = use_count[id] == 1 && !is_output[id];

        match &node.op {
            IrOp::Input(slot) => {
                let new_id = emitter.push_node(IrOp::Input(*slot), node.shape.clone(), node.dtype);
                emitter.remap[id] = Some(new_id);
                emitter.new_input_ids.push(new_id);
            }
            IrOp::Unary { op, x } => {
                let can_fuse_self = node.dtype == DType::F32
                    && graph.nodes[*x].dtype == DType::F32
                    && graph.nodes[*x].shape == node.shape;

                if can_fuse_self {
                    let chain = if let Some(mut prev) =
                        emitter.take_matching_pending(*x, &node.shape, node.dtype)
                    {
                        prev.steps.push(FusedStep::Unary(*op));
                        prev.op_count += 1;
                        prev.single_op = None;
                        prev
                    } else {
                        let x_new = emitter.resolve_value(*x);
                        PendingChain {
                            steps: vec![FusedStep::LoadInput(0), FusedStep::Unary(*op)],
                            inputs: vec![x_new],
                            op_count: 1,
                            single_op: Some(IrOp::Unary { op: *op, x: x_new }),
                            shape: node.shape.clone(),
                            dtype: node.dtype,
                        }
                    };
                    emitter.place_or_flush(id, chain, can_defer);
                } else {
                    let x_new = emitter.resolve_value(*x);
                    let new_id = emitter.push_node(
                        IrOp::Unary { op: *op, x: x_new },
                        node.shape.clone(),
                        node.dtype,
                    );
                    emitter.remap[id] = Some(new_id);
                }
            }
            IrOp::Binary { op, a, b } => {
                let na = &graph.nodes[*a];
                let nb = &graph.nodes[*b];
                let same_shape_f32 = node.dtype == DType::F32
                    && na.dtype == DType::F32
                    && nb.dtype == DType::F32
                    && na.shape == node.shape
                    && nb.shape == node.shape;

                if same_shape_f32 {
                    let chain = if let Some(mut prev) =
                        emitter.take_matching_pending(*a, &node.shape, node.dtype)
                    {
                        let b_new = emitter.resolve_value(*b);
                        let b_slot = prev.intern_input(b_new);
                        prev.steps.push(FusedStep::BinaryWithInput(*op, b_slot));
                        prev.op_count += 1;
                        prev.single_op = None;
                        prev
                    } else if let Some(mut prev) = is_commutative(*op)
                        .then(|| emitter.take_matching_pending(*b, &node.shape, node.dtype))
                        .flatten()
                    {
                        let a_new = emitter.resolve_value(*a);
                        let a_slot = prev.intern_input(a_new);
                        prev.steps.push(FusedStep::BinaryWithInput(*op, a_slot));
                        prev.op_count += 1;
                        prev.single_op = None;
                        prev
                    } else {
                        let a_new = emitter.resolve_value(*a);
                        let b_new = emitter.resolve_value(*b);
                        let mut inputs = vec![a_new];
                        let b_slot = if b_new == a_new {
                            0
                        } else {
                            inputs.push(b_new);
                            1
                        };
                        PendingChain {
                            steps: vec![
                                FusedStep::LoadInput(0),
                                FusedStep::BinaryWithInput(*op, b_slot),
                            ],
                            inputs,
                            op_count: 1,
                            single_op: Some(IrOp::Binary {
                                op: *op,
                                a: a_new,
                                b: b_new,
                            }),
                            shape: node.shape.clone(),
                            dtype: node.dtype,
                        }
                    };
                    emitter.place_or_flush(id, chain, can_defer);
                } else {
                    let a_new = emitter.resolve_value(*a);
                    let b_new = emitter.resolve_value(*b);
                    let new_id = emitter.push_node(
                        IrOp::Binary {
                            op: *op,
                            a: a_new,
                            b: b_new,
                        },
                        node.shape.clone(),
                        node.dtype,
                    );
                    emitter.remap[id] = Some(new_id);
                }
            }
            IrOp::FusedChain { steps, inputs } => {
                let remapped: Vec<ValueId> = inputs
                    .iter()
                    .map(|&inp| emitter.resolve_value(inp))
                    .collect();
                let new_id = emitter.push_node(
                    IrOp::FusedChain {
                        steps: steps.clone(),
                        inputs: remapped,
                    },
                    node.shape.clone(),
                    node.dtype,
                );
                emitter.fused_groups += 1;
                emitter.remap[id] = Some(new_id);
            }
            other => {
                let mapped = remap_ir_op(other, |dep| emitter.resolve_value(dep));
                let new_id = emitter.push_node(mapped, node.shape.clone(), node.dtype);
                emitter.remap[id] = Some(new_id);
            }
        }
    }

    let new_outputs: Vec<ValueId> = graph
        .outputs()
        .iter()
        .map(|&id| emitter.resolve_value(id))
        .collect();
    let new_output = new_outputs
        .first()
        .copied()
        .unwrap_or_else(|| emitter.resolve_value(graph.output));

    let optimized = IrGraph {
        nodes: emitter.new_nodes,
        input_ids: emitter.new_input_ids,
        input_sym_shapes: graph.input_sym_shapes,
        input_devices: graph.input_devices,
        output: new_output,
        outputs: new_outputs,
    };
    (optimized, emitter.fused_groups)
}

fn remap_ir_op<F: FnMut(ValueId) -> ValueId>(op: &IrOp, mut map: F) -> IrOp {
    match op {
        IrOp::Input(slot) => IrOp::Input(*slot),
        IrOp::Unary { op, x } => IrOp::Unary {
            op: *op,
            x: map(*x),
        },
        IrOp::Binary { op, a, b } => IrOp::Binary {
            op: *op,
            a: map(*a),
            b: map(*b),
        },
        IrOp::FusedChain { steps, inputs } => IrOp::FusedChain {
            steps: steps.clone(),
            inputs: inputs.iter().map(|&id| map(id)).collect(),
        },
        IrOp::Matmul { a, b } => IrOp::Matmul {
            a: map(*a),
            b: map(*b),
        },
        IrOp::MatmulEpilogue {
            lhs,
            rhs,
            bias,
            activation,
        } => IrOp::MatmulEpilogue {
            lhs: map(*lhs),
            rhs: map(*rhs),
            bias: bias.map(&mut map),
            activation: *activation,
        },
        IrOp::RmsNorm { x, weight, eps } => IrOp::RmsNorm {
            x: map(*x),
            weight: map(*weight),
            eps: *eps,
        },
        IrOp::LayerNorm {
            input,
            weight,
            bias,
            eps,
        } => IrOp::LayerNorm {
            input: map(*input),
            weight: map(*weight),
            bias: map(*bias),
            eps: *eps,
        },
        IrOp::Softmax { x, dim } => IrOp::Softmax {
            x: map(*x),
            dim: *dim,
        },
        IrOp::Reshape {
            input,
            target_shape,
        } => IrOp::Reshape {
            input: map(*input),
            target_shape: target_shape.clone(),
        },
        IrOp::Transpose { input, dim0, dim1 } => IrOp::Transpose {
            input: map(*input),
            dim0: *dim0,
            dim1: *dim1,
        },
        IrOp::Reduce {
            op,
            input,
            dims,
            keepdim,
        } => IrOp::Reduce {
            op: *op,
            input: map(*input),
            dims: dims.clone(),
            keepdim: *keepdim,
        },
        IrOp::Embedding { weight, indices } => IrOp::Embedding {
            weight: map(*weight),
            indices: map(*indices),
        },
        IrOp::Sdpa {
            q,
            k,
            v,
            is_causal,
            enable_gqa,
        } => IrOp::Sdpa {
            q: map(*q),
            k: map(*k),
            v: map(*v),
            is_causal: *is_causal,
            enable_gqa: *enable_gqa,
        },
        IrOp::CrossEntropy { logits, targets } => IrOp::CrossEntropy {
            logits: map(*logits),
            targets: map(*targets),
        },
        IrOp::Conv1d {
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
        } => IrOp::Conv1d {
            input: map(*input),
            weight: map(*weight),
            bias: bias.map(&mut map),
            stride: *stride,
            padding: *padding,
            dilation: *dilation,
            groups: *groups,
        },
        IrOp::Conv2d {
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
        } => IrOp::Conv2d {
            input: map(*input),
            weight: map(*weight),
            bias: bias.map(&mut map),
            stride: *stride,
            padding: *padding,
            dilation: *dilation,
            groups: *groups,
        },
        IrOp::MaxPool2d {
            input,
            kernel_size,
            stride,
            padding,
        } => IrOp::MaxPool2d {
            input: map(*input),
            kernel_size: *kernel_size,
            stride: *stride,
            padding: *padding,
        },
        IrOp::AvgPool2d {
            input,
            kernel_size,
            stride,
            padding,
        } => IrOp::AvgPool2d {
            input: map(*input),
            kernel_size: *kernel_size,
            stride: *stride,
            padding: *padding,
        },
        IrOp::AdaptiveAvgPool2d { input, output_size } => IrOp::AdaptiveAvgPool2d {
            input: map(*input),
            output_size: *output_size,
        },
        IrOp::BatchNorm2d {
            input,
            weight,
            bias,
            running_mean,
            running_var,
            training,
            momentum,
            eps,
        } => IrOp::BatchNorm2d {
            input: map(*input),
            weight: weight.map(&mut map),
            bias: bias.map(&mut map),
            running_mean: running_mean.map(&mut map),
            running_var: running_var.map(&mut map),
            training: *training,
            momentum: *momentum,
            eps: *eps,
        },
        IrOp::GroupNorm {
            input,
            weight,
            bias,
            num_groups,
            eps,
        } => IrOp::GroupNorm {
            input: map(*input),
            weight: weight.map(&mut map),
            bias: bias.map(&mut map),
            num_groups: *num_groups,
            eps: *eps,
        },
        IrOp::Pad {
            input,
            pad,
            mode,
            value,
        } => IrOp::Pad {
            input: map(*input),
            pad: pad.clone(),
            mode: *mode,
            value: *value,
        },
        IrOp::Clamp { input, min, max } => IrOp::Clamp {
            input: map(*input),
            min: *min,
            max: *max,
        },
        IrOp::Where { condition, x, y } => IrOp::Where {
            condition: map(*condition),
            x: map(*x),
            y: map(*y),
        },
        IrOp::Gather { input, dim, index } => IrOp::Gather {
            input: map(*input),
            dim: *dim,
            index: map(*index),
        },
        IrOp::IndexSelect { input, dim, index } => IrOp::IndexSelect {
            input: map(*input),
            dim: *dim,
            index: map(*index),
        },
        IrOp::LeakyRelu { x, negative_slope } => IrOp::LeakyRelu {
            x: map(*x),
            negative_slope: *negative_slope,
        },
        IrOp::Elu { x, alpha } => IrOp::Elu {
            x: map(*x),
            alpha: *alpha,
        },
        IrOp::Selu { x } => IrOp::Selu { x: map(*x) },
        IrOp::Mish { x } => IrOp::Mish { x: map(*x) },
        IrOp::Hardswish { x } => IrOp::Hardswish { x: map(*x) },
        IrOp::Hardsigmoid { x } => IrOp::Hardsigmoid { x: map(*x) },
        IrOp::Softplus { x, beta, threshold } => IrOp::Softplus {
            x: map(*x),
            beta: *beta,
            threshold: *threshold,
        },
        IrOp::MseLoss { input, target } => IrOp::MseLoss {
            input: map(*input),
            target: map(*target),
        },
        IrOp::BceWithLogitsLoss { input, target } => IrOp::BceWithLogitsLoss {
            input: map(*input),
            target: map(*target),
        },
        IrOp::KlDivLoss {
            input,
            target,
            batchmean,
            log_target,
        } => IrOp::KlDivLoss {
            input: map(*input),
            target: map(*target),
            batchmean: *batchmean,
            log_target: *log_target,
        },
        IrOp::Permute { input, dims } => IrOp::Permute {
            input: map(*input),
            dims: dims.clone(),
        },
        IrOp::Slice {
            input,
            dim,
            start,
            end,
            step,
        } => IrOp::Slice {
            input: map(*input),
            dim: *dim,
            start: *start,
            end: *end,
            step: *step,
        },
        IrOp::Select { input, dim, index } => IrOp::Select {
            input: map(*input),
            dim: *dim,
            index: *index,
        },
        IrOp::Unsqueeze { input, dim } => IrOp::Unsqueeze {
            input: map(*input),
            dim: *dim,
        },
        IrOp::Squeeze { input, dim } => IrOp::Squeeze {
            input: map(*input),
            dim: *dim,
        },
        IrOp::Cat { inputs, dim } => IrOp::Cat {
            inputs: inputs.iter().map(|&id| map(id)).collect(),
            dim: *dim,
        },
        IrOp::Stack { inputs, dim } => IrOp::Stack {
            inputs: inputs.iter().map(|&id| map(id)).collect(),
            dim: *dim,
        },
        IrOp::LogSoftmax { input, dim } => IrOp::LogSoftmax {
            input: map(*input),
            dim: *dim,
        },
        IrOp::LogSumExp {
            input,
            dims,
            keepdim,
        } => IrOp::LogSumExp {
            input: map(*input),
            dims: dims.clone(),
            keepdim: *keepdim,
        },
        IrOp::Amax {
            input,
            dims,
            keepdim,
        } => IrOp::Amax {
            input: map(*input),
            dims: dims.clone(),
            keepdim: *keepdim,
        },
        IrOp::Amin {
            input,
            dims,
            keepdim,
        } => IrOp::Amin {
            input: map(*input),
            dims: dims.clone(),
            keepdim: *keepdim,
        },
        IrOp::Conv3d {
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
        } => IrOp::Conv3d {
            input: map(*input),
            weight: map(*weight),
            bias: bias.map(&mut map),
            stride: *stride,
            padding: *padding,
            dilation: *dilation,
            groups: *groups,
        },
        IrOp::Interpolate {
            input,
            out_h,
            out_w,
            mode,
            align_corners,
        } => IrOp::Interpolate {
            input: map(*input),
            out_h: *out_h,
            out_w: *out_w,
            mode: *mode,
            align_corners: *align_corners,
        },
        IrOp::GridSample {
            input,
            grid,
            mode,
            padding_mode,
            align_corners,
        } => IrOp::GridSample {
            input: map(*input),
            grid: map(*grid),
            mode: *mode,
            padding_mode: *padding_mode,
            align_corners: *align_corners,
        },
        IrOp::Addcmul {
            input,
            tensor1,
            tensor2,
            value,
        } => IrOp::Addcmul {
            input: map(*input),
            tensor1: map(*tensor1),
            tensor2: map(*tensor2),
            value: *value,
        },
    }
}

#[inline]
fn is_commutative(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Add | BinaryOp::Mul | BinaryOp::Maximum | BinaryOp::Minimum
    )
}

struct FusionEmitter {
    new_nodes: Vec<IrNode>,
    new_input_ids: Vec<ValueId>,
    remap: Vec<Option<ValueId>>,
    pending: Vec<Option<PendingChain>>,
    fused_groups: usize,
}

impl FusionEmitter {
    fn new(orig_len: usize) -> Self {
        Self {
            new_nodes: Vec::with_capacity(orig_len),
            new_input_ids: Vec::new(),
            remap: vec![None; orig_len],
            pending: (0..orig_len).map(|_| None).collect(),
            fused_groups: 0,
        }
    }

    fn push_node(&mut self, op: IrOp, shape: Shape, dtype: DType) -> ValueId {
        let id = self.new_nodes.len();
        self.new_nodes.push(IrNode {
            id,
            op,
            shape,
            dtype,
        });
        id
    }

    fn has_matching_pending(&self, orig_id: ValueId, shape: &Shape, dtype: DType) -> bool {
        matches!(
            self.pending.get(orig_id).and_then(Option::as_ref),
            Some(c) if c.shape == *shape && c.dtype == dtype
        )
    }

    fn take_matching_pending(
        &mut self,
        orig_id: ValueId,
        shape: &Shape,
        dtype: DType,
    ) -> Option<PendingChain> {
        if self.has_matching_pending(orig_id, shape, dtype) {
            self.pending[orig_id].take()
        } else {
            None
        }
    }

    fn place_or_flush(&mut self, orig_id: ValueId, chain: PendingChain, can_defer: bool) {
        if can_defer {
            self.pending[orig_id] = Some(chain);
        } else {
            let new_id = self.emit_chain(chain);
            self.remap[orig_id] = Some(new_id);
        }
    }

    fn emit_chain(&mut self, chain: PendingChain) -> ValueId {
        if chain.op_count >= 2 {
            self.fused_groups += 1;
            self.push_node(
                IrOp::FusedChain {
                    steps: chain.steps,
                    inputs: chain.inputs,
                },
                chain.shape,
                chain.dtype,
            )
        } else if let Some(single) = chain.single_op {
            self.push_node(single, chain.shape, chain.dtype)
        } else {
            self.push_node(
                IrOp::FusedChain {
                    steps: chain.steps,
                    inputs: chain.inputs,
                },
                chain.shape,
                chain.dtype,
            )
        }
    }

    /// Resolves an original [`ValueId`] into its emitted [`ValueId`], flushing any deferred chain.
    fn resolve_value(&mut self, orig_id: ValueId) -> ValueId {
        if let Some(new_id) = self.remap[orig_id] {
            return new_id;
        }
        if let Some(chain) = self.pending[orig_id].take() {
            let new_id = self.emit_chain(chain);
            self.remap[orig_id] = Some(new_id);
            return new_id;
        }
        orig_id
    }
}
