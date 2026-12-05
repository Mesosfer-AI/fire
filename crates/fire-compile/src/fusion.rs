//! Pointwise operator fusion pass collapsing single-consumer same-shape chains.
//!
//! Collapses linear chains of `IrOp::Unary` and `IrOp::Binary` nodes (for example
//! `t0 = x * scale; t1 = t0 + bias; t2 = silu(t1); t3 = t2 + residual`) into a single
//! `IrOp::FusedChain`, eliminating intermediate tensor allocations and memory round-trips.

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

/// Optimizes an [`IrGraph`] by fusing consecutive single-consumer same-shape pointwise ops.
///
/// Returns `(optimized_graph, fused_groups)` where `fused_groups` is the number of
/// multi-op `IrOp::FusedChain` nodes emitted.
pub fn optimize_graph(graph: IrGraph) -> (IrGraph, usize) {
    let n = graph.nodes.len();
    let mut use_count = vec![0usize; n];
    for node in &graph.nodes {
        node.for_each_operand(|dep| {
            if dep < n {
                use_count[dep] += 1;
            }
        });
    }

    let mut emitter = FusionEmitter::new(n);

    for node in &graph.nodes {
        let id = node.id;
        let is_output = id == graph.output;
        let can_defer = use_count[id] == 1 && !is_output;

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
            IrOp::Matmul { a, b } => {
                let a_new = emitter.resolve_value(*a);
                let b_new = emitter.resolve_value(*b);
                let new_id = emitter.push_node(
                    IrOp::Matmul { a: a_new, b: b_new },
                    node.shape.clone(),
                    node.dtype,
                );
                emitter.remap[id] = Some(new_id);
            }
            IrOp::RmsNorm { x, weight, eps } => {
                let x_new = emitter.resolve_value(*x);
                let w_new = emitter.resolve_value(*weight);
                let new_id = emitter.push_node(
                    IrOp::RmsNorm {
                        x: x_new,
                        weight: w_new,
                        eps: *eps,
                    },
                    node.shape.clone(),
                    node.dtype,
                );
                emitter.remap[id] = Some(new_id);
            }
            IrOp::Softmax { x, dim } => {
                let x_new = emitter.resolve_value(*x);
                let new_id = emitter.push_node(
                    IrOp::Softmax {
                        x: x_new,
                        dim: *dim,
                    },
                    node.shape.clone(),
                    node.dtype,
                );
                emitter.remap[id] = Some(new_id);
            }
        }
    }

    let new_output = emitter.resolve_value(graph.output);
    let optimized = IrGraph {
        nodes: emitter.new_nodes,
        input_ids: emitter.new_input_ids,
        output: new_output,
    };
    (optimized, emitter.fused_groups)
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
