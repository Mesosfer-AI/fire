//! Lightweight topological SSA intermediate representation, symbolic dimensions,
//! and fluent graph builder.

use std::collections::HashMap;

use fire_backend::{BinaryOp, FusedStep, ReduceOp, UnaryOp};
use fire_types::{DType, Device, FireError, FireResult, Shape};

/// Unique SSA value identifier, equal to the node's topological index inside [`IrGraph`].
pub type ValueId = usize;

/// Static or named symbolic dimension for dynamic-shape graph inputs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SymDim {
    /// Fixed compile-time dimension size.
    Static(usize),
    /// Named runtime-bound symbolic dimension (e.g., `"B"` or `"T"`).
    Symbolic(String),
}

/// Operation performed by an SSA IR node.
#[derive(Debug, Clone)]
pub enum IrOp {
    /// External graph input at positional slot `index`.
    Input(usize),
    /// Pointwise unary operation.
    Unary { op: UnaryOp, x: ValueId },
    /// Pointwise binary operation (supports NumPy/PyTorch broadcasting).
    Binary {
        op: BinaryOp,
        a: ValueId,
        b: ValueId,
    },
    /// Fused chain of same-shape pointwise operations executed in a single kernel pass.
    FusedChain {
        steps: Vec<FusedStep>,
        inputs: Vec<ValueId>,
    },
    /// Matrix multiplication supporting 2D, 3D batched, and general N-D broadcasting.
    Matmul { a: ValueId, b: ValueId },
    /// Fused matrix multiplication with optional bias addition and optional activation epilogue.
    MatmulEpilogue {
        lhs: ValueId,
        rhs: ValueId,
        bias: Option<ValueId>,
        activation: Option<UnaryOp>,
    },
    /// Root Mean Square normalization over the trailing dimension.
    RmsNorm {
        x: ValueId,
        weight: ValueId,
        eps: f32,
    },
    /// Standard Layer Normalization over the trailing dimension.
    LayerNorm {
        input: ValueId,
        weight: ValueId,
        bias: ValueId,
        eps: f32,
    },
    /// Numerically stable softmax along `dim`.
    Softmax { x: ValueId, dim: isize },
    /// Shape view/reshape supporting at most one `-1` inferred dimension.
    Reshape {
        input: ValueId,
        target_shape: Vec<isize>,
    },
    /// Zero-copy axis swap between `dim0` and `dim1`.
    Transpose {
        input: ValueId,
        dim0: isize,
        dim1: isize,
    },
    /// Single-axis, multi-axis, or global (`dims.is_empty()`) reduction.
    Reduce {
        op: ReduceOp,
        input: ValueId,
        dims: Vec<isize>,
        keepdim: bool,
    },
    /// Embedding table lookup (`weight [V, D]`, `indices [...]`).
    Embedding { weight: ValueId, indices: ValueId },
    /// Scaled dot-product attention (`[B, Hq, Tq, D]`, `[B, Hkv, Tk, D]`, `[B, Hkv, Tk, Dv]`).
    Sdpa {
        q: ValueId,
        k: ValueId,
        v: ValueId,
        is_causal: bool,
        enable_gqa: bool,
    },
    /// Mean cross-entropy loss (`logits [N, V]`, `targets [N]`).
    CrossEntropy { logits: ValueId, targets: ValueId },
}

/// Single SSA node carrying its value id, operation, static/example output shape, and scalar dtype.
#[derive(Debug, Clone)]
pub struct IrNode {
    pub id: ValueId,
    pub op: IrOp,
    pub shape: Shape,
    pub dtype: DType,
}

impl IrNode {
    /// Byte size required to materialize this node's output tensor.
    #[inline]
    pub fn byte_size(&self) -> usize {
        self.shape.numel().saturating_mul(self.dtype.byte_size())
    }

    /// Returns true if this node represents an external graph input.
    #[inline]
    pub fn is_input(&self) -> bool {
        matches!(self.op, IrOp::Input(_))
    }

    /// Invokes `f` with every [`ValueId`] consumed by this node.
    pub fn for_each_operand<F: FnMut(ValueId)>(&self, mut f: F) {
        match &self.op {
            IrOp::Input(_) => {}
            IrOp::Unary { x, .. } | IrOp::Softmax { x, .. } => f(*x),
            IrOp::Reshape { input, .. }
            | IrOp::Transpose { input, .. }
            | IrOp::Reduce { input, .. } => f(*input),
            IrOp::Binary { a, b, .. } | IrOp::Matmul { a, b } => {
                f(*a);
                f(*b);
            }
            IrOp::MatmulEpilogue { lhs, rhs, bias, .. } => {
                f(*lhs);
                f(*rhs);
                if let Some(b) = bias {
                    f(*b);
                }
            }
            IrOp::RmsNorm { x, weight, .. } => {
                f(*x);
                f(*weight);
            }
            IrOp::LayerNorm {
                input,
                weight,
                bias,
                ..
            } => {
                f(*input);
                f(*weight);
                f(*bias);
            }
            IrOp::Embedding { weight, indices } => {
                f(*weight);
                f(*indices);
            }
            IrOp::Sdpa { q, k, v, .. } => {
                f(*q);
                f(*k);
                f(*v);
            }
            IrOp::CrossEntropy { logits, targets } => {
                f(*logits);
                f(*targets);
            }
            IrOp::FusedChain { inputs, .. } => {
                for &inp in inputs {
                    f(inp);
                }
            }
        }
    }
}

/// Immutable, validated topological SSA computation graph supporting single or multiple outputs
/// and optional symbolic input dimension metadata.
#[derive(Debug, Clone)]
pub struct IrGraph {
    pub nodes: Vec<IrNode>,
    pub input_ids: Vec<ValueId>,
    /// Optional symbolic dimension annotations per input slot (`len == input_ids.len()`).
    pub input_sym_shapes: Vec<Option<Vec<SymDim>>>,
    /// Optional device metadata recorded per input slot (`len == input_ids.len()`).
    pub input_devices: Vec<Option<Device>>,
    /// Primary graph output value id (always equal to `outputs[0]` when `outputs` is non-empty).
    pub output: ValueId,
    /// All graph output value ids (contains `[output]` for single-output graphs).
    pub outputs: Vec<ValueId>,
}

impl IrGraph {
    /// Returns all nodes in topological execution order.
    #[inline]
    pub fn nodes(&self) -> &[IrNode] {
        &self.nodes
    }

    /// Looks up a node by its SSA [`ValueId`].
    #[inline]
    pub fn node(&self, id: ValueId) -> Option<&IrNode> {
        self.nodes.get(id)
    }

    /// Number of positional graph inputs.
    #[inline]
    pub fn num_inputs(&self) -> usize {
        self.input_ids.len()
    }

    /// Primary output value id of the graph.
    #[inline]
    pub fn output(&self) -> ValueId {
        self.output
    }

    /// All output value ids of the graph.
    #[inline]
    pub fn outputs(&self) -> &[ValueId] {
        if self.outputs.is_empty() {
            std::slice::from_ref(&self.output)
        } else {
            &self.outputs
        }
    }

    /// Optional symbolic shape specification for input slot `slot`.
    #[inline]
    pub fn input_sym_shape(&self, slot: usize) -> Option<&[SymDim]> {
        self.input_sym_shapes.get(slot).and_then(|s| s.as_deref())
    }

    /// Optional recorded device for input slot `slot`.
    #[inline]
    pub fn input_device(&self, slot: usize) -> Option<Device> {
        self.input_devices.get(slot).copied().flatten()
    }

    /// Returns `true` if any input carries symbolic dimension annotations.
    pub fn has_symbolic_inputs(&self) -> bool {
        self.input_sym_shapes.iter().any(|spec| {
            spec.as_ref()
                .is_some_and(|dims| dims.iter().any(|d| matches!(d, SymDim::Symbolic(_))))
        })
    }
}

/// Fluent builder for constructing validated SSA [`IrGraph`] instances.
#[derive(Debug, Default)]
pub struct GraphBuilder {
    nodes: Vec<IrNode>,
    input_ids: Vec<ValueId>,
    input_sym_shapes: Vec<Option<Vec<SymDim>>>,
    input_devices: Vec<Option<Device>>,
    deferred_error: Option<FireError>,
}

impl GraphBuilder {
    /// Creates an empty graph builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Looks up an already-recorded node by [`ValueId`].
    #[inline]
    pub fn node(&self, id: ValueId) -> Option<&IrNode> {
        self.nodes.get(id)
    }

    /// Declares a new positional graph input with static `shape` and `dtype`.
    pub fn input(&mut self, shape: Shape, dtype: DType) -> ValueId {
        let id = self.nodes.len();
        let input_slot = self.input_ids.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Input(input_slot),
            shape,
            dtype,
        });
        self.input_ids.push(id);
        self.input_sym_shapes.push(None);
        self.input_devices.push(None);
        id
    }

    /// Declares a positional graph input with symbolic dimension metadata (`shape`),
    /// validated against `concrete_example`, along with its `dtype` and `device`.
    pub fn input_sym(
        &mut self,
        shape: &[SymDim],
        concrete_example: Shape,
        dtype: DType,
        device: Device,
    ) -> FireResult<ValueId> {
        if shape.len() != concrete_example.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "Symbolic shape rank {} does not match concrete example shape {}",
                shape.len(),
                concrete_example
            )));
        }
        let mut local_bindings: HashMap<&str, usize> = HashMap::new();
        for (axis, (sym, &actual)) in shape.iter().zip(concrete_example.dims()).enumerate() {
            match sym {
                SymDim::Static(expected) => {
                    if *expected != actual {
                        return Err(FireError::ShapeMismatch(format!(
                            "Symbolic input static dim at axis {axis} expects {expected}, got {actual}"
                        )));
                    }
                }
                SymDim::Symbolic(name) => {
                    if let Some(&prev) = local_bindings.get(name.as_str()) {
                        if prev != actual {
                            return Err(FireError::ShapeMismatch(format!(
                                "Symbolic dim '{name}' bound inconsistently: {prev} vs {actual}"
                            )));
                        }
                    } else {
                        local_bindings.insert(name.as_str(), actual);
                    }
                }
            }
        }
        let id = self.nodes.len();
        let input_slot = self.input_ids.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Input(input_slot),
            shape: concrete_example,
            dtype,
        });
        self.input_ids.push(id);
        self.input_sym_shapes.push(Some(shape.to_vec()));
        self.input_devices.push(Some(device));
        Ok(id)
    }

    /// Declares a positional graph input with concrete `shape`, `dtype`, and `device` metadata.
    pub(crate) fn input_with_device(
        &mut self,
        shape: Shape,
        dtype: DType,
        device: Device,
    ) -> ValueId {
        let id = self.nodes.len();
        let input_slot = self.input_ids.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Input(input_slot),
            shape,
            dtype,
        });
        self.input_ids.push(id);
        self.input_sym_shapes.push(None);
        self.input_devices.push(Some(device));
        id
    }

    /// Appends a pointwise unary operation node.
    pub fn unary(&mut self, op: UnaryOp, x: ValueId) -> ValueId {
        let id = self.nodes.len();
        let (shape, dtype) = match self.nodes.get(x) {
            Some(node) => (node.shape.clone(), node.dtype),
            None => {
                if self.deferred_error.is_none() {
                    self.deferred_error = Some(FireError::InvalidArgument(format!(
                        "Unary op references invalid ValueId {x}"
                    )));
                }
                (Shape::scalar(), DType::F32)
            }
        };
        self.nodes.push(IrNode {
            id,
            op: IrOp::Unary { op, x },
            shape,
            dtype,
        });
        id
    }

    /// Appends a pointwise binary operation node with broadcasting validation.
    pub fn binary(&mut self, op: BinaryOp, a: ValueId, b: ValueId) -> FireResult<ValueId> {
        let na = self.require_node(a)?;
        let nb = self.require_node(b)?;
        let out_shape = Shape::broadcast(&na.shape, &nb.shape)?;
        let dtype = DType::promote(na.dtype, nb.dtype);
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Binary { op, a, b },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a 2D, 3D batched, or N-D broadcast matrix multiplication node.
    pub fn matmul(&mut self, a: ValueId, b: ValueId) -> FireResult<ValueId> {
        let na = self.require_node(a)?;
        let nb = self.require_node(b)?;
        let out_shape = infer_matmul_shape(&na.shape, &nb.shape)?;
        let dtype = DType::promote(na.dtype, nb.dtype);
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Matmul { a, b },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a fused matrix multiplication with optional bias and optional activation epilogue.
    pub fn matmul_epilogue(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        bias: Option<ValueId>,
        activation: Option<UnaryOp>,
    ) -> FireResult<ValueId> {
        let nl = self.require_node(lhs)?;
        let nr = self.require_node(rhs)?;
        let mm_shape = infer_matmul_shape(&nl.shape, &nr.shape)?;
        let mut dtype = DType::promote(nl.dtype, nr.dtype);
        let out_shape = if let Some(b_id) = bias {
            let nb = self.require_node(b_id)?;
            dtype = DType::promote(dtype, nb.dtype);
            Shape::broadcast(&mm_shape, &nb.shape)?
        } else {
            mm_shape
        };
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::MatmulEpilogue {
                lhs,
                rhs,
                bias,
                activation,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends an RMSNorm node over the last dimension of `x`.
    pub fn rms_norm(&mut self, x: ValueId, weight: ValueId, eps: f32) -> FireResult<ValueId> {
        let nx = self.require_node(x)?;
        let nw = self.require_node(weight)?;
        let shape = infer_rms_norm_shape(&nx.shape, &nw.shape)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::RmsNorm { x, weight, eps },
            shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a LayerNorm node over the last dimension of `input`.
    pub fn layer_norm(
        &mut self,
        input: ValueId,
        weight: ValueId,
        bias: ValueId,
        eps: f32,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let nw = self.require_node(weight)?;
        let nb = self.require_node(bias)?;
        if nx.dtype != nw.dtype || nx.dtype != nb.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "LayerNorm dtype mismatch: {}, {}, {}",
                nx.dtype, nw.dtype, nb.dtype
            )));
        }
        let shape = infer_layer_norm_shape(&nx.shape, &nw.shape, &nb.shape)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::LayerNorm {
                input,
                weight,
                bias,
                eps,
            },
            shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a softmax node along dimension `dim` (supports negative indexing).
    pub fn softmax(&mut self, x: ValueId, dim: isize) -> FireResult<ValueId> {
        let nx = self.require_node(x)?;
        nx.shape.resolve_dim(dim)?;
        let shape = nx.shape.clone();
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Softmax { x, dim },
            shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a reshape node supporting at most one `-1` inferred dimension.
    pub fn reshape(&mut self, input: ValueId, target_shape: Vec<isize>) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let out_shape = Shape::infer_dims(&target_shape, nx.shape.numel())?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Reshape {
                input,
                target_shape,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a zero-copy transpose node swapping `dim0` and `dim1`.
    pub fn transpose(&mut self, input: ValueId, dim0: isize, dim1: isize) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let out_shape = infer_transpose_shape(&nx.shape, dim0, dim1)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Transpose { input, dim0, dim1 },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a single-axis, multi-axis, or global (`dims.is_empty()`) reduction node.
    pub fn reduce(
        &mut self,
        op: ReduceOp,
        input: ValueId,
        dims: Vec<isize>,
        keepdim: bool,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Reduce requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        let (out_shape, _) = infer_reduce_shape(&nx.shape, &dims, keepdim, op)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Reduce {
                op,
                input,
                dims,
                keepdim,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends an embedding lookup node (`weight [V, D]`, `indices [...]`).
    pub fn embedding(&mut self, weight: ValueId, indices: ValueId) -> FireResult<ValueId> {
        let nw = self.require_node(weight)?;
        let ni = self.require_node(indices)?;
        if !nw.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Embedding weight must be floating-point, got {}",
                nw.dtype
            )));
        }
        if !matches!(ni.dtype, DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "Embedding indices must be I32 or I64, got {}",
                ni.dtype
            )));
        }
        let out_shape = infer_embedding_shape(&nw.shape, &ni.shape)?;
        let dtype = nw.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Embedding { weight, indices },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a scaled dot-product attention node supporting causal masking and GQA.
    pub fn sdpa(
        &mut self,
        q: ValueId,
        k: ValueId,
        v: ValueId,
        is_causal: bool,
        enable_gqa: bool,
    ) -> FireResult<ValueId> {
        let nq = self.require_node(q)?;
        let nk = self.require_node(k)?;
        let nv = self.require_node(v)?;
        if nq.dtype != nk.dtype || nq.dtype != nv.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "SDPA dtype mismatch: {}, {}, {}",
                nq.dtype, nk.dtype, nv.dtype
            )));
        }
        if !nq.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "SDPA requires floating-point dtype, got {}",
                nq.dtype
            )));
        }
        let out_shape = infer_sdpa_shape(&nq.shape, &nk.shape, &nv.shape, enable_gqa)?;
        let dtype = nq.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Sdpa {
                q,
                k,
                v,
                is_causal,
                enable_gqa,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a mean cross-entropy loss node (`logits [N, V]`, `targets [N]`).
    pub fn cross_entropy(&mut self, logits: ValueId, targets: ValueId) -> FireResult<ValueId> {
        let nl = self.require_node(logits)?;
        let nt = self.require_node(targets)?;
        if !nl.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "CrossEntropy logits must be floating-point, got {}",
                nl.dtype
            )));
        }
        if !matches!(nt.dtype, DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "CrossEntropy targets must be I32 or I64, got {}",
                nt.dtype
            )));
        }
        let out_shape = infer_cross_entropy_shape(&nl.shape, &nt.shape)?;
        let dtype = nl.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::CrossEntropy { logits, targets },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Validates all SSA references and finalizes a single-output graph.
    pub fn finish(self, output: ValueId) -> FireResult<IrGraph> {
        self.build_multi(vec![output])
    }

    /// Alias for [`Self::finish`], finalizing a single-output graph.
    pub fn build(self, output: ValueId) -> FireResult<IrGraph> {
        self.build_multi(vec![output])
    }

    /// Alias for [`Self::build_multi`], finalizing a multi-output graph.
    pub fn finish_multi(self, outputs: Vec<ValueId>) -> FireResult<IrGraph> {
        self.build_multi(outputs)
    }

    /// Validates all SSA references and finalizes a graph with one or more `outputs`.
    pub fn build_multi(self, outputs: Vec<ValueId>) -> FireResult<IrGraph> {
        if let Some(err) = self.deferred_error {
            return Err(err);
        }
        if outputs.is_empty() {
            return Err(FireError::InvalidArgument(
                "Graph must declare at least one output".into(),
            ));
        }
        for &out in &outputs {
            if out >= self.nodes.len() {
                return Err(FireError::InvalidArgument(format!(
                    "Graph output ValueId {out} out of bounds (nodes={})",
                    self.nodes.len()
                )));
            }
        }
        for node in &self.nodes {
            let mut invalid = None;
            node.for_each_operand(|dep| {
                if dep >= node.id {
                    invalid = Some(dep);
                }
            });
            if let Some(dep) = invalid {
                return Err(FireError::InvalidArgument(format!(
                    "SSA topological violation: node {} references ValueId {dep}",
                    node.id
                )));
            }
        }
        let primary = outputs[0];
        Ok(IrGraph {
            nodes: self.nodes,
            input_ids: self.input_ids,
            input_sym_shapes: self.input_sym_shapes,
            input_devices: self.input_devices,
            output: primary,
            outputs,
        })
    }

    fn require_node(&self, id: ValueId) -> FireResult<&IrNode> {
        self.nodes.get(id).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "Referenced ValueId {id} out of bounds (nodes={})",
                self.nodes.len()
            ))
        })
    }
}

/// Computes output shape for general PyTorch `matmul` (1D..N-D broadcasting).
pub(crate) fn infer_matmul_shape(a: &Shape, b: &Shape) -> FireResult<Shape> {
    let ra = a.rank();
    let rb = b.rank();
    if ra == 0 || rb == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "Matmul does not support 0-D scalar inputs, got {a} and {b}"
        )));
    }
    let da = a.dims();
    let db = b.dims();
    match (ra, rb) {
        (1, 1) => {
            if da[0] != db[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "1D dot product mismatch: {a} vs {b}"
                )));
            }
            Ok(Shape::scalar())
        }
        (1, _) => {
            let k_a = da[0];
            let k_b = db[rb - 2];
            if k_a != k_b {
                return Err(FireError::ShapeMismatch(format!(
                    "Matmul inner dim mismatch: {a} vs {b}"
                )));
            }
            let mut out = db[..rb - 2].to_vec();
            out.push(db[rb - 1]);
            Shape::try_new(&out)
        }
        (_, 1) => {
            let k_a = da[ra - 1];
            let k_b = db[0];
            if k_a != k_b {
                return Err(FireError::ShapeMismatch(format!(
                    "Matmul inner dim mismatch: {a} vs {b}"
                )));
            }
            Shape::try_new(&da[..ra - 1])
        }
        (2, 2) => Shape::matmul_output(a, b),
        _ => {
            let m = da[ra - 2];
            let k_a = da[ra - 1];
            let k_b = db[rb - 2];
            let n = db[rb - 1];
            if k_a != k_b {
                return Err(FireError::ShapeMismatch(format!(
                    "Matmul inner dim mismatch: {a} vs {b}"
                )));
            }
            let batch_a = Shape::new(&da[..ra - 2]);
            let batch_b = Shape::new(&db[..rb - 2]);
            let batch_out = Shape::broadcast(&batch_a, &batch_b)?;
            let mut out = batch_out.dims().to_vec();
            out.push(m);
            out.push(n);
            Shape::try_new(&out)
        }
    }
}

/// Validates and computes output shape for `RMSNorm`.
pub(crate) fn infer_rms_norm_shape(x: &Shape, w: &Shape) -> FireResult<Shape> {
    if x.rank() == 0 || w.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "RmsNorm expects rank>=1 input and 1D weight, got {x} and {w}"
        )));
    }
    let last_dim = x.dims()[x.rank() - 1];
    if w.dims()[0] != last_dim {
        return Err(FireError::ShapeMismatch(format!(
            "RmsNorm weight shape {w} does not match input trailing dim {last_dim}"
        )));
    }
    Ok(x.clone())
}

/// Validates and computes output shape for `LayerNorm`.
pub(crate) fn infer_layer_norm_shape(x: &Shape, w: &Shape, b: &Shape) -> FireResult<Shape> {
    if x.rank() == 0 || w.rank() != 1 || b.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "LayerNorm expects rank>=1 input and 1D weight/bias, got {x}, {w}, {b}"
        )));
    }
    let last_dim = x.dims()[x.rank() - 1];
    if w.dims()[0] != last_dim || b.dims()[0] != last_dim {
        return Err(FireError::ShapeMismatch(format!(
            "LayerNorm weight {w} / bias {b} do not match input trailing dim {last_dim}"
        )));
    }
    Ok(x.clone())
}

/// Validates and computes output shape for `Transpose`.
pub(crate) fn infer_transpose_shape(shape: &Shape, dim0: isize, dim1: isize) -> FireResult<Shape> {
    if shape.rank() == 0 {
        let _ = shape.resolve_dim_or_scalar(dim0)?;
        let _ = shape.resolve_dim_or_scalar(dim1)?;
        return Ok(Shape::scalar());
    }
    let d0 = shape.resolve_dim(dim0)?;
    let d1 = shape.resolve_dim(dim1)?;
    let mut dims = shape.dims().to_vec();
    dims.swap(d0, d1);
    Ok(Shape::from(dims))
}

/// Validates and computes `(output_shape, sorted_resolved_dims)` for single-, multi-, or global reduction.
pub(crate) fn infer_reduce_shape(
    shape: &Shape,
    dims: &[isize],
    keepdim: bool,
    op: ReduceOp,
) -> FireResult<(Shape, Vec<usize>)> {
    let rank = shape.rank();
    let resolved: Vec<usize> = if dims.is_empty() {
        (0..rank).collect()
    } else {
        let mut out = Vec::with_capacity(dims.len());
        for &d in dims {
            let rd = shape.resolve_dim(d)?;
            if out.contains(&rd) {
                return Err(FireError::InvalidArgument(format!(
                    "Duplicate reduction dimension {d} (resolved to {rd}) for shape {shape}"
                )));
            }
            out.push(rd);
        }
        out.sort_unstable();
        out
    };

    if matches!(op, ReduceOp::Max) {
        let reduced_numel: usize = resolved
            .iter()
            .map(|&d| shape.dims()[d])
            .fold(1usize, usize::saturating_mul);
        if reduced_numel == 0 {
            return Err(FireError::InvalidArgument(
                "Cannot compute max over an empty dimension".into(),
            ));
        }
    }

    let mut out_dims = Vec::with_capacity(rank);
    for (axis, &sz) in shape.dims().iter().enumerate() {
        if resolved.binary_search(&axis).is_ok() {
            if keepdim {
                out_dims.push(1);
            }
        } else {
            out_dims.push(sz);
        }
    }
    Ok((Shape::from(out_dims), resolved))
}

/// Validates and computes output shape for `Embedding`.
pub(crate) fn infer_embedding_shape(weight: &Shape, indices: &Shape) -> FireResult<Shape> {
    if weight.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "Embedding weight must be 2D [V, D], got {weight}"
        )));
    }
    let mut out_dims = indices.dims().to_vec();
    out_dims.push(weight.dims()[1]);
    Shape::try_new(&out_dims)
}

/// Validates and computes output shape for 4D SDPA (with optional GQA).
pub(crate) fn infer_sdpa_shape(
    q: &Shape,
    k: &Shape,
    v: &Shape,
    enable_gqa: bool,
) -> FireResult<Shape> {
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "SDPA expects 4D [B, H, T, D] tensors, got {q}, {k}, {v}"
        )));
    }
    let (qd, kd, vd) = (q.dims(), k.dims(), v.dims());
    let (b, hq, tq, dq) = (qd[0], qd[1], qd[2], qd[3]);
    let (bk, hkv, tk, dk) = (kd[0], kd[1], kd[2], kd[3]);
    let (bv, hv, tv, dv) = (vd[0], vd[1], vd[2], vd[3]);
    if b != bk || b != bv || hkv != hv || tk != tv || dq != dk {
        return Err(FireError::ShapeMismatch(format!(
            "SDPA incompatible q/k/v shapes: {q}, {k}, {v}"
        )));
    }
    if dq == 0 {
        return Err(FireError::InvalidArgument(
            "SDPA head dimension D cannot be 0".into(),
        ));
    }
    if !enable_gqa && hq != hkv {
        return Err(FireError::ShapeMismatch(format!(
            "SDPA head count mismatch with enable_gqa=false: Hq={hq} vs Hkv={hkv}"
        )));
    }
    if enable_gqa && (hkv == 0 || !hq.is_multiple_of(hkv)) {
        return Err(FireError::ShapeMismatch(format!(
            "SDPA GQA requires Hkv > 0 and Hq divisible by Hkv, got Hq={hq}, Hkv={hkv}"
        )));
    }
    Ok(Shape::new(&[b, hq, tq, dv]))
}

/// Validates and computes output shape for 2D `CrossEntropy`.
pub(crate) fn infer_cross_entropy_shape(logits: &Shape, targets: &Shape) -> FireResult<Shape> {
    if logits.rank() != 2 || targets.rank() != 1 || logits.dims()[0] != targets.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "CrossEntropy expects logits [N, V] and targets [N], got {logits} and {targets}"
        )));
    }
    if logits.dims()[0] == 0 || logits.dims()[1] == 0 {
        return Err(FireError::InvalidArgument(
            "CrossEntropy requires non-empty logits [N, V]".into(),
        ));
    }
    Ok(Shape::scalar())
}

/// Validates runtime input shapes against optional symbolic dimension specs and returns the
/// resolved `symbol -> concrete_size` map.
pub(crate) fn validate_sym_binding(
    graph: &IrGraph,
    input_shapes: &[&Shape],
) -> FireResult<HashMap<String, usize>> {
    let mut bindings: HashMap<String, usize> = HashMap::new();
    for (slot, &val_id) in graph.input_ids.iter().enumerate() {
        let actual = input_shapes[slot];
        if let Some(sym_dims) = graph.input_sym_shape(slot) {
            if actual.rank() != sym_dims.len() {
                return Err(FireError::ShapeMismatch(format!(
                    "Dynamic graph input {slot} expected rank {}, got {}",
                    sym_dims.len(),
                    actual
                )));
            }
            for (axis, (sym, &dim_val)) in sym_dims.iter().zip(actual.dims()).enumerate() {
                match sym {
                    SymDim::Static(expected) => {
                        if dim_val != *expected {
                            return Err(FireError::ShapeMismatch(format!(
                                "Dynamic graph input {slot} axis {axis} expects static dim {expected}, got {dim_val}"
                            )));
                        }
                    }
                    SymDim::Symbolic(name) => {
                        if let Some(&prev) = bindings.get(name) {
                            if prev != dim_val {
                                return Err(FireError::ShapeMismatch(format!(
                                    "Symbolic dimension '{name}' mismatch on input {slot} axis {axis}: bound to {prev}, got {dim_val}"
                                )));
                            }
                        } else {
                            bindings.insert(name.clone(), dim_val);
                        }
                    }
                }
            }
        } else {
            let expected_rank = graph.nodes[val_id].shape.rank();
            if actual.rank() != expected_rank {
                return Err(FireError::ShapeMismatch(format!(
                    "Dynamic graph input {slot} expected rank {expected_rank}, got {actual}"
                )));
            }
        }
    }
    Ok(bindings)
}
