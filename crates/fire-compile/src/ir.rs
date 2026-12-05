//! Lightweight topological SSA intermediate representation and fluent graph builder.

use fire_backend::{BinaryOp, FusedStep, UnaryOp};
use fire_types::{DType, FireError, FireResult, Shape};

/// Unique SSA value identifier, equal to the node's topological index inside [`IrGraph`].
pub type ValueId = usize;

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
    /// 2D or 3D batched matrix multiplication.
    Matmul { a: ValueId, b: ValueId },
    /// Root Mean Square normalization over the trailing dimension.
    RmsNorm {
        x: ValueId,
        weight: ValueId,
        eps: f32,
    },
    /// Numerically stable softmax along `dim`.
    Softmax { x: ValueId, dim: isize },
}

/// Single SSA node carrying its value id, operation, static output shape, and scalar dtype.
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
            IrOp::Binary { a, b, .. } | IrOp::Matmul { a, b } => {
                f(*a);
                f(*b);
            }
            IrOp::RmsNorm { x, weight, .. } => {
                f(*x);
                f(*weight);
            }
            IrOp::FusedChain { inputs, .. } => {
                for &inp in inputs {
                    f(inp);
                }
            }
        }
    }
}

/// Immutable, validated topological SSA computation graph.
#[derive(Debug, Clone)]
pub struct IrGraph {
    pub nodes: Vec<IrNode>,
    pub input_ids: Vec<ValueId>,
    pub output: ValueId,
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

    /// Final output value id of the graph.
    #[inline]
    pub fn output(&self) -> ValueId {
        self.output
    }
}

/// Fluent builder for constructing validated SSA [`IrGraph`] instances.
#[derive(Debug, Default)]
pub struct GraphBuilder {
    nodes: Vec<IrNode>,
    input_ids: Vec<ValueId>,
    deferred_error: Option<FireError>,
}

impl GraphBuilder {
    /// Creates an empty graph builder.
    pub fn new() -> Self {
        Self::default()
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

    /// Appends a 2D or 3D batched matrix multiplication node.
    pub fn matmul(&mut self, a: ValueId, b: ValueId) -> FireResult<ValueId> {
        let na = self.require_node(a)?;
        let nb = self.require_node(b)?;
        let out_shape = Shape::matmul_output(&na.shape, &nb.shape)?;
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

    /// Appends an RMSNorm node over the last dimension of `x`.
    pub fn rms_norm(&mut self, x: ValueId, weight: ValueId, eps: f32) -> FireResult<ValueId> {
        let nx = self.require_node(x)?;
        let nw = self.require_node(weight)?;
        if nx.shape.rank() == 0 || nw.shape.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "RmsNorm expects rank>=1 input and 1D weight, got {} and {}",
                nx.shape, nw.shape
            )));
        }
        let last_dim = nx.shape.dims()[nx.shape.rank() - 1];
        if nw.shape.dims()[0] != last_dim {
            return Err(FireError::ShapeMismatch(format!(
                "RmsNorm weight shape {} does not match input trailing dim {last_dim}",
                nw.shape
            )));
        }
        let shape = nx.shape.clone();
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

    /// Validates all SSA references and finalizes the graph with the given `output` value.
    pub fn finish(self, output: ValueId) -> FireResult<IrGraph> {
        if let Some(err) = self.deferred_error {
            return Err(err);
        }
        if output >= self.nodes.len() {
            return Err(FireError::InvalidArgument(format!(
                "Graph output ValueId {output} out of bounds (nodes={})",
                self.nodes.len()
            )));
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
        Ok(IrGraph {
            nodes: self.nodes,
            input_ids: self.input_ids,
            output,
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
