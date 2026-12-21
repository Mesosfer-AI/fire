//! Core SSA [`GraphBuilder`] definition, input registration, core ops, and graph finalization.

use std::collections::HashMap;

use fire_backend::{BinaryOp, ReduceOp, UnaryOp};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::ops_graph::{IrGraph, IrNode, IrOp};
use super::shape_inference::{
    infer_cross_entropy_shape, infer_embedding_shape, infer_layer_norm_shape, infer_matmul_shape,
    infer_reduce_shape, infer_rms_norm_shape, infer_sdpa_shape, infer_transpose_shape,
};
use super::sym_dim::{SymDim, ValueId};

/// Fluent builder for constructing validated SSA [`IrGraph`] instances.
#[derive(Debug, Default)]
pub struct GraphBuilder {
    pub(super) nodes: Vec<IrNode>,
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

    pub(crate) fn require_node(&self, id: ValueId) -> FireResult<&IrNode> {
        self.nodes.get(id).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "Referenced ValueId {id} out of bounds (nodes={})",
                self.nodes.len()
            ))
        })
    }

    pub(crate) fn push_node(&mut self, op: IrOp, shape: Shape, dtype: DType) -> ValueId {
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op,
            shape,
            dtype,
        });
        id
    }
}
