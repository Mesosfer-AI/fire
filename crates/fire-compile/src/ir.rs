//! Lightweight topological SSA intermediate representation, symbolic dimensions,
//! and fluent graph builder.

mod builder_core;
mod builder_spatial_ext;
mod ops_graph;
mod shape_inference;
mod sym_dim;
#[cfg(test)]
mod tests;

pub use builder_core::GraphBuilder;
pub use ops_graph::{IrGraph, IrNode, IrOp};
pub use sym_dim::{IrPadMode, SymDim, ValueId};

pub(crate) use shape_inference::{
    infer_adaptive_avg_pool2d_shape, infer_pad_shape, infer_reduce_shape, infer_sdpa_shape,
    norm_acc_dtype, validate_norm_param_node,
};
pub(crate) use sym_dim::validate_sym_binding;
