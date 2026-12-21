//! SSA value identifiers, symbolic dimensions, padding modes, and dynamic binding validation.

use std::collections::HashMap;

use fire_types::{FireError, FireResult, Shape};

use super::ops_graph::IrGraph;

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

/// Padding boundary mode for [`IrOp::Pad`] matching `torch.nn.functional.pad`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrPadMode {
    /// Fill padded regions with a constant scalar value.
    Constant,
    /// Mirror elements across the boundary excluding the edge element itself.
    Reflect,
    /// Repeat the boundary edge element.
    Replicate,
    /// Wrap around cyclically from the opposite end of each padded axis.
    Circular,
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
