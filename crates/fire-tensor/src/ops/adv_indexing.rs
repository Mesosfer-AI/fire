//! Differentiable scatter, `take_along_dim`, `index_add`/`index_copy`/`index_fill`,
//! and multi-tensor advanced indexing (`adv_index`, `adv_index_put`) operations
//! matching PyTorch 2.14.1 forward and backward semantics.

pub mod multi_tensor_index;
pub mod scatter_index_ops;

pub(crate) use scatter_index_ops::gather_validated_for_backward;

#[cfg(test)]
mod tests;
