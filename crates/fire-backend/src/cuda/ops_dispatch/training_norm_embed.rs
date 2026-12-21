//! Fused extended cross-entropy, RMSNorm backward, analytical unary backward, fused residual
//! MLP/ReLU^2 blocks, and RoPE (embedding kernels live in `embed_fast`).

mod ce_rms_unary;
mod fused_mlp_rope;
#[cfg(test)]
mod tests;

pub(super) use super::embed_fast::EMBED_DET_MAX_INDICES;
#[cfg(test)]
pub(crate) use fused_mlp_rope::{CUDA_SIGMOID_GATED_ADD_SRC, CUDA_WEIGHTED_RESIDUAL_BWD_SRC};
