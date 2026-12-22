//! Differentiable N-D broadcasting matrix multiplication (`matmul`), fused `addmm`, and 1D `outer`.

mod fused_linear_fp8_grad;
pub(crate) mod infer_weight_cache;
mod matmul_addmm_outer;

pub use infer_weight_cache::{
    clear_inference_weight_cache, clear_inference_weight_cache_for_device,
};

#[cfg(test)]
mod tests;
