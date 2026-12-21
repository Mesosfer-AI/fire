#![forbid(unsafe_code)]
//! High-level differentiable tensor operations and quasi-random engine:
//! - [`FlexBlockMask`], [`FlexScoreMod`], [`create_block_mask`], [`create_mask`],
//!   [`flex_attention`], [`flex_attention_with_lse`] with full reverse-mode autograd
//!   (`FlexAttentionBackward`, including GQA and broadcast bias gradient reduction)
//! - [`conv_tbc`] with `ConvTbcBackward` (PyTorch 2.14.1 `ConvolutionTBC.cpp` semantics)
//! - [`fractional_max_pool2d_with_indices`] & [`fractional_max_pool3d_with_indices`] with
//!   `FractionalMaxPool2dBackward` / `FractionalMaxPool3dBackward`
//! - [`threshold`], [`threshold_`], [`rrelu`], [`rrelu_`] with `ThresholdBackward` /
//!   `RreluBackward` (first- and higher-order `create_graph = true` compatible)
//! - [`binomial`] & [`poisson`] stochastic tensor samplers
//! - Bit-exact [`SobolEngine`] (`dimension` in `1..=1111`, Joe-Kuo D(6) direction numbers,
//!   Owen scrambling, `draw`, `draw_base2`, `fast_forward`, `reset`)

pub mod block_mask_attention;
pub mod conv_tbc_frac_pool;
pub mod sobol_engine;
mod sobol_tables;
pub mod threshold_rrelu_samplers;

pub use block_mask_attention::*;
pub use conv_tbc_frac_pool::*;
pub use sobol_engine::*;
pub use threshold_rrelu_samplers::*;

#[cfg(test)]
mod tests;
