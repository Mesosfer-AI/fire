//! Host-RAM mock CUDA evaluator for FlashAttention-2, fused attention softmax, and extended
//! cross-entropy backward kernels, delegating strided/compare/reduce kernels to
//! [`super::strided_compare_mock`].

mod mock_sim;
#[cfg(test)]
mod parity_tests;

pub(super) use mock_sim::try_eval_mock_p2_kernel;
