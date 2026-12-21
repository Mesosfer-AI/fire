//! Differentiable extended loss functions matching PyTorch 2.14.1 (`ATen/native/{Loss,LossNLL,LossCTC}.cpp`):
//! `mse_loss`, `l1_loss`, `smooth_l1_loss`, `huber_loss`, `binary_cross_entropy_with_logits`,
//! `binary_cross_entropy`, `nll_loss`, `kl_div`, `cosine_embedding_loss`, and `ctc_loss`.

pub mod nll_cosine_ctc;
pub mod pointwise_bce_kl;

pub use fire_backend::LossReduction;
pub use nll_cosine_ctc::*;
pub use pointwise_bce_kl::*;

#[cfg(test)]
mod tests;
