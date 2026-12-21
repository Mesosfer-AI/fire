//! Order statistics, `NaN`-safe reductions, elementary math, and view/split helpers matching
//! PyTorch 2.14.1 forward and reverse-mode autograd semantics.
//!
//! All order statistics and `NaN` reductions dispatch natively to `fire_backend::dispatch_dropin`
//! (`run_median_dim`, `run_kthvalue_dim`, `run_mode_dim`, `run_quantile_dim`,
//! `run_nan_reduce_dim`), and all elementary math ops and backward passes compose native
//! differentiable `Tensor` primitives so live OpenCL iGPU execution maintains
//! `cpu_fallback_ops == 0`.

pub use fire_backend::QuantileInterp;

pub mod cov_elem_math;
pub mod order_nan_stats;
pub mod split_view_strided;

#[cfg(test)]
mod tests;

pub use cov_elem_math::*;
pub use order_nan_stats::*;
pub use split_view_strided::*;
