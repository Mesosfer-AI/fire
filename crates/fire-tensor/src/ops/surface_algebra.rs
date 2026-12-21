//! Algebra, fused arithmetic, cross product, combinations, gradient, `histogramdd`,
//! `cholesky_inverse`, `lu_unpack`, and `linalg.polar` matching PyTorch 2.14.1 forward and
//! reverse-mode / higher-order autograd semantics.
//!
//! - Fused ternary arithmetic: [`addcmul`], [`addcdiv`] (native `fire_backend::run_addcmul` /
//!   `run_addcdiv` with `cpu_fallback_ops == 0` on OpenCL iGPU, broadcast un-reducing, complex
//!   Wirtinger support, and `create_graph = true` / `F64` `gradgradcheck` support).
//! - BLAS-style multiply-add: [`addmv`], [`addbmm`] with `beta == 0.0` NaN-safe autograd
//!   preservation matching `baddbmm` / `addr`.
//! - Cross product: [`cross`] (and `Tensor::linalg_cross`) dispatching natively to
//!   `fire_backend::run_cross` across float, integer, and complex dtypes with Wirtinger &
//!   higher-order autograd.
//! - Combinatorics, calculus, and histograms: [`combinations`], [`gradient`], [`histogramdd`].
//! - Linear algebra: [`cholesky_inverse`], [`lu_unpack`], [`linalg_polar`] (exact closed-form
//!   multi-output polar backward with `s_i + s_j` denominators, smooth even at repeated singular
//!   values).

pub mod chol_lu_polar;
pub mod comb_grad_histdd;
pub mod ternary_blas_cross;

#[cfg(test)]
mod tests;

pub use chol_lu_polar::*;
pub use comb_grad_histdd::*;
pub use ternary_blas_cross::*;
