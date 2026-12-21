//! Discrete & multivariate probability distributions (`Categorical`, `Bernoulli`, `Dirichlet`,
//! `MultivariateNormal`) and Straight-Through Gumbel-Softmax (`gumbel_softmax`,
//! `gumbel_softmax_with_noise`) matching PyTorch 2.14.1 semantics.

pub mod categorical_bernoulli;
pub mod dirichlet_mvn;

pub use categorical_bernoulli::*;
pub use dirichlet_mvn::*;

pub(crate) use categorical_bernoulli::bce_with_logits;
pub(crate) use dirichlet_mvn::{cholesky_lower, solve_lower_triangular};

#[cfg(test)]
mod tests;
