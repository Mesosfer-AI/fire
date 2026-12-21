//! Extended probability distributions (22 PyTorch 2.14.1 distributions) built on
//! [`crate::continuous::Distribution`], [`crate::transforms::TransformedDistribution`],
//! and differentiable special functions.

pub mod continuous_heavy;
pub mod discrete_count;
pub mod matrix_wishart_lkj;
pub mod meta_mixture_relaxed;

pub use continuous_heavy::*;
pub use discrete_count::*;
pub use matrix_wishart_lkj::*;
pub use meta_mixture_relaxed::*;

#[cfg(test)]
mod tests;
