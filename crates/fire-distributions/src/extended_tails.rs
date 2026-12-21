//! Extended distribution tails (9 PyTorch 2.14.1 distributions:
//! `LowRankMultivariateNormal`, `LKJCholesky`, `LogisticNormal`, `Kumaraswamy`,
//! `InverseGamma`, `FisherSnedecor`, `GeneralizedPareto`, `ContinuousBernoulli`,
//! `OneHotCategoricalStraightThrough`).

pub mod lowrank_mvn;
pub mod scalar_relaxed_tails;

// Re-export LKJCholesky and LogisticNormal from `crate::extended` so `lib.rs` glob re-exports
// resolve to a single canonical definition without ambiguity.
pub use crate::extended::{LKJCholesky, LogisticNormal};
pub use lowrank_mvn::*;
pub use scalar_relaxed_tails::*;

#[cfg(test)]
mod tests;
