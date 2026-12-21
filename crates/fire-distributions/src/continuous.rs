//! Core [`Distribution`] trait and 7 continuous probability distributions
//! (`Normal`, `Uniform`, `Exponential`, `Laplace`, `Gumbel`, `Gamma`, `Beta`)
//! matching PyTorch 2.14.1 (`torch.distributions`) semantics.

pub mod gamma_beta;
pub mod loc_scale_exp;

pub use gamma_beta::*;
pub use loc_scale_exp::*;

pub(crate) use gamma_beta::standard_gamma_rsample;

#[cfg(test)]
mod tests;
