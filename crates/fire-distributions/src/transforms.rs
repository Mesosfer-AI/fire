//! Bijective transforms, parameter/support [`Constraint`]s, [`biject_to`]/[`transform_to`],
//! and [`TransformedDistribution`] matching PyTorch 2.14.1 (`torch.distributions.transforms`
//! and `torch.distributions.constraints`).

pub mod constraints_basic;
pub mod stick_cholesky_compose;
pub mod transformed_dist;

pub use constraints_basic::*;
pub use stick_cholesky_compose::*;
pub use transformed_dist::*;

pub(crate) use constraints_basic::{atanh_tensor, sum_rightmost};

#[cfg(test)]
mod tests;
