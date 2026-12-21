//! Drop-in optimizers (`Adamax`, `ASGD`, `Rprop`, `SparseAdam`) matching PyTorch 2.14.1.
//!
//! All optimizers support multi-[`crate::param_group::ParamGroup`] configuration, device-resident
//! tensor updates (zero host-CPU fallbacks on `Device::Igpu`), and checkpointable
//! [`crate::param_group::OptimizerStateDict`] serialization.

pub mod adamax_asgd;
pub mod rprop_sparse_adam;

pub use adamax_asgd::*;
pub use rprop_sparse_adam::*;

#[cfg(test)]
mod tests;
