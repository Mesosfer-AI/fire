//! Ahead-of-Time (AOT) joint forward+backward graph compiler and executor.
//!
//! Takes a traced or manually constructed forward [`crate::ir::IrGraph`], applies full operator
//! fusion (`MatmulEpilogue` + `FusedChain`), performs differentiability and minimal
//! saved-activation analysis, lowers explicit reverse-mode backward rules for every supported
//! [`crate::ir::IrOp`], and computes joint forward+backward linear-scan memory planning stats.

mod bwd_attn_moe_ext;
mod bwd_core_math_norm;
mod bwd_spatial_conv_pool;
mod bwd_views_losses_ext;
mod schedule_liveness;
mod step_runner;
#[cfg(test)]
mod tests_attn_moe_ext;
#[cfg(test)]
mod tests_core;
#[cfg(test)]
mod tests_spatial_ops_ext;
#[cfg(test)]
mod tests_subsystems;

pub use schedule_liveness::{compile_training_graph, CompiledTrainingGraph, TrainingStepReport};
