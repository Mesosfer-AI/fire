#![forbid(unsafe_code)]
//! Device-resident memory-efficient optimizers (`AdamW`, `AdamW8bit`, `Sgd`, `Muon`),
//! parameter groups, learning rate schedulers, and gradient clipping.

pub mod adamw;
pub mod adamw_8bit;
pub mod adaptive_ext;
pub mod lbfgs_swa;
pub mod muon;
pub mod optim_dropin;
pub mod param_group;
pub mod scheduler;
pub mod schedulers_dropin;
pub mod schedulers_ext;
pub mod sgd;

pub use adamw::{AdamW, AdamWConfig};
pub use adamw_8bit::{AdamW8bit, BLOCK_SIZE};
pub use adaptive_ext::*;
pub use lbfgs_swa::*;
pub use muon::{AdjustLrFn, Muon, MuonConfig};
pub use optim_dropin::*;
pub use param_group::{OptimizerStateDict, ParamGroup};
pub use scheduler::{
    clip_grad_norm, clip_grad_norm_, clip_grad_value_, CosineAnnealingLR, LinearLR, StepLR,
    WarmupCosineScheduler,
};
pub use schedulers_dropin::*;
pub use schedulers_ext::*;
pub use sgd::Sgd;
