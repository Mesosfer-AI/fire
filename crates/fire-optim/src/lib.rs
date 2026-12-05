#![forbid(unsafe_code)]
//! Memory-efficient optimizers (`AdamW`, blockwise 8-bit `AdamW8bit`, `Sgd`),
//! learning rate schedulers, and gradient norm clipping.

pub mod adamw;
pub mod adamw_8bit;
pub mod scheduler;
pub mod sgd;

pub use adamw::{AdamW, AdamWConfig};
pub use adamw_8bit::{AdamW8bit, BLOCK_SIZE};
pub use scheduler::{clip_grad_norm, WarmupCosineScheduler};
pub use sgd::Sgd;
