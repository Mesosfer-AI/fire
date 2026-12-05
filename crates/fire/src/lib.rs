#![forbid(unsafe_code)]
//! `fire` — fast-compiling, memory-efficient deep learning framework in Rust.
//!
//! This umbrella crate re-exports the layered Fire workspace crates (`types`, `alloc`, `backend`,
//! `tensor`, `compile`, `nn`, `optim`) alongside a curated [`prelude`] for ergonomic model
//! construction, compilation, training, and serialization.

pub use fire_alloc as alloc;
pub use fire_backend as backend;
pub use fire_compile as compile;
pub use fire_nn as nn;
pub use fire_optim as optim;
pub use fire_tensor as tensor;
pub use fire_types as types;

/// Curated re-exports for everyday tensor, compilation, neural network, and optimizer usage.
pub mod prelude {
    pub use fire_compile::{CompileReport, CompiledGraph, GraphBuilder, MemoryPlanStats};
    pub use fire_nn::safetensors::{load_safetensors, save_safetensors};
    pub use fire_nn::{
        CausalSelfAttention, Embedding, Int8Linear, LayerNorm, Linear, Module, RMSNorm,
    };
    pub use fire_optim::{
        clip_grad_norm, AdamW, AdamW8bit, AdamWConfig, Sgd, WarmupCosineScheduler,
    };
    pub use fire_tensor::checkpoint::checkpoint;
    pub use fire_tensor::{no_grad, Tensor};
    pub use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};
}
