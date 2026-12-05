#![forbid(unsafe_code)]
//! Modular neural network layers, weight-only Int8 quantization, and pure-Rust Safetensors I/O.

pub mod attention;
pub mod embedding;
pub mod linear;
pub mod module;
pub mod norm;
pub mod quant;
pub mod safetensors;

pub use attention::CausalSelfAttention;
pub use embedding::Embedding;
pub use linear::Linear;
pub use module::Module;
pub use norm::{LayerNorm, RMSNorm};
pub use quant::Int8Linear;
pub use safetensors::{load_safetensors, save_safetensors};
