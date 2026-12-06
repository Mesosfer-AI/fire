#![forbid(unsafe_code)]
//! Modular neural network layers, weight-only Int8 quantization, LLM blocks, and pure-Rust Safetensors I/O.

pub mod attention;
pub mod containers;
pub mod conv_norm;
pub mod embedding;
pub mod fp8_linear;
pub mod init;
pub mod linear;
pub mod losses_act_layers;
pub mod mlp_drop;
pub mod module;
pub mod norm;
pub mod quant;
pub mod rnn_transformer;
pub mod rope_kv;
pub mod safetensors;
pub mod spatial_layers;

pub use attention::{CausalSelfAttention, GPTConfig, TransformerBlock, GPT};
pub use containers::{ModuleDict, ModuleList, Sequential};
pub use conv_norm::{BatchNorm2d, Conv1d, Conv2d, GroupNorm};
pub use embedding::Embedding;
pub use linear::Linear;
pub use losses_act_layers::*;
pub use mlp_drop::{Dropout, MlpActivation, MLP};
pub use module::{LoadStateDictReport, Module};
pub use norm::{LayerNorm, RMSNorm};
pub use quant::Int8Linear;
pub use rnn_transformer::*;
pub use rope_kv::{KVCache, RotaryEmbedding};
pub use safetensors::{
    load_safetensors, load_safetensors_with_metadata, save_safetensors,
    save_safetensors_with_metadata,
};
pub use spatial_layers::*;
