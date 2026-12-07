#![forbid(unsafe_code)]
//! Modular neural network layers, weight-only Int8 quantization, LLM blocks, and pure-Rust Safetensors I/O.

pub mod attention;
pub mod checkpoint_io;
pub mod containers;
pub mod conv_norm;
pub mod dropin_layers;
pub mod embedding;
pub mod fp8_linear;
pub mod init;
pub mod init_ext;
pub mod linear;
pub mod longtail_layers;
pub mod lora_dora;
pub mod losses_act_layers;
pub mod mlp_drop;
pub mod module;
pub mod norm;
pub mod quant;
pub mod quant_adv;
pub mod rnn_pack_prune;
pub mod rnn_transformer;
pub mod rope_kv;
pub mod safetensors;
pub mod spatial_layers;
pub mod utils_and_lazy_ext;
pub mod vision_metric_layers;

pub use attention::{CausalSelfAttention, GPTConfig, TransformerBlock, GPT};
pub use checkpoint_io::{
    load_checkpoint, load_checkpoint_to_json_manifest, save_checkpoint,
    save_checkpoint_from_json_manifest, CheckpointValue, BUNDLE_METADATA_KEY,
};
pub use containers::{ModuleDict, ModuleList, Sequential};
pub use conv_norm::{BatchNorm2d, Conv1d, Conv2d, GroupNorm};
pub use dropin_layers::*;
pub use embedding::Embedding;
pub use linear::Linear;
pub use longtail_layers::{
    feature_alpha_dropout, feature_alpha_dropout_with_gen, AdaptiveLogSoftmaxWithLoss,
    AffineParametrization, AsmOutput, FeatureAlphaDropout, Hardshrink, LinearCrossEntropyLoss,
    Parametrization, ParametrizedLinear, TailCluster,
};
pub use lora_dora::*;
pub use losses_act_layers::*;
pub use mlp_drop::{Dropout, MlpActivation, MLP};
pub use module::{LoadStateDictReport, Module};
pub use norm::{LayerNorm, RMSNorm};
pub use quant::Int8Linear;
pub use quant_adv::*;
pub use rnn_pack_prune::*;
pub use rnn_transformer::*;
pub use rope_kv::{KVCache, RotaryEmbedding};
pub use safetensors::{
    load_safetensors, load_safetensors_with_metadata, save_safetensors,
    save_safetensors_with_metadata,
};
pub use spatial_layers::*;
pub use utils_and_lazy_ext::*;
pub use vision_metric_layers::*;
