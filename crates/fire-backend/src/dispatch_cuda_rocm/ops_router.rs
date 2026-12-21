//! Core and extended discrete-GPU (`Device::Cuda` and `Device::Rocm`) op routing dispatchers.

mod attn_spatial_quant;
mod core_norm_ce;

pub(crate) use attn_spatial_quant::{
    run_cuda_or_rocm_bitwise_not, run_cuda_or_rocm_cdist, run_cuda_or_rocm_comp_float_binary,
    run_cuda_or_rocm_comp_int_binary, run_cuda_or_rocm_embedding,
    run_cuda_or_rocm_fake_quantize_per_tensor, run_cuda_or_rocm_fused_pointwise,
    run_cuda_or_rocm_int4_linear, run_cuda_or_rocm_int8_linear, run_cuda_or_rocm_nf4_linear,
    run_cuda_or_rocm_precompile_fused, run_cuda_or_rocm_sdpa, run_cuda_or_rocm_searchsorted,
    run_cuda_or_rocm_special_binary, run_cuda_or_rocm_special_logit,
    run_cuda_or_rocm_special_unary, run_cuda_pow, try_cuda_or_rocm_special_binary,
};
pub(crate) use core_norm_ce::{
    run_cuda_or_rocm_argmax, run_cuda_or_rocm_binary, run_cuda_or_rocm_cross_entropy,
    run_cuda_or_rocm_cross_entropy_backward, run_cuda_or_rocm_layer_norm,
    run_cuda_or_rocm_materialize, run_cuda_or_rocm_matmul, run_cuda_or_rocm_reduce,
    run_cuda_or_rocm_rms_norm, run_cuda_or_rocm_rms_norm_opt, run_cuda_or_rocm_softmax,
    run_cuda_or_rocm_unary,
};
