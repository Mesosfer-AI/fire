//! FlexAttention forward/backward, channels-last 2D/3D memory-format permutation, and
//! `as_strided_scatter` CUDA dispatchers.

mod attention_launch;
mod permute_strided_scatter;

pub use attention_launch::FlexAttentionCudaParams;
pub(super) use permute_strided_scatter::{
    f32_to_le_bytes, i64_to_le_bytes, read_f32_slice, read_i64_slice, read_idx_as_i64, require_f32,
    require_index_dtype,
};
