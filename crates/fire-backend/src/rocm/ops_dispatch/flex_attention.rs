//! ROCm runtime dispatch for FlexAttention (fwd/bwd across all 8 score-mod modes),
//! channels-last 2D/3D permutations, and arbitrary-rank `as_strided_scatter`.

pub mod attention_launch;
pub mod permute_strided_scatter;

pub use attention_launch::*;
pub(super) use permute_strided_scatter::{
    arg_ptr, checked_elem_bytes, f32_to_le_bytes, grid_1d, i64_to_le_bytes, is_mock_rocm,
    is_rocm_capturing, read_f32_slice, read_i64_slice, read_idx_as_i64, require_f32,
    require_index_dtype,
};
