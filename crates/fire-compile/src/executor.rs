//! Graph compilation driver, kernel precompilation telemetry, and liveness-guided executor
//! supporting static, multi-output, and symbolic dynamic-shape execution.

mod op_kernels;
mod runtime_driver;
#[cfg(test)]
mod tests;

pub use runtime_driver::{CompileReport, CompiledGraph};

pub(crate) use op_kernels::{
    build_adaptive_pool_1d_matrix, build_pad_axis_indices, cast_if_needed, coerce_indices_to_i32,
    decode_grid_sample_mode, decode_grid_sample_padding_mode, decode_interpolate_mode,
    dim_usize_to_isize, run_binary_op, run_matmul_any, run_matmul_epilogue_parts, run_softplus_fwd,
    run_unary_op, scalar_const_like, with_tensor_views, SELU_ALPHA, SELU_SCALE,
};
pub(crate) use runtime_driver::{exec_ir_op, get_env};
