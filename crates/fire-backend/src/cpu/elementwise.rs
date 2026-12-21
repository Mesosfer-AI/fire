//! CPU elementwise unary, broadcast binary, and fused pointwise kernels.

pub mod binary_fused_run;
pub mod scalar_math;
pub mod unary_clamp_run;

pub use binary_fused_run::*;
pub use scalar_math::*;
pub use unary_clamp_run::*;

pub(crate) use binary_fused_run::{run_binary, run_fused_pointwise, validate_fused_steps};
pub(crate) use unary_clamp_run::{
    quantize_bound_f64, run_cast, run_clamp, run_clamp_backward, run_unary,
};
