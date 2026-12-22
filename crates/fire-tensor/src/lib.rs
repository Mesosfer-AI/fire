#![forbid(unsafe_code)]
//! Zero-copy strided `Tensor` views, storage-level version tracking, reverse-mode autograd,
//! and activation checkpointing for the Fire deep learning framework.

pub mod autograd;
pub mod checkpoint;
pub mod custom_fn;
pub mod hooks;
pub mod masked;
pub mod ops;
pub mod storage;
pub mod tensor;

#[cfg(test)]
mod tests;

pub use autograd::{
    detect_anomaly, enable_grad, grad, inference_mode, is_anomaly_check_nan_enabled,
    is_anomaly_enabled, is_grad_enabled, is_inference_mode, no_grad, set_detect_anomaly,
    set_grad_enabled, AnomalyModeGuard, InferenceModeGuard, NoGradGuard, SetGradEnabledGuard,
};
pub use checkpoint::{checkpoint, checkpoint_multi};
pub use fire_types::{Generator, MemoryFormat};
pub use ops::amp::{
    autocast, autocast_dtype, is_autocast_enabled, AutocastGuard, GradScaler, GradScalerConfig,
};
pub use ops::flex_attn::{
    binomial, conv_tbc, create_block_mask, create_mask, flex_attention, flex_attention_with_lse,
    fractional_max_pool2d_with_indices, fractional_max_pool3d_with_indices, poisson, rrelu, rrelu_,
    threshold, threshold_, FlexBlockMask, FlexScoreMod, FlexScoreModKind, SobolEngine,
};
pub use ops::gradcheck::{gradcheck, GradcheckConfig};
pub use ops::gradgradcheck::{gradgradcheck, GradgradcheckConfig};
pub use ops::grouped_mm::{grouped_mm, scaled_grouped_mm};
pub use ops::longtail_ops::{
    assert_close, default_assert_close_tolerances, ger, hardshrink, matrix_sqrth, msort, renorm,
    AssertCloseResult,
};
pub use ops::surface_math_reduce::broadcast_shapes;
pub use ops::{clear_inference_weight_cache, clear_inference_weight_cache_for_device, CompareOp};
pub use storage::Storage;
pub use tensor::{Tensor, UntypedStorageInfo};

/// Records a host-CPU fallback in backend execution telemetry when an upper-layer op
/// (`fire-tensor` or `fire-optim`) executes on host CPU for an accelerator tensor.
#[inline]
pub fn record_host_fallback(device: fire_types::Device) {
    if !matches!(device, fire_types::Device::Cpu | fire_types::Device::Meta) {
        fire_backend::record_cpu_fallback_op();
    }
}
