#![forbid(unsafe_code)]
//! Zero-copy strided `Tensor` views, storage-level version tracking, reverse-mode autograd,
//! and activation checkpointing for the Fire deep learning framework.

pub mod autograd;
pub mod checkpoint;
pub mod ops;
pub mod storage;
pub mod tensor;

#[cfg(test)]
mod tests;

pub use autograd::{is_grad_enabled, no_grad, NoGradGuard};
pub use checkpoint::checkpoint;
pub use fire_types::Generator;
pub use ops::CompareOp;
pub use storage::Storage;
pub use tensor::Tensor;

/// Records a host-CPU fallback in backend execution telemetry when an upper-layer op
/// (`fire-tensor` or `fire-optim`) executes on host CPU for an accelerator tensor.
#[inline]
pub fn record_host_fallback(device: fire_types::Device) {
    if !matches!(device, fire_types::Device::Cpu | fire_types::Device::Meta) {
        fire_backend::record_cpu_fallback_op();
    }
}
