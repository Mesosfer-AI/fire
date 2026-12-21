//! Reverse-mode automatic differentiation engine, version-checked saved tensors, and grad-mode guards.

mod engine;
mod guards_saved;

#[allow(unused_imports)]
pub(crate) use engine::gc_dead_consumed_graphs;
#[cfg(test)]
pub(crate) use engine::{
    debug_consumed_tracker_has_group, debug_consumed_tracker_has_id,
    debug_force_consumed_gc_and_len,
};
pub use engine::{grad, grad_ext};
pub use guards_saved::{
    detect_anomaly, enable_grad, inference_mode, is_anomaly_check_nan_enabled, is_anomaly_enabled,
    is_grad_enabled, is_inference_mode, no_grad, reduce_grad_to_shape, set_detect_anomaly,
    set_grad_enabled, AnomalyModeGuard, GradNode, InferenceModeGuard, NoGradGuard, SavedTensor,
    SetGradEnabledGuard,
};
pub(crate) use guards_saved::{
    next_multi_output_group_id, with_grad_enabled, SavedSlot, StripSavedSlot,
};

#[cfg(test)]
mod tests_core;
#[cfg(test)]
mod tests_higher_order;
