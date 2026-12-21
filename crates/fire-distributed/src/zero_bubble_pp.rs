//! Interleaved 1F1B (`ScheduleInterleaved1F1B`) and Zero-Bubble Pipeline Parallelism
//! (`ScheduleInterleavedZeroBubble`, ZB-H1/ZB-V style) over round-robin virtual stages
//! (`InterleavedStage`).
//!
//! - [`InterleavedStage`] wraps `V` virtual [`PipelineStage`](crate::pipeline_ckpt::PipelineStage)s assigned round-robin to each
//!   rank (`global_stage = rank + v * world_size`, `total_stages = world_size * V`).
//! - [`ScheduleInterleaved1F1B`] executes warmup forwards, steady-state interleaved 1F1B, and
//!   cooldown backwards across all virtual stages using tagged full-duplex P2P communication.
//! - [`ScheduleInterleavedZeroBubble`] splits each microbatch backward pass into:
//!   1. **`B` (`BackwardInput`)**: computes activation-input gradient `dX` via
//!      `fire_tensor::grad(..., retain_graph = true)` and immediately forwards `dX` to the
//!      previous stage to unblock upstream ranks with zero weight-gradient wait.
//!   2. **`W` (`BackwardWeight`)**: enqueues deferred parameter-gradient work into a local
//!      FIFO `w_queue` and drains it during pipeline bubble slots and cooldown via
//!      `fire_tensor::grad(..., retain_graph = false)`, accumulating exact gradients into
//!      every stage parameter's `.grad` slot.

pub mod interleaved_schedules;

pub use interleaved_schedules::*;

#[cfg(test)]
pub(crate) use interleaved_schedules::build_interleaved_plan;

#[cfg(test)]
mod tests;
