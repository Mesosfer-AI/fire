//! Pipeline parallelism (`PipelineStage`, `ScheduleGPipe`, `Schedule1F1B`), cross-rank
//! `SyncBatchNorm`, and sharded Safetensors distributed checkpointing
//! (`save_sharded_checkpoint`, `load_sharded_checkpoint`, `consolidate_sharded_checkpoint`).

pub mod pipeline_schedules;
pub mod sharded_checkpoint;
pub mod sync_batch_norm;

pub use pipeline_schedules::*;
pub use sharded_checkpoint::*;
pub use sync_batch_norm::*;

pub(crate) use sync_batch_norm::convert_module_tensor;

#[cfg(test)]
mod tests;
