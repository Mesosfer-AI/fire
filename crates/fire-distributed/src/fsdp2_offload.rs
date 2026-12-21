//! FSDP2 per-parameter sharding (`fully_shard`, `Fsdp2Module`, `Fsdp2ParamShard`) with
//! pinned host-RAM CPU offloading (`CPUOffloadPolicy`), plus `DTensor` placement helpers
//! (`distribute_tensor`, `distribute_module_params`, `distribute_module`).
//!
//! Unlike FSDP1's monolithic flat buffer, FSDP2 tracks each registered parameter independently
//! via [`Fsdp2ParamShard`]:
//! - Parameters are broadcast from rank 0 on initialization, evenly partitioned (zero-padded
//!   when `numel % world_size != 0`) into `[ceil(numel / world_size)]` local shards, and
//!   immediately released to zero-byte `Device::Meta` on the wrapped module.
//! - When [`CPUOffloadPolicy`] is enabled, persistent parameter shards and reduced gradient
//!   shards live on `Device::Cpu` (page-locked via [`Tensor::pin_memory`](fire_tensor::Tensor::pin_memory) when
//!   `pin_memory == true`) while the compute-device parameter holds zero bytes between passes.
//! - [`Fsdp2Module::unshard`] transfers each local shard to its compute device via
//!   [`Tensor::to_device_async`](fire_tensor::Tensor::to_device_async) and runs `all_gather_into_tensor` across ranks to materialize
//!   full parameters in place.
//! - [`Fsdp2Module::post_backward_reduce_scatter`] runs `reduce_scatter_tensor(..., Avg)` across
//!   ranks, offloads the resulting gradient shards according to [`CPUOffloadPolicy`], clears full
//!   gradients, and automatically reshards when `reshard_after_forward == true`.

pub mod module_runtime;
pub mod shard_offload;

pub use module_runtime::*;
pub use shard_offload::*;

#[cfg(test)]
mod tests;
