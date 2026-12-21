//! 1D/2D `DeviceMesh`, `Placement`, `DTensor`, differentiable autograd collectives,
//! Megatron-LM Tensor Parallelism (`ColwiseParallelLinear`, `RowwiseParallelLinear`), and
//! Sequence Parallelism (`SequenceParallelRMSNorm`, `SequenceParallelLayerNorm`).

pub mod mesh_dtensor;
pub mod tensor_seq_parallel;

pub use mesh_dtensor::*;
pub use tensor_seq_parallel::*;

#[cfg(test)]
mod tests;
