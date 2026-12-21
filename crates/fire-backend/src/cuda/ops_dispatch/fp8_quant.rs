//! On-device CUDA dynamic FP8 tensorwise quantization kernels (`fire_cuda_fp8_amax`,
//! `fire_cuda_fp8_amax_pair`, `fire_cuda_fp8_quant_cast`, `fire_cuda_fp8_quant_dual`)
//! with zero D2H host syncs.

mod kernels_src;
mod launchers;
#[cfg(test)]
mod tests;

pub use kernels_src::CUDA_FP8_QUANT_SRC;

use super::BLOCK_1D;
use crate::cuda::FP8_AMAX_RING_SLOTS;

const FP8_AMAX_MAX_BLOCKS: usize = 1024;
const _: () = assert!(BLOCK_1D == 256);
const FP8_AMAX_SLOT_BYTES: usize = 2 * std::mem::size_of::<u32>();
const FP8_AMAX_RING_BYTES: usize = FP8_AMAX_RING_SLOTS * FP8_AMAX_SLOT_BYTES;
const FP8_EPS: f64 = 1e-12;
const FP8_E4M3_MAX: f64 = 448.0;
const FP8_E5M2_MAX: f64 = 57344.0;
