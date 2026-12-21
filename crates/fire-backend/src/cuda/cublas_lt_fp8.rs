//! Native CUDA FP8 `scaled_mm` execution via Ada/Hopper (`sm_89+`) cuBLASLt Tensor Cores
//! with zero-CPU-fallback on-device FP16 cuBLAS and NVRTC kernel fallbacks.

pub(crate) mod fallback_f16;
pub(crate) mod plan_cache_exec;

pub(crate) use plan_cache_exec::{LtAlgoCacheKey, LtCachedPlan};

#[cfg(test)]
mod tests;
