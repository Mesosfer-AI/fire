//! CUDA device introspection (`CudaDeviceProperties`, `cuda_mem_get_info`, rich
//! `CudaMemoryStats`), per-device CUDA RNG state table, optional NVTX profiling runtime
//! (`libnvToolsExt.so.1` / `nvToolsExt64_1.dll` with thread-local fallback stack), and
//! optional runtime-loaded NVIDIA NCCL (`libnccl.so.2` / `nccl64_2.dll`) dynamic loader.
//!
//! All native library probing uses `libloading` with zero compile-time CUDA/NCCL SDK
//! dependencies and degrades cleanly without panicking on hosts lacking NVIDIA drivers.

macro_rules! load_introspect_sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: `$name` is a NUL-terminated CUDA Driver / toolkit C symbol matching ABI `$ty`.
        // `Option<$ty>` + `lift_option` safely rejects null symbol addresses.
        unsafe { $lib.get::<Option<$ty>>($name) }
            .ok()
            .and_then(libloading::Symbol::lift_option)
            .map(|sym| *sym)
    }};
}

pub mod device_mem_rng;
pub mod nvtx_nccl;

pub use device_mem_rng::*;
pub use nvtx_nccl::*;

#[cfg(test)]
mod tests;
