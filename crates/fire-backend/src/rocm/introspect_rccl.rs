//! ROCm device introspection (`RocmDeviceProperties`, `rocm_mem_get_info`, rich
//! `RocmMemoryStats`), per-device ROCm RNG state table, optional ROCTX profiling runtime
//! (`libroctx64.so` / `roctx64.dll` with thread-local fallback stack), and optional
//! runtime-loaded AMD RCCL (`librccl.so` / `rccl.dll`) dynamic loader.
//!
//! Mirrors [`crate::cuda::introspect_nccl`] 1-to-1 with zero compile-time ROCm/RCCL SDK
//! dependencies and degrades cleanly without panicking on hosts lacking AMD ROCm drivers.

macro_rules! load_rocm_introspect_sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: `$name` is a NUL-terminated AMD HIP / ROCTX / RCCL C symbol matching ABI `$ty`.
        // `Option<$ty>` + `lift_option` safely rejects null symbol addresses.
        unsafe { $lib.get::<Option<$ty>>($name) }
            .ok()
            .and_then(libloading::Symbol::lift_option)
            .map(|sym| *sym)
    }};
}

pub mod device_mem_rng;
pub mod roctx_rccl;

#[cfg(test)]
mod tests;

pub use device_mem_rng::*;
pub use roctx_rccl::*;
