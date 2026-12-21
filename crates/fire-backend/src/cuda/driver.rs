//! Runtime-loaded CUDA Driver API (`nvcuda.dll` / `libcuda.so.1` / `libcuda.dylib`) and optional
//! cuBLAS (`cublas64_12.dll` / `libcublas.so.12`) FFI bindings via `libloading` with zero
//! compile-time CUDA SDK dependencies.

macro_rules! load_sym_opt {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: `$name` is a NUL-terminated C symbol name matching ABI `$ty`.
        // `Option<$ty>` + `lift_option` safely rejects null symbol addresses.
        unsafe { $lib.get::<Option<$ty>>($name) }
            .ok()
            .and_then(libloading::Symbol::lift_option)
            .map(|sym| *sym)
    }};
}

pub mod cublas_lt_api;
pub mod cuda_driver_api;

pub use cublas_lt_api::*;
pub use cuda_driver_api::*;

#[cfg(test)]
mod tests;
