//! Wave 10 Group 19 OpenCL 1.2/3.0 zero-fallback iGPU kernels for `fire.special`.
//!
//! All kernels target strict portable OpenCL C 1.2/3.0 (strictly `float` compute with
//! zero `double` / `cl_khr_fp64` and zero `cl_khr_fp16`), use 64-bit `ulong` element
//! indexing, and execute natively on `Device::Igpu` for `F32`, `F16`, and `BF16` with
//! `cpu_fallback_ops == 0`.

mod launchers;
mod sources;
