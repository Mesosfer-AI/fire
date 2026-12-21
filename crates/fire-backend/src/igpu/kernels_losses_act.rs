//! OpenCL iGPU zero-fallback kernels for Wave 8 losses, activations, and non-constant padding.
//!
//! All kernels target portable OpenCL 1.2/3.0 (no `cl_khr_fp16`), use 64-bit `ulong` indexing,
//! and execute natively on `Device::Igpu` for `F32`, `F16`, and `BF16` with `cpu_fallback_ops == 0`.

mod launchers;
mod sources;
