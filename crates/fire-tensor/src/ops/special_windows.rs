//! Differentiable `fire.special` tensor ops & extended `fire.signal.windows` (Group 19).
//!
//! All forward kernels dispatch directly to `fire_backend::dispatch_comp_special` (CPU, native
//! OpenCL iGPU with zero CPU fallback for `F32`/`F16`/`BF16`, and zero-byte Meta), and all
//! reverse-mode backward passes and window generators compose native differentiable `Tensor`
//! operations without host-CPU element loops.

pub mod ortho_poly_windows;
pub mod special_math;

pub use ortho_poly_windows::*;
pub use special_math::*;

#[cfg(test)]
mod tests;
