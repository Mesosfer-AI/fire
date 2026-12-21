//! Differentiable scans (`cumsum`, `cumprod`), transforms (`roll`, `flip`, `repeat`, `tile`),
//! view transforms (`unbind`, `movedim`, `swapaxes`, `diag`, zero-copy `diagonal`, `trace`),
//! general differentiable `einsum`, and set/encoding ops (`one_hot`, `nonzero`, `unique`, `bincount`).

pub mod einsum_set_ops;
pub mod scans_transforms_views;

pub use einsum_set_ops::*;

#[cfg(test)]
mod tests;
