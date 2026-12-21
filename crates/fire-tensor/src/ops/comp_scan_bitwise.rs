//! Differentiable `cummax`, `cummin`, `logcumsumexp`, `diff`, `trapezoid`, `cumulative_trapezoid`,
//! float manipulation (`hypot`, `copysign`, `nextafter`, `heaviside`, `frexp`, `ldexp`),
//! `gcd`/`lcm`, bitwise ops, and layout helpers (`hstack`, `vstack`, `dstack`, `column_stack`,
//! `tensor_split`, `rot90`, `broadcast_tensors`) (Group 20).

pub mod float_bitwise_stack;
pub mod scans_diff_trapz;

pub use float_bitwise_stack::*;
pub use scans_diff_trapz::*;

#[cfg(test)]
mod tests;
