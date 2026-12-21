//! Differentiable unary elementwise ops (`neg`, `abs`, `exp`, `log`, `sqrt`, `rsqrt`,
//! `silu`, `gelu`, `relu`, `tanh`, `sigmoid`, `sin`, `cos`, `square`, `reciprocal`,
//! `asin`, `acos`, `atan`, `sinh`, `cosh`, `erf`, `erfc`, `expm1`, `log1p`,
//! `floor`, `ceil`, `round`, `trunc`, `sign`, `nan_to_num`, `clamp`, `pow_scalar`, `pow_tensor`).

mod core_math_act;
mod trig_round_clamp;

#[cfg(test)]
use core_math_act::Softcap15Backward;

#[cfg(test)]
mod tests;
