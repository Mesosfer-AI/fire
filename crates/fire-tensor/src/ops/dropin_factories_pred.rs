//! Tensor factories, RNG state accessors, matrix-index helpers, and predicates.
//!
//! Provides both `impl Tensor` methods and matching free functions for:
//! - Global RNG state tensors: [`get_rng_state`], [`set_rng_state`]
//! - Factories & matrix-index helpers: [`eye`], [`randperm`], [`rand_like`], [`randn_like`],
//!   [`randint_like`], [`logspace`], [`tril_indices`], [`triu_indices`], [`diag_embed`],
//!   [`diagflat`], [`unravel_index`]
//! - Predicates & comparisons: [`isfinite`], [`isposinf`], [`isneginf`], [`signbit`], [`sgn`],
//!   [`logical_xor`], [`isclose`], [`allclose`], [`tensor_equal`]

pub mod predicates_close;
pub mod rng_factories_indices;

#[cfg(test)]
mod tests;

pub use predicates_close::*;
pub use rng_factories_indices::*;
