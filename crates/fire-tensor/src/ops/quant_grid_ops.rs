//! Differentiable tensor ops for packed INT4/NF4 linear, fake quantization (STE),
//! 4D/5D `affine_grid`, and 4D/5D `grid_sample`.

pub mod affine_grid_sample;
pub mod int4_nf4_fake_quant;

pub use affine_grid_sample::*;
pub use int4_nf4_fake_quant::*;

#[cfg(test)]
mod tests_grid;
#[cfg(test)]
mod tests_quant;
