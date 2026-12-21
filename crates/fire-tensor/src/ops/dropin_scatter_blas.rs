//! Scatter/segment reductions, functional view-scatters, and BLAS contractions.
//!
//! Provides PyTorch 2.14.1-compatible differentiable operations across CPU, OpenCL iGPU
//! (zero host CPU fallback), and Meta:
//! - Scatter / index / segment reductions: [`scatter_reduce`], [`index_reduce`], [`segment_reduce`],
//!   [`take`], [`put`], [`put_`], [`masked_scatter`], [`unique_consecutive`].
//! - Functional view-scatters: [`select_scatter`], [`slice_scatter`], [`diagonal_scatter`].
//! - BLAS & tensor contractions: [`bmm`], [`baddbmm`], [`mm`], [`mv`], [`dot`], [`vdot`],
//!   [`inner`], [`addr`], [`pdist`].

pub use fire_backend::{ScatterReduceMode, SegmentReduceMode};

pub mod blas_contractions;
pub mod scatter_segment_unique;
pub mod view_scatters;

#[cfg(test)]
mod tests;

pub use blas_contractions::*;
pub use scatter_segment_unique::*;
pub use view_scatters::*;
