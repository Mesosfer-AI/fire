#![forbid(unsafe_code)]
//! Backend dispatchers for 4D/5D `affine_grid`, `grid_sample` (forward + `grad_input` +
//! `grad_grid`), 1D/3D pooling (`max_pool1d/3d`, `avg_pool1d/3d`, `adaptive_avg/max_pool1d/3d`),
//! and `max_unpool2d` across CPU, OpenCL iGPU (zero fallback for `F32`/`F16`/`BF16`), discrete
//! GPUs, and Meta.

mod grid_sample;
mod pool_unpool;
#[cfg(test)]
mod tests;

pub use grid_sample::*;
pub use pool_unpool::*;
/// Interpolation mode for 4D/5D `grid_sample` matching `torch.nn.functional.grid_sample`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GridSampleMode {
    #[default]
    Bilinear,
    Nearest,
    Bicubic,
}

/// Out-of-bounds padding mode for 4D/5D `grid_sample` matching `torch.nn.functional.grid_sample`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GridSamplePaddingMode {
    #[default]
    Zeros,
    Border,
    Reflection,
}

/// Parameters for 1D pooling (`max_pool1d` / `avg_pool1d`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pool1dParams {
    pub kernel_size: usize,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub ceil_mode: bool,
    pub count_include_pad: bool,
}

/// Parameters for 3D pooling (`max_pool3d` / `avg_pool3d`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pool3dParams {
    pub kernel_size: [usize; 3],
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub dilation: [usize; 3],
    pub ceil_mode: bool,
    pub count_include_pad: bool,
}

/// Parameters for 2D max unpooling (`max_unpool2d`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaxUnpool2dParams {
    pub kernel_size: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub output_size: Option<[usize; 2]>,
}
