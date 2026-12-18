//! OpenCL 1.2/3.0 zero-fallback iGPU kernels for 4D/5D `affine_grid`, `grid_sample`
//! (forward + `grad_input` + `grad_grid`), 1D/3D pooling (`max_pool1d/3d`, `avg_pool1d/3d`,
//! `adaptive_avg/max_pool1d/3d`), and `max_unpool2d`.

mod ops;
mod sources;
