//! OpenCL 1.2/3.0 iGPU zero-fallback kernels for extended spatial vision ops
//! (`conv3d`, `conv_transpose1d/2d/3d`, `adaptive_avg_pool2d`, `adaptive_max_pool2d`,
//! `interpolate` across all 5 modes, `unfold_im2col`, `fold_col2im`, `embedding_bag`)
//! and native `F32`/`F16`/`BF16` CSR `SpMM` (`run_csr_spmm`).

mod conv3d_transpose_ops;
mod conv3d_transpose_src;
mod pool_interp_spmm_ops;
mod pool_interp_spmm_src;
