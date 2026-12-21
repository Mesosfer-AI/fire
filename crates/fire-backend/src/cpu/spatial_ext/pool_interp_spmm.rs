//! CPU kernels and multi-device dispatchers for adaptive 2D pooling, interpolation,
//! `unfold_im2col` / `fold_col2im`, `embedding_bag`, and CSR `SpMM`.

pub mod adaptive_pool_interp;
pub mod im2col_embed_spmm;

pub use adaptive_pool_interp::*;
pub use im2col_embed_spmm::*;

pub(crate) use im2col_embed_spmm::cpu_csr_spmm;
