//! MoE grouped GEMM (`grouped_mm`, `scaled_grouped_mm`, `grouped_mm_backward`) and long-tail
//! (`kron`, `renorm`, `hardshrink`, `unfold1d_view_backward`) CUDA dispatchers plus unit tests.

mod grouped_gemm;
mod longtail_ops;
#[cfg(test)]
mod tests;
