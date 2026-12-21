//! Differentiable N-D broadcasting matrix multiplication (`matmul`), fused `addmm`, and 1D `outer`.

mod fused_linear_fp8_grad;
mod matmul_addmm_outer;

#[cfg(test)]
mod tests;
