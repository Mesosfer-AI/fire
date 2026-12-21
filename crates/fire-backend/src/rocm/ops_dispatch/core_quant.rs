//! Core & quantization HIP kernel launchers on [`crate::rocm::RocmContext`] (elementwise, GEMM,
//! softmax, norms, reductions, Int4/NF4/fake-quant, cdist, special math, bitwise, searchsorted,
//! masked reduce, and 17-dtype cast/copy/compare/reduce/where/gather).

pub mod core_elementwise_norm;
pub mod quant_special_dtype17;
