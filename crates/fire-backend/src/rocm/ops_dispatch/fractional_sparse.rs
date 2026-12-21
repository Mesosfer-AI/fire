//! ROCm runtime dispatch for `conv_tbc` (fwd/bwd), 2D & 3D fractional max pooling
//! (fwd/bwd), sparse BSR SpMM, CSR sampled addmm (SDDMM), threshold, and RReLU.

mod conv_frac_pool;
mod sparse_threshold_rrelu;
