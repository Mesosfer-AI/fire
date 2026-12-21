//! ROCm runtime dispatch for predicates, fused binary ops, logsumexp, amax/amin,
//! nan-reductions, prod, scatter-reduce, segment-reduce, and order statistics.

pub mod reduce_arith_pred;
pub mod scatter_segment_stats;
