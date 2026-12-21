//! MoE distributed collectives (`all_to_all`, `all_to_all_single`, `gather`, `scatter`),
//! isolated subgroup creation (`ProcessGroup::new_group`), and deadlock-free batched
//! point-to-point communication (`P2POp`, `P2POpKind`, `ProcessGroup::batch_isend_irecv`).

pub mod all_to_all_p2p;
#[cfg(test)]
mod tests;

pub use all_to_all_p2p::*;
