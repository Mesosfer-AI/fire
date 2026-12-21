//! Variable-length packed sequence utilities (`PackedSequence`, `pad_sequence`,
//! `pack_padded_sequence`, `pad_packed_sequence`, packed `RNN`/`LSTM`/`GRU` execution)
//! and structured/unstructured weight pruning (`l1_unstructured`, `ln_structured`,
//! `random_unstructured`, `remove_prune`) matching PyTorch 2.14.1 semantics.

pub mod packed_sequence;
pub mod pruning;

pub use packed_sequence::*;
pub use pruning::*;

#[cfg(test)]
mod tests;
