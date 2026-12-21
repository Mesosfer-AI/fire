//! Distributed key-value coordination stores (`DistStore`, `InMemoryStore`, `FileStore`,
//! `TCPStore`, and `PrefixStore`) mirroring `torch.distributed.Store`.
//!
//! All implementations are pure Rust (`#![forbid(unsafe_code)]`), thread-safe (`Send + Sync`),
//! and deadlock-free across Windows and Unix platforms.

pub mod file_store;
pub mod in_memory_prefix;
pub mod tcp_store;
#[cfg(test)]
mod tests;

pub use file_store::*;
pub use in_memory_prefix::*;
pub use tcp_store::*;
