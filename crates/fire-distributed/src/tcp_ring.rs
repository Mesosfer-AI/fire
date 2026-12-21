//! Pure-Rust multi-process / multi-socket TCP rendezvous, star collectives, bandwidth-optimal
//! ring all-reduce, and direct peer-to-peer transport.
//!
//! Wire framing on every socket uses little-endian length-prefixed frames:
//! `[u32 tag][u64 byte_len][payload]`.

pub mod framing_rendezvous;
pub mod ring_star_collectives;
pub mod subgroups_p2p;
#[cfg(test)]
mod tests;

pub(crate) use framing_rendezvous::normalize_host;
pub use framing_rendezvous::TcpTransport;
