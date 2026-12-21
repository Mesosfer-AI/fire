//! Extended distributed collectives mirroring `torch.distributed`:
//! - Single-destination [`reduce`]
//! - Coalesced [`all_reduce_coalesced`] and [`all_gather_coalesced`]
//! - List-based [`reduce_scatter_list`]
//! - Timeout-enforcing [`monitored_barrier`]
//! - Subgroup partitioning [`split_group`] and [`new_subgroups`]
//! - Variable-length raw-byte collectives ([`broadcast_bytes`], [`all_gather_bytes`],
//!   [`gather_bytes`], [`scatter_bytes`], [`send_bytes`], [`recv_bytes`]) backing Python
//!   object-collective APIs over both `InProc` and `Tcp`.

pub mod coalesced_subgroups_bytes;
#[cfg(test)]
mod tests;

pub use coalesced_subgroups_bytes::*;
