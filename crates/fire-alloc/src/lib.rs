//! Layer 0 memory primitives: 64-byte aligned buffers, power-of-2 CPU slab pool, and telemetry.

pub mod aligned;
pub mod slab_pool;
pub mod stats;

pub use aligned::{AlignedBuf, ALIGNMENT};
pub use slab_pool::{CpuSlabPool, PooledCpuBuffer};
pub use stats::{MemoryStatsSnapshot, MemoryTracker};
