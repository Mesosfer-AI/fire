//! Layer 0 memory primitives: 64-byte aligned buffers, thread-local + power-of-2 CPU slab pool,
//! and atomic memory telemetry.

pub mod aligned;
pub mod external;
pub mod slab_pool;
pub mod stats;

pub use aligned::{AlignedBuf, ALIGNMENT, PINNED_ALIGNMENT};
pub use external::ExternalCpuBuffer;
pub use slab_pool::{CpuSlabPool, PooledCpuBuffer};
pub use stats::{MemoryStatsSnapshot, MemoryTracker};
