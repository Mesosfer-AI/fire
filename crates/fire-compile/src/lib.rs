#![forbid(unsafe_code)]
//! Fast SSA graph compiler, pointwise operator fusion, and linear-scan static memory planner.
//!
//! `fire-compile` traces tensor computations into a lightweight topological SSA IR (`IrGraph`),
//! fuses consecutive same-shape pointwise ops into single `IrOp::FusedChain` kernels to eliminate
//! intermediate allocations and memory round-trips, computes exact buffer liveness intervals,
//! and precompiles/dispatches fused kernels through `fire-backend`.

pub mod executor;
pub mod fusion;
pub mod ir;
pub mod liveness;

pub use executor::{CompileReport, CompiledGraph};
pub use fusion::optimize_graph;
pub use ir::{GraphBuilder, IrGraph, IrNode, IrOp, ValueId};
pub use liveness::{plan_memory, BufferSlotId, MemoryPlan, MemoryPlanStats, ValueLiveness};
