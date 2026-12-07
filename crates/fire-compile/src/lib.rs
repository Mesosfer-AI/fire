#![forbid(unsafe_code)]
//! Fast SSA graph compiler, operator/epilogue fusion, symbolic shape tracing,
//! linear-scan static memory planner, and joint forward-backward AOT Autograd compiler.

pub mod aot_autograd;
pub mod executor;
pub mod executor_wave14;
pub mod fusion;
pub mod ir;
pub mod ir_wave14;
pub mod liveness;
pub mod trace;

pub use aot_autograd::{compile_training_graph, CompiledTrainingGraph, TrainingStepReport};
pub use executor::{CompileReport, CompiledGraph};
pub use fusion::optimize_graph;
pub use ir::{GraphBuilder, IrGraph, IrNode, IrOp, IrPadMode, SymDim, ValueId};
pub use liveness::{plan_memory, BufferSlotId, MemoryPlan, MemoryPlanStats, ValueLiveness};
pub use trace::{trace_fn, TracedTensor, Tracer};
