#![forbid(unsafe_code)]
//! Hierarchical profiler with Chrome trace JSON export, dynamic-shape `ExportedProgram`,
//! and zero-dependency ONNX `ModelProto` binary wire exporter.

pub mod export_prog;
pub mod onnx;
pub mod profiler;
pub mod proto_wire;

pub use export_prog::{export_program, DimConstraint, ExportedProgram, TensorSpec};
pub use onnx::{
    dtype_to_onnx_elem_type, export_onnx_bytes, export_onnx_file, inspect_onnx_bytes,
    OnnxModelSummary, DEFAULT_ONNX_OPSET, ONNX_IR_VERSION,
};
pub use profiler::{
    record_function, record_function_with_shapes, OpProfileRow, ProfileEvent, ProfileSession,
    ProfilerAction, ProfilerActivity, ProfilerConfig, ProfilerSchedule, RecordScope,
};
pub use proto_wire::{ProtoField, ProtoReader, ProtoWriter, WireType};
