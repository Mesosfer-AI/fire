//! Zero-dependency ONNX `ModelProto` (`ir_version=9`, `opset=18`) binary exporter and
//! structural wire inspector built directly on [`crate::proto_wire`].
//!
//! Follows the official `onnx.proto3` binary wire schema for `ModelProto`, `GraphProto`,
//! `NodeProto`, `TensorProto`, `ValueInfoProto`, `TypeProto`, `TensorShapeProto`, and
//! `AttributeProto`.

pub mod inspector;
mod lower_attn_moe_ext;
mod lower_core_ops;
mod lower_spatial_nn;
pub mod proto_emit;

pub use inspector::*;
pub use proto_emit::*;

#[cfg(test)]
mod tests_core;
#[cfg(test)]
mod tests_ext;
