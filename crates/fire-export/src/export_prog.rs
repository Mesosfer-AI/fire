//! Dynamic-shape `ExportedProgram` runtime, input constraint validation, and portable
//! bundle serialization (`program.json` + `weights.safetensors`, `torch.export` equivalent).

pub mod bundle_io_run;
mod bundle_ops_de;
mod bundle_ops_ser;
pub mod specs_constraints;
pub mod sym_propagation;

pub use specs_constraints::*;

#[allow(unused_imports)]
pub(crate) use sym_propagation::derive_node_sym_shapes;
pub(crate) use sym_propagation::propagate_program_sym_shapes;

#[cfg(test)]
mod tests;
