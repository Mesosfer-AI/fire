//! Zero-dependency ONNX `ModelProto` (`ir_version=9`, `opset=18`) binary exporter and
//! structural wire inspector built directly on [`crate::proto_wire`].
//!
//! Follows the official `onnx.proto3` binary wire schema for `ModelProto`, `GraphProto`,
//! `NodeProto`, `TensorProto`, `ValueInfoProto`, `TypeProto`, `TensorShapeProto`, and
//! `AttributeProto`.

use std::fs;
use std::path::Path;

use fire_backend::{BinaryOp, FusedStep, ReduceOp, UnaryOp};
use fire_compile::{IrOp, IrPadMode, SymDim};
use fire_tensor::Tensor;
use fire_types::{DType, FireError, FireResult};

use crate::export_prog::{ExportedProgram, TensorSpec};
use crate::proto_wire::{ProtoField, ProtoReader, ProtoWriter};

#[path = "onnx_wave14.rs"]
mod onnx_wave14;

/// ONNX IR version emitted in `ModelProto.ir_version`.
pub const ONNX_IR_VERSION: i64 = 9;

/// Default ONNX `ai.onnx` opset version emitted in `ModelProto.opset_import`.
pub const DEFAULT_ONNX_OPSET: i64 = 18;

const PRODUCER_NAME: &str = "fire";
const PRODUCER_VERSION: &str = env!("CARGO_PKG_VERSION");
const DEFAULT_GRAPH_NAME: &str = "fire_exported_graph";

/// Upper bound on nodes / initializers inspected in [`inspect_onnx_bytes`] to cap memory use.
const MAX_INSPECT_ITEMS: usize = 1_000_000;

/// ONNX `AttributeProto.AttributeType` enum discriminants (`onnx.proto3`).
mod attr_type {
    pub const FLOAT: u64 = 1;
    pub const INT: u64 = 2;
    pub const STRING: u64 = 3;
    pub const TENSOR: u64 = 4;
    pub const INTS: u64 = 7;
}

/// Structural summary returned by [`inspect_onnx_bytes`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxModelSummary {
    pub ir_version: i64,
    pub producer_name: String,
    pub opset_version: i64,
    pub graph_name: String,
    pub num_nodes: usize,
    pub op_types: Vec<String>,
    pub num_initializers: usize,
    pub input_names: Vec<String>,
    pub output_names: Vec<String>,
}

/// Maps a Fire [`DType`] to the official ONNX `TensorProto.DataType` integer enum.
pub fn dtype_to_onnx_elem_type(dtype: DType) -> i32 {
    match dtype {
        DType::F32 => 1,
        DType::U8 => 2,
        DType::I8 => 3,
        DType::U16 => 4,
        DType::I16 => 5,
        DType::I32 => 6,
        DType::I64 => 7,
        DType::Bool => 9,
        DType::F16 => 10,
        DType::F64 => 11,
        DType::U32 => 12,
        DType::U64 => 13,
        DType::Complex64 => 14,
        DType::Complex128 => 15,
        DType::BF16 => 16,
        DType::F8E4M3Fn => 17,
        DType::F8E5M2 => 19,
    }
}

/// Exports `program` to standard ONNX `ModelProto` binary protobuf bytes.
pub fn export_onnx_bytes(program: &ExportedProgram, opset_version: i64) -> FireResult<Vec<u8>> {
    if opset_version < 1 {
        return Err(FireError::InvalidArgument(format!(
            "ONNX opset_version must be >= 1, got {opset_version}"
        )));
    }

    let (graph_bytes, uses_fire_domain) = encode_graph_proto(program, opset_version)?;

    let mut opset = ProtoWriter::new();
    // OperatorSetIdProto: 1=domain ("" for default ai.onnx), 2=version
    opset.write_string_field(1, "");
    opset.write_int64_field(2, opset_version);

    let mut model = ProtoWriter::with_capacity(graph_bytes.len().saturating_add(160));
    // ModelProto:
    // 1=ir_version, 2=producer_name, 3=producer_version, 7=graph, 8=opset_import
    model.write_int64_field(1, ONNX_IR_VERSION);
    model.write_string_field(2, PRODUCER_NAME);
    model.write_string_field(3, PRODUCER_VERSION);
    model.write_message_field(7, &graph_bytes);
    model.write_message_field(8, &opset);
    if uses_fire_domain {
        let mut fire_opset = ProtoWriter::new();
        fire_opset.write_string_field(1, onnx_wave14::FIRE_ONNX_DOMAIN);
        fire_opset.write_int64_field(2, onnx_wave14::FIRE_ONNX_DOMAIN_VERSION);
        model.write_message_field(8, &fire_opset);
    }
    Ok(model.into_bytes())
}

/// Exports `program` to an `.onnx` binary protobuf file at `path`.
pub fn export_onnx_file(
    program: &ExportedProgram,
    path: &Path,
    opset_version: i64,
) -> FireResult<()> {
    let bytes = export_onnx_bytes(program, opset_version)?;
    fs::write(path, bytes).map_err(|e| {
        FireError::IoError(format!(
            "Failed to write ONNX model to '{}': {e}",
            path.display()
        ))
    })
}

/// Parses and structurally verifies raw ONNX `ModelProto` protobuf bytes via [`ProtoReader`].
pub fn inspect_onnx_bytes(bytes: &[u8]) -> FireResult<OnnxModelSummary> {
    let mut reader = ProtoReader::new(bytes);
    let mut ir_version: i64 = 0;
    let mut producer_name = String::new();
    let mut opset_version: i64 = 0;
    let mut graph_summary: Option<GraphSummary> = None;

    while let Some((field_num, field)) = reader.next_field()? {
        match field_num {
            1 => ir_version = field.as_i64()?,
            2 => producer_name = field.as_str()?.to_string(),
            7 => {
                if graph_summary.is_some() {
                    return Err(FireError::IoError(
                        "ONNX ModelProto contains duplicate graph field".into(),
                    ));
                }
                graph_summary = Some(inspect_graph_proto(field.as_submessage()?)?);
            }
            8 => {
                let (domain, version) = inspect_opset_import(field.as_submessage()?)?;
                if domain.is_empty() || opset_version == 0 {
                    opset_version = version;
                }
            }
            _ => {}
        }
    }

    if ir_version <= 0 {
        return Err(FireError::IoError(format!(
            "ONNX ModelProto missing or invalid ir_version ({ir_version})"
        )));
    }
    let graph = graph_summary.ok_or_else(|| {
        FireError::IoError("ONNX ModelProto is missing required GraphProto (field 7)".into())
    })?;

    Ok(OnnxModelSummary {
        ir_version,
        producer_name,
        opset_version,
        graph_name: graph.name,
        num_nodes: graph.op_types.len(),
        op_types: graph.op_types,
        num_initializers: graph.num_initializers,
        input_names: graph.input_names,
        output_names: graph.output_names,
    })
}

// ---------------------------------------------------------------------------
// ONNX GraphProto / NodeProto / TensorProto / ValueInfoProto encoding
// ---------------------------------------------------------------------------

struct OnnxEmitter {
    nodes: Vec<Vec<u8>>,
    next_tmp: usize,
    uses_fire_domain: bool,
}

impl OnnxEmitter {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            next_tmp: 0,
            uses_fire_domain: false,
        }
    }

    fn fresh_name(&mut self, prefix: &str) -> String {
        let id = self.next_tmp;
        self.next_tmp += 1;
        format!("{prefix}_{id}")
    }

    fn emit_node(
        &mut self,
        op_type: &str,
        name: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: &[ProtoWriter],
    ) {
        self.emit_domain_node("", op_type, name, inputs, outputs, attrs);
    }

    fn emit_domain_node(
        &mut self,
        domain: &str,
        op_type: &str,
        name: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: &[ProtoWriter],
    ) {
        if domain == onnx_wave14::FIRE_ONNX_DOMAIN {
            self.uses_fire_domain = true;
        }
        let mut w = ProtoWriter::new();
        for inp in inputs {
            w.write_string_field(1, inp);
        }
        for out in outputs {
            w.write_string_field(2, out);
        }
        w.write_string_field(3, name);
        w.write_string_field(4, op_type);
        for attr in attrs {
            w.write_message_field(5, attr);
        }
        if !domain.is_empty() {
            w.write_string_field(7, domain);
        }
        self.nodes.push(w.into_bytes());
    }

    fn emit_i64_1d_const(&mut self, prefix: &str, values: &[i64]) -> String {
        let out_name = self.fresh_name(prefix);
        let mut raw = Vec::with_capacity(values.len().saturating_mul(8));
        for &v in values {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let tensor_proto = encode_raw_tensor_proto(
            &out_name,
            &[values.len() as i64],
            dtype_to_onnx_elem_type(DType::I64),
            &raw,
        );
        let attr = encode_attr_tensor("value", &tensor_proto);
        self.emit_node("Constant", &out_name, &[], &[&out_name], &[attr]);
        out_name
    }

    fn emit_i64_scalar_const(&mut self, prefix: &str, value: i64) -> String {
        let out_name = self.fresh_name(prefix);
        let raw = value.to_le_bytes();
        let tensor_proto =
            encode_raw_tensor_proto(&out_name, &[], dtype_to_onnx_elem_type(DType::I64), &raw);
        let attr = encode_attr_tensor("value", &tensor_proto);
        self.emit_node("Constant", &out_name, &[], &[&out_name], &[attr]);
        out_name
    }

    fn emit_scalar_const(&mut self, prefix: &str, value: f64, dtype: DType) -> String {
        let out_name = self.fresh_name(prefix);
        let val_f32 = value as f32;
        let (elem_type, raw): (i32, Vec<u8>) = match dtype {
            DType::F64 => (
                dtype_to_onnx_elem_type(DType::F64),
                value.to_le_bytes().to_vec(),
            ),
            DType::F16 => (
                dtype_to_onnx_elem_type(DType::F16),
                DType::f32_to_f16_bits(val_f32).to_le_bytes().to_vec(),
            ),
            DType::BF16 => (
                dtype_to_onnx_elem_type(DType::BF16),
                DType::f32_to_bf16_bits(val_f32).to_le_bytes().to_vec(),
            ),
            DType::F8E4M3Fn => (
                dtype_to_onnx_elem_type(DType::F8E4M3Fn),
                vec![DType::f32_to_f8e4m3fn_bits(val_f32)],
            ),
            DType::F8E5M2 => (
                dtype_to_onnx_elem_type(DType::F8E5M2),
                vec![DType::f32_to_f8e5m2_bits(val_f32)],
            ),
            _ => (
                dtype_to_onnx_elem_type(DType::F32),
                val_f32.to_le_bytes().to_vec(),
            ),
        };
        let tensor_proto = encode_raw_tensor_proto(&out_name, &[], elem_type, &raw);
        let attr = encode_attr_tensor("value", &tensor_proto);
        self.emit_node("Constant", &out_name, &[], &[&out_name], &[attr]);
        out_name
    }

    fn emit_1d_fill_const(&mut self, prefix: &str, len: usize, value: f32, dtype: DType) -> String {
        let out_name = self.fresh_name(prefix);
        let (elem_type, unit): (i32, Vec<u8>) = match dtype {
            DType::F64 => (
                dtype_to_onnx_elem_type(DType::F64),
                f64::from(value).to_le_bytes().to_vec(),
            ),
            DType::F16 => (
                dtype_to_onnx_elem_type(DType::F16),
                DType::f32_to_f16_bits(value).to_le_bytes().to_vec(),
            ),
            DType::BF16 => (
                dtype_to_onnx_elem_type(DType::BF16),
                DType::f32_to_bf16_bits(value).to_le_bytes().to_vec(),
            ),
            DType::F8E4M3Fn => (
                dtype_to_onnx_elem_type(DType::F8E4M3Fn),
                vec![DType::f32_to_f8e4m3fn_bits(value)],
            ),
            DType::F8E5M2 => (
                dtype_to_onnx_elem_type(DType::F8E5M2),
                vec![DType::f32_to_f8e5m2_bits(value)],
            ),
            _ => (
                dtype_to_onnx_elem_type(DType::F32),
                value.to_le_bytes().to_vec(),
            ),
        };
        let mut raw = Vec::with_capacity(len.saturating_mul(unit.len()));
        for _ in 0..len {
            raw.extend_from_slice(&unit);
        }
        let tensor_proto = encode_raw_tensor_proto(&out_name, &[len as i64], elem_type, &raw);
        let attr = encode_attr_tensor("value", &tensor_proto);
        self.emit_node("Constant", &out_name, &[], &[&out_name], &[attr]);
        out_name
    }

    fn emit_unary(&mut self, op: UnaryOp, input: &str, output: &str, dtype: DType) {
        if let Some(op_type) = direct_onnx_unary(op) {
            let name = self.fresh_name(op_type);
            self.emit_node(op_type, &name, &[input], &[output], &[]);
            return;
        }
        match op {
            UnaryOp::Gelu => {
                // ONNX Opset-18 standard decomposition: 0.5 * x * (1.0 + Erf(x * (1 / sqrt(2))))
                let inv_sqrt2 = self.emit_scalar_const(
                    "gelu_inv_sqrt2",
                    std::f64::consts::FRAC_1_SQRT_2,
                    dtype,
                );
                let one = self.emit_scalar_const("gelu_one", 1.0, dtype);
                let half = self.emit_scalar_const("gelu_half", 0.5, dtype);
                let scaled = self.fresh_name("gelu_scaled");
                let erf_out = self.fresh_name("gelu_erf");
                let one_plus_erf = self.fresh_name("gelu_one_plus_erf");
                let half_x = self.fresh_name("gelu_half_x");
                let mul1_n = self.fresh_name("Mul");
                let erf_n = self.fresh_name("Erf");
                let add_n = self.fresh_name("Add");
                let mul2_n = self.fresh_name("Mul");
                let mul3_n = self.fresh_name("Mul");
                self.emit_node("Mul", &mul1_n, &[input, &inv_sqrt2], &[&scaled], &[]);
                self.emit_node("Erf", &erf_n, &[&scaled], &[&erf_out], &[]);
                self.emit_node("Add", &add_n, &[&erf_out, &one], &[&one_plus_erf], &[]);
                self.emit_node("Mul", &mul2_n, &[input, &half], &[&half_x], &[]);
                self.emit_node("Mul", &mul3_n, &[&half_x, &one_plus_erf], &[output], &[]);
            }
            UnaryOp::Silu => {
                let sig = self.fresh_name("silu_sig");
                let sig_n = self.fresh_name("Sigmoid");
                let mul_n = self.fresh_name("Mul");
                self.emit_node("Sigmoid", &sig_n, &[input], &[&sig], &[]);
                self.emit_node("Mul", &mul_n, &[input, &sig], &[output], &[]);
            }
            UnaryOp::Rsqrt => {
                let sq = self.fresh_name("rsqrt_sqrt");
                let sq_n = self.fresh_name("Sqrt");
                let rc_n = self.fresh_name("Reciprocal");
                self.emit_node("Sqrt", &sq_n, &[input], &[&sq], &[]);
                self.emit_node("Reciprocal", &rc_n, &[&sq], &[output], &[]);
            }
            UnaryOp::Square => {
                let mul_n = self.fresh_name("Mul");
                self.emit_node("Mul", &mul_n, &[input, input], &[output], &[]);
            }
            UnaryOp::Expm1 => {
                let ex = self.fresh_name("expm1_exp");
                let one = self.emit_scalar_const("const_one", 1.0, dtype);
                let ex_n = self.fresh_name("Exp");
                let sub_n = self.fresh_name("Sub");
                self.emit_node("Exp", &ex_n, &[input], &[&ex], &[]);
                self.emit_node("Sub", &sub_n, &[&ex, &one], &[output], &[]);
            }
            UnaryOp::Log1p => {
                let one = self.emit_scalar_const("const_one", 1.0, dtype);
                let xp1 = self.fresh_name("log1p_add");
                let add_n = self.fresh_name("Add");
                let log_n = self.fresh_name("Log");
                self.emit_node("Add", &add_n, &[input, &one], &[&xp1], &[]);
                self.emit_node("Log", &log_n, &[&xp1], &[output], &[]);
            }
            UnaryOp::Erfc => {
                let erf_out = self.fresh_name("erfc_erf");
                let one = self.emit_scalar_const("const_one", 1.0, dtype);
                let erf_n = self.fresh_name("Erf");
                let sub_n = self.fresh_name("Sub");
                self.emit_node("Erf", &erf_n, &[input], &[&erf_out], &[]);
                self.emit_node("Sub", &sub_n, &[&one, &erf_out], &[output], &[]);
            }
            UnaryOp::Trunc => {
                let abs_out = self.fresh_name("trunc_abs");
                let flr_out = self.fresh_name("trunc_floor");
                let sgn_out = self.fresh_name("trunc_sign");
                let abs_n = self.fresh_name("Abs");
                let flr_n = self.fresh_name("Floor");
                let sgn_n = self.fresh_name("Sign");
                let mul_n = self.fresh_name("Mul");
                self.emit_node("Abs", &abs_n, &[input], &[&abs_out], &[]);
                self.emit_node("Floor", &flr_n, &[&abs_out], &[&flr_out], &[]);
                self.emit_node("Sign", &sgn_n, &[input], &[&sgn_out], &[]);
                self.emit_node("Mul", &mul_n, &[&sgn_out, &flr_out], &[output], &[]);
            }
            // All other variants were matched by `direct_onnx_unary`.
            _ => {
                let name = self.fresh_name("Identity");
                self.emit_node("Identity", &name, &[input], &[output], &[]);
            }
        }
    }
}

fn direct_onnx_unary(op: UnaryOp) -> Option<&'static str> {
    match op {
        UnaryOp::Neg => Some("Neg"),
        UnaryOp::Abs => Some("Abs"),
        UnaryOp::Exp => Some("Exp"),
        UnaryOp::Log => Some("Log"),
        UnaryOp::Sqrt => Some("Sqrt"),
        UnaryOp::Relu => Some("Relu"),
        UnaryOp::Tanh => Some("Tanh"),
        UnaryOp::Sigmoid => Some("Sigmoid"),
        UnaryOp::Sin => Some("Sin"),
        UnaryOp::Cos => Some("Cos"),
        UnaryOp::Reciprocal => Some("Reciprocal"),
        UnaryOp::Asin => Some("Asin"),
        UnaryOp::Acos => Some("Acos"),
        UnaryOp::Atan => Some("Atan"),
        UnaryOp::Sinh => Some("Sinh"),
        UnaryOp::Cosh => Some("Cosh"),
        UnaryOp::Erf => Some("Erf"),
        UnaryOp::Floor => Some("Floor"),
        UnaryOp::Ceil => Some("Ceil"),
        UnaryOp::Round => Some("Round"),
        UnaryOp::Sign => Some("Sign"),
        UnaryOp::Acosh => Some("Acosh"),
        UnaryOp::Asinh => Some("Asinh"),
        UnaryOp::Atanh => Some("Atanh"),
        UnaryOp::Gelu
        | UnaryOp::Silu
        | UnaryOp::Rsqrt
        | UnaryOp::Square
        | UnaryOp::Expm1
        | UnaryOp::Log1p
        | UnaryOp::Erfc
        | UnaryOp::Trunc => None,
    }
}

fn binary_op_to_onnx(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "Add",
        BinaryOp::Sub => "Sub",
        BinaryOp::Mul => "Mul",
        BinaryOp::Div => "Div",
        BinaryOp::Maximum => "Max",
        BinaryOp::Minimum => "Min",
    }
}

fn encode_graph_proto(
    program: &ExportedProgram,
    opset_version: i64,
) -> FireResult<(Vec<u8>, bool)> {
    let graph = &program.graph;
    let num_user = program.user_input_specs.len();
    let outputs = graph.outputs();
    let node_syms = crate::export_prog::propagate_program_sym_shapes(program)?;

    // Assign deterministic SSA tensor names across inputs, intermediates, and outputs.
    let mut val_names: Vec<String> = vec![String::new(); graph.nodes.len()];
    for node in &graph.nodes {
        val_names[node.id] = match node.op {
            IrOp::Input(slot) => {
                if slot < num_user {
                    program.user_input_specs[slot].name.clone()
                } else {
                    let p_idx = slot - num_user;
                    program.param_names.get(p_idx).cloned().ok_or_else(|| {
                        FireError::InvalidArgument(format!(
                            "Missing parameter name for graph slot {slot}"
                        ))
                    })?
                }
            }
            _ => format!("v_{}", node.id),
        };
    }

    // Bind the first output spec name directly to non-input output nodes to avoid extra Identity ops.
    for (out_idx, &out_id) in outputs.iter().enumerate() {
        let Some(node) = graph.node(out_id) else {
            return Err(FireError::InvalidArgument(format!(
                "Output ValueId {out_id} out of bounds"
            )));
        };
        let Some(spec) = program.output_specs.get(out_idx) else {
            return Err(FireError::InvalidArgument(format!(
                "Missing output_spec for output index {out_idx}"
            )));
        };
        if !node.is_input() && val_names[out_id].starts_with("v_") {
            val_names[out_id] = spec.name.clone();
        }
    }

    let mut emitter = OnnxEmitter::new();
    for node in &graph.nodes {
        let out_name = val_names[node.id].clone();
        match &node.op {
            IrOp::Input(_) => {}
            IrOp::Matmul { a, b } => {
                let n = emitter.fresh_name("MatMul");
                emitter.emit_node(
                    "MatMul",
                    &n,
                    &[&val_names[*a], &val_names[*b]],
                    &[&out_name],
                    &[],
                );
            }
            IrOp::MatmulEpilogue {
                lhs,
                rhs,
                bias,
                activation,
            } => {
                let mm_out = if bias.is_none() && activation.is_none() {
                    out_name.clone()
                } else {
                    emitter.fresh_name("mm")
                };
                let mm_name = emitter.fresh_name("MatMul");
                emitter.emit_node(
                    "MatMul",
                    &mm_name,
                    &[&val_names[*lhs], &val_names[*rhs]],
                    &[&mm_out],
                    &[],
                );

                let post_bias = if let Some(b_id) = bias {
                    let add_out = if activation.is_none() {
                        out_name.clone()
                    } else {
                        emitter.fresh_name("mm_bias")
                    };
                    let add_name = emitter.fresh_name("Add");
                    emitter.emit_node(
                        "Add",
                        &add_name,
                        &[&mm_out, &val_names[*b_id]],
                        &[&add_out],
                        &[],
                    );
                    add_out
                } else {
                    mm_out
                };

                if let Some(act) = activation {
                    emitter.emit_unary(*act, &post_bias, &out_name, node.dtype);
                }
            }
            IrOp::Binary { op, a, b } => {
                let op_type = binary_op_to_onnx(*op);
                let n = emitter.fresh_name(op_type);
                emitter.emit_node(
                    op_type,
                    &n,
                    &[&val_names[*a], &val_names[*b]],
                    &[&out_name],
                    &[],
                );
            }
            IrOp::Unary { op, x } => {
                emitter.emit_unary(*op, &val_names[*x], &out_name, node.dtype);
            }
            IrOp::Softmax { x, dim } => {
                let n = emitter.fresh_name("Softmax");
                let axis_attr = encode_attr_int("axis", *dim as i64);
                emitter.emit_node("Softmax", &n, &[&val_names[*x]], &[&out_name], &[axis_attr]);
            }
            IrOp::LayerNorm {
                input,
                weight,
                bias,
                eps,
            } => {
                let n = emitter.fresh_name("LayerNormalization");
                let attrs = [
                    encode_attr_int("axis", -1),
                    encode_attr_float("epsilon", *eps),
                ];
                emitter.emit_node(
                    "LayerNormalization",
                    &n,
                    &[&val_names[*input], &val_names[*weight], &val_names[*bias]],
                    &[&out_name],
                    &attrs,
                );
            }
            IrOp::RmsNorm { x, weight, eps } => {
                let n = emitter.fresh_name("SimplifiedLayerNormalization");
                let attrs = [
                    encode_attr_int("axis", -1),
                    encode_attr_float("epsilon", *eps),
                ];
                emitter.emit_node(
                    "SimplifiedLayerNormalization",
                    &n,
                    &[&val_names[*x], &val_names[*weight]],
                    &[&out_name],
                    &attrs,
                );
            }
            IrOp::Reshape {
                input,
                target_shape,
            } => {
                let dims_i64: Vec<i64> = target_shape.iter().map(|&d| d as i64).collect();
                let shape_const = emitter.emit_i64_1d_const("reshape_shape", &dims_i64);
                let n = emitter.fresh_name("Reshape");
                emitter.emit_node(
                    "Reshape",
                    &n,
                    &[&val_names[*input], &shape_const],
                    &[&out_name],
                    &[],
                );
            }
            IrOp::Transpose { input, dim0, dim1 } => {
                let in_node = graph.node(*input).ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "Transpose references invalid ValueId {input}"
                    ))
                })?;
                let rank = in_node.shape.rank();
                let mut perm: Vec<i64> = (0..rank as i64).collect();
                if rank > 0 {
                    let d0 = in_node.shape.resolve_dim(*dim0)?;
                    let d1 = in_node.shape.resolve_dim(*dim1)?;
                    perm.swap(d0, d1);
                }
                let n = emitter.fresh_name("Transpose");
                let perm_attr = encode_attr_ints("perm", &perm);
                emitter.emit_node(
                    "Transpose",
                    &n,
                    &[&val_names[*input]],
                    &[&out_name],
                    &[perm_attr],
                );
            }
            IrOp::Reduce {
                op,
                input,
                dims,
                keepdim,
            } => {
                let axes_i64: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
                let axes_const = (!axes_i64.is_empty())
                    .then(|| emitter.emit_i64_1d_const("reduce_axes", &axes_i64));
                let keepdims_attr = encode_attr_int("keepdims", i64::from(*keepdim));

                match op {
                    ReduceOp::Sum | ReduceOp::Mean | ReduceOp::Max => {
                        let op_type = match op {
                            ReduceOp::Sum => "ReduceSum",
                            ReduceOp::Mean => "ReduceMean",
                            _ => "ReduceMax",
                        };
                        let n = emitter.fresh_name(op_type);
                        if let Some(ref axes) = axes_const {
                            emitter.emit_node(
                                op_type,
                                &n,
                                &[&val_names[*input], axes],
                                &[&out_name],
                                &[keepdims_attr],
                            );
                        } else {
                            emitter.emit_node(
                                op_type,
                                &n,
                                &[&val_names[*input]],
                                &[&out_name],
                                &[keepdims_attr],
                            );
                        }
                    }
                    ReduceOp::Var => {
                        // Population variance: ReduceMean((x - ReduceMean(x, keepdims=1))^2).
                        let mean_val = emitter.fresh_name("var_mean");
                        let mean_n = emitter.fresh_name("ReduceMean");
                        let keep1 = encode_attr_int("keepdims", 1);
                        if let Some(ref axes) = axes_const {
                            emitter.emit_node(
                                "ReduceMean",
                                &mean_n,
                                &[&val_names[*input], axes],
                                &[&mean_val],
                                &[keep1],
                            );
                        } else {
                            emitter.emit_node(
                                "ReduceMean",
                                &mean_n,
                                &[&val_names[*input]],
                                &[&mean_val],
                                &[keep1],
                            );
                        }
                        let diff_val = emitter.fresh_name("var_diff");
                        let sub_n = emitter.fresh_name("Sub");
                        emitter.emit_node(
                            "Sub",
                            &sub_n,
                            &[&val_names[*input], &mean_val],
                            &[&diff_val],
                            &[],
                        );
                        let sq_val = emitter.fresh_name("var_sq");
                        let mul_n = emitter.fresh_name("Mul");
                        emitter.emit_node("Mul", &mul_n, &[&diff_val, &diff_val], &[&sq_val], &[]);
                        let out_n = emitter.fresh_name("ReduceMean");
                        if let Some(ref axes) = axes_const {
                            emitter.emit_node(
                                "ReduceMean",
                                &out_n,
                                &[&sq_val, axes],
                                &[&out_name],
                                &[keepdims_attr],
                            );
                        } else {
                            emitter.emit_node(
                                "ReduceMean",
                                &out_n,
                                &[&sq_val],
                                &[&out_name],
                                &[keepdims_attr],
                            );
                        }
                    }
                }
            }
            IrOp::Embedding { weight, indices } => {
                let n = emitter.fresh_name("Gather");
                let axis_attr = encode_attr_int("axis", 0);
                emitter.emit_node(
                    "Gather",
                    &n,
                    &[&val_names[*weight], &val_names[*indices]],
                    &[&out_name],
                    &[axis_attr],
                );
            }
            IrOp::FusedChain { steps, inputs } => {
                lower_fused_chain(
                    &mut emitter,
                    steps,
                    inputs,
                    &val_names,
                    &out_name,
                    node.dtype,
                )?;
            }
            IrOp::Sdpa {
                q,
                k,
                v,
                is_causal,
                enable_gqa,
            } => {
                if !*is_causal && !*enable_gqa {
                    let q_node = graph.node(*q).ok_or_else(|| {
                        FireError::InvalidArgument(format!("SDPA references invalid q ValueId {q}"))
                    })?;
                    let head_dim = q_node.shape.dims().last().copied().unwrap_or(1).max(1);
                    let scale = 1.0f64 / (head_dim as f64).sqrt();

                    let k_t = emitter.fresh_name("sdpa_kt");
                    let t_n = emitter.fresh_name("Transpose");
                    let perm_attr = encode_attr_ints("perm", &[0, 1, 3, 2]);
                    emitter.emit_node("Transpose", &t_n, &[&val_names[*k]], &[&k_t], &[perm_attr]);

                    let scores = emitter.fresh_name("sdpa_scores");
                    let mm1_n = emitter.fresh_name("MatMul");
                    emitter.emit_node("MatMul", &mm1_n, &[&val_names[*q], &k_t], &[&scores], &[]);

                    let scale_c = emitter.emit_scalar_const("sdpa_scale", scale, node.dtype);
                    let scaled = emitter.fresh_name("sdpa_scaled");
                    let mul_n = emitter.fresh_name("Mul");
                    emitter.emit_node("Mul", &mul_n, &[&scores, &scale_c], &[&scaled], &[]);

                    let probs = emitter.fresh_name("sdpa_probs");
                    let sm_n = emitter.fresh_name("Softmax");
                    let sm_attr = encode_attr_int("axis", -1);
                    emitter.emit_node("Softmax", &sm_n, &[&scaled], &[&probs], &[sm_attr]);

                    let mm2_n = emitter.fresh_name("MatMul");
                    emitter.emit_node(
                        "MatMul",
                        &mm2_n,
                        &[&probs, &val_names[*v]],
                        &[&out_name],
                        &[],
                    );
                } else {
                    let n = emitter.fresh_name("ScaledDotProductAttention");
                    let attrs = [
                        encode_attr_int("is_causal", i64::from(*is_causal)),
                        encode_attr_int("enable_gqa", i64::from(*enable_gqa)),
                    ];
                    emitter.emit_node(
                        "ScaledDotProductAttention",
                        &n,
                        &[&val_names[*q], &val_names[*k], &val_names[*v]],
                        &[&out_name],
                        &attrs,
                    );
                }
            }
            IrOp::CrossEntropy { logits, targets } => {
                let n = emitter.fresh_name("SoftmaxCrossEntropyLoss");
                let red_attr = encode_attr_string("reduction", b"mean");
                emitter.emit_node(
                    "SoftmaxCrossEntropyLoss",
                    &n,
                    &[&val_names[*logits], &val_names[*targets]],
                    &[&out_name],
                    &[red_attr],
                );
            }
            IrOp::Conv1d {
                input,
                weight,
                bias,
                stride,
                padding,
                dilation,
                groups,
            } => {
                let n = emitter.fresh_name("Conv");
                let attrs = [
                    encode_attr_ints("strides", &[*stride as i64]),
                    encode_attr_ints("pads", &[*padding as i64, *padding as i64]),
                    encode_attr_ints("dilations", &[*dilation as i64]),
                    encode_attr_int("group", *groups as i64),
                ];
                if let Some(b_id) = bias {
                    emitter.emit_node(
                        "Conv",
                        &n,
                        &[&val_names[*input], &val_names[*weight], &val_names[*b_id]],
                        &[&out_name],
                        &attrs,
                    );
                } else {
                    emitter.emit_node(
                        "Conv",
                        &n,
                        &[&val_names[*input], &val_names[*weight]],
                        &[&out_name],
                        &attrs,
                    );
                }
            }
            IrOp::Conv2d {
                input,
                weight,
                bias,
                stride,
                padding,
                dilation,
                groups,
            } => {
                let n = emitter.fresh_name("Conv");
                let attrs = [
                    encode_attr_ints("strides", &[stride[0] as i64, stride[1] as i64]),
                    encode_attr_ints(
                        "pads",
                        &[
                            padding[0] as i64,
                            padding[1] as i64,
                            padding[0] as i64,
                            padding[1] as i64,
                        ],
                    ),
                    encode_attr_ints("dilations", &[dilation[0] as i64, dilation[1] as i64]),
                    encode_attr_int("group", *groups as i64),
                ];
                if let Some(b_id) = bias {
                    emitter.emit_node(
                        "Conv",
                        &n,
                        &[&val_names[*input], &val_names[*weight], &val_names[*b_id]],
                        &[&out_name],
                        &attrs,
                    );
                } else {
                    emitter.emit_node(
                        "Conv",
                        &n,
                        &[&val_names[*input], &val_names[*weight]],
                        &[&out_name],
                        &attrs,
                    );
                }
            }
            IrOp::MaxPool2d {
                input,
                kernel_size,
                stride,
                padding,
            } => {
                let n = emitter.fresh_name("MaxPool");
                let attrs = [
                    encode_attr_ints(
                        "kernel_shape",
                        &[kernel_size[0] as i64, kernel_size[1] as i64],
                    ),
                    encode_attr_ints("strides", &[stride[0] as i64, stride[1] as i64]),
                    encode_attr_ints(
                        "pads",
                        &[
                            padding[0] as i64,
                            padding[1] as i64,
                            padding[0] as i64,
                            padding[1] as i64,
                        ],
                    ),
                ];
                emitter.emit_node("MaxPool", &n, &[&val_names[*input]], &[&out_name], &attrs);
            }
            IrOp::AvgPool2d {
                input,
                kernel_size,
                stride,
                padding,
            } => {
                let n = emitter.fresh_name("AveragePool");
                let attrs = [
                    encode_attr_ints(
                        "kernel_shape",
                        &[kernel_size[0] as i64, kernel_size[1] as i64],
                    ),
                    encode_attr_ints("strides", &[stride[0] as i64, stride[1] as i64]),
                    encode_attr_ints(
                        "pads",
                        &[
                            padding[0] as i64,
                            padding[1] as i64,
                            padding[0] as i64,
                            padding[1] as i64,
                        ],
                    ),
                ];
                emitter.emit_node(
                    "AveragePool",
                    &n,
                    &[&val_names[*input]],
                    &[&out_name],
                    &attrs,
                );
            }
            IrOp::AdaptiveAvgPool2d { input, output_size } => {
                if *output_size == [1, 1] {
                    let n = emitter.fresh_name("GlobalAveragePool");
                    emitter.emit_node(
                        "GlobalAveragePool",
                        &n,
                        &[&val_names[*input]],
                        &[&out_name],
                        &[],
                    );
                } else {
                    let in_node = graph.node(*input).ok_or_else(|| {
                        FireError::InvalidArgument(format!(
                            "AdaptiveAvgPool2d references invalid ValueId {input}"
                        ))
                    })?;
                    let dims = in_node.shape.dims();
                    let divisible = dims.len() == 4
                        && dims[2] > 0
                        && dims[3] > 0
                        && output_size[0] > 0
                        && output_size[1] > 0
                        && dims[2].is_multiple_of(output_size[0])
                        && dims[3].is_multiple_of(output_size[1]);
                    if divisible {
                        let sh = (dims[2] / output_size[0]) as i64;
                        let sw = (dims[3] / output_size[1]) as i64;
                        let n = emitter.fresh_name("AveragePool");
                        let attrs = [
                            encode_attr_ints("kernel_shape", &[sh, sw]),
                            encode_attr_ints("strides", &[sh, sw]),
                        ];
                        emitter.emit_node(
                            "AveragePool",
                            &n,
                            &[&val_names[*input]],
                            &[&out_name],
                            &attrs,
                        );
                    } else {
                        return Err(FireError::UnknownOp(format!(
                            "ONNX opset 18 cannot represent non-divisible AdaptiveAvgPool2d from {dims:?} to {output_size:?}"
                        )));
                    }
                }
            }
            IrOp::BatchNorm2d {
                input,
                weight,
                bias,
                running_mean,
                running_var,
                training: _,
                momentum,
                eps,
            } => {
                let in_node = graph.node(*input).ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "BatchNorm2d references invalid ValueId {input}"
                    ))
                })?;
                let channels = in_node.shape.dims().get(1).copied().unwrap_or(1);
                let scale_name = match weight {
                    Some(id) => val_names[*id].clone(),
                    None => emitter.emit_1d_fill_const("bn_scale", channels, 1.0, node.dtype),
                };
                let bias_name = match bias {
                    Some(id) => val_names[*id].clone(),
                    None => emitter.emit_1d_fill_const("bn_bias", channels, 0.0, node.dtype),
                };
                let mean_name = match running_mean {
                    Some(id) => val_names[*id].clone(),
                    None => emitter.emit_1d_fill_const("bn_mean", channels, 0.0, node.dtype),
                };
                let var_name = match running_var {
                    Some(id) => val_names[*id].clone(),
                    None => emitter.emit_1d_fill_const("bn_var", channels, 1.0, node.dtype),
                };
                let n = emitter.fresh_name("BatchNormalization");
                let attrs = [
                    encode_attr_float("epsilon", *eps),
                    encode_attr_float("momentum", 1.0 - *momentum),
                ];
                emitter.emit_node(
                    "BatchNormalization",
                    &n,
                    &[
                        &val_names[*input],
                        &scale_name,
                        &bias_name,
                        &mean_name,
                        &var_name,
                    ],
                    &[&out_name],
                    &attrs,
                );
            }
            IrOp::GroupNorm {
                input,
                weight,
                bias,
                num_groups,
                eps,
            } => {
                let in_node = graph.node(*input).ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "GroupNorm references invalid ValueId {input}"
                    ))
                })?;
                let rank = in_node.shape.rank();
                if rank < 2 {
                    return Err(FireError::ShapeMismatch(format!(
                        "GroupNorm expects rank >= 2 input [N, C, ...], got {}",
                        in_node.shape
                    )));
                }
                // ONNX Opset 18 GroupNormalization requires scale and bias of shape [num_groups].
                // Apply per-channel affine weight/bias [C] afterwards via Reshape([1, -1, 1, ...]) + Mul/Add.
                let gn_scale = emitter.emit_1d_fill_const("gn_scale", *num_groups, 1.0, node.dtype);
                let gn_bias = emitter.emit_1d_fill_const("gn_bias", *num_groups, 0.0, node.dtype);
                let has_affine = weight.is_some() || bias.is_some();
                let mut cur = if has_affine {
                    emitter.fresh_name("gn_norm")
                } else {
                    out_name.clone()
                };
                let n = emitter.fresh_name("GroupNormalization");
                let attrs = [
                    encode_attr_float("epsilon", *eps),
                    encode_attr_int("num_groups", *num_groups as i64),
                ];
                emitter.emit_node(
                    "GroupNormalization",
                    &n,
                    &[&val_names[*input], &gn_scale, &gn_bias],
                    &[&cur],
                    &attrs,
                );
                if has_affine {
                    let mut affine_shape = vec![1i64; rank];
                    affine_shape[1] = -1;
                    let shape_const = emitter.emit_i64_1d_const("gn_affine_shape", &affine_shape);
                    if let Some(w_id) = weight {
                        let w_node = graph.node(*w_id).ok_or_else(|| {
                            FireError::InvalidArgument(format!(
                                "GroupNorm references invalid weight ValueId {w_id}"
                            ))
                        })?;
                        let w_src = if w_node.dtype == node.dtype {
                            val_names[*w_id].clone()
                        } else {
                            let cast_out = emitter.fresh_name("gn_w_cast");
                            let cast_n = emitter.fresh_name("Cast");
                            let to_attr = encode_attr_int(
                                "to",
                                i64::from(dtype_to_onnx_elem_type(node.dtype)),
                            );
                            emitter.emit_node(
                                "Cast",
                                &cast_n,
                                &[&val_names[*w_id]],
                                &[&cast_out],
                                &[to_attr],
                            );
                            cast_out
                        };
                        let w_reshaped = emitter.fresh_name("gn_w_reshaped");
                        let r_n = emitter.fresh_name("Reshape");
                        emitter.emit_node(
                            "Reshape",
                            &r_n,
                            &[&w_src, &shape_const],
                            &[&w_reshaped],
                            &[],
                        );
                        let mul_out = if bias.is_some() {
                            emitter.fresh_name("gn_scaled")
                        } else {
                            out_name.clone()
                        };
                        let mul_n = emitter.fresh_name("Mul");
                        emitter.emit_node("Mul", &mul_n, &[&cur, &w_reshaped], &[&mul_out], &[]);
                        cur = mul_out;
                    }
                    if let Some(b_id) = bias {
                        let b_node = graph.node(*b_id).ok_or_else(|| {
                            FireError::InvalidArgument(format!(
                                "GroupNorm references invalid bias ValueId {b_id}"
                            ))
                        })?;
                        let b_src = if b_node.dtype == node.dtype {
                            val_names[*b_id].clone()
                        } else {
                            let cast_out = emitter.fresh_name("gn_b_cast");
                            let cast_n = emitter.fresh_name("Cast");
                            let to_attr = encode_attr_int(
                                "to",
                                i64::from(dtype_to_onnx_elem_type(node.dtype)),
                            );
                            emitter.emit_node(
                                "Cast",
                                &cast_n,
                                &[&val_names[*b_id]],
                                &[&cast_out],
                                &[to_attr],
                            );
                            cast_out
                        };
                        let b_reshaped = emitter.fresh_name("gn_b_reshaped");
                        let r_n = emitter.fresh_name("Reshape");
                        emitter.emit_node(
                            "Reshape",
                            &r_n,
                            &[&b_src, &shape_const],
                            &[&b_reshaped],
                            &[],
                        );
                        let add_n = emitter.fresh_name("Add");
                        emitter.emit_node("Add", &add_n, &[&cur, &b_reshaped], &[&out_name], &[]);
                    }
                }
            }
            IrOp::Pad {
                input,
                pad,
                mode,
                value,
            } => {
                let in_node = graph.node(*input).ok_or_else(|| {
                    FireError::InvalidArgument(format!("Pad references invalid ValueId {input}"))
                })?;
                let rank = in_node.shape.rank();
                let num_pairs = pad.len() / 2;
                let non_circular_mode: Option<&[u8]> = match mode {
                    IrPadMode::Constant => Some(b"constant"),
                    IrPadMode::Reflect => Some(b"reflect"),
                    IrPadMode::Replicate => Some(b"edge"),
                    IrPadMode::Circular => None,
                };
                if let Some(mode_bytes) = non_circular_mode {
                    let mut onnx_pads = vec![0i64; rank.saturating_mul(2)];
                    for pair_idx in 0..num_pairs {
                        if pair_idx >= rank {
                            break;
                        }
                        let axis = rank - 1 - pair_idx;
                        onnx_pads[axis] = pad[2 * pair_idx] as i64;
                        onnx_pads[rank + axis] = pad[2 * pair_idx + 1] as i64;
                    }
                    let pads_const = emitter.emit_i64_1d_const("pad_spec", &onnx_pads);
                    let mode_attr = encode_attr_string("mode", mode_bytes);
                    let n = emitter.fresh_name("Pad");
                    if *mode == IrPadMode::Constant {
                        let val_const = emitter.emit_scalar_const("pad_val", *value, node.dtype);
                        emitter.emit_node(
                            "Pad",
                            &n,
                            &[&val_names[*input], &pads_const, &val_const],
                            &[&out_name],
                            &[mode_attr],
                        );
                    } else {
                        emitter.emit_node(
                            "Pad",
                            &n,
                            &[&val_names[*input], &pads_const],
                            &[&out_name],
                            &[mode_attr],
                        );
                    }
                } else {
                    // ONNX Pad mode="wrap" requires opset 19+; lower via opset-18 Slice + Concat.
                    let mut active_axes = Vec::new();
                    for pair_idx in 0..num_pairs {
                        if pair_idx >= rank {
                            break;
                        }
                        let axis = (rank - 1 - pair_idx) as i64;
                        let left = pad[2 * pair_idx] as i64;
                        let right = pad[2 * pair_idx + 1] as i64;
                        if left != 0 || right != 0 {
                            active_axes.push((axis, left, right));
                        }
                    }
                    if active_axes.is_empty() {
                        let id_n = emitter.fresh_name("Identity");
                        emitter.emit_node(
                            "Identity",
                            &id_n,
                            &[&val_names[*input]],
                            &[&out_name],
                            &[],
                        );
                    } else {
                        let mut cur = val_names[*input].clone();
                        for (idx, &(axis, left, right)) in active_axes.iter().enumerate() {
                            let is_last = idx + 1 == active_axes.len();
                            let step_out = if is_last {
                                out_name.clone()
                            } else {
                                emitter.fresh_name("circ_pad")
                            };
                            let axes_c = emitter.emit_i64_1d_const("circ_axes", &[axis]);
                            let mut parts: Vec<String> = Vec::with_capacity(3);
                            if left > 0 {
                                let starts_c = emitter.emit_i64_1d_const("circ_l_starts", &[-left]);
                                let ends_c = emitter.emit_i64_1d_const("circ_l_ends", &[i64::MAX]);
                                let l_out = emitter.fresh_name("circ_left");
                                let s_n = emitter.fresh_name("Slice");
                                emitter.emit_node(
                                    "Slice",
                                    &s_n,
                                    &[&cur, &starts_c, &ends_c, &axes_c],
                                    &[&l_out],
                                    &[],
                                );
                                parts.push(l_out);
                            }
                            if left < 0 || right < 0 {
                                let crop_l = (-left).max(0);
                                let crop_r = (-right).max(0);
                                let end = if crop_r > 0 { -crop_r } else { i64::MAX };
                                let starts_c =
                                    emitter.emit_i64_1d_const("circ_crop_starts", &[crop_l]);
                                let ends_c = emitter.emit_i64_1d_const("circ_crop_ends", &[end]);
                                let s_n = emitter.fresh_name("Slice");
                                if left <= 0 && right <= 0 {
                                    emitter.emit_node(
                                        "Slice",
                                        &s_n,
                                        &[&cur, &starts_c, &ends_c, &axes_c],
                                        &[&step_out],
                                        &[],
                                    );
                                    cur = step_out;
                                    continue;
                                }
                                let mid_out = emitter.fresh_name("circ_mid");
                                emitter.emit_node(
                                    "Slice",
                                    &s_n,
                                    &[&cur, &starts_c, &ends_c, &axes_c],
                                    &[&mid_out],
                                    &[],
                                );
                                parts.push(mid_out);
                            } else {
                                parts.push(cur.clone());
                            }
                            if right > 0 {
                                let starts_c = emitter.emit_i64_1d_const("circ_r_starts", &[0]);
                                let ends_c = emitter.emit_i64_1d_const("circ_r_ends", &[right]);
                                let r_out = emitter.fresh_name("circ_right");
                                let s_n = emitter.fresh_name("Slice");
                                emitter.emit_node(
                                    "Slice",
                                    &s_n,
                                    &[&cur, &starts_c, &ends_c, &axes_c],
                                    &[&r_out],
                                    &[],
                                );
                                parts.push(r_out);
                            }
                            let part_refs: Vec<&str> = parts.iter().map(String::as_str).collect();
                            let concat_n = emitter.fresh_name("Concat");
                            let axis_attr = encode_attr_int("axis", axis);
                            emitter.emit_node(
                                "Concat",
                                &concat_n,
                                &part_refs,
                                &[&step_out],
                                &[axis_attr],
                            );
                            cur = step_out;
                        }
                    }
                }
            }
            IrOp::Clamp { input, min, max } => {
                let min_name = min
                    .map(|v| emitter.emit_scalar_const("clip_min", v, node.dtype))
                    .unwrap_or_default();
                let max_name = max
                    .map(|v| emitter.emit_scalar_const("clip_max", v, node.dtype))
                    .unwrap_or_default();
                let n = emitter.fresh_name("Clip");
                emitter.emit_node(
                    "Clip",
                    &n,
                    &[&val_names[*input], &min_name, &max_name],
                    &[&out_name],
                    &[],
                );
            }
            IrOp::Where { condition, x, y } => {
                let n = emitter.fresh_name("Where");
                emitter.emit_node(
                    "Where",
                    &n,
                    &[&val_names[*condition], &val_names[*x], &val_names[*y]],
                    &[&out_name],
                    &[],
                );
            }
            IrOp::Gather { input, dim, index } => {
                let n = emitter.fresh_name("GatherElements");
                let axis_attr = encode_attr_int("axis", *dim as i64);
                emitter.emit_node(
                    "GatherElements",
                    &n,
                    &[&val_names[*input], &val_names[*index]],
                    &[&out_name],
                    &[axis_attr],
                );
            }
            IrOp::IndexSelect { input, dim, index } => {
                let n = emitter.fresh_name("Gather");
                let axis_attr = encode_attr_int("axis", *dim as i64);
                emitter.emit_node(
                    "Gather",
                    &n,
                    &[&val_names[*input], &val_names[*index]],
                    &[&out_name],
                    &[axis_attr],
                );
            }
            IrOp::LeakyRelu { x, negative_slope } => {
                let n = emitter.fresh_name("LeakyRelu");
                let alpha_attr = encode_attr_float("alpha", *negative_slope as f32);
                emitter.emit_node(
                    "LeakyRelu",
                    &n,
                    &[&val_names[*x]],
                    &[&out_name],
                    &[alpha_attr],
                );
            }
            IrOp::Elu { x, alpha } => {
                let n = emitter.fresh_name("Elu");
                let alpha_attr = encode_attr_float("alpha", *alpha as f32);
                emitter.emit_node("Elu", &n, &[&val_names[*x]], &[&out_name], &[alpha_attr]);
            }
            IrOp::Selu { x } => {
                let n = emitter.fresh_name("Selu");
                let attrs = [
                    encode_attr_float("alpha", 1.673_263_2_f32),
                    encode_attr_float("gamma", 1.050_701_f32),
                ];
                emitter.emit_node("Selu", &n, &[&val_names[*x]], &[&out_name], &attrs);
            }
            IrOp::Mish { x } => {
                let n = emitter.fresh_name("Mish");
                emitter.emit_node("Mish", &n, &[&val_names[*x]], &[&out_name], &[]);
            }
            IrOp::Hardswish { x } => {
                let n = emitter.fresh_name("HardSwish");
                emitter.emit_node("HardSwish", &n, &[&val_names[*x]], &[&out_name], &[]);
            }
            IrOp::Hardsigmoid { x } => {
                let n = emitter.fresh_name("HardSigmoid");
                let attrs = [
                    encode_attr_float("alpha", 1.0_f32 / 6.0_f32),
                    encode_attr_float("beta", 0.5_f32),
                ];
                emitter.emit_node("HardSigmoid", &n, &[&val_names[*x]], &[&out_name], &attrs);
            }
            IrOp::Softplus {
                x,
                beta,
                threshold: _,
            } => {
                if (*beta - 1.0).abs() <= f64::EPSILON {
                    let n = emitter.fresh_name("Softplus");
                    emitter.emit_node("Softplus", &n, &[&val_names[*x]], &[&out_name], &[]);
                } else {
                    let beta_c = emitter.emit_scalar_const("sp_beta", *beta, node.dtype);
                    let scaled = emitter.fresh_name("sp_scaled");
                    let mul_n = emitter.fresh_name("Mul");
                    emitter.emit_node("Mul", &mul_n, &[&val_names[*x], &beta_c], &[&scaled], &[]);
                    let sp = emitter.fresh_name("sp_raw");
                    let sp_n = emitter.fresh_name("Softplus");
                    emitter.emit_node("Softplus", &sp_n, &[&scaled], &[&sp], &[]);
                    let div_n = emitter.fresh_name("Div");
                    emitter.emit_node("Div", &div_n, &[&sp, &beta_c], &[&out_name], &[]);
                }
            }
            IrOp::MseLoss { input, target } => {
                let diff = emitter.fresh_name("mse_diff");
                let sub_n = emitter.fresh_name("Sub");
                emitter.emit_node(
                    "Sub",
                    &sub_n,
                    &[&val_names[*input], &val_names[*target]],
                    &[&diff],
                    &[],
                );
                let sq = emitter.fresh_name("mse_sq");
                let mul_n = emitter.fresh_name("Mul");
                emitter.emit_node("Mul", &mul_n, &[&diff, &diff], &[&sq], &[]);
                let mean_n = emitter.fresh_name("ReduceMean");
                let kd = encode_attr_int("keepdims", 0);
                emitter.emit_node("ReduceMean", &mean_n, &[&sq], &[&out_name], &[kd]);
            }
            IrOp::BceWithLogitsLoss { input, target } => {
                // mean(softplus(x) - x * target)
                let sp = emitter.fresh_name("bce_sp");
                let sp_n = emitter.fresh_name("Softplus");
                emitter.emit_node("Softplus", &sp_n, &[&val_names[*input]], &[&sp], &[]);
                let xt = emitter.fresh_name("bce_xt");
                let mul_n = emitter.fresh_name("Mul");
                emitter.emit_node(
                    "Mul",
                    &mul_n,
                    &[&val_names[*input], &val_names[*target]],
                    &[&xt],
                    &[],
                );
                let elem = emitter.fresh_name("bce_elem");
                let sub_n = emitter.fresh_name("Sub");
                emitter.emit_node("Sub", &sub_n, &[&sp, &xt], &[&elem], &[]);
                let mean_n = emitter.fresh_name("ReduceMean");
                let kd = encode_attr_int("keepdims", 0);
                emitter.emit_node("ReduceMean", &mean_n, &[&elem], &[&out_name], &[kd]);
            }
            IrOp::KlDivLoss {
                input,
                target,
                batchmean,
                log_target,
            } => {
                let elem = if *log_target {
                    let exp_t = emitter.fresh_name("kl_exp_t");
                    let exp_n = emitter.fresh_name("Exp");
                    emitter.emit_node("Exp", &exp_n, &[&val_names[*target]], &[&exp_t], &[]);
                    let diff = emitter.fresh_name("kl_diff");
                    let sub_n = emitter.fresh_name("Sub");
                    emitter.emit_node(
                        "Sub",
                        &sub_n,
                        &[&val_names[*target], &val_names[*input]],
                        &[&diff],
                        &[],
                    );
                    let out_e = emitter.fresh_name("kl_elem");
                    let mul_n = emitter.fresh_name("Mul");
                    emitter.emit_node("Mul", &mul_n, &[&exp_t, &diff], &[&out_e], &[]);
                    out_e
                } else {
                    let zero_c = emitter.emit_scalar_const("kl_zero", 0.0, node.dtype);
                    let eps_c = emitter.emit_scalar_const("kl_eps", 1e-30, node.dtype);
                    let pos_mask = emitter.fresh_name("kl_pos");
                    let gt_n = emitter.fresh_name("Greater");
                    emitter.emit_node(
                        "Greater",
                        &gt_n,
                        &[&val_names[*target], &zero_c],
                        &[&pos_mask],
                        &[],
                    );
                    let safe_t = emitter.fresh_name("kl_safe_t");
                    let max_n = emitter.fresh_name("Max");
                    emitter.emit_node(
                        "Max",
                        &max_n,
                        &[&val_names[*target], &eps_c],
                        &[&safe_t],
                        &[],
                    );
                    let log_t = emitter.fresh_name("kl_log_t");
                    let log_n = emitter.fresh_name("Log");
                    emitter.emit_node("Log", &log_n, &[&safe_t], &[&log_t], &[]);
                    let diff = emitter.fresh_name("kl_diff");
                    let sub_n = emitter.fresh_name("Sub");
                    emitter.emit_node("Sub", &sub_n, &[&log_t, &val_names[*input]], &[&diff], &[]);
                    let prod = emitter.fresh_name("kl_prod");
                    let mul_n = emitter.fresh_name("Mul");
                    emitter.emit_node("Mul", &mul_n, &[&val_names[*target], &diff], &[&prod], &[]);
                    let masked = emitter.fresh_name("kl_elem");
                    let where_n = emitter.fresh_name("Where");
                    emitter.emit_node(
                        "Where",
                        &where_n,
                        &[&pos_mask, &prod, &zero_c],
                        &[&masked],
                        &[],
                    );
                    masked
                };
                let kd = encode_attr_int("keepdims", 0);
                if *batchmean {
                    let in_node = graph.node(*input).ok_or_else(|| {
                        FireError::InvalidArgument(format!(
                            "KlDivLoss references invalid ValueId {input}"
                        ))
                    })?;
                    let sum_val = emitter.fresh_name("kl_sum");
                    let sum_n = emitter.fresh_name("ReduceSum");
                    emitter.emit_node("ReduceSum", &sum_n, &[&elem], &[&sum_val], &[kd]);
                    let batch_val = if in_node.shape.rank() == 0 {
                        emitter.emit_scalar_const("kl_batch", 1.0, node.dtype)
                    } else {
                        let shape_val = emitter.fresh_name("kl_in_shape");
                        let shape_n = emitter.fresh_name("Shape");
                        emitter.emit_node(
                            "Shape",
                            &shape_n,
                            &[&val_names[*input]],
                            &[&shape_val],
                            &[],
                        );
                        let zero_idx = emitter.emit_i64_scalar_const("kl_batch_idx", 0);
                        let batch_i64 = emitter.fresh_name("kl_batch_i64");
                        let gather_n = emitter.fresh_name("Gather");
                        let axis_attr = encode_attr_int("axis", 0);
                        emitter.emit_node(
                            "Gather",
                            &gather_n,
                            &[&shape_val, &zero_idx],
                            &[&batch_i64],
                            &[axis_attr],
                        );
                        let batch_fp = emitter.fresh_name("kl_batch_fp");
                        let cast_n = emitter.fresh_name("Cast");
                        let to_attr =
                            encode_attr_int("to", i64::from(dtype_to_onnx_elem_type(node.dtype)));
                        emitter.emit_node("Cast", &cast_n, &[&batch_i64], &[&batch_fp], &[to_attr]);
                        batch_fp
                    };
                    let div_n = emitter.fresh_name("Div");
                    emitter.emit_node("Div", &div_n, &[&sum_val, &batch_val], &[&out_name], &[]);
                } else {
                    let mean_n = emitter.fresh_name("ReduceMean");
                    emitter.emit_node("ReduceMean", &mean_n, &[&elem], &[&out_name], &[kd]);
                }
            }
            IrOp::Permute { input, dims } => {
                let perm: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
                let n = emitter.fresh_name("Transpose");
                let perm_attr = encode_attr_ints("perm", &perm);
                emitter.emit_node(
                    "Transpose",
                    &n,
                    &[&val_names[*input]],
                    &[&out_name],
                    &[perm_attr],
                );
            }
            IrOp::Slice {
                input,
                dim,
                start,
                end,
                step,
            } => {
                if *step == 0 {
                    return Err(FireError::InvalidArgument(
                        "Cannot export Slice with step == 0 to ONNX".into(),
                    ));
                }
                let start_i64 = (*start).min(i64::MAX as usize) as i64;
                let end_i64 = (*end).min(i64::MAX as usize) as i64;
                let dim_i64 = i64::try_from(*dim).map_err(|_| {
                    FireError::InvalidArgument(format!("Slice dim {dim} exceeds i64::MAX"))
                })?;
                let step_i64 = i64::try_from(*step).map_err(|_| {
                    FireError::InvalidArgument(format!("Slice step {step} exceeds i64::MAX"))
                })?;
                let starts_c = emitter.emit_i64_1d_const("slice_starts", &[start_i64]);
                let ends_c = emitter.emit_i64_1d_const("slice_ends", &[end_i64]);
                let axes_c = emitter.emit_i64_1d_const("slice_axes", &[dim_i64]);
                let steps_c = emitter.emit_i64_1d_const("slice_steps", &[step_i64]);
                let n = emitter.fresh_name("Slice");
                emitter.emit_node(
                    "Slice",
                    &n,
                    &[&val_names[*input], &starts_c, &ends_c, &axes_c, &steps_c],
                    &[&out_name],
                    &[],
                );
            }
            IrOp::Select { input, dim, index } => {
                let idx_c = emitter.emit_i64_scalar_const("select_idx", *index as i64);
                let axis_attr = encode_attr_int("axis", *dim as i64);
                let n = emitter.fresh_name("Gather");
                emitter.emit_node(
                    "Gather",
                    &n,
                    &[&val_names[*input], &idx_c],
                    &[&out_name],
                    &[axis_attr],
                );
            }
            IrOp::Unsqueeze { input, dim } => {
                let axes_c = emitter.emit_i64_1d_const("unsqueeze_axes", &[*dim as i64]);
                let n = emitter.fresh_name("Unsqueeze");
                emitter.emit_node(
                    "Unsqueeze",
                    &n,
                    &[&val_names[*input], &axes_c],
                    &[&out_name],
                    &[],
                );
            }
            IrOp::Squeeze { input, dim } => match dim {
                None => {
                    let n = emitter.fresh_name("Squeeze");
                    emitter.emit_node("Squeeze", &n, &[&val_names[*input]], &[&out_name], &[]);
                }
                Some(d) => {
                    let in_node = graph.node(*input).ok_or_else(|| {
                        FireError::InvalidArgument(format!(
                            "Squeeze references invalid ValueId {input}"
                        ))
                    })?;
                    let dim_sym = node_syms.get(*input).and_then(|s| s.get(*d));
                    let should_squeeze = match dim_sym {
                        Some(SymDim::Symbolic(sym_name)) => {
                            if in_node.shape.dims().get(*d).copied() == Some(1) {
                                return Err(FireError::InvalidArgument(format!(
                                    "Cannot export Squeeze(dim={d}) to ONNX on symbolic dimension '{sym_name}' with example size 1"
                                )));
                            }
                            false
                        }
                        Some(SymDim::Static(n)) => *n == 1,
                        None => in_node.shape.dims().get(*d).copied() == Some(1),
                    };
                    if should_squeeze {
                        let d_i64 = i64::try_from(*d).map_err(|_| {
                            FireError::InvalidArgument(format!("Squeeze dim {d} exceeds i64::MAX"))
                        })?;
                        let axes_c = emitter.emit_i64_1d_const("squeeze_axes", &[d_i64]);
                        let n = emitter.fresh_name("Squeeze");
                        emitter.emit_node(
                            "Squeeze",
                            &n,
                            &[&val_names[*input], &axes_c],
                            &[&out_name],
                            &[],
                        );
                    } else {
                        let n = emitter.fresh_name("Identity");
                        emitter.emit_node("Identity", &n, &[&val_names[*input]], &[&out_name], &[]);
                    }
                }
            },
            IrOp::Cat { inputs, dim } => {
                if inputs.is_empty() {
                    return Err(FireError::InvalidArgument(
                        "Cannot export empty Cat to ONNX".into(),
                    ));
                }
                let mut inp_refs = Vec::with_capacity(inputs.len());
                for &id in inputs {
                    let name = val_names.get(id).ok_or_else(|| {
                        FireError::InvalidArgument(format!("Cat references invalid ValueId {id}"))
                    })?;
                    inp_refs.push(name.as_str());
                }
                let axis_attr = encode_attr_int("axis", *dim as i64);
                let n = emitter.fresh_name("Concat");
                emitter.emit_node("Concat", &n, &inp_refs, &[&out_name], &[axis_attr]);
            }
            IrOp::Stack { inputs, dim } => {
                if inputs.is_empty() {
                    return Err(FireError::InvalidArgument(
                        "Cannot export empty Stack to ONNX".into(),
                    ));
                }
                let axes_c = emitter.emit_i64_1d_const("stack_axes", &[*dim as i64]);
                let mut unsq_names = Vec::with_capacity(inputs.len());
                for &id in inputs {
                    let src_name = val_names.get(id).ok_or_else(|| {
                        FireError::InvalidArgument(format!("Stack references invalid ValueId {id}"))
                    })?;
                    let unsq_out = emitter.fresh_name("stack_unsq");
                    let unsq_n = emitter.fresh_name("Unsqueeze");
                    emitter.emit_node(
                        "Unsqueeze",
                        &unsq_n,
                        &[src_name.as_str(), &axes_c],
                        &[&unsq_out],
                        &[],
                    );
                    unsq_names.push(unsq_out);
                }
                let unsq_refs: Vec<&str> = unsq_names.iter().map(String::as_str).collect();
                let axis_attr = encode_attr_int("axis", *dim as i64);
                let concat_n = emitter.fresh_name("Concat");
                emitter.emit_node("Concat", &concat_n, &unsq_refs, &[&out_name], &[axis_attr]);
            }
            IrOp::LogSoftmax { input, dim } => {
                let n = emitter.fresh_name("LogSoftmax");
                let axis_attr = encode_attr_int("axis", *dim as i64);
                emitter.emit_node(
                    "LogSoftmax",
                    &n,
                    &[&val_names[*input]],
                    &[&out_name],
                    &[axis_attr],
                );
            }
            IrOp::LogSumExp {
                input,
                dims,
                keepdim,
            }
            | IrOp::Amax {
                input,
                dims,
                keepdim,
            }
            | IrOp::Amin {
                input,
                dims,
                keepdim,
            } => {
                let op_type = match &node.op {
                    IrOp::LogSumExp { .. } => "ReduceLogSumExp",
                    IrOp::Amax { .. } => "ReduceMax",
                    _ => "ReduceMin",
                };
                let keepdims_attr = encode_attr_int("keepdims", i64::from(*keepdim));
                let n = emitter.fresh_name(op_type);
                if !dims.is_empty() {
                    let axes_i64: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
                    let axes_c = emitter.emit_i64_1d_const("reduce_axes", &axes_i64);
                    emitter.emit_node(
                        op_type,
                        &n,
                        &[&val_names[*input], &axes_c],
                        &[&out_name],
                        &[keepdims_attr],
                    );
                } else {
                    emitter.emit_node(
                        op_type,
                        &n,
                        &[&val_names[*input]],
                        &[&out_name],
                        &[keepdims_attr],
                    );
                }
            }
            IrOp::Conv3d {
                input,
                weight,
                bias,
                stride,
                padding,
                dilation,
                groups,
            } => {
                let n = emitter.fresh_name("Conv");
                let attrs = [
                    encode_attr_ints(
                        "strides",
                        &[stride[0] as i64, stride[1] as i64, stride[2] as i64],
                    ),
                    encode_attr_ints(
                        "pads",
                        &[
                            padding[0] as i64,
                            padding[1] as i64,
                            padding[2] as i64,
                            padding[0] as i64,
                            padding[1] as i64,
                            padding[2] as i64,
                        ],
                    ),
                    encode_attr_ints(
                        "dilations",
                        &[dilation[0] as i64, dilation[1] as i64, dilation[2] as i64],
                    ),
                    encode_attr_int("group", *groups as i64),
                ];
                if let Some(b_id) = bias {
                    emitter.emit_node(
                        "Conv",
                        &n,
                        &[&val_names[*input], &val_names[*weight], &val_names[*b_id]],
                        &[&out_name],
                        &attrs,
                    );
                } else {
                    emitter.emit_node(
                        "Conv",
                        &n,
                        &[&val_names[*input], &val_names[*weight]],
                        &[&out_name],
                        &attrs,
                    );
                }
            }
            IrOp::Interpolate {
                input,
                out_h,
                out_w,
                mode,
                align_corners,
            } => {
                let mode_bytes: &[u8] = match *mode {
                    0 => b"nearest",
                    1 => b"linear",
                    2 => b"cubic",
                    other => {
                        return Err(FireError::InvalidArgument(format!(
                            "Unsupported Interpolate mode {other} for ONNX export"
                        )));
                    }
                };
                let coord_mode: &[u8] = if *mode == 0 {
                    b"asymmetric"
                } else if *align_corners {
                    b"align_corners"
                } else {
                    b"half_pixel"
                };
                let mut attrs = vec![
                    encode_attr_string("mode", mode_bytes),
                    encode_attr_string("coordinate_transformation_mode", coord_mode),
                ];
                if *mode == 0 {
                    attrs.push(encode_attr_string("nearest_mode", b"floor"));
                }
                let shape_val = emitter.fresh_name("interp_in_shape");
                let shape_n = emitter.fresh_name("Shape");
                emitter.emit_node("Shape", &shape_n, &[&val_names[*input]], &[&shape_val], &[]);
                let starts_c = emitter.emit_i64_1d_const("interp_nc_starts", &[0]);
                let ends_c = emitter.emit_i64_1d_const("interp_nc_ends", &[2]);
                let axes_c = emitter.emit_i64_1d_const("interp_nc_axes", &[0]);
                let nc_val = emitter.fresh_name("interp_nc");
                let slice_n = emitter.fresh_name("Slice");
                emitter.emit_node(
                    "Slice",
                    &slice_n,
                    &[&shape_val, &starts_c, &ends_c, &axes_c],
                    &[&nc_val],
                    &[],
                );
                let hw_c = emitter.emit_i64_1d_const("interp_hw", &[*out_h as i64, *out_w as i64]);
                let sizes_val = emitter.fresh_name("interp_sizes");
                let concat_n = emitter.fresh_name("Concat");
                let axis0 = encode_attr_int("axis", 0);
                emitter.emit_node(
                    "Concat",
                    &concat_n,
                    &[&nc_val, &hw_c],
                    &[&sizes_val],
                    &[axis0],
                );
                let resize_n = emitter.fresh_name("Resize");
                emitter.emit_node(
                    "Resize",
                    &resize_n,
                    &[&val_names[*input], "", "", &sizes_val],
                    &[&out_name],
                    &attrs,
                );
            }
            IrOp::GridSample {
                input,
                grid,
                mode,
                padding_mode,
                align_corners,
            } => {
                let in_node = graph.node(*input).ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "GridSample references invalid ValueId {input}"
                    ))
                })?;
                if in_node.shape.rank() == 5 && opset_version < 20 {
                    return Err(FireError::UnknownOp(
                        "ONNX opset < 20 GridSample only supports 4D inputs; export with opset_version >= 20 for 5D GridSample".into(),
                    ));
                }
                let mode_bytes: &[u8] = if opset_version >= 20 {
                    match *mode {
                        0 => b"linear",
                        1 => b"nearest",
                        2 => b"cubic",
                        other => {
                            return Err(FireError::InvalidArgument(format!(
                                "Unsupported GridSample mode {other} for ONNX export"
                            )));
                        }
                    }
                } else {
                    match *mode {
                        0 => b"bilinear",
                        1 => b"nearest",
                        2 => b"bicubic",
                        other => {
                            return Err(FireError::InvalidArgument(format!(
                                "Unsupported GridSample mode {other} for ONNX export"
                            )));
                        }
                    }
                };
                let pad_bytes: &[u8] = match *padding_mode {
                    0 => b"zeros",
                    1 => b"border",
                    2 => b"reflection",
                    other => {
                        return Err(FireError::InvalidArgument(format!(
                            "Unsupported GridSample padding_mode {other} for ONNX export"
                        )));
                    }
                };
                let attrs = [
                    encode_attr_string("mode", mode_bytes),
                    encode_attr_string("padding_mode", pad_bytes),
                    encode_attr_int("align_corners", i64::from(*align_corners)),
                ];
                let n = emitter.fresh_name("GridSample");
                emitter.emit_node(
                    "GridSample",
                    &n,
                    &[&val_names[*input], &val_names[*grid]],
                    &[&out_name],
                    &attrs,
                );
            }
            IrOp::Addcmul {
                input,
                tensor1,
                tensor2,
                value,
            } => {
                let mut cast_operand = |id: usize, prefix: &str| -> FireResult<String> {
                    let op_node = graph.node(id).ok_or_else(|| {
                        FireError::InvalidArgument(format!(
                            "Addcmul references invalid ValueId {id}"
                        ))
                    })?;
                    if op_node.dtype == node.dtype {
                        Ok(val_names[id].clone())
                    } else {
                        let cast_out = emitter.fresh_name(prefix);
                        let cast_n = emitter.fresh_name("Cast");
                        let to_attr =
                            encode_attr_int("to", i64::from(dtype_to_onnx_elem_type(node.dtype)));
                        emitter.emit_node(
                            "Cast",
                            &cast_n,
                            &[&val_names[id]],
                            &[&cast_out],
                            &[to_attr],
                        );
                        Ok(cast_out)
                    }
                };
                let inp_name = cast_operand(*input, "addcmul_in_cast")?;
                let t1_name = cast_operand(*tensor1, "addcmul_t1_cast")?;
                let t2_name = cast_operand(*tensor2, "addcmul_t2_cast")?;
                let prod = emitter.fresh_name("addcmul_prod");
                let mul1_n = emitter.fresh_name("Mul");
                emitter.emit_node("Mul", &mul1_n, &[&t1_name, &t2_name], &[&prod], &[]);
                let rhs = if (*value - 1.0).abs() <= f64::EPSILON {
                    prod
                } else {
                    let val_c = emitter.emit_scalar_const("addcmul_val", *value, node.dtype);
                    let scaled = emitter.fresh_name("addcmul_scaled");
                    let mul2_n = emitter.fresh_name("Mul");
                    emitter.emit_node("Mul", &mul2_n, &[&prod, &val_c], &[&scaled], &[]);
                    scaled
                };
                let add_n = emitter.fresh_name("Add");
                emitter.emit_node("Add", &add_n, &[&inp_name, &rhs], &[&out_name], &[]);
            }
            _ => {
                if !onnx_wave14::emit_wave14_op(
                    &mut emitter,
                    graph,
                    node,
                    &val_names,
                    &node_syms,
                    &out_name,
                    opset_version,
                )? {
                    return Err(FireError::UnknownOp(format!(
                        "Unsupported IR op for ONNX export: {:?}",
                        node.op
                    )));
                }
            }
        }
    }

    // Ensure every declared graph output name is produced (handles passthrough or aliased outputs).
    for (out_idx, &out_id) in outputs.iter().enumerate() {
        let spec_name = &program.output_specs[out_idx].name;
        if val_names[out_id] != *spec_name {
            let n = emitter.fresh_name("Identity");
            emitter.emit_node("Identity", &n, &[&val_names[out_id]], &[spec_name], &[]);
        }
    }

    let mut gw = ProtoWriter::new();
    // GraphProto field 1: repeated NodeProto node
    for node_bytes in &emitter.nodes {
        gw.write_message_field(1, node_bytes);
    }
    // GraphProto field 2: string name
    gw.write_string_field(2, DEFAULT_GRAPH_NAME);
    // GraphProto field 5: repeated TensorProto initializer
    for (name, tensor) in program.named_params() {
        let init_proto = encode_tensor_proto(name, tensor)?;
        gw.write_message_field(5, &init_proto);
    }
    // GraphProto field 11: repeated ValueInfoProto input (user inputs only; IR >= 4)
    for spec in &program.user_input_specs {
        let vi = encode_value_info_proto(spec);
        gw.write_message_field(11, &vi);
    }
    // GraphProto field 12: repeated ValueInfoProto output
    for spec in &program.output_specs {
        let vi = encode_value_info_proto(spec);
        gw.write_message_field(12, &vi);
    }
    Ok((gw.into_bytes(), emitter.uses_fire_domain))
}

fn lower_fused_chain(
    emitter: &mut OnnxEmitter,
    steps: &[FusedStep],
    inputs: &[usize],
    val_names: &[String],
    final_output: &str,
    dtype: DType,
) -> FireResult<()> {
    if steps.is_empty() {
        return Err(FireError::InvalidArgument(
            "Cannot export empty FusedChain to ONNX".into(),
        ));
    }

    // Find index of the last compute step so it can write directly to `final_output`.
    let last_compute_idx = steps
        .iter()
        .rposition(|s| !matches!(s, FusedStep::LoadInput(_)));

    let mut current: Option<String> = None;
    for (idx, &step) in steps.iter().enumerate() {
        let is_last = last_compute_idx == Some(idx);
        match step {
            FusedStep::LoadInput(inp_idx) => {
                let &vid = inputs.get(inp_idx).ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "FusedChain LoadInput({inp_idx}) out of bounds (inputs={})",
                        inputs.len()
                    ))
                })?;
                current = Some(val_names[vid].clone());
            }
            FusedStep::AddConst(c) => {
                let cur = current.as_deref().ok_or_else(|| {
                    FireError::InvalidArgument("FusedChain AddConst before LoadInput".into())
                })?;
                let c_name = emitter.emit_scalar_const("fused_add_c", f64::from(c), dtype);
                let out = if is_last {
                    final_output.to_string()
                } else {
                    emitter.fresh_name("fused_add")
                };
                let n = emitter.fresh_name("Add");
                emitter.emit_node("Add", &n, &[cur, &c_name], &[&out], &[]);
                current = Some(out);
            }
            FusedStep::MulConst(c) => {
                let cur = current.as_deref().ok_or_else(|| {
                    FireError::InvalidArgument("FusedChain MulConst before LoadInput".into())
                })?;
                let c_name = emitter.emit_scalar_const("fused_mul_c", f64::from(c), dtype);
                let out = if is_last {
                    final_output.to_string()
                } else {
                    emitter.fresh_name("fused_mul")
                };
                let n = emitter.fresh_name("Mul");
                emitter.emit_node("Mul", &n, &[cur, &c_name], &[&out], &[]);
                current = Some(out);
            }
            FusedStep::Unary(uop) => {
                let cur = current.as_deref().ok_or_else(|| {
                    FireError::InvalidArgument("FusedChain Unary before LoadInput".into())
                })?;
                let out = if is_last {
                    final_output.to_string()
                } else {
                    emitter.fresh_name("fused_unary")
                };
                emitter.emit_unary(uop, cur, &out, dtype);
                current = Some(out);
            }
            FusedStep::BinaryWithInput(bop, inp_idx) => {
                let cur = current.as_deref().ok_or_else(|| {
                    FireError::InvalidArgument("FusedChain BinaryWithInput before LoadInput".into())
                })?;
                let &vid = inputs.get(inp_idx).ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "FusedChain BinaryWithInput input index {inp_idx} out of bounds"
                    ))
                })?;
                let out = if is_last {
                    final_output.to_string()
                } else {
                    emitter.fresh_name("fused_bin")
                };
                let op_type = binary_op_to_onnx(bop);
                let n = emitter.fresh_name(op_type);
                emitter.emit_node(op_type, &n, &[cur, &val_names[vid]], &[&out], &[]);
                current = Some(out);
            }
        }
    }

    if last_compute_idx.is_none() {
        let cur = current
            .ok_or_else(|| FireError::InvalidArgument("FusedChain produced no SSA value".into()))?;
        let n = emitter.fresh_name("Identity");
        emitter.emit_node("Identity", &n, &[&cur], &[final_output], &[]);
    }
    Ok(())
}

fn encode_tensor_proto(name: &str, tensor: &Tensor) -> FireResult<ProtoWriter> {
    let raw_bytes = tensor.to_bytes()?;
    let dims: Vec<i64> = tensor
        .dims()
        .iter()
        .map(|&d| {
            i64::try_from(d).map_err(|_| {
                FireError::InvalidArgument(format!("Tensor '{name}' dimension {d} overflows i64"))
            })
        })
        .collect::<FireResult<Vec<_>>>()?;
    let elem_type = dtype_to_onnx_elem_type(tensor.dtype());
    Ok(encode_raw_tensor_proto(name, &dims, elem_type, &raw_bytes))
}

fn encode_raw_tensor_proto(
    name: &str,
    dims: &[i64],
    elem_type: i32,
    raw_data: &[u8],
) -> ProtoWriter {
    let mut w = ProtoWriter::with_capacity(raw_data.len().saturating_add(name.len() + 32));
    // TensorProto: 1=dims (packed int64), 2=data_type (int32), 8=name, 9=raw_data
    w.write_packed_int64_field(1, dims);
    w.write_int64_field(2, i64::from(elem_type));
    w.write_string_field(8, name);
    w.write_bytes_field(9, raw_data);
    w
}

fn encode_value_info_proto(spec: &TensorSpec) -> ProtoWriter {
    let mut shape_proto = ProtoWriter::new();
    for dim in &spec.shape {
        let mut dim_proto = ProtoWriter::new();
        match dim {
            SymDim::Static(n) => dim_proto.write_int64_field(1, *n as i64),
            SymDim::Symbolic(s) => dim_proto.write_string_field(2, s),
        }
        // TensorShapeProto field 1: repeated Dimension dim
        shape_proto.write_message_field(1, &dim_proto);
    }

    let mut tensor_type = ProtoWriter::new();
    // TypeProto.Tensor: 1=elem_type (int32), 2=shape (TensorShapeProto)
    tensor_type.write_int64_field(1, i64::from(dtype_to_onnx_elem_type(spec.dtype)));
    tensor_type.write_message_field(2, &shape_proto);

    let mut type_proto = ProtoWriter::new();
    // TypeProto: 1=tensor_type (TypeProto.Tensor)
    type_proto.write_message_field(1, &tensor_type);

    let mut vi = ProtoWriter::new();
    // ValueInfoProto: 1=name, 2=type
    vi.write_string_field(1, &spec.name);
    vi.write_message_field(2, &type_proto);
    vi
}

fn encode_attr_float(name: &str, value: f32) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string_field(1, name);
    w.write_float_field(2, value);
    w.write_varint_field(20, attr_type::FLOAT);
    w
}

fn encode_attr_int(name: &str, value: i64) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string_field(1, name);
    w.write_int64_field(3, value);
    w.write_varint_field(20, attr_type::INT);
    w
}

fn encode_attr_string(name: &str, value: &[u8]) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string_field(1, name);
    w.write_bytes_field(4, value);
    w.write_varint_field(20, attr_type::STRING);
    w
}

fn encode_attr_tensor(name: &str, tensor: &ProtoWriter) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string_field(1, name);
    w.write_message_field(5, tensor);
    w.write_varint_field(20, attr_type::TENSOR);
    w
}

fn encode_attr_ints(name: &str, values: &[i64]) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string_field(1, name);
    // Official onnx.proto3 AttributeProto: field 8 is `repeated int64 ints = 8;`
    w.write_packed_int64_field(8, values);
    w.write_varint_field(20, attr_type::INTS);
    w
}

// ---------------------------------------------------------------------------
// Structural ONNX Protobuf Inspector
// ---------------------------------------------------------------------------

struct GraphSummary {
    name: String,
    op_types: Vec<String>,
    num_initializers: usize,
    input_names: Vec<String>,
    output_names: Vec<String>,
}

fn inspect_opset_import(mut reader: ProtoReader<'_>) -> FireResult<(String, i64)> {
    let mut domain = String::new();
    let mut version: i64 = 0;
    while let Some((field_num, field)) = reader.next_field()? {
        match field_num {
            1 => domain = field.as_str()?.to_string(),
            2 => version = field.as_i64()?,
            _ => {}
        }
    }
    Ok((domain, version))
}

fn inspect_graph_proto(mut reader: ProtoReader<'_>) -> FireResult<GraphSummary> {
    let mut name = String::new();
    let mut op_types = Vec::new();
    let mut num_initializers = 0usize;
    let mut input_names = Vec::new();
    let mut output_names = Vec::new();

    while let Some((field_num, field)) = reader.next_field()? {
        match field_num {
            1 => {
                if op_types.len() >= MAX_INSPECT_ITEMS {
                    return Err(FireError::IoError(
                        "ONNX GraphProto node count exceeds safety cap".into(),
                    ));
                }
                let op_type = inspect_node_proto(field.as_submessage()?)?;
                op_types.push(op_type);
            }
            2 => name = field.as_str()?.to_string(),
            5 => {
                if num_initializers >= MAX_INSPECT_ITEMS {
                    return Err(FireError::IoError(
                        "ONNX GraphProto initializer count exceeds safety cap".into(),
                    ));
                }
                validate_tensor_proto(field.as_submessage()?)?;
                num_initializers += 1;
            }
            11 => {
                if input_names.len() >= MAX_INSPECT_ITEMS {
                    return Err(FireError::IoError(
                        "ONNX GraphProto input count exceeds safety cap".into(),
                    ));
                }
                input_names.push(inspect_value_info_proto(field.as_submessage()?)?);
            }
            12 => {
                if output_names.len() >= MAX_INSPECT_ITEMS {
                    return Err(FireError::IoError(
                        "ONNX GraphProto output count exceeds safety cap".into(),
                    ));
                }
                output_names.push(inspect_value_info_proto(field.as_submessage()?)?);
            }
            _ => {}
        }
    }

    Ok(GraphSummary {
        name,
        op_types,
        num_initializers,
        input_names,
        output_names,
    })
}

fn inspect_node_proto(mut reader: ProtoReader<'_>) -> FireResult<String> {
    let mut op_type = String::new();
    while let Some((field_num, field)) = reader.next_field()? {
        match field_num {
            1..=3 => {
                let _ = field.as_str()?;
            }
            4 => op_type = field.as_str()?.to_string(),
            5 => validate_attribute_proto(field.as_submessage()?)?,
            7 => {
                let _ = field.as_str()?;
            }
            _ => {}
        }
    }
    if op_type.is_empty() {
        return Err(FireError::IoError(
            "ONNX NodeProto missing required op_type (field 4)".into(),
        ));
    }
    Ok(op_type)
}

fn validate_attribute_proto(mut reader: ProtoReader<'_>) -> FireResult<()> {
    while let Some((field_num, field)) = reader.next_field()? {
        match field_num {
            1 => {
                let _ = field.as_str()?;
            }
            2 => {
                let _ = field.as_f32()?;
            }
            3 | 20 => {
                let _ = field.as_i64()?;
            }
            4 => {
                let _ = field.as_bytes()?;
            }
            5 => validate_tensor_proto(field.as_submessage()?)?,
            8 => match field {
                ProtoField::LengthDelimited(_) => {
                    let _ = field.as_packed_i64()?;
                }
                ProtoField::Varint(_) => {
                    let _ = field.as_i64()?;
                }
                _ => {
                    return Err(FireError::IoError(
                        "ONNX AttributeProto.ints has invalid wire type".into(),
                    ));
                }
            },
            _ => {}
        }
    }
    Ok(())
}

fn validate_tensor_proto(mut reader: ProtoReader<'_>) -> FireResult<()> {
    let mut has_data_type = false;
    while let Some((field_num, field)) = reader.next_field()? {
        match field_num {
            1 => match field {
                ProtoField::LengthDelimited(_) => {
                    let _ = field.as_packed_i64()?;
                }
                ProtoField::Varint(_) => {
                    let _ = field.as_i64()?;
                }
                _ => {
                    return Err(FireError::IoError(
                        "ONNX TensorProto.dims has invalid wire type".into(),
                    ));
                }
            },
            2 => {
                let dt = field.as_i32()?;
                if dt <= 0 {
                    return Err(FireError::IoError(format!(
                        "ONNX TensorProto has invalid data_type {dt}"
                    )));
                }
                has_data_type = true;
            }
            8 => {
                let _ = field.as_str()?;
            }
            9 => {
                let _ = field.as_bytes()?;
            }
            _ => {}
        }
    }
    if !has_data_type {
        return Err(FireError::IoError(
            "ONNX TensorProto missing required data_type (field 2)".into(),
        ));
    }
    Ok(())
}

fn inspect_value_info_proto(mut reader: ProtoReader<'_>) -> FireResult<String> {
    let mut name = String::new();
    while let Some((field_num, field)) = reader.next_field()? {
        match field_num {
            1 => name = field.as_str()?.to_string(),
            2 => validate_type_proto(field.as_submessage()?)?,
            _ => {}
        }
    }
    if name.is_empty() {
        return Err(FireError::IoError(
            "ONNX ValueInfoProto missing required name (field 1)".into(),
        ));
    }
    Ok(name)
}

fn validate_type_proto(mut reader: ProtoReader<'_>) -> FireResult<()> {
    while let Some((field_num, field)) = reader.next_field()? {
        if field_num == 1 {
            let mut tensor_r = field.as_submessage()?;
            while let Some((tf, tfield)) = tensor_r.next_field()? {
                match tf {
                    1 => {
                        let _ = tfield.as_i32()?;
                    }
                    2 => {
                        let mut shape_r = tfield.as_submessage()?;
                        while let Some((sf, sfield)) = shape_r.next_field()? {
                            if sf == 1 {
                                let mut dim_r = sfield.as_submessage()?;
                                while let Some((df, dfield)) = dim_r.next_field()? {
                                    match df {
                                        1 => {
                                            let _ = dfield.as_i64()?;
                                        }
                                        2 => {
                                            let _ = dfield.as_str()?;
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export_prog::{export_program, DimConstraint, TensorSpec};
    use fire_compile::{optimize_graph, GraphBuilder};
    use fire_types::{Device, Shape};

    #[test]
    fn export_mlp_and_inspect_onnx_structure() {
        let mut gb = GraphBuilder::new();
        let x = gb.input(Shape::new(&[2, 4]), DType::F32);
        let w1 = gb.input(Shape::new(&[4, 6]), DType::F32);
        let b1 = gb.input(Shape::new(&[6]), DType::F32);
        let ln_w = gb.input(Shape::new(&[6]), DType::F32);
        let ln_b = gb.input(Shape::new(&[6]), DType::F32);

        let mm = gb.matmul(x, w1).expect("mm");
        let add = gb.binary(BinaryOp::Add, mm, b1).expect("add");
        let act = gb.unary(UnaryOp::Relu, add);
        let ln = gb.layer_norm(act, ln_w, ln_b, 1e-5).expect("ln");
        let sm = gb.softmax(ln, -1).expect("sm");
        let graph = gb.finish(sm).expect("finish");

        // Run optimizer too so `MatmulEpilogue` lowering is exercised!
        let (opt_graph, _) = optimize_graph(graph);

        let params = vec![
            (
                "fc.weight".to_string(),
                Tensor::ones(&[4, 6], DType::F32, Device::Cpu).expect("w1"),
            ),
            (
                "fc.bias".to_string(),
                Tensor::zeros(&[6], DType::F32, Device::Cpu).expect("b1"),
            ),
            (
                "ln.weight".to_string(),
                Tensor::ones(&[6], DType::F32, Device::Cpu).expect("ln_w"),
            ),
            (
                "ln.bias".to_string(),
                Tensor::zeros(&[6], DType::F32, Device::Cpu).expect("ln_b"),
            ),
        ];

        let user_specs = vec![TensorSpec {
            name: "input_x".to_string(),
            shape: vec![SymDim::Symbolic("B".to_string()), SymDim::Static(4)],
            dtype: DType::F32,
        }];
        let constraints = vec![DimConstraint {
            input_index: 0,
            dim: 0,
            name: "B".to_string(),
            min: 1,
            max: 16,
        }];

        let prog = export_program(opt_graph, params, user_specs, constraints).expect("export");
        let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("export onnx");

        let summary = inspect_onnx_bytes(&bytes).expect("inspect onnx");
        assert_eq!(summary.ir_version, ONNX_IR_VERSION);
        assert_eq!(summary.producer_name, "fire");
        assert_eq!(summary.opset_version, 18);
        assert_eq!(summary.graph_name, "fire_exported_graph");
        assert_eq!(summary.num_initializers, 4);
        assert_eq!(summary.input_names, vec!["input_x"]);
        assert_eq!(summary.output_names, vec!["output_0"]);
        assert_eq!(
            summary.op_types,
            vec!["MatMul", "Add", "Relu", "LayerNormalization", "Softmax"]
        );
        assert_eq!(summary.num_nodes, 5);

        // Verify symbolic dim_param `"B"` is encoded directly in GraphProto.input's TensorShapeProto.
        assert!(
            bytes.windows(7).any(|w| w == b"input_x"),
            "input name missing in protobuf bytes"
        );
        let mut found_dim_param_b = false;
        let mut mr = ProtoReader::new(&bytes);
        while let Some((mf, mv)) = mr.next_field().expect("model field") {
            if mf == 7 {
                let mut gr = mv.as_submessage().expect("graph");
                while let Some((gf, gv)) = gr.next_field().expect("graph field") {
                    if gf == 11 {
                        let mut vr = gv.as_submessage().expect("value_info");
                        while let Some((vf, vv)) = vr.next_field().expect("vi field") {
                            if vf == 2 {
                                let mut tr = vv.as_submessage().expect("type_proto");
                                while let Some((tf, tv)) = tr.next_field().expect("tp field") {
                                    if tf == 1 {
                                        let mut ttr = tv.as_submessage().expect("tensor_type");
                                        while let Some((ttf, ttv)) =
                                            ttr.next_field().expect("tt field")
                                        {
                                            if ttf == 2 {
                                                let mut sr = ttv.as_submessage().expect("shape");
                                                while let Some((sf, sv)) =
                                                    sr.next_field().expect("shape field")
                                                {
                                                    if sf == 1 {
                                                        let mut dr =
                                                            sv.as_submessage().expect("dim");
                                                        while let Some((df, dv)) =
                                                            dr.next_field().expect("dim field")
                                                        {
                                                            if df == 2
                                                                && dv.as_str().expect("dim_param")
                                                                    == "B"
                                                            {
                                                                found_dim_param_b = true;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(
            found_dim_param_b,
            "expected symbolic dim_param 'B' in ONNX input shape"
        );

        let path =
            std::env::temp_dir().join(format!("fire_export_onnx_test_{}.onnx", std::process::id()));
        export_onnx_file(&prog, &path, DEFAULT_ONNX_OPSET).expect("write onnx file");
        let disk_bytes = fs::read(&path).expect("read onnx file");
        assert_eq!(disk_bytes, bytes);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn export_covers_sdpa_cross_entropy_and_reduce_var() {
        let mut gb = GraphBuilder::new();
        let q = gb.input(Shape::new(&[1, 2, 4, 8]), DType::F32);
        let k = gb.input(Shape::new(&[1, 2, 4, 8]), DType::F32);
        let v = gb.input(Shape::new(&[1, 2, 4, 8]), DType::F32);
        let targets = gb.input(Shape::new(&[8]), DType::I32);

        let attn = gb.sdpa(q, k, v, false, false).expect("sdpa");
        let flat = gb.reshape(attn, vec![8, 8]).expect("flat");
        let var = gb.reduce(ReduceOp::Var, flat, vec![1], false).expect("var");
        let ce = gb.cross_entropy(flat, targets).expect("ce");
        let graph = gb.finish_multi(vec![var, ce]).expect("finish multi");

        let specs = vec![
            TensorSpec {
                name: "q".into(),
                shape: vec![
                    SymDim::Static(1),
                    SymDim::Static(2),
                    SymDim::Static(4),
                    SymDim::Static(8),
                ],
                dtype: DType::F32,
            },
            TensorSpec {
                name: "k".into(),
                shape: vec![
                    SymDim::Static(1),
                    SymDim::Static(2),
                    SymDim::Static(4),
                    SymDim::Static(8),
                ],
                dtype: DType::F32,
            },
            TensorSpec {
                name: "v".into(),
                shape: vec![
                    SymDim::Static(1),
                    SymDim::Static(2),
                    SymDim::Static(4),
                    SymDim::Static(8),
                ],
                dtype: DType::F32,
            },
            TensorSpec {
                name: "targets".into(),
                shape: vec![SymDim::Static(8)],
                dtype: DType::I32,
            },
        ];

        let prog = export_program(graph, Vec::new(), specs, Vec::new()).expect("export");
        let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("export onnx");
        let summary = inspect_onnx_bytes(&bytes).expect("inspect");
        assert_eq!(summary.input_names, vec!["q", "k", "v", "targets"]);
        assert_eq!(summary.output_names, vec!["output_0", "output_1"]);
        assert!(summary
            .op_types
            .contains(&"SoftmaxCrossEntropyLoss".to_string()));
        assert!(summary.op_types.contains(&"Softmax".to_string()));
        assert!(summary.op_types.contains(&"ReduceMean".to_string()));
    }

    #[test]
    fn export_covers_rmsnorm_embedding_reshape_transpose_reduce_and_fused_chain() {
        let mut gb = GraphBuilder::new();
        let idx = gb.input(Shape::new(&[2, 3]), DType::I32);
        let emb_w = gb.input(Shape::new(&[16, 4]), DType::F32);
        let rms_w = gb.input(Shape::new(&[4]), DType::F32);

        let emb = gb.embedding(emb_w, idx).expect("emb"); // [2, 3, 4]
        let rms = gb.rms_norm(emb, rms_w, 1e-6).expect("rms");
        let t = gb.transpose(rms, 1, 2).expect("transpose"); // [2, 4, 3]
        let r = gb.reshape(t, vec![-1, 12]).expect("reshape"); // [2, 12]
        let s1 = gb.unary(UnaryOp::Silu, r);
        let s2 = gb.unary(UnaryOp::Tanh, s1); // fuses with Silu under optimize_graph
        let red = gb
            .reduce(ReduceOp::Mean, s2, vec![1], false)
            .expect("reduce");
        let graph = gb.finish(red).expect("finish");
        let (opt_graph, _) = optimize_graph(graph);

        let params = vec![
            (
                "emb.weight".to_string(),
                Tensor::ones(&[16, 4], DType::F32, Device::Cpu).expect("emb_w"),
            ),
            (
                "rms.weight".to_string(),
                Tensor::ones(&[4], DType::F32, Device::Cpu).expect("rms_w"),
            ),
        ];
        let user_specs = vec![TensorSpec {
            name: "token_ids".to_string(),
            shape: vec![SymDim::Symbolic("B".to_string()), SymDim::Static(3)],
            dtype: DType::I32,
        }];

        let prog = export_program(opt_graph, params, user_specs, Vec::new()).expect("export");
        let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("export onnx");
        let summary = inspect_onnx_bytes(&bytes).expect("inspect onnx");

        assert_eq!(summary.ir_version, 9);
        assert_eq!(summary.opset_version, 18);
        assert_eq!(summary.num_initializers, 2);
        assert!(summary.op_types.contains(&"Gather".to_string()));
        assert!(summary
            .op_types
            .contains(&"SimplifiedLayerNormalization".to_string()));
        assert!(summary.op_types.contains(&"Transpose".to_string()));
        assert!(summary.op_types.contains(&"Reshape".to_string()));
        assert!(summary.op_types.contains(&"Sigmoid".to_string()));
        assert!(summary.op_types.contains(&"Mul".to_string()));
        assert!(summary.op_types.contains(&"Tanh".to_string()));
        assert!(summary.op_types.contains(&"ReduceMean".to_string()));
    }

    #[test]
    fn dtype_to_onnx_mapping_matches_standard_table() {
        assert_eq!(dtype_to_onnx_elem_type(DType::F32), 1);
        assert_eq!(dtype_to_onnx_elem_type(DType::U8), 2);
        assert_eq!(dtype_to_onnx_elem_type(DType::I8), 3);
        assert_eq!(dtype_to_onnx_elem_type(DType::U16), 4);
        assert_eq!(dtype_to_onnx_elem_type(DType::I16), 5);
        assert_eq!(dtype_to_onnx_elem_type(DType::I32), 6);
        assert_eq!(dtype_to_onnx_elem_type(DType::I64), 7);
        assert_eq!(dtype_to_onnx_elem_type(DType::Bool), 9);
        assert_eq!(dtype_to_onnx_elem_type(DType::F16), 10);
        assert_eq!(dtype_to_onnx_elem_type(DType::F64), 11);
        assert_eq!(dtype_to_onnx_elem_type(DType::U32), 12);
        assert_eq!(dtype_to_onnx_elem_type(DType::U64), 13);
        assert_eq!(dtype_to_onnx_elem_type(DType::Complex64), 14);
        assert_eq!(dtype_to_onnx_elem_type(DType::Complex128), 15);
        assert_eq!(dtype_to_onnx_elem_type(DType::BF16), 16);
        assert_eq!(dtype_to_onnx_elem_type(DType::F8E4M3Fn), 17);
        assert_eq!(dtype_to_onnx_elem_type(DType::F8E5M2), 19);
    }

    #[test]
    fn inspect_rejects_corrupt_or_empty_onnx_bytes() {
        assert!(inspect_onnx_bytes(&[]).is_err());
        assert!(inspect_onnx_bytes(&[0x08, 0x09]).is_err()); // missing graph
        assert!(inspect_onnx_bytes(&[0xFF, 0xFF, 0xFF]).is_err()); // truncated varint
    }

    #[derive(Debug)]
    struct ParsedNode {
        op_type: String,
        inputs: Vec<String>,
        outputs: Vec<String>,
        int_attrs: Vec<(String, i64)>,
        string_attrs: Vec<(String, String)>,
        tensor_attr_dims: Option<(Vec<i64>, i32, Vec<u8>)>,
    }

    fn parse_onnx_nodes(bytes: &[u8]) -> Vec<ParsedNode> {
        let mut out = Vec::new();
        let mut mr = ProtoReader::new(bytes);
        while let Some((mf, mv)) = mr.next_field().expect("model field") {
            if mf == 7 {
                let mut gr = mv.as_submessage().expect("graph");
                while let Some((gf, gv)) = gr.next_field().expect("graph field") {
                    if gf == 1 {
                        let mut nr = gv.as_submessage().expect("node");
                        let mut op_type = String::new();
                        let mut inputs = Vec::new();
                        let mut outputs = Vec::new();
                        let mut int_attrs = Vec::new();
                        let mut string_attrs = Vec::new();
                        let mut tensor_attr_dims = None;
                        while let Some((nf, nv)) = nr.next_field().expect("node field") {
                            match nf {
                                1 => inputs.push(nv.as_str().expect("in").to_string()),
                                2 => outputs.push(nv.as_str().expect("out").to_string()),
                                4 => op_type = nv.as_str().expect("op").to_string(),
                                5 => {
                                    let mut ar = nv.as_submessage().expect("attr");
                                    let mut aname = String::new();
                                    let mut aval_i: Option<i64> = None;
                                    let mut aval_s: Option<String> = None;
                                    let mut atensor: Option<(Vec<i64>, i32, Vec<u8>)> = None;
                                    while let Some((af, av)) = ar.next_field().expect("attr field")
                                    {
                                        match af {
                                            1 => aname = av.as_str().expect("aname").to_string(),
                                            3 => aval_i = Some(av.as_i64().expect("ai")),
                                            4 => {
                                                aval_s = Some(av.as_str().expect("as").to_string())
                                            }
                                            5 => {
                                                let mut tr = av.as_submessage().expect("tensor");
                                                let mut dims = Vec::new();
                                                let mut dt = 0i32;
                                                let mut raw = Vec::new();
                                                while let Some((tf, tv)) =
                                                    tr.next_field().expect("tf")
                                                {
                                                    match tf {
                                                        1 => match tv {
                                                            ProtoField::LengthDelimited(_) => {
                                                                dims = tv
                                                                    .as_packed_i64()
                                                                    .expect("dims");
                                                            }
                                                            ProtoField::Varint(_) => {
                                                                dims.push(
                                                                    tv.as_i64().expect("dim"),
                                                                );
                                                            }
                                                            _ => {}
                                                        },
                                                        2 => dt = tv.as_i32().expect("dt"),
                                                        9 => {
                                                            raw =
                                                                tv.as_bytes().expect("raw").to_vec()
                                                        }
                                                        _ => {}
                                                    }
                                                }
                                                atensor = Some((dims, dt, raw));
                                            }
                                            _ => {}
                                        }
                                    }
                                    if let Some(v) = aval_i {
                                        int_attrs.push((aname.clone(), v));
                                    }
                                    if let Some(s) = aval_s {
                                        string_attrs.push((aname, s));
                                    }
                                    if let Some(t) = atensor {
                                        tensor_attr_dims = Some(t);
                                    }
                                }
                                _ => {}
                            }
                        }
                        out.push(ParsedNode {
                            op_type,
                            inputs,
                            outputs,
                            int_attrs,
                            string_attrs,
                            tensor_attr_dims,
                        });
                    }
                }
            }
        }
        out
    }

    #[test]
    fn export_kl_div_batchmean_uses_dynamic_shape_gather_cast_div() {
        let mut gb = GraphBuilder::new();
        let inp = gb.input(Shape::new(&[4, 8]), DType::F32);
        let tgt = gb.input(Shape::new(&[4, 8]), DType::F32);
        let loss = gb.kl_div_loss(inp, tgt, true, false).expect("kl");
        let graph = gb.finish(loss).expect("finish");

        let specs = vec![
            TensorSpec {
                name: "log_probs".into(),
                shape: vec![SymDim::Symbolic("B".into()), SymDim::Static(8)],
                dtype: DType::F32,
            },
            TensorSpec {
                name: "targets".into(),
                shape: vec![SymDim::Symbolic("B".into()), SymDim::Static(8)],
                dtype: DType::F32,
            },
        ];
        let prog = export_program(graph, Vec::new(), specs, Vec::new()).expect("export");
        let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("onnx");
        let summary = inspect_onnx_bytes(&bytes).expect("inspect");

        assert!(summary.op_types.contains(&"Shape".to_string()));
        assert!(summary.op_types.contains(&"Gather".to_string()));
        assert!(summary.op_types.contains(&"Cast".to_string()));
        assert!(summary.op_types.contains(&"ReduceSum".to_string()));
        assert!(summary.op_types.contains(&"Div".to_string()));

        let nodes = parse_onnx_nodes(&bytes);
        let gather = nodes
            .iter()
            .find(|n| n.op_type == "Gather")
            .expect("Gather node");
        assert!(gather.int_attrs.contains(&("axis".to_string(), 0)));
        // Gather index must be a 0-D scalar I64 constant with value 0 so Gather returns a scalar.
        let idx_const = nodes
            .iter()
            .find(|n| n.op_type == "Constant" && n.outputs.first() == gather.inputs.get(1))
            .expect("scalar index Constant");
        let (dims, dt, raw) = idx_const.tensor_attr_dims.as_ref().expect("tensor attr");
        assert!(
            dims.is_empty(),
            "Gather index must be 0-D scalar, got {dims:?}"
        );
        assert_eq!(*dt, dtype_to_onnx_elem_type(DType::I64));
        assert_eq!(raw.as_slice(), &0i64.to_le_bytes());

        let cast = nodes
            .iter()
            .find(|n| n.op_type == "Cast")
            .expect("Cast node");
        assert!(cast.int_attrs.contains(&(
            "to".to_string(),
            i64::from(dtype_to_onnx_elem_type(DType::F32))
        )));
    }

    #[test]
    fn export_group_norm_opset18_uses_num_groups_scale_bias_and_channel_affine() {
        // 4D input [2, 6, 4, 4] with num_groups=2 (num_groups != C) and affine weight/bias [6]
        let mut gb = GraphBuilder::new();
        let x = gb.input(Shape::new(&[2, 6, 4, 4]), DType::F32);
        let w = gb.input(Shape::new(&[6]), DType::F32);
        let b = gb.input(Shape::new(&[6]), DType::F32);
        let gn = gb.group_norm(x, Some(w), Some(b), 2, 1e-5).expect("gn");
        let graph = gb.finish(gn).expect("finish");

        let params = vec![
            (
                "gn.weight".into(),
                Tensor::ones(&[6], DType::F32, Device::Cpu).expect("w"),
            ),
            (
                "gn.bias".into(),
                Tensor::zeros(&[6], DType::F32, Device::Cpu).expect("b"),
            ),
        ];
        let specs = vec![TensorSpec {
            name: "x".into(),
            shape: vec![
                SymDim::Symbolic("N".into()),
                SymDim::Static(6),
                SymDim::Static(4),
                SymDim::Static(4),
            ],
            dtype: DType::F32,
        }];
        let prog = export_program(graph, params, specs, Vec::new()).expect("export");
        let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("onnx");
        let summary = inspect_onnx_bytes(&bytes).expect("inspect");

        assert!(summary.op_types.contains(&"GroupNormalization".to_string()));
        assert!(summary.op_types.contains(&"Reshape".to_string()));
        assert!(summary.op_types.contains(&"Mul".to_string()));
        assert!(summary.op_types.contains(&"Add".to_string()));

        let nodes = parse_onnx_nodes(&bytes);
        let gn_node = nodes
            .iter()
            .find(|n| n.op_type == "GroupNormalization")
            .expect("GroupNormalization");
        assert!(gn_node.int_attrs.contains(&("num_groups".to_string(), 2)));

        // Both scale and bias fed into GroupNormalization must have shape [num_groups] = [2].
        for input_idx in [1usize, 2] {
            let c_node = nodes
                .iter()
                .find(|n| {
                    n.op_type == "Constant" && n.outputs.first() == gn_node.inputs.get(input_idx)
                })
                .expect("gn scale/bias constant");
            let (dims, _, _) = c_node.tensor_attr_dims.as_ref().expect("tensor attr");
            assert_eq!(
                dims,
                &vec![2i64],
                "GroupNormalization input {input_idx} must have shape [num_groups]"
            );
        }

        // Affine reshape target for rank-4 input must be [1, -1, 1, 1].
        let reshape_node = nodes
            .iter()
            .find(|n| n.op_type == "Reshape")
            .expect("Reshape");
        let shape_c = nodes
            .iter()
            .find(|n| n.op_type == "Constant" && n.outputs.first() == reshape_node.inputs.get(1))
            .expect("affine shape constant");
        let (sdims, _, sraw) = shape_c.tensor_attr_dims.as_ref().expect("shape tensor");
        assert_eq!(sdims, &vec![4i64]);
        let shape_vals: Vec<i64> = sraw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_le_bytes(c))
            .collect();
        assert_eq!(shape_vals, vec![1, -1, 1, 1]);

        // Also test rank-2 input [2, 6] with num_groups=3 -> affine reshape target [1, -1].
        let mut gb2 = GraphBuilder::new();
        let x2 = gb2.input(Shape::new(&[2, 6]), DType::F32);
        let w2 = gb2.input(Shape::new(&[6]), DType::F32);
        let gn2 = gb2.group_norm(x2, Some(w2), None, 3, 1e-5).expect("gn2");
        let g2 = gb2.finish(gn2).expect("finish2");
        let prog2 = export_program(
            g2,
            vec![(
                "w".into(),
                Tensor::ones(&[6], DType::F32, Device::Cpu).expect("w2"),
            )],
            vec![TensorSpec {
                name: "x2".into(),
                shape: vec![SymDim::Static(2), SymDim::Static(6)],
                dtype: DType::F32,
            }],
            Vec::new(),
        )
        .expect("export2");
        let bytes2 = export_onnx_bytes(&prog2, DEFAULT_ONNX_OPSET).expect("onnx2");
        let nodes2 = parse_onnx_nodes(&bytes2);
        let r2 = nodes2
            .iter()
            .find(|n| n.op_type == "Reshape")
            .expect("Reshape 2D");
        let sc2 = nodes2
            .iter()
            .find(|n| n.op_type == "Constant" && n.outputs.first() == r2.inputs.get(1))
            .expect("shape const 2D");
        let (_, _, sraw2) = sc2.tensor_attr_dims.as_ref().expect("shape tensor 2D");
        let vals2: Vec<i64> = sraw2
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_le_bytes(c))
            .collect();
        assert_eq!(vals2, vec![1, -1]);
    }

    #[test]
    fn export_gelu_lowers_to_opset18_erf_decomposition() {
        let mut gb = GraphBuilder::new();
        let x = gb.input(Shape::new(&[2, 4]), DType::F32);
        let y = gb.unary(UnaryOp::Gelu, x);
        let graph = gb.finish(y).expect("finish");

        let specs = vec![TensorSpec {
            name: "x".into(),
            shape: vec![SymDim::Static(2), SymDim::Static(4)],
            dtype: DType::F32,
        }];
        let prog = export_program(graph, Vec::new(), specs, Vec::new()).expect("export");
        let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("onnx");
        let summary = inspect_onnx_bytes(&bytes).expect("inspect");

        assert!(
            !summary.op_types.contains(&"Gelu".to_string()),
            "Opset 18 must NOT emit Opset-20 Gelu op: {:?}",
            summary.op_types
        );
        assert!(summary.op_types.contains(&"Erf".to_string()));
        assert!(summary.op_types.contains(&"Add".to_string()));
        assert_eq!(summary.op_types.iter().filter(|op| *op == "Mul").count(), 3);
    }

    #[test]
    fn export_circular_pad_lowers_to_opset18_slice_and_concat() {
        // Positive multi-axis circular pad (W: left=1, right=2; H: left=0, right=1)
        let mut gb = GraphBuilder::new();
        let x = gb.input(Shape::new(&[1, 2, 4, 5]), DType::F32);
        let p = gb
            .pad(x, vec![1, 2, 0, 1], IrPadMode::Circular, 0.0)
            .expect("pad");
        let graph = gb.finish(p).expect("finish");

        let specs = vec![TensorSpec {
            name: "x".into(),
            shape: vec![
                SymDim::Symbolic("N".into()),
                SymDim::Static(2),
                SymDim::Static(4),
                SymDim::Static(5),
            ],
            dtype: DType::F32,
        }];
        let prog = export_program(graph, Vec::new(), specs, Vec::new()).expect("export");
        let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("onnx");
        let summary = inspect_onnx_bytes(&bytes).expect("inspect");

        assert!(
            !summary.op_types.contains(&"Pad".to_string()),
            "Circular pad must NOT emit Pad(mode='wrap') in Opset 18: {:?}",
            summary.op_types
        );
        assert!(
            !bytes.windows(4).any(|w| w == b"wrap"),
            "Opset-19 'wrap' attribute string must not appear in Opset-18 bytes"
        );
        assert!(summary.op_types.contains(&"Slice".to_string()));
        assert!(summary.op_types.contains(&"Concat".to_string()));

        // Negative crop circular pad emits pure Slice (no Concat, no Pad).
        let mut gb_crop = GraphBuilder::new();
        let xc = gb_crop.input(Shape::new(&[1, 2, 4, 5]), DType::F32);
        let pc = gb_crop
            .pad(xc, vec![-1, -1], IrPadMode::Circular, 0.0)
            .expect("crop");
        let gc = gb_crop.finish(pc).expect("finish crop");
        let prog_c = export_program(
            gc,
            Vec::new(),
            vec![TensorSpec {
                name: "x".into(),
                shape: vec![
                    SymDim::Static(1),
                    SymDim::Static(2),
                    SymDim::Static(4),
                    SymDim::Static(5),
                ],
                dtype: DType::F32,
            }],
            Vec::new(),
        )
        .expect("export crop");
        let bytes_c = export_onnx_bytes(&prog_c, DEFAULT_ONNX_OPSET).expect("onnx crop");
        let sum_c = inspect_onnx_bytes(&bytes_c).expect("inspect crop");
        assert!(!sum_c.op_types.contains(&"Pad".to_string()));
        assert!(sum_c.op_types.contains(&"Slice".to_string()));
        assert!(!sum_c.op_types.contains(&"Concat".to_string()));
    }

    #[test]
    fn export_adaptive_avg_pool2d_rejects_non_divisible_and_allows_divisible() {
        // Non-divisible 5x5 -> 2x2 must return Err(FireError::UnknownOp(_))
        let mut gb_bad = GraphBuilder::new();
        let x_bad = gb_bad.input(Shape::new(&[1, 2, 5, 5]), DType::F32);
        let p_bad = gb_bad.adaptive_avg_pool2d(x_bad, [2, 2]).expect("ir pool");
        let g_bad = gb_bad.finish(p_bad).expect("finish bad");
        let prog_bad = export_program(
            g_bad,
            Vec::new(),
            vec![TensorSpec {
                name: "x".into(),
                shape: vec![
                    SymDim::Static(1),
                    SymDim::Static(2),
                    SymDim::Static(5),
                    SymDim::Static(5),
                ],
                dtype: DType::F32,
            }],
            Vec::new(),
        )
        .expect("export bad");
        let err = export_onnx_bytes(&prog_bad, DEFAULT_ONNX_OPSET)
            .expect_err("non-divisible AdaptiveAvgPool2d must fail ONNX opset 18 export");
        assert!(
            matches!(err, FireError::UnknownOp(_)),
            "expected FireError::UnknownOp, got {err:?}"
        );

        // Divisible 4x6 -> 2x3 emits AveragePool; [1, 1] emits GlobalAveragePool.
        let mut gb_ok = GraphBuilder::new();
        let x_ok = gb_ok.input(Shape::new(&[1, 2, 4, 6]), DType::F32);
        let p_div = gb_ok.adaptive_avg_pool2d(x_ok, [2, 3]).expect("div");
        let p_gap = gb_ok.adaptive_avg_pool2d(p_div, [1, 1]).expect("gap");
        let g_ok = gb_ok.finish(p_gap).expect("finish ok");
        let prog_ok = export_program(
            g_ok,
            Vec::new(),
            vec![TensorSpec {
                name: "x".into(),
                shape: vec![
                    SymDim::Static(1),
                    SymDim::Static(2),
                    SymDim::Static(4),
                    SymDim::Static(6),
                ],
                dtype: DType::F32,
            }],
            Vec::new(),
        )
        .expect("export ok");
        let bytes_ok = export_onnx_bytes(&prog_ok, DEFAULT_ONNX_OPSET).expect("onnx ok");
        let sum_ok = inspect_onnx_bytes(&bytes_ok).expect("inspect ok");
        assert_eq!(sum_ok.op_types, vec!["AveragePool", "GlobalAveragePool"]);
    }

    #[test]
    fn export_addcmul_mixed_dtype_emits_cast() {
        let mut gb = GraphBuilder::new();
        let inp = gb.input(Shape::new(&[2, 3]), DType::F16);
        let t1 = gb.input(Shape::new(&[2, 1]), DType::F32);
        let t2 = gb.input(Shape::new(&[1, 3]), DType::F32);
        let out = gb.addcmul(inp, t1, t2, 0.75).expect("addcmul");
        let graph = gb.finish(out).expect("finish");

        let specs = vec![
            TensorSpec {
                name: "inp".into(),
                shape: vec![SymDim::Static(2), SymDim::Static(3)],
                dtype: DType::F16,
            },
            TensorSpec {
                name: "t1".into(),
                shape: vec![SymDim::Static(2), SymDim::Static(1)],
                dtype: DType::F32,
            },
            TensorSpec {
                name: "t2".into(),
                shape: vec![SymDim::Static(1), SymDim::Static(3)],
                dtype: DType::F32,
            },
        ];
        let prog = export_program(graph, Vec::new(), specs, Vec::new()).expect("export");
        let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("onnx");
        let nodes = parse_onnx_nodes(&bytes);

        let casts: Vec<&ParsedNode> = nodes.iter().filter(|n| n.op_type == "Cast").collect();
        assert_eq!(
            casts.len(),
            1,
            "expected exactly 1 Cast node for F16 operand, got {casts:?}"
        );
        assert_eq!(casts[0].inputs, vec!["inp".to_string()]);
        assert!(casts[0].int_attrs.contains(&(
            "to".to_string(),
            i64::from(dtype_to_onnx_elem_type(DType::F32))
        )));

        let add = nodes.iter().find(|n| n.op_type == "Add").expect("Add node");
        assert_eq!(
            add.inputs.first(),
            casts[0].outputs.first(),
            "Add must consume cast output instead of raw F16 input"
        );
    }

    #[test]
    fn export_grid_sample_opset18_vs_opset20() {
        // 5D GridSample: fails at opset 18, succeeds with mode="linear" at opset 20.
        let mut gb5 = GraphBuilder::new();
        let x5 = gb5.input(Shape::new(&[1, 2, 3, 3, 3]), DType::F32);
        let g5 = gb5.input(Shape::new(&[1, 2, 2, 2, 3]), DType::F32);
        let gs5 = gb5.grid_sample(x5, g5, 0, 0, false).expect("gs5");
        let graph5 = gb5.finish(gs5).expect("finish5");
        let prog5 = export_program(
            graph5,
            Vec::new(),
            vec![
                TensorSpec {
                    name: "x".into(),
                    shape: vec![
                        SymDim::Static(1),
                        SymDim::Static(2),
                        SymDim::Static(3),
                        SymDim::Static(3),
                        SymDim::Static(3),
                    ],
                    dtype: DType::F32,
                },
                TensorSpec {
                    name: "grid".into(),
                    shape: vec![
                        SymDim::Static(1),
                        SymDim::Static(2),
                        SymDim::Static(2),
                        SymDim::Static(2),
                        SymDim::Static(3),
                    ],
                    dtype: DType::F32,
                },
            ],
            Vec::new(),
        )
        .expect("export5");

        let err18 = export_onnx_bytes(&prog5, 18).expect_err("5D GridSample must fail at opset 18");
        assert!(
            matches!(err18, FireError::UnknownOp(_)),
            "expected FireError::UnknownOp, got {err18:?}"
        );

        let bytes20 = export_onnx_bytes(&prog5, 20).expect("5D GridSample at opset 20");
        let sum20 = inspect_onnx_bytes(&bytes20).expect("inspect20");
        assert_eq!(sum20.opset_version, 20);
        let nodes20 = parse_onnx_nodes(&bytes20);
        let gs_node20 = nodes20
            .iter()
            .find(|n| n.op_type == "GridSample")
            .expect("GridSample node at opset 20");
        assert!(
            gs_node20
                .string_attrs
                .contains(&("mode".to_string(), "linear".to_string())),
            "opset 20 must emit mode='linear', got {:?}",
            gs_node20.string_attrs
        );

        // 4D GridSample: opset 18 emits "bilinear"/"bicubic", opset 20 emits "linear"/"cubic".
        let mut gb4 = GraphBuilder::new();
        let x4 = gb4.input(Shape::new(&[1, 2, 4, 4]), DType::F32);
        let g4 = gb4.input(Shape::new(&[1, 2, 2, 2]), DType::F32);
        let gs4 = gb4.grid_sample(x4, g4, 0, 1, true).expect("gs4");
        let graph4 = gb4.finish(gs4).expect("finish4");
        let prog4 = export_program(
            graph4,
            Vec::new(),
            vec![
                TensorSpec {
                    name: "x".into(),
                    shape: vec![
                        SymDim::Static(1),
                        SymDim::Static(2),
                        SymDim::Static(4),
                        SymDim::Static(4),
                    ],
                    dtype: DType::F32,
                },
                TensorSpec {
                    name: "grid".into(),
                    shape: vec![
                        SymDim::Static(1),
                        SymDim::Static(2),
                        SymDim::Static(2),
                        SymDim::Static(2),
                    ],
                    dtype: DType::F32,
                },
            ],
            Vec::new(),
        )
        .expect("export4");

        let b4_18 = export_onnx_bytes(&prog4, 18).expect("4D opset 18");
        let n4_18 = parse_onnx_nodes(&b4_18);
        let gs4_18 = n4_18
            .iter()
            .find(|n| n.op_type == "GridSample")
            .expect("gs4_18");
        assert!(gs4_18
            .string_attrs
            .contains(&("mode".to_string(), "bilinear".to_string())));

        let b4_20 = export_onnx_bytes(&prog4, 20).expect("4D opset 20");
        let n4_20 = parse_onnx_nodes(&b4_20);
        let gs4_20 = n4_20
            .iter()
            .find(|n| n.op_type == "GridSample")
            .expect("gs4_20");
        assert!(gs4_20
            .string_attrs
            .contains(&("mode".to_string(), "linear".to_string())));
    }

    #[test]
    fn export_slice_clamps_usize_max_and_rejects_zero_step() {
        let mut gb = GraphBuilder::new();
        let x = gb.input(Shape::new(&[2, 6]), DType::F32);
        let sl = gb.slice(x, 1, 1, usize::MAX, 2).expect("slice");
        let graph = gb.finish(sl).expect("finish");
        let prog = export_program(
            graph,
            Vec::new(),
            vec![TensorSpec {
                name: "x".into(),
                shape: vec![SymDim::Static(2), SymDim::Static(6)],
                dtype: DType::F32,
            }],
            Vec::new(),
        )
        .expect("export");
        let bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET).expect("onnx");
        let nodes = parse_onnx_nodes(&bytes);
        let slice_node = nodes
            .iter()
            .find(|n| n.op_type == "Slice")
            .expect("Slice node");
        let ends_c = nodes
            .iter()
            .find(|n| n.op_type == "Constant" && n.outputs.first() == slice_node.inputs.get(2))
            .expect("slice ends constant");
        let (_, _, raw) = ends_c.tensor_attr_dims.as_ref().expect("ends tensor");
        assert_eq!(raw.as_slice(), &i64::MAX.to_le_bytes());

        // Mutating step to 0 must be rejected cleanly with InvalidArgument.
        let mut prog_bad = prog.clone();
        prog_bad.graph.nodes[sl].op = IrOp::Slice {
            input: x,
            dim: 1,
            start: 0,
            end: 2,
            step: 0,
        };
        assert!(matches!(
            export_onnx_bytes(&prog_bad, DEFAULT_ONNX_OPSET),
            Err(FireError::InvalidArgument(_))
        ));
    }

    #[test]
    fn export_squeeze_rejects_symbolic_dim_with_example_size_one() {
        let mut gb = GraphBuilder::new();
        let x = gb.input(Shape::new(&[1, 4]), DType::F32);
        let sq = gb.squeeze(x, Some(0)).expect("squeeze");
        let graph = gb.finish(sq).expect("finish");
        let prog = export_program(
            graph,
            Vec::new(),
            vec![TensorSpec {
                name: "x".into(),
                shape: vec![SymDim::Symbolic("B".into()), SymDim::Static(4)],
                dtype: DType::F32,
            }],
            Vec::new(),
        )
        .expect("export");
        assert!(matches!(
            export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET),
            Err(FireError::InvalidArgument(_))
        ));
    }
}
