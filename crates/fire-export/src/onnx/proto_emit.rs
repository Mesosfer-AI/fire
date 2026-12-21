use std::fs;
use std::path::Path;

use fire_backend::{BinaryOp, UnaryOp};
use fire_compile::{IrGraph, IrOp, SymDim};
use fire_tensor::Tensor;
use fire_types::{DType, FireError, FireResult};

use crate::export_prog::{ExportedProgram, TensorSpec};
use crate::proto_wire::ProtoWriter;

use super::lower_attn_moe_ext::lower_attn_moe_ext_op;
use super::lower_core_ops::lower_core_op;
use super::lower_spatial_nn::lower_spatial_nn_op;

/// ONNX IR version emitted in `ModelProto.ir_version`.
pub const ONNX_IR_VERSION: i64 = 9;

/// Default ONNX `ai.onnx` opset version emitted in `ModelProto.opset_import`.
pub const DEFAULT_ONNX_OPSET: i64 = 18;

const PRODUCER_NAME: &str = "fire";
const PRODUCER_VERSION: &str = env!("CARGO_PKG_VERSION");
const DEFAULT_GRAPH_NAME: &str = "fire_exported_graph";

/// Custom ONNX operator domain for Fire-specific composite and modern Transformer operators.
pub(super) const FIRE_ONNX_DOMAIN: &str = "ai.fire";

/// Default operator set version for the `ai.fire` custom domain.
pub(super) const FIRE_ONNX_DOMAIN_VERSION: i64 = 1;

/// ONNX `AttributeProto.AttributeType` enum discriminants (`onnx.proto3`).
mod attr_type {
    pub const FLOAT: u64 = 1;
    pub const INT: u64 = 2;
    pub const STRING: u64 = 3;
    pub const TENSOR: u64 = 4;
    pub const INTS: u64 = 7;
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
        fire_opset.write_string_field(1, FIRE_ONNX_DOMAIN);
        fire_opset.write_int64_field(2, FIRE_ONNX_DOMAIN_VERSION);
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

pub(super) struct OnnxEmitter {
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

    pub(super) fn fresh_name(&mut self, prefix: &str) -> String {
        let id = self.next_tmp;
        self.next_tmp += 1;
        format!("{prefix}_{id}")
    }

    pub(super) fn emit_node(
        &mut self,
        op_type: &str,
        name: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: &[ProtoWriter],
    ) {
        self.emit_domain_node("", op_type, name, inputs, outputs, attrs);
    }

    pub(super) fn emit_domain_node(
        &mut self,
        domain: &str,
        op_type: &str,
        name: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: &[ProtoWriter],
    ) {
        if domain == FIRE_ONNX_DOMAIN {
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

    pub(super) fn emit_i64_1d_const(&mut self, prefix: &str, values: &[i64]) -> String {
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

    pub(super) fn emit_i64_scalar_const(&mut self, prefix: &str, value: i64) -> String {
        let out_name = self.fresh_name(prefix);
        let raw = value.to_le_bytes();
        let tensor_proto =
            encode_raw_tensor_proto(&out_name, &[], dtype_to_onnx_elem_type(DType::I64), &raw);
        let attr = encode_attr_tensor("value", &tensor_proto);
        self.emit_node("Constant", &out_name, &[], &[&out_name], &[attr]);
        out_name
    }

    pub(super) fn emit_scalar_const(&mut self, prefix: &str, value: f64, dtype: DType) -> String {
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

    pub(super) fn emit_1d_fill_const(
        &mut self,
        prefix: &str,
        len: usize,
        value: f32,
        dtype: DType,
    ) -> String {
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

    pub(super) fn emit_unary(&mut self, op: UnaryOp, input: &str, output: &str, dtype: DType) {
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

pub(super) fn binary_op_to_onnx(op: BinaryOp) -> &'static str {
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
        if matches!(node.op, IrOp::Input(_)) {
            continue;
        }
        if !lower_core_op(&mut emitter, graph, node, &val_names, &node_syms, &out_name)?
            && !lower_spatial_nn_op(
                &mut emitter,
                graph,
                node,
                &val_names,
                &node_syms,
                &out_name,
                opset_version,
            )?
            && !lower_attn_moe_ext_op(&mut emitter, graph, node, &val_names, &node_syms, &out_name)?
        {
            return Err(FireError::UnknownOp(format!(
                "Unsupported IR op for ONNX export: {:?}",
                node.op
            )));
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

pub(super) fn encode_raw_tensor_proto(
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

pub(super) fn encode_attr_float(name: &str, value: f32) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string_field(1, name);
    w.write_float_field(2, value);
    w.write_varint_field(20, attr_type::FLOAT);
    w
}

pub(super) fn encode_attr_int(name: &str, value: i64) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string_field(1, name);
    w.write_int64_field(3, value);
    w.write_varint_field(20, attr_type::INT);
    w
}

pub(super) fn encode_attr_string(name: &str, value: &[u8]) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string_field(1, name);
    w.write_bytes_field(4, value);
    w.write_varint_field(20, attr_type::STRING);
    w
}

pub(super) fn encode_attr_tensor(name: &str, tensor: &ProtoWriter) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string_field(1, name);
    w.write_message_field(5, tensor);
    w.write_varint_field(20, attr_type::TENSOR);
    w
}

pub(super) fn encode_attr_ints(name: &str, values: &[i64]) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    w.write_string_field(1, name);
    // Official onnx.proto3 AttributeProto: field 8 is `repeated int64 ints = 8;`
    w.write_packed_int64_field(8, values);
    w.write_varint_field(20, attr_type::INTS);
    w
}

pub(super) fn cast_if_dtype_differs(
    emitter: &mut OnnxEmitter,
    graph: &IrGraph,
    id: usize,
    val_names: &[String],
    target_dtype: DType,
    prefix: &str,
    op_name: &str,
) -> FireResult<String> {
    let op_node = graph.node(id).ok_or_else(|| {
        FireError::InvalidArgument(format!("{op_name} references invalid ValueId {id}"))
    })?;
    if op_node.dtype == target_dtype {
        Ok(val_names[id].clone())
    } else {
        let cast_out = emitter.fresh_name(prefix);
        let cast_n = emitter.fresh_name("Cast");
        let to_attr = encode_attr_int("to", i64::from(dtype_to_onnx_elem_type(target_dtype)));
        emitter.emit_node("Cast", &cast_n, &[&val_names[id]], &[&cast_out], &[to_attr]);
        Ok(cast_out)
    }
}

pub(super) fn emit_typed_scalar_const(
    emitter: &mut OnnxEmitter,
    prefix: &str,
    value: f64,
    dtype: DType,
) -> String {
    if dtype.is_floating_point() {
        return emitter.emit_scalar_const(prefix, value, dtype);
    }
    let out_name = emitter.fresh_name(prefix);
    let elem_type = dtype_to_onnx_elem_type(dtype);
    let raw: Vec<u8> = match dtype {
        DType::I64 => (value as i64).to_le_bytes().to_vec(),
        DType::I32 => (value as i32).to_le_bytes().to_vec(),
        DType::I16 => (value as i16).to_le_bytes().to_vec(),
        DType::I8 => (value as i8).to_le_bytes().to_vec(),
        DType::U64 => (value as u64).to_le_bytes().to_vec(),
        DType::U32 => (value as u32).to_le_bytes().to_vec(),
        DType::U16 => (value as u16).to_le_bytes().to_vec(),
        DType::U8 => (value as u8).to_le_bytes().to_vec(),
        DType::Bool => vec![u8::from(value != 0.0)],
        _ => (value as f32).to_le_bytes().to_vec(),
    };
    let tensor_proto = encode_raw_tensor_proto(&out_name, &[], elem_type, &raw);
    let attr = encode_attr_tensor("value", &tensor_proto);
    emitter.emit_node("Constant", &out_name, &[], &[&out_name], &[attr]);
    out_name
}
