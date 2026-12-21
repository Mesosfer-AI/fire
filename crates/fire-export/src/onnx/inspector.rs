use fire_types::{FireError, FireResult};

use crate::proto_wire::{ProtoField, ProtoReader};

/// Upper bound on nodes / initializers inspected in [`inspect_onnx_bytes`] to cap memory use.
const MAX_INSPECT_ITEMS: usize = 1_000_000;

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
