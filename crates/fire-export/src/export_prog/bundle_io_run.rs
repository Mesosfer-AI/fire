use std::fs;
use std::path::Path;

use fire_compile::{CompiledGraph, IrGraph, IrNode, IrOp, SymDim, ValueId};
use fire_nn::safetensors::{load_safetensors, save_safetensors};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};
use serde_json::{Map, Value};

use super::bundle_ops_de::{
    deserialize_ir_op, json_to_usize, req_array, req_str, req_u64, req_usize,
};
use super::bundle_ops_ser::serialize_ir_op;
use super::{DimConstraint, ExportedProgram, TensorSpec};

/// Bundle manifest format version written to `program.json`.
const BUNDLE_FORMAT_VERSION: u64 = 1;

/// Upper bound on `program.json` byte size when loading bundles from disk (64 MiB).
const MAX_MANIFEST_BYTES: usize = 64 * 1024 * 1024;

/// Upper bound on nodes accepted when loading an `IrGraph` manifest from disk.
const MAX_GRAPH_NODES: usize = 1_000_000;

impl ExportedProgram {
    /// Validates `user_inputs` against specs and constraints, then executes the exported program
    /// (supporting dynamic symbolic batch/sequence dimensions via `CompiledGraph::run_dynamic`).
    pub fn run(&self, user_inputs: &[Tensor]) -> FireResult<Vec<Tensor>> {
        let _bindings = self.validate_inputs(user_inputs)?;

        let target_device = if let Some(first) = user_inputs.first() {
            let dev = first.device();
            for (i, t) in user_inputs.iter().enumerate().skip(1) {
                if t.device() != dev {
                    return Err(FireError::DeviceMismatch(format!(
                        "All user inputs must reside on the same device: input 0 is on {dev}, input {i} is on {}",
                        t.device()
                    )));
                }
            }
            dev
        } else if let Some(first_param) = self.params.first() {
            first_param.device()
        } else {
            Device::Cpu
        };

        let mut all_inputs: Vec<&Tensor> =
            Vec::with_capacity(user_inputs.len() + self.params.len());
        all_inputs.extend(user_inputs.iter());
        all_inputs.extend(self.params.iter());

        let compiled = self.get_or_compile(target_device)?;
        compiled.run_dynamic(&all_inputs)
    }

    fn get_or_compile(&self, device: Device) -> FireResult<CompiledGraph> {
        {
            let guard = self.compiled_cache.lock().map_err(|_| {
                FireError::BackendError("ExportedProgram compile cache lock poisoned".into())
            })?;
            if let Some(existing) = guard.get(&device) {
                return Ok(existing.clone());
            }
        }
        let compiled = CompiledGraph::compile(self.graph.clone(), device)?;
        let mut guard = self.compiled_cache.lock().map_err(|_| {
            FireError::BackendError("ExportedProgram compile cache lock poisoned".into())
        })?;
        let entry = guard.entry(device).or_insert_with(|| compiled.clone());
        Ok(entry.clone())
    }

    /// Saves a portable directory bundle containing `program.json` (IR graph, specs, constraints)
    /// and `weights.safetensors` (parameter tensors).
    pub fn save_bundle(&self, dir: &Path) -> FireResult<()> {
        fs::create_dir_all(dir).map_err(|e| {
            FireError::IoError(format!(
                "Failed to create export bundle directory '{}': {e}",
                dir.display()
            ))
        })?;

        let manifest = serialize_manifest(self)?;
        let manifest_json = serde_json::to_string_pretty(&manifest).map_err(|e| {
            FireError::IoError(format!("Failed to serialize program.json manifest: {e}"))
        })?;
        let program_path = dir.join("program.json");
        fs::write(&program_path, manifest_json).map_err(|e| {
            FireError::IoError(format!("Failed to write '{}': {e}", program_path.display()))
        })?;

        let weights_path = dir.join("weights.safetensors");
        let named: Vec<(&str, &Tensor)> = self
            .param_names
            .iter()
            .map(String::as_str)
            .zip(self.params.iter())
            .collect();
        save_safetensors(&weights_path, &named)?;
        Ok(())
    }

    /// Loads an [`ExportedProgram`] bundle from `dir` onto [`Device::Cpu`].
    pub fn load_bundle(dir: &Path) -> FireResult<Self> {
        Self::load_bundle_on_device(dir, Device::Cpu)
    }

    /// Loads an [`ExportedProgram`] bundle from `dir`, placing parameter tensors on `device`.
    pub fn load_bundle_on_device(dir: &Path, device: Device) -> FireResult<Self> {
        let program_path = dir.join("program.json");
        let raw_bytes = fs::read(&program_path).map_err(|e| {
            FireError::IoError(format!("Failed to read '{}': {e}", program_path.display()))
        })?;
        if raw_bytes.len() > MAX_MANIFEST_BYTES {
            return Err(FireError::IoError(format!(
                "program.json size {} exceeds safety cap {MAX_MANIFEST_BYTES}",
                raw_bytes.len()
            )));
        }
        let manifest_val: Value = serde_json::from_slice(&raw_bytes).map_err(|e| {
            FireError::IoError(format!("Invalid JSON in '{}': {e}", program_path.display()))
        })?;

        let parsed = deserialize_manifest(&manifest_val)?;

        let weights_path = dir.join("weights.safetensors");
        let mut weights = load_safetensors(&weights_path, device)?;

        let mut params = Vec::with_capacity(parsed.param_names.len());
        for name in parsed.param_names {
            let tensor = weights.remove(&name).ok_or_else(|| {
                FireError::IoError(format!(
                    "Missing parameter tensor '{name}' in '{}'",
                    weights_path.display()
                ))
            })?;
            params.push((name, tensor));
        }

        let mut prog = Self::export_program(
            parsed.graph,
            params,
            parsed.user_input_specs,
            parsed.constraints,
        )?;
        if parsed.output_specs.len() == prog.output_specs.len() {
            prog.output_specs = parsed.output_specs;
        }
        Ok(prog)
    }
}

struct ParsedManifest {
    graph: IrGraph,
    param_names: Vec<String>,
    user_input_specs: Vec<TensorSpec>,
    output_specs: Vec<TensorSpec>,
    constraints: Vec<DimConstraint>,
}

fn serialize_manifest(prog: &ExportedProgram) -> FireResult<Value> {
    let mut root = Map::new();
    root.insert(
        "format_version".to_string(),
        Value::from(BUNDLE_FORMAT_VERSION),
    );
    root.insert(
        "user_input_specs".to_string(),
        Value::Array(
            prog.user_input_specs
                .iter()
                .map(serialize_tensor_spec)
                .collect(),
        ),
    );
    root.insert(
        "output_specs".to_string(),
        Value::Array(
            prog.output_specs
                .iter()
                .map(serialize_tensor_spec)
                .collect(),
        ),
    );
    root.insert(
        "param_names".to_string(),
        Value::Array(
            prog.param_names
                .iter()
                .map(|s| Value::String(s.clone()))
                .collect(),
        ),
    );
    root.insert(
        "constraints".to_string(),
        Value::Array(prog.constraints.iter().map(serialize_constraint).collect()),
    );
    root.insert("graph".to_string(), serialize_graph(&prog.graph)?);
    Ok(Value::Object(root))
}

fn serialize_sym_dim(d: &SymDim) -> Value {
    let mut obj = Map::new();
    match d {
        SymDim::Static(n) => {
            obj.insert("static".to_string(), Value::from(*n as u64));
        }
        SymDim::Symbolic(name) => {
            obj.insert("sym".to_string(), Value::String(name.clone()));
        }
    }
    Value::Object(obj)
}

fn serialize_tensor_spec(spec: &TensorSpec) -> Value {
    let mut obj = Map::new();
    obj.insert("name".to_string(), Value::String(spec.name.clone()));
    obj.insert(
        "dtype".to_string(),
        Value::String(spec.dtype.safetensors_name().to_string()),
    );
    obj.insert(
        "shape".to_string(),
        Value::Array(spec.shape.iter().map(serialize_sym_dim).collect()),
    );
    Value::Object(obj)
}

fn serialize_constraint(c: &DimConstraint) -> Value {
    let mut obj = Map::new();
    obj.insert("input_index".to_string(), Value::from(c.input_index as u64));
    obj.insert("dim".to_string(), Value::from(c.dim as u64));
    obj.insert("name".to_string(), Value::String(c.name.clone()));
    obj.insert("min".to_string(), Value::from(c.min as u64));
    obj.insert("max".to_string(), Value::from(c.max as u64));
    Value::Object(obj)
}

fn serialize_graph(graph: &IrGraph) -> FireResult<Value> {
    let mut nodes_json = Vec::with_capacity(graph.nodes.len());
    for node in &graph.nodes {
        let mut nobj = Map::new();
        nobj.insert("id".to_string(), Value::from(node.id as u64));
        nobj.insert(
            "shape".to_string(),
            Value::Array(
                node.shape
                    .dims()
                    .iter()
                    .map(|&d| Value::from(d as u64))
                    .collect(),
            ),
        );
        nobj.insert(
            "dtype".to_string(),
            Value::String(node.dtype.safetensors_name().to_string()),
        );
        nobj.insert("op".to_string(), serialize_ir_op(&node.op)?);
        nodes_json.push(Value::Object(nobj));
    }

    let sym_shapes_json: Vec<Value> = graph
        .input_sym_shapes
        .iter()
        .map(|opt| match opt {
            Some(dims) => Value::Array(dims.iter().map(serialize_sym_dim).collect()),
            None => Value::Null,
        })
        .collect();

    let devices_json: Vec<Value> = graph
        .input_devices
        .iter()
        .map(|opt| match opt {
            Some(dev) => Value::String(dev.to_string()),
            None => Value::Null,
        })
        .collect();

    let mut gobj = Map::new();
    gobj.insert("nodes".to_string(), Value::Array(nodes_json));
    gobj.insert(
        "input_ids".to_string(),
        Value::Array(
            graph
                .input_ids
                .iter()
                .map(|&id| Value::from(id as u64))
                .collect(),
        ),
    );
    gobj.insert(
        "input_sym_shapes".to_string(),
        Value::Array(sym_shapes_json),
    );
    gobj.insert("input_devices".to_string(), Value::Array(devices_json));
    gobj.insert("output".to_string(), Value::from(graph.output as u64));
    gobj.insert(
        "outputs".to_string(),
        Value::Array(
            graph
                .outputs()
                .iter()
                .map(|&id| Value::from(id as u64))
                .collect(),
        ),
    );
    Ok(Value::Object(gobj))
}

fn deserialize_manifest(val: &Value) -> FireResult<ParsedManifest> {
    let obj = val
        .as_object()
        .ok_or_else(|| FireError::IoError("program.json root must be a JSON object".into()))?;

    let version = req_u64(obj, "format_version")?;
    if version != BUNDLE_FORMAT_VERSION {
        return Err(FireError::VersionMismatch(format!(
            "Unsupported ExportedProgram bundle version {version}, expected {BUNDLE_FORMAT_VERSION}"
        )));
    }

    let user_input_specs = req_array(obj, "user_input_specs")?
        .iter()
        .map(deserialize_tensor_spec)
        .collect::<FireResult<Vec<_>>>()?;

    let output_specs = req_array(obj, "output_specs")?
        .iter()
        .map(deserialize_tensor_spec)
        .collect::<FireResult<Vec<_>>>()?;

    let param_names = req_array(obj, "param_names")?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_string)
                .ok_or_else(|| FireError::IoError("param_names entries must be strings".into()))
        })
        .collect::<FireResult<Vec<_>>>()?;

    let constraints = req_array(obj, "constraints")?
        .iter()
        .map(deserialize_constraint)
        .collect::<FireResult<Vec<_>>>()?;

    let graph_val = obj
        .get("graph")
        .ok_or_else(|| FireError::IoError("program.json missing 'graph' field".into()))?;
    let graph = deserialize_graph(graph_val)?;

    Ok(ParsedManifest {
        graph,
        param_names,
        user_input_specs,
        output_specs,
        constraints,
    })
}

fn deserialize_sym_dim(val: &Value) -> FireResult<SymDim> {
    let obj = val
        .as_object()
        .ok_or_else(|| FireError::IoError("SymDim entry must be a JSON object".into()))?;
    if let Some(static_val) = obj.get("static") {
        let n = json_to_usize(static_val, "SymDim.static")?;
        return Ok(SymDim::Static(n));
    }
    if let Some(sym_val) = obj.get("sym") {
        let name = sym_val
            .as_str()
            .ok_or_else(|| FireError::IoError("SymDim.sym must be a string".into()))?;
        return Ok(SymDim::Symbolic(name.to_string()));
    }
    Err(FireError::IoError(
        "SymDim object must contain either 'static' or 'sym'".into(),
    ))
}

fn deserialize_tensor_spec(val: &Value) -> FireResult<TensorSpec> {
    let obj = val
        .as_object()
        .ok_or_else(|| FireError::IoError("TensorSpec must be a JSON object".into()))?;
    let name = req_str(obj, "name")?.to_string();
    let dtype = DType::parse(req_str(obj, "dtype")?)?;
    let shape = req_array(obj, "shape")?
        .iter()
        .map(deserialize_sym_dim)
        .collect::<FireResult<Vec<_>>>()?;
    Ok(TensorSpec { name, shape, dtype })
}

fn deserialize_constraint(val: &Value) -> FireResult<DimConstraint> {
    let obj = val
        .as_object()
        .ok_or_else(|| FireError::IoError("DimConstraint must be a JSON object".into()))?;
    Ok(DimConstraint {
        input_index: req_usize(obj, "input_index")?,
        dim: req_usize(obj, "dim")?,
        name: req_str(obj, "name")?.to_string(),
        min: req_usize(obj, "min")?,
        max: req_usize(obj, "max")?,
    })
}

fn deserialize_graph(val: &Value) -> FireResult<IrGraph> {
    let obj = val
        .as_object()
        .ok_or_else(|| FireError::IoError("graph must be a JSON object".into()))?;
    let nodes_arr = req_array(obj, "nodes")?;
    if nodes_arr.len() > MAX_GRAPH_NODES {
        return Err(FireError::IoError(format!(
            "Graph node count {} exceeds safety cap {MAX_GRAPH_NODES}",
            nodes_arr.len()
        )));
    }

    let mut nodes = Vec::with_capacity(nodes_arr.len());
    for (expected_id, nval) in nodes_arr.iter().enumerate() {
        let nobj = nval
            .as_object()
            .ok_or_else(|| FireError::IoError("IR node must be a JSON object".into()))?;
        let id = req_usize(nobj, "id")?;
        if id != expected_id {
            return Err(FireError::IoError(format!(
                "IR node id {id} does not match topological index {expected_id}"
            )));
        }
        let dims = req_array(nobj, "shape")?
            .iter()
            .map(|d| json_to_usize(d, "node.shape"))
            .collect::<FireResult<Vec<_>>>()?;
        let shape = Shape::try_new(&dims)?;
        let dtype = DType::parse(req_str(nobj, "dtype")?)?;
        let op_val = nobj
            .get("op")
            .ok_or_else(|| FireError::IoError(format!("IR node {id} missing 'op'")))?;
        let op = deserialize_ir_op(op_val)?;
        let node = IrNode {
            id,
            op,
            shape,
            dtype,
        };
        let mut bad_dep = None;
        node.for_each_operand(|dep| {
            if dep >= id {
                bad_dep = Some(dep);
            }
        });
        if let Some(dep) = bad_dep {
            return Err(FireError::IoError(format!(
                "SSA topological violation in bundle: node {id} references ValueId {dep}"
            )));
        }
        nodes.push(node);
    }

    let input_ids = req_array(obj, "input_ids")?
        .iter()
        .map(|v| json_to_usize(v, "input_ids"))
        .collect::<FireResult<Vec<ValueId>>>()?;
    for (slot, &id) in input_ids.iter().enumerate() {
        let Some(node) = nodes.get(id) else {
            return Err(FireError::IoError(format!(
                "input_ids[{slot}] references out-of-bounds ValueId {id}"
            )));
        };
        if !matches!(node.op, IrOp::Input(s) if s == slot) {
            return Err(FireError::IoError(format!(
                "input_ids[{slot}] points to non-matching node {id}"
            )));
        }
    }

    let input_sym_shapes = req_array(obj, "input_sym_shapes")?
        .iter()
        .map(|v| {
            if v.is_null() {
                Ok(None)
            } else {
                let arr = v.as_array().ok_or_else(|| {
                    FireError::IoError("input_sym_shapes entry must be array or null".into())
                })?;
                arr.iter()
                    .map(deserialize_sym_dim)
                    .collect::<FireResult<Vec<_>>>()
                    .map(Some)
            }
        })
        .collect::<FireResult<Vec<_>>>()?;

    let input_devices = req_array(obj, "input_devices")?
        .iter()
        .map(|v| {
            if v.is_null() {
                Ok(None)
            } else {
                let s = v.as_str().ok_or_else(|| {
                    FireError::IoError("input_devices entry must be string or null".into())
                })?;
                Device::parse(s).map(Some)
            }
        })
        .collect::<FireResult<Vec<_>>>()?;

    let output = req_usize(obj, "output")?;
    let outputs = req_array(obj, "outputs")?
        .iter()
        .map(|v| json_to_usize(v, "outputs"))
        .collect::<FireResult<Vec<ValueId>>>()?;

    if outputs.is_empty() {
        return Err(FireError::IoError(
            "Bundle graph must have at least one output".into(),
        ));
    }
    for &out_id in &outputs {
        if out_id >= nodes.len() {
            return Err(FireError::IoError(format!(
                "Bundle graph output ValueId {out_id} out of bounds (nodes={})",
                nodes.len()
            )));
        }
    }
    if output != outputs[0] {
        return Err(FireError::IoError(format!(
            "Bundle graph primary output {output} disagrees with outputs[0] {}",
            outputs[0]
        )));
    }

    Ok(IrGraph {
        nodes,
        input_ids,
        input_sym_shapes,
        input_devices,
        output,
        outputs,
    })
}
