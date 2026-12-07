//! Dynamic-shape `ExportedProgram` runtime, input constraint validation, and portable
//! bundle serialization (`program.json` + `weights.safetensors`, `torch.export` equivalent).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Mutex;

use fire_backend::{BinaryOp, FusedStep, ReduceOp, UnaryOp};
use fire_compile::{CompiledGraph, IrGraph, IrNode, IrOp, IrPadMode, SymDim, ValueId};
use fire_nn::safetensors::{load_safetensors, save_safetensors};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};
use serde_json::{Map, Value};

/// Bundle manifest format version written to `program.json`.
const BUNDLE_FORMAT_VERSION: u64 = 1;

/// Upper bound on `program.json` byte size when loading bundles from disk (64 MiB).
const MAX_MANIFEST_BYTES: usize = 64 * 1024 * 1024;

/// Upper bound on nodes accepted when loading an `IrGraph` manifest from disk.
const MAX_GRAPH_NODES: usize = 1_000_000;

/// Inclusive bounds constraint `[min, max]` on a specific input tensor dimension.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DimConstraint {
    /// Index into `ExportedProgram::user_input_specs`.
    pub input_index: usize,
    /// Dimension axis on that user input (`0..rank`).
    pub dim: usize,
    /// Symbolic dimension name (e.g., `"B"` or `"T"`).
    pub name: String,
    /// Inclusive lower bound on the runtime dimension size.
    pub min: usize,
    /// Inclusive upper bound on the runtime dimension size.
    pub max: usize,
}

/// Named tensor signature carrying static or symbolic dimensions and scalar [`DType`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<SymDim>,
    pub dtype: DType,
}

/// Self-contained exported program pairing an SSA [`IrGraph`], lifted model parameters,
/// symbolic input/output specifications, and dynamic dimension constraints.
pub struct ExportedProgram {
    pub graph: IrGraph,
    pub param_names: Vec<String>,
    pub params: Vec<Tensor>,
    pub user_input_specs: Vec<TensorSpec>,
    pub output_specs: Vec<TensorSpec>,
    pub constraints: Vec<DimConstraint>,
    compiled_cache: Mutex<HashMap<Device, CompiledGraph>>,
}

impl std::fmt::Debug for ExportedProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExportedProgram")
            .field("num_nodes", &self.graph.nodes.len())
            .field("param_names", &self.param_names)
            .field("user_input_specs", &self.user_input_specs)
            .field("output_specs", &self.output_specs)
            .field("constraints", &self.constraints)
            .finish()
    }
}

impl Clone for ExportedProgram {
    fn clone(&self) -> Self {
        Self {
            graph: self.graph.clone(),
            param_names: self.param_names.clone(),
            params: self.params.clone(),
            user_input_specs: self.user_input_specs.clone(),
            output_specs: self.output_specs.clone(),
            constraints: self.constraints.clone(),
            compiled_cache: Mutex::new(HashMap::new()),
        }
    }
}

impl ExportedProgram {
    /// Constructs and validates an [`ExportedProgram`] from an SSA [`IrGraph`], trailing lifted
    /// parameter tensors, user input specifications, and dynamic dimension constraints.
    ///
    /// Graph inputs are ordered as `[user_inputs..., params...]`.
    pub fn export_program(
        mut graph: IrGraph,
        params: Vec<(String, Tensor)>,
        user_input_specs: Vec<TensorSpec>,
        constraints: Vec<DimConstraint>,
    ) -> FireResult<Self> {
        let num_user = user_input_specs.len();
        let num_params = params.len();
        let total_expected = num_user.checked_add(num_params).ok_or_else(|| {
            FireError::InvalidArgument("Input + parameter count overflows usize".into())
        })?;
        if graph.num_inputs() != total_expected {
            return Err(FireError::InvalidArgument(format!(
                "IrGraph declares {} inputs, but got {} user inputs + {} params ({total_expected})",
                graph.num_inputs(),
                num_user,
                num_params
            )));
        }

        // Validate unique non-empty names across user inputs and parameters.
        let mut seen_names = HashSet::with_capacity(total_expected);
        let mut example_sym_bindings: HashMap<String, usize> = HashMap::new();
        let mut all_input_sym_shapes: Vec<Vec<SymDim>> = Vec::with_capacity(total_expected);

        for (slot, spec) in user_input_specs.iter().enumerate() {
            if spec.name.is_empty() {
                return Err(FireError::InvalidArgument(format!(
                    "User input spec at slot {slot} must have a non-empty name"
                )));
            }
            if !seen_names.insert(spec.name.clone()) {
                return Err(FireError::InvalidArgument(format!(
                    "Duplicate input/parameter name '{}'",
                    spec.name
                )));
            }
            let val_id = graph.input_ids[slot];
            let node = graph.node(val_id).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "IrGraph input slot {slot} references out-of-bounds ValueId {val_id}"
                ))
            })?;
            if spec.dtype != node.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "User input '{}' dtype {} does not match graph input dtype {}",
                    spec.name, spec.dtype, node.dtype
                )));
            }
            if spec.shape.len() != node.shape.rank() {
                return Err(FireError::ShapeMismatch(format!(
                    "User input '{}' spec rank {} does not match graph example shape {}",
                    spec.name,
                    spec.shape.len(),
                    node.shape
                )));
            }
            for (axis, (sym, &example_dim)) in spec.shape.iter().zip(node.shape.dims()).enumerate()
            {
                match sym {
                    SymDim::Static(expected) => {
                        if *expected != example_dim {
                            return Err(FireError::ShapeMismatch(format!(
                                "User input '{}' axis {axis} static dim {expected} does not match graph example dim {example_dim}",
                                spec.name
                            )));
                        }
                    }
                    SymDim::Symbolic(sym_name) => {
                        if sym_name.is_empty() {
                            return Err(FireError::InvalidArgument(format!(
                                "User input '{}' axis {axis} has an empty symbolic dim name",
                                spec.name
                            )));
                        }
                        if let Some(&prev) = example_sym_bindings.get(sym_name) {
                            if prev != example_dim {
                                return Err(FireError::ShapeMismatch(format!(
                                    "Symbolic dim '{sym_name}' example mismatch on input '{}' axis {axis}: {prev} vs {example_dim}",
                                    spec.name
                                )));
                            }
                        } else {
                            example_sym_bindings.insert(sym_name.clone(), example_dim);
                        }
                    }
                }
            }
            all_input_sym_shapes.push(spec.shape.clone());
        }

        let mut param_names = Vec::with_capacity(num_params);
        let mut param_tensors = Vec::with_capacity(num_params);
        for (p_idx, (name, tensor)) in params.into_iter().enumerate() {
            if name.is_empty() || name == "__metadata__" {
                return Err(FireError::InvalidArgument(format!(
                    "Invalid parameter name '{name}' at index {p_idx}"
                )));
            }
            if !seen_names.insert(name.clone()) {
                return Err(FireError::InvalidArgument(format!(
                    "Duplicate input/parameter name '{name}'"
                )));
            }
            let slot = num_user + p_idx;
            let val_id = graph.input_ids[slot];
            let node = graph.node(val_id).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "IrGraph parameter slot {slot} references out-of-bounds ValueId {val_id}"
                ))
            })?;
            if tensor.dtype() != node.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "Parameter '{name}' dtype {} does not match graph slot {slot} dtype {}",
                    tensor.dtype(),
                    node.dtype
                )));
            }
            if tensor.shape() != &node.shape {
                return Err(FireError::ShapeMismatch(format!(
                    "Parameter '{name}' shape {} does not match graph slot {slot} shape {}",
                    tensor.shape(),
                    node.shape
                )));
            }
            all_input_sym_shapes.push(tensor.dims().iter().map(|&d| SymDim::Static(d)).collect());
            param_names.push(name);
            param_tensors.push(tensor);
        }

        // Validate constraints: min <= max, input_index < num_user, dim < rank.
        for (c_idx, c) in constraints.iter().enumerate() {
            if c.min > c.max {
                return Err(FireError::InvalidArgument(format!(
                    "DimConstraint[{c_idx}] '{}' has invalid range: min ({}) > max ({})",
                    c.name, c.min, c.max
                )));
            }
            let spec = user_input_specs.get(c.input_index).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "DimConstraint[{c_idx}] '{}' input_index {} out of bounds (num_user_inputs={num_user})",
                    c.name, c.input_index
                ))
            })?;
            if c.dim >= spec.shape.len() {
                return Err(FireError::InvalidArgument(format!(
                    "DimConstraint[{c_idx}] '{}' dim {} out of bounds for input '{}' of rank {}",
                    c.name,
                    c.dim,
                    spec.name,
                    spec.shape.len()
                )));
            }
            if let SymDim::Static(fixed) = spec.shape[c.dim] {
                if fixed < c.min || fixed > c.max {
                    return Err(FireError::InvalidArgument(format!(
                        "DimConstraint[{c_idx}] '{}' range [{}..={}] conflicts with static dim {fixed}",
                        c.name, c.min, c.max
                    )));
                }
            }
        }

        // Synchronize graph symbolic shape metadata with user specs and static parameter shapes.
        graph.input_sym_shapes = all_input_sym_shapes.iter().cloned().map(Some).collect();
        if graph.input_devices.len() < total_expected {
            graph.input_devices.resize(total_expected, None);
        }

        let output_specs = derive_output_specs(&graph, &all_input_sym_shapes)?;

        Ok(Self {
            graph,
            param_names,
            params: param_tensors,
            user_input_specs,
            output_specs,
            constraints,
            compiled_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Returns the underlying SSA [`IrGraph`].
    #[inline]
    pub fn graph(&self) -> &IrGraph {
        &self.graph
    }

    /// Returns lifted parameter names matching trailing graph inputs.
    #[inline]
    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    /// Returns lifted parameter tensors matching trailing graph inputs.
    #[inline]
    pub fn params(&self) -> &[Tensor] {
        &self.params
    }

    /// Returns an iterator of `(name, &Tensor)` pairs for all lifted parameters.
    pub fn named_params(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.param_names
            .iter()
            .map(String::as_str)
            .zip(self.params.iter())
    }

    /// Returns user input tensor specifications.
    #[inline]
    pub fn user_input_specs(&self) -> &[TensorSpec] {
        &self.user_input_specs
    }

    /// Returns inferred output tensor specifications.
    #[inline]
    pub fn output_specs(&self) -> &[TensorSpec] {
        &self.output_specs
    }

    /// Returns registered dynamic dimension constraints.
    #[inline]
    pub fn constraints(&self) -> &[DimConstraint] {
        &self.constraints
    }

    /// Validates runtime user inputs against input count, rank, dtype, static dimensions,
    /// cross-input symbolic consistency, and `[min, max]` [`DimConstraint`] ranges.
    ///
    /// Returns the resolved `symbol_name -> concrete_size` map on success.
    /// Returns [`FireError::ShapeMismatch`] for rank/static/symbolic inconsistencies,
    /// [`FireError::DTypeMismatch`] for dtype mismatches, and [`FireError::InvalidArgument`]
    /// for input count or [`DimConstraint`] bound violations.
    pub fn validate_inputs(&self, user_inputs: &[Tensor]) -> FireResult<HashMap<String, usize>> {
        if user_inputs.len() != self.user_input_specs.len() {
            return Err(FireError::InvalidArgument(format!(
                "ExportedProgram expected {} user inputs, got {}",
                self.user_input_specs.len(),
                user_inputs.len()
            )));
        }

        let mut bindings: HashMap<String, usize> = HashMap::new();
        for (idx, (tensor, spec)) in user_inputs.iter().zip(&self.user_input_specs).enumerate() {
            if tensor.dtype() != spec.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "Input {idx} ('{}') expected dtype {}, got {}",
                    spec.name,
                    spec.dtype,
                    tensor.dtype()
                )));
            }
            if tensor.rank() != spec.shape.len() {
                return Err(FireError::ShapeMismatch(format!(
                    "Input {idx} ('{}') expected rank {}, got shape {}",
                    spec.name,
                    spec.shape.len(),
                    tensor.shape()
                )));
            }
            for (axis, (sym, &actual)) in spec.shape.iter().zip(tensor.dims()).enumerate() {
                match sym {
                    SymDim::Static(expected) => {
                        if actual != *expected {
                            return Err(FireError::ShapeMismatch(format!(
                                "Input {idx} ('{}') axis {axis} expected static dim {expected}, got {actual}",
                                spec.name
                            )));
                        }
                    }
                    SymDim::Symbolic(sym_name) => {
                        if let Some(&prev) = bindings.get(sym_name) {
                            if prev != actual {
                                return Err(FireError::ShapeMismatch(format!(
                                    "Symbolic dimension '{sym_name}' inconsistency on input {idx} ('{}') axis {axis}: bound to {prev}, got {actual}",
                                    spec.name
                                )));
                            }
                        } else {
                            bindings.insert(sym_name.clone(), actual);
                        }
                    }
                }
            }
        }

        for c in &self.constraints {
            let actual = user_inputs[c.input_index].dims()[c.dim];
            if actual < c.min || actual > c.max {
                return Err(FireError::InvalidArgument(format!(
                    "DimConstraint '{}' on input {} dim {} violated: got {}, allowed range is [{}..={}]",
                    c.name, c.input_index, c.dim, actual, c.min, c.max
                )));
            }
            if !c.name.is_empty() {
                if let Some(&prev) = bindings.get(&c.name) {
                    if prev != actual {
                        return Err(FireError::ShapeMismatch(format!(
                            "Constrained dimension '{}' inconsistent: previously {prev}, got {actual}",
                            c.name
                        )));
                    }
                } else {
                    bindings.insert(c.name.clone(), actual);
                }
            }
        }

        Ok(bindings)
    }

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

/// Free-function constructor mirroring [`ExportedProgram::export_program`].
pub fn export_program(
    graph: IrGraph,
    params: Vec<(String, Tensor)>,
    user_input_specs: Vec<TensorSpec>,
    constraints: Vec<DimConstraint>,
) -> FireResult<ExportedProgram> {
    ExportedProgram::export_program(graph, params, user_input_specs, constraints)
}

// ---------------------------------------------------------------------------
// Symbolic shape propagation for `output_specs`
// ---------------------------------------------------------------------------

/// Propagates symbolic dimensions through every node in `graph` from `input_sym`.
pub(crate) fn derive_node_sym_shapes(
    graph: &IrGraph,
    input_sym: &[Vec<SymDim>],
) -> FireResult<Vec<Vec<SymDim>>> {
    let mut node_syms: Vec<Vec<SymDim>> = Vec::with_capacity(graph.nodes.len());

    for node in &graph.nodes {
        let fallback_static = || -> Vec<SymDim> {
            node.shape
                .dims()
                .iter()
                .map(|&d| SymDim::Static(d))
                .collect()
        };

        let sym_shape = match &node.op {
            IrOp::Input(slot) => input_sym
                .get(*slot)
                .cloned()
                .unwrap_or_else(fallback_static),
            IrOp::Unary { x, .. }
            | IrOp::Softmax { x, .. }
            | IrOp::LogSoftmax { input: x, .. }
            | IrOp::RmsNorm { x, .. }
            | IrOp::LayerNorm { input: x, .. }
            | IrOp::BatchNorm2d { input: x, .. }
            | IrOp::GroupNorm { input: x, .. }
            | IrOp::InstanceNorm { input: x, .. }
            | IrOp::RoPE { x, .. }
            | IrOp::Cumsum { input: x, .. }
            | IrOp::ScatterAdd { input: x, .. }
            | IrOp::Triu { input: x, .. }
            | IrOp::Tril { input: x, .. }
            | IrOp::Roll { input: x, .. }
            | IrOp::Flip { input: x, .. }
            | IrOp::Clamp { input: x, .. }
            | IrOp::LeakyRelu { x, .. }
            | IrOp::Elu { x, .. }
            | IrOp::Selu { x }
            | IrOp::Mish { x }
            | IrOp::Hardswish { x }
            | IrOp::Hardsigmoid { x }
            | IrOp::Softplus { x, .. } => {
                node_syms.get(*x).cloned().unwrap_or_else(fallback_static)
            }
            IrOp::Conv1d { input, .. }
            | IrOp::Conv2d { input, .. }
            | IrOp::Conv3d { input, .. }
            | IrOp::ConvTranspose1d { input, .. }
            | IrOp::ConvTranspose2d { input, .. }
            | IrOp::ConvTranspose3d { input, .. }
            | IrOp::MaxPool2d { input, .. }
            | IrOp::AvgPool2d { input, .. }
            | IrOp::AdaptiveAvgPool2d { input, .. } => {
                let mut out = fallback_static();
                if let (Some(src), Some(first)) = (node_syms.get(*input), out.first_mut()) {
                    if let Some(batch_sym) = src.first() {
                        *first = batch_sym.clone();
                    }
                }
                out
            }
            IrOp::Pad { input, pad, .. } => {
                if let Some(src) = node_syms.get(*input) {
                    let rank = src.len();
                    let padded_axes = pad.len() / 2;
                    let mut out = fallback_static();
                    let untouched = rank.saturating_sub(padded_axes);
                    let copy_len = untouched.min(out.len());
                    out[..copy_len].clone_from_slice(&src[..copy_len]);
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Where { condition, x, y } => {
                match (
                    node_syms.get(*condition),
                    node_syms.get(*x),
                    node_syms.get(*y),
                ) {
                    (Some(sc), Some(sx), Some(sy)) => {
                        let xy = broadcast_sym_shapes(sx, sy, node.shape.dims());
                        broadcast_sym_shapes(sc, &xy, node.shape.dims())
                    }
                    _ => fallback_static(),
                }
            }
            IrOp::Gather { index, .. } => node_syms
                .get(*index)
                .cloned()
                .unwrap_or_else(fallback_static),
            IrOp::IndexSelect { input, dim, index } => {
                if let (Some(src), Some(in_node), Some(idx_sym)) = (
                    node_syms.get(*input),
                    graph.node(*input),
                    node_syms.get(*index),
                ) {
                    let mut out = src.clone();
                    if let Ok(axis) = in_node.shape.resolve_dim(*dim) {
                        if axis < out.len() {
                            if let Some(idx_len) = idx_sym.first() {
                                out[axis] = idx_len.clone();
                            }
                        }
                    }
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Binary { a, b, .. } => match (node_syms.get(*a), node_syms.get(*b)) {
                (Some(sa), Some(sb)) => broadcast_sym_shapes(sa, sb, node.shape.dims()),
                _ => fallback_static(),
            },
            IrOp::FusedChain { inputs, .. } => {
                if let Some(&first) = inputs.first() {
                    let mut acc = node_syms
                        .get(first)
                        .cloned()
                        .unwrap_or_else(fallback_static);
                    for &inp in &inputs[1..] {
                        if let Some(other) = node_syms.get(inp) {
                            acc = broadcast_sym_shapes(&acc, other, node.shape.dims());
                        }
                    }
                    acc
                } else {
                    fallback_static()
                }
            }
            IrOp::Matmul { a, b } => match (node_syms.get(*a), node_syms.get(*b)) {
                (Some(sa), Some(sb)) => matmul_sym_shapes(sa, sb, node.shape.dims()),
                _ => fallback_static(),
            },
            IrOp::MatmulEpilogue { lhs, rhs, bias, .. } => {
                match (node_syms.get(*lhs), node_syms.get(*rhs)) {
                    (Some(sl), Some(sr)) => {
                        let mm = matmul_sym_shapes(sl, sr, node.shape.dims());
                        if let Some(b_id) = bias {
                            if let Some(sb) = node_syms.get(*b_id) {
                                broadcast_sym_shapes(&mm, sb, node.shape.dims())
                            } else {
                                mm
                            }
                        } else {
                            mm
                        }
                    }
                    _ => fallback_static(),
                }
            }
            IrOp::Transpose { input, dim0, dim1 } => {
                if let (Some(src), Some(in_node)) = (node_syms.get(*input), graph.node(*input)) {
                    let mut out = src.clone();
                    if let (Ok(d0), Ok(d1)) = (
                        in_node.shape.resolve_dim(*dim0),
                        in_node.shape.resolve_dim(*dim1),
                    ) {
                        if d0 < out.len() && d1 < out.len() {
                            out.swap(d0, d1);
                        }
                    }
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Reduce {
                input,
                dims,
                keepdim,
                ..
            } => {
                if let (Some(src), Some(in_node)) = (node_syms.get(*input), graph.node(*input)) {
                    let rank = src.len();
                    let reduced: HashSet<usize> = if dims.is_empty() {
                        (0..rank).collect()
                    } else {
                        dims.iter()
                            .filter_map(|&d| in_node.shape.resolve_dim(d).ok())
                            .collect()
                    };
                    let mut out = Vec::with_capacity(rank);
                    for (axis, dim) in src.iter().enumerate() {
                        if reduced.contains(&axis) {
                            if *keepdim {
                                out.push(SymDim::Static(1));
                            }
                        } else {
                            out.push(dim.clone());
                        }
                    }
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Embedding { weight, indices } => {
                match (node_syms.get(*weight), node_syms.get(*indices)) {
                    (Some(sw), Some(si)) if sw.len() == 2 => {
                        let mut out = si.clone();
                        out.push(sw[1].clone());
                        out
                    }
                    _ => fallback_static(),
                }
            }
            IrOp::Sdpa { q, v, .. } => match (node_syms.get(*q), node_syms.get(*v)) {
                (Some(sq), Some(sv)) if sq.len() == 4 && sv.len() == 4 => {
                    vec![sq[0].clone(), sq[1].clone(), sq[2].clone(), sv[3].clone()]
                }
                _ => fallback_static(),
            },
            IrOp::CrossEntropy { .. }
            | IrOp::MseLoss { .. }
            | IrOp::BceWithLogitsLoss { .. }
            | IrOp::KlDivLoss { .. } => Vec::new(),
            IrOp::Reshape {
                input,
                target_shape,
            } => infer_reshape_sym_shape(node_syms.get(*input), target_shape, node.shape.dims()),
            IrOp::Permute { input, dims } => {
                if let Some(src) = node_syms.get(*input) {
                    if dims.len() == src.len() && dims.iter().all(|&d| d < src.len()) {
                        dims.iter().map(|&d| src[d].clone()).collect()
                    } else {
                        fallback_static()
                    }
                } else {
                    fallback_static()
                }
            }
            IrOp::Slice {
                input,
                dim,
                start,
                end,
                step,
            } => {
                if *step == 0 {
                    return Err(FireError::InvalidArgument("Slice step must be > 0".into()));
                }
                if let Some(src) = node_syms.get(*input) {
                    let mut out = src.clone();
                    if *dim < out.len() {
                        match &out[*dim] {
                            SymDim::Static(n) => {
                                let s = (*start).min(*n);
                                let e = (*end).min(*n);
                                out[*dim] = SymDim::Static(if e <= s {
                                    0
                                } else {
                                    (e - s).div_ceil(*step)
                                });
                            }
                            SymDim::Symbolic(_) => {
                                if *end <= *start {
                                    out[*dim] = SymDim::Static(0);
                                } else if let Some(&fb) = node.shape.dims().get(*dim) {
                                    out[*dim] = SymDim::Static(fb);
                                }
                            }
                        }
                    }
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Select { input, dim, .. } => {
                if let Some(src) = node_syms.get(*input) {
                    let mut out = src.clone();
                    if *dim < out.len() {
                        out.remove(*dim);
                    }
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Unsqueeze { input, dim } => {
                if let Some(src) = node_syms.get(*input) {
                    let mut out = src.clone();
                    if *dim <= out.len() {
                        out.insert(*dim, SymDim::Static(1));
                    }
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Squeeze { input, dim } => {
                if let Some(src) = node_syms.get(*input) {
                    match dim {
                        Some(d) => {
                            let mut out = src.clone();
                            if matches!(out.get(*d), Some(SymDim::Static(1))) {
                                out.remove(*d);
                            }
                            out
                        }
                        None => src
                            .iter()
                            .filter(|sym| !matches!(sym, SymDim::Static(1)))
                            .cloned()
                            .collect(),
                    }
                } else {
                    fallback_static()
                }
            }
            IrOp::Cat { inputs, dim } => {
                if let Some(src) = inputs.first().and_then(|&id| node_syms.get(id)) {
                    let mut out = src.clone();
                    for &inp in &inputs[1..] {
                        if let Some(other) = node_syms.get(inp) {
                            if other.len() == out.len() {
                                for (axis, od) in other.iter().enumerate() {
                                    if axis != *dim
                                        && matches!(
                                            (&out[axis], od),
                                            (SymDim::Static(_), SymDim::Symbolic(_))
                                        )
                                    {
                                        out[axis] = od.clone();
                                    }
                                }
                            }
                        }
                    }
                    if *dim < out.len() {
                        let mut static_sum: Option<usize> = Some(0);
                        for &inp in inputs {
                            match node_syms.get(inp).and_then(|s| s.get(*dim)) {
                                Some(SymDim::Static(n)) => {
                                    static_sum = static_sum.and_then(|acc| acc.checked_add(*n));
                                }
                                _ => {
                                    static_sum = None;
                                    break;
                                }
                            }
                        }
                        if let Some(total) = static_sum {
                            out[*dim] = SymDim::Static(total);
                        } else if inputs.len() > 1 {
                            if let Some(&fb) = node.shape.dims().get(*dim) {
                                out[*dim] = SymDim::Static(fb);
                            }
                        }
                    }
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Stack { inputs, dim } => {
                if let Some(src) = inputs.first().and_then(|&id| node_syms.get(id)) {
                    let mut out = src.clone();
                    for &inp in &inputs[1..] {
                        if let Some(other) = node_syms.get(inp) {
                            if other.len() == out.len() {
                                for (axis, od) in other.iter().enumerate() {
                                    if matches!(
                                        (&out[axis], od),
                                        (SymDim::Static(_), SymDim::Symbolic(_))
                                    ) {
                                        out[axis] = od.clone();
                                    }
                                }
                            }
                        }
                    }
                    if *dim <= out.len() {
                        out.insert(*dim, SymDim::Static(inputs.len()));
                    }
                    out
                } else {
                    fallback_static()
                }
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
                if let Some(src) = node_syms.get(*input) {
                    let rank = src.len();
                    let reduced: HashSet<usize> = if dims.is_empty() {
                        (0..rank).collect()
                    } else {
                        dims.iter().copied().collect()
                    };
                    let mut out = Vec::with_capacity(rank);
                    for (axis, dim) in src.iter().enumerate() {
                        if reduced.contains(&axis) {
                            if *keepdim {
                                out.push(SymDim::Static(1));
                            }
                        } else {
                            out.push(dim.clone());
                        }
                    }
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Interpolate {
                input,
                out_h,
                out_w,
                ..
            } => {
                if let Some(src) = node_syms.get(*input) {
                    if src.len() == 4 {
                        vec![
                            src[0].clone(),
                            src[1].clone(),
                            SymDim::Static(*out_h),
                            SymDim::Static(*out_w),
                        ]
                    } else {
                        fallback_static()
                    }
                } else {
                    fallback_static()
                }
            }
            IrOp::GridSample { input, grid, .. } => {
                match (node_syms.get(*input), node_syms.get(*grid)) {
                    (Some(si), Some(sg)) if si.len() == 4 && sg.len() == 4 => {
                        vec![si[0].clone(), si[1].clone(), sg[1].clone(), sg[2].clone()]
                    }
                    (Some(si), Some(sg)) if si.len() == 5 && sg.len() == 5 => vec![
                        si[0].clone(),
                        si[1].clone(),
                        sg[1].clone(),
                        sg[2].clone(),
                        sg[3].clone(),
                    ],
                    _ => fallback_static(),
                }
            }
            IrOp::Addcmul {
                input,
                tensor1,
                tensor2,
                ..
            }
            | IrOp::Addcdiv {
                input,
                tensor1,
                tensor2,
                ..
            } => match (
                node_syms.get(*input),
                node_syms.get(*tensor1),
                node_syms.get(*tensor2),
            ) {
                (Some(si), Some(s1), Some(s2)) => {
                    let s12 = broadcast_sym_shapes(s1, s2, node.shape.dims());
                    broadcast_sym_shapes(si, &s12, node.shape.dims())
                }
                _ => fallback_static(),
            },
            IrOp::GroupedMm { a, b, offs, .. } | IrOp::ScaledGroupedMm { a, b, offs, .. } => {
                match (node_syms.get(*a), node_syms.get(*b)) {
                    (Some(sa), Some(sb)) if sa.len() == 3 && sb.len() == 3 => {
                        vec![sa[0].clone(), sa[1].clone(), sb[2].clone()]
                    }
                    (Some(sa), Some(sb)) if sa.len() == 2 && sb.len() == 3 => {
                        vec![sa[0].clone(), sb[2].clone()]
                    }
                    (Some(sa), Some(sb)) if sa.len() == 3 && sb.len() == 2 => {
                        vec![sa[1].clone(), sb[1].clone()]
                    }
                    (Some(sa), Some(sb)) if sa.len() == 2 && sb.len() == 2 => {
                        let g_dim = offs
                            .and_then(|o| node_syms.get(o))
                            .and_then(|so| so.first().cloned())
                            .unwrap_or_else(|| {
                                SymDim::Static(node.shape.dims().first().copied().unwrap_or(1))
                            });
                        vec![g_dim, sa[0].clone(), sb[1].clone()]
                    }
                    _ => fallback_static(),
                }
            }
            IrOp::LinearCrossEntropy { .. } => Vec::new(),
            IrOp::FlexAttention { q, v, .. } => match (node_syms.get(*q), node_syms.get(*v)) {
                (Some(sq), Some(sv)) if sq.len() == 4 && sv.len() == 4 => {
                    vec![sq[0].clone(), sq[1].clone(), sq[2].clone(), sv[3].clone()]
                }
                _ => fallback_static(),
            },
            IrOp::AdaptiveMaxPool2d { input, output_size } => {
                if let Some(src) = node_syms.get(*input) {
                    if src.len() == 4 {
                        vec![
                            src[0].clone(),
                            src[1].clone(),
                            SymDim::Static(output_size[0]),
                            SymDim::Static(output_size[1]),
                        ]
                    } else if src.len() == 3 {
                        vec![
                            src[0].clone(),
                            SymDim::Static(output_size[0]),
                            SymDim::Static(output_size[1]),
                        ]
                    } else {
                        fallback_static()
                    }
                } else {
                    fallback_static()
                }
            }
            IrOp::AffineGrid { theta, size, .. } => {
                if let Some(st) = node_syms.get(*theta) {
                    if let Some(batch) = st.first() {
                        match size.len() {
                            4 => vec![
                                batch.clone(),
                                SymDim::Static(size[2]),
                                SymDim::Static(size[3]),
                                SymDim::Static(2),
                            ],
                            5 => vec![
                                batch.clone(),
                                SymDim::Static(size[2]),
                                SymDim::Static(size[3]),
                                SymDim::Static(size[4]),
                                SymDim::Static(3),
                            ],
                            _ => fallback_static(),
                        }
                    } else {
                        fallback_static()
                    }
                } else {
                    fallback_static()
                }
            }
            IrOp::Cdist { x1, x2, .. } => match (node_syms.get(*x1), node_syms.get(*x2)) {
                (Some(s1), Some(s2)) if s1.len() >= 2 && s2.len() >= 2 => {
                    let r1 = s1.len();
                    let r2 = s2.len();
                    let fb = node.shape.dims();
                    let batch_fb = if fb.len() >= 2 {
                        &fb[..fb.len() - 2]
                    } else {
                        &[]
                    };
                    let mut out = broadcast_sym_shapes(&s1[..r1 - 2], &s2[..r2 - 2], batch_fb);
                    out.push(s1[r1 - 2].clone());
                    out.push(s2[r2 - 2].clone());
                    out
                }
                _ => fallback_static(),
            },
            IrOp::Kron { a, b } => match (node_syms.get(*a), node_syms.get(*b)) {
                (Some(sa), Some(sb)) => {
                    let max_r = sa.len().max(sb.len());
                    let pad_a = max_r - sa.len();
                    let pad_b = max_r - sb.len();
                    let fb = node.shape.dims();
                    let mut out = Vec::with_capacity(max_r);
                    for i in 0..max_r {
                        let da = if i >= pad_a {
                            &sa[i - pad_a]
                        } else {
                            &SymDim::Static(1)
                        };
                        let db = if i >= pad_b {
                            &sb[i - pad_b]
                        } else {
                            &SymDim::Static(1)
                        };
                        let dim = match (da, db) {
                            (SymDim::Static(x), SymDim::Static(y)) => {
                                SymDim::Static(x.saturating_mul(*y))
                            }
                            (SymDim::Symbolic(s), SymDim::Static(1))
                            | (SymDim::Static(1), SymDim::Symbolic(s)) => {
                                SymDim::Symbolic(s.clone())
                            }
                            _ => SymDim::Static(fb.get(i).copied().unwrap_or(1)),
                        };
                        out.push(dim);
                    }
                    out
                }
                _ => fallback_static(),
            },
            IrOp::Unfold {
                input,
                dim,
                size,
                step,
            } => {
                if let Some(src) = node_syms.get(*input) {
                    if src.is_empty() {
                        vec![SymDim::Static(*size)]
                    } else if *dim < src.len() && *step > 0 {
                        let mut out = src.clone();
                        out[*dim] = match src[*dim] {
                            SymDim::Static(n) if n >= *size => {
                                SymDim::Static((n - *size) / *step + 1)
                            }
                            _ => SymDim::Static(node.shape.dims().get(*dim).copied().unwrap_or(1)),
                        };
                        out.push(SymDim::Static(*size));
                        out
                    } else {
                        fallback_static()
                    }
                } else {
                    fallback_static()
                }
            }
            IrOp::Topk { input, k, dim, .. } => {
                if let Some(src) = node_syms.get(*input) {
                    if *dim < src.len() {
                        let mut out = src.clone();
                        out[*dim] = SymDim::Static(*k);
                        out
                    } else {
                        fallback_static()
                    }
                } else {
                    fallback_static()
                }
            }
            IrOp::MaskedFill { input, mask, .. } => {
                match (node_syms.get(*input), node_syms.get(*mask)) {
                    (Some(si), Some(sm)) => broadcast_sym_shapes(si, sm, node.shape.dims()),
                    _ => fallback_static(),
                }
            }
            IrOp::RepeatInterleave {
                input,
                repeats,
                dim,
            } => {
                if let Some(src) = node_syms.get(*input) {
                    if *dim < src.len() {
                        let mut out = src.clone();
                        out[*dim] = match &src[*dim] {
                            SymDim::Static(n) => SymDim::Static(n.saturating_mul(*repeats)),
                            SymDim::Symbolic(s) if *repeats == 1 => SymDim::Symbolic(s.clone()),
                            _ => SymDim::Static(node.shape.dims().get(*dim).copied().unwrap_or(1)),
                        };
                        out
                    } else {
                        fallback_static()
                    }
                } else {
                    fallback_static()
                }
            }
        };

        node_syms.push(sym_shape);
    }

    Ok(node_syms)
}

/// Computes propagated symbolic shapes for every node in `program.graph`.
pub(crate) fn propagate_program_sym_shapes(
    program: &ExportedProgram,
) -> FireResult<Vec<Vec<SymDim>>> {
    let mut input_sym = Vec::with_capacity(program.user_input_specs.len() + program.params.len());
    for spec in &program.user_input_specs {
        input_sym.push(spec.shape.clone());
    }
    for param in &program.params {
        input_sym.push(param.dims().iter().map(|&d| SymDim::Static(d)).collect());
    }
    derive_node_sym_shapes(&program.graph, &input_sym)
}

fn derive_output_specs(graph: &IrGraph, input_sym: &[Vec<SymDim>]) -> FireResult<Vec<TensorSpec>> {
    let node_syms = derive_node_sym_shapes(graph, input_sym)?;
    Ok(graph
        .outputs()
        .iter()
        .enumerate()
        .map(|(out_idx, &val_id)| {
            let dtype = graph.node(val_id).map_or(DType::F32, |n| n.dtype);
            let shape = node_syms.get(val_id).cloned().unwrap_or_default();
            TensorSpec {
                name: format!("output_{out_idx}"),
                shape,
                dtype,
            }
        })
        .collect())
}

fn broadcast_sym_shapes(a: &[SymDim], b: &[SymDim], fallback: &[usize]) -> Vec<SymDim> {
    let out_rank = a.len().max(b.len());
    let mut out = Vec::with_capacity(out_rank);
    for i in 0..out_rank {
        let da = i.checked_sub(out_rank - a.len()).and_then(|idx| a.get(idx));
        let db = i.checked_sub(out_rank - b.len()).and_then(|idx| b.get(idx));
        let dim = match (da, db) {
            (Some(x), None) | (None, Some(x)) => x.clone(),
            (Some(SymDim::Static(1)), Some(y)) => y.clone(),
            (Some(x), Some(SymDim::Static(1))) => x.clone(),
            (Some(x), Some(y)) if x == y => x.clone(),
            (Some(SymDim::Symbolic(s)), Some(SymDim::Static(_)))
            | (Some(SymDim::Static(_)), Some(SymDim::Symbolic(s))) => SymDim::Symbolic(s.clone()),
            _ => SymDim::Static(fallback.get(i).copied().unwrap_or(1)),
        };
        out.push(dim);
    }
    out
}

fn matmul_sym_shapes(a: &[SymDim], b: &[SymDim], fallback: &[usize]) -> Vec<SymDim> {
    let (ra, rb) = (a.len(), b.len());
    match (ra, rb) {
        (0, _) | (_, 0) => fallback.iter().map(|&d| SymDim::Static(d)).collect(),
        (1, 1) => Vec::new(),
        (1, _) => {
            let mut out = b[..rb - 2].to_vec();
            out.push(b[rb - 1].clone());
            out
        }
        (_, 1) => a[..ra - 1].to_vec(),
        (2, 2) => vec![a[0].clone(), b[1].clone()],
        _ => {
            let batch_fb = if fallback.len() >= 2 {
                &fallback[..fallback.len() - 2]
            } else {
                &[]
            };
            let mut out = broadcast_sym_shapes(&a[..ra - 2], &b[..rb - 2], batch_fb);
            out.push(a[ra - 2].clone());
            out.push(b[rb - 1].clone());
            out
        }
    }
}

fn infer_reshape_sym_shape(
    input_sym: Option<&Vec<SymDim>>,
    target_shape: &[isize],
    fallback: &[usize],
) -> Vec<SymDim> {
    let single_sym: Option<String> = input_sym.and_then(|dims| {
        let mut syms = dims.iter().filter_map(|d| match d {
            SymDim::Symbolic(name) => Some(name.clone()),
            SymDim::Static(_) => None,
        });
        let first = syms.next()?;
        if syms.next().is_none() {
            Some(first)
        } else {
            None
        }
    });

    target_shape
        .iter()
        .enumerate()
        .map(|(axis, &d)| {
            if d >= 0 {
                SymDim::Static(d as usize)
            } else if let Some(ref sym_name) = single_sym {
                SymDim::Symbolic(sym_name.clone())
            } else {
                SymDim::Static(fallback.get(axis).copied().unwrap_or(1))
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Portable JSON manifest serialization / deserialization (`program.json`)
// ---------------------------------------------------------------------------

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

fn f32_to_json(val: f32) -> FireResult<Value> {
    if !val.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "Cannot serialize non-finite f32 value {val} in program.json"
        )));
    }
    Ok(Value::from(f64::from(val)))
}

fn f64_to_json(val: f64) -> FireResult<Value> {
    if !val.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "Cannot serialize non-finite f64 value {val} in program.json"
        )));
    }
    Ok(Value::from(val))
}

fn f64_ext_to_json(val: f64) -> Value {
    if val.is_finite() {
        Value::from(val)
    } else if val.is_infinite() {
        if val.is_sign_positive() {
            Value::String("inf".to_string())
        } else {
            Value::String("-inf".to_string())
        }
    } else {
        Value::String("nan".to_string())
    }
}

fn opt_usize_to_json(v: Option<usize>) -> Value {
    match v {
        Some(id) => Value::from(id as u64),
        None => Value::Null,
    }
}

fn opt_i64_to_json(v: Option<i64>) -> Value {
    match v {
        Some(id) => Value::from(id),
        None => Value::Null,
    }
}

fn usize_pair_to_json(pair: [usize; 2]) -> Value {
    Value::Array(vec![
        Value::from(pair[0] as u64),
        Value::from(pair[1] as u64),
    ])
}

fn usize_triple_to_json(triple: [usize; 3]) -> Value {
    Value::Array(vec![
        Value::from(triple[0] as u64),
        Value::from(triple[1] as u64),
        Value::from(triple[2] as u64),
    ])
}

fn usize_vec_to_json(vals: &[usize]) -> Value {
    Value::Array(vals.iter().map(|&v| Value::from(v as u64)).collect())
}

fn isize_vec_to_json(vals: &[isize]) -> Value {
    Value::Array(vals.iter().map(|&v| Value::from(v as i64)).collect())
}

fn pad_mode_to_str(mode: IrPadMode) -> &'static str {
    match mode {
        IrPadMode::Constant => "Constant",
        IrPadMode::Reflect => "Reflect",
        IrPadMode::Replicate => "Replicate",
        IrPadMode::Circular => "Circular",
    }
}

fn str_to_pad_mode(s: &str) -> FireResult<IrPadMode> {
    match s {
        "Constant" => Ok(IrPadMode::Constant),
        "Reflect" => Ok(IrPadMode::Reflect),
        "Replicate" => Ok(IrPadMode::Replicate),
        "Circular" => Ok(IrPadMode::Circular),
        other => Err(FireError::UnknownOp(format!("Unknown IrPadMode '{other}'"))),
    }
}

fn serialize_ir_op(op: &IrOp) -> FireResult<Value> {
    let mut obj = Map::new();
    match op {
        IrOp::Input(slot) => {
            obj.insert("kind".to_string(), Value::String("Input".to_string()));
            obj.insert("slot".to_string(), Value::from(*slot as u64));
        }
        IrOp::Unary { op, x } => {
            obj.insert("kind".to_string(), Value::String("Unary".to_string()));
            obj.insert(
                "op".to_string(),
                Value::String(unary_op_to_str(*op).to_string()),
            );
            obj.insert("x".to_string(), Value::from(*x as u64));
        }
        IrOp::Binary { op, a, b } => {
            obj.insert("kind".to_string(), Value::String("Binary".to_string()));
            obj.insert(
                "op".to_string(),
                Value::String(binary_op_to_str(*op).to_string()),
            );
            obj.insert("a".to_string(), Value::from(*a as u64));
            obj.insert("b".to_string(), Value::from(*b as u64));
        }
        IrOp::FusedChain { steps, inputs } => {
            obj.insert("kind".to_string(), Value::String("FusedChain".to_string()));
            let mut steps_json = Vec::with_capacity(steps.len());
            for step in steps {
                steps_json.push(serialize_fused_step(*step)?);
            }
            obj.insert("steps".to_string(), Value::Array(steps_json));
            obj.insert(
                "inputs".to_string(),
                Value::Array(inputs.iter().map(|&id| Value::from(id as u64)).collect()),
            );
        }
        IrOp::Matmul { a, b } => {
            obj.insert("kind".to_string(), Value::String("Matmul".to_string()));
            obj.insert("a".to_string(), Value::from(*a as u64));
            obj.insert("b".to_string(), Value::from(*b as u64));
        }
        IrOp::MatmulEpilogue {
            lhs,
            rhs,
            bias,
            activation,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("MatmulEpilogue".to_string()),
            );
            obj.insert("lhs".to_string(), Value::from(*lhs as u64));
            obj.insert("rhs".to_string(), Value::from(*rhs as u64));
            obj.insert(
                "bias".to_string(),
                match bias {
                    Some(id) => Value::from(*id as u64),
                    None => Value::Null,
                },
            );
            obj.insert(
                "activation".to_string(),
                match activation {
                    Some(act) => Value::String(unary_op_to_str(*act).to_string()),
                    None => Value::Null,
                },
            );
        }
        IrOp::RmsNorm { x, weight, eps } => {
            obj.insert("kind".to_string(), Value::String("RmsNorm".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("eps".to_string(), f32_to_json(*eps)?);
        }
        IrOp::LayerNorm {
            input,
            weight,
            bias,
            eps,
        } => {
            obj.insert("kind".to_string(), Value::String("LayerNorm".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("bias".to_string(), Value::from(*bias as u64));
            obj.insert("eps".to_string(), f32_to_json(*eps)?);
        }
        IrOp::Softmax { x, dim } => {
            obj.insert("kind".to_string(), Value::String("Softmax".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
            obj.insert("dim".to_string(), Value::from(*dim as i64));
        }
        IrOp::Reshape {
            input,
            target_shape,
        } => {
            obj.insert("kind".to_string(), Value::String("Reshape".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert(
                "target_shape".to_string(),
                Value::Array(
                    target_shape
                        .iter()
                        .map(|&d| Value::from(d as i64))
                        .collect(),
                ),
            );
        }
        IrOp::Transpose { input, dim0, dim1 } => {
            obj.insert("kind".to_string(), Value::String("Transpose".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim0".to_string(), Value::from(*dim0 as i64));
            obj.insert("dim1".to_string(), Value::from(*dim1 as i64));
        }
        IrOp::Reduce {
            op,
            input,
            dims,
            keepdim,
        } => {
            obj.insert("kind".to_string(), Value::String("Reduce".to_string()));
            obj.insert(
                "op".to_string(),
                Value::String(reduce_op_to_str(*op).to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert(
                "dims".to_string(),
                Value::Array(dims.iter().map(|&d| Value::from(d as i64)).collect()),
            );
            obj.insert("keepdim".to_string(), Value::Bool(*keepdim));
        }
        IrOp::Embedding { weight, indices } => {
            obj.insert("kind".to_string(), Value::String("Embedding".to_string()));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("indices".to_string(), Value::from(*indices as u64));
        }
        IrOp::Sdpa {
            q,
            k,
            v,
            is_causal,
            enable_gqa,
        } => {
            obj.insert("kind".to_string(), Value::String("Sdpa".to_string()));
            obj.insert("q".to_string(), Value::from(*q as u64));
            obj.insert("k".to_string(), Value::from(*k as u64));
            obj.insert("v".to_string(), Value::from(*v as u64));
            obj.insert("is_causal".to_string(), Value::Bool(*is_causal));
            obj.insert("enable_gqa".to_string(), Value::Bool(*enable_gqa));
        }
        IrOp::CrossEntropy { logits, targets } => {
            obj.insert(
                "kind".to_string(),
                Value::String("CrossEntropy".to_string()),
            );
            obj.insert("logits".to_string(), Value::from(*logits as u64));
            obj.insert("targets".to_string(), Value::from(*targets as u64));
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
            obj.insert("kind".to_string(), Value::String("Conv1d".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("stride".to_string(), Value::from(*stride as u64));
            obj.insert("padding".to_string(), Value::from(*padding as u64));
            obj.insert("dilation".to_string(), Value::from(*dilation as u64));
            obj.insert("groups".to_string(), Value::from(*groups as u64));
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
            obj.insert("kind".to_string(), Value::String("Conv2d".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("stride".to_string(), usize_pair_to_json(*stride));
            obj.insert("padding".to_string(), usize_pair_to_json(*padding));
            obj.insert("dilation".to_string(), usize_pair_to_json(*dilation));
            obj.insert("groups".to_string(), Value::from(*groups as u64));
        }
        IrOp::MaxPool2d {
            input,
            kernel_size,
            stride,
            padding,
        } => {
            obj.insert("kind".to_string(), Value::String("MaxPool2d".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("kernel_size".to_string(), usize_pair_to_json(*kernel_size));
            obj.insert("stride".to_string(), usize_pair_to_json(*stride));
            obj.insert("padding".to_string(), usize_pair_to_json(*padding));
        }
        IrOp::AvgPool2d {
            input,
            kernel_size,
            stride,
            padding,
        } => {
            obj.insert("kind".to_string(), Value::String("AvgPool2d".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("kernel_size".to_string(), usize_pair_to_json(*kernel_size));
            obj.insert("stride".to_string(), usize_pair_to_json(*stride));
            obj.insert("padding".to_string(), usize_pair_to_json(*padding));
        }
        IrOp::AdaptiveAvgPool2d { input, output_size } => {
            obj.insert(
                "kind".to_string(),
                Value::String("AdaptiveAvgPool2d".to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("output_size".to_string(), usize_pair_to_json(*output_size));
        }
        IrOp::BatchNorm2d {
            input,
            weight,
            bias,
            running_mean,
            running_var,
            training,
            momentum,
            eps,
        } => {
            obj.insert("kind".to_string(), Value::String("BatchNorm2d".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), opt_usize_to_json(*weight));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("running_mean".to_string(), opt_usize_to_json(*running_mean));
            obj.insert("running_var".to_string(), opt_usize_to_json(*running_var));
            obj.insert("training".to_string(), Value::Bool(*training));
            obj.insert("momentum".to_string(), f32_to_json(*momentum)?);
            obj.insert("eps".to_string(), f32_to_json(*eps)?);
        }
        IrOp::GroupNorm {
            input,
            weight,
            bias,
            num_groups,
            eps,
        } => {
            obj.insert("kind".to_string(), Value::String("GroupNorm".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), opt_usize_to_json(*weight));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("num_groups".to_string(), Value::from(*num_groups as u64));
            obj.insert("eps".to_string(), f32_to_json(*eps)?);
        }
        IrOp::Pad {
            input,
            pad,
            mode,
            value,
        } => {
            obj.insert("kind".to_string(), Value::String("Pad".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert(
                "pad".to_string(),
                Value::Array(pad.iter().map(|&p| Value::from(p as i64)).collect()),
            );
            obj.insert(
                "mode".to_string(),
                Value::String(pad_mode_to_str(*mode).to_string()),
            );
            obj.insert("value".to_string(), f64_to_json(*value)?);
        }
        IrOp::Clamp { input, min, max } => {
            obj.insert("kind".to_string(), Value::String("Clamp".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert(
                "min".to_string(),
                match min {
                    Some(v) => f64_to_json(*v)?,
                    None => Value::Null,
                },
            );
            obj.insert(
                "max".to_string(),
                match max {
                    Some(v) => f64_to_json(*v)?,
                    None => Value::Null,
                },
            );
        }
        IrOp::Where { condition, x, y } => {
            obj.insert("kind".to_string(), Value::String("Where".to_string()));
            obj.insert("condition".to_string(), Value::from(*condition as u64));
            obj.insert("x".to_string(), Value::from(*x as u64));
            obj.insert("y".to_string(), Value::from(*y as u64));
        }
        IrOp::Gather { input, dim, index } => {
            obj.insert("kind".to_string(), Value::String("Gather".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as i64));
            obj.insert("index".to_string(), Value::from(*index as u64));
        }
        IrOp::IndexSelect { input, dim, index } => {
            obj.insert("kind".to_string(), Value::String("IndexSelect".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as i64));
            obj.insert("index".to_string(), Value::from(*index as u64));
        }
        IrOp::LeakyRelu { x, negative_slope } => {
            obj.insert("kind".to_string(), Value::String("LeakyRelu".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
            obj.insert("negative_slope".to_string(), f64_to_json(*negative_slope)?);
        }
        IrOp::Elu { x, alpha } => {
            obj.insert("kind".to_string(), Value::String("Elu".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
            obj.insert("alpha".to_string(), f64_to_json(*alpha)?);
        }
        IrOp::Selu { x } => {
            obj.insert("kind".to_string(), Value::String("Selu".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
        }
        IrOp::Mish { x } => {
            obj.insert("kind".to_string(), Value::String("Mish".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
        }
        IrOp::Hardswish { x } => {
            obj.insert("kind".to_string(), Value::String("Hardswish".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
        }
        IrOp::Hardsigmoid { x } => {
            obj.insert("kind".to_string(), Value::String("Hardsigmoid".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
        }
        IrOp::Softplus { x, beta, threshold } => {
            obj.insert("kind".to_string(), Value::String("Softplus".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
            obj.insert("beta".to_string(), f64_to_json(*beta)?);
            obj.insert("threshold".to_string(), f64_to_json(*threshold)?);
        }
        IrOp::MseLoss { input, target } => {
            obj.insert("kind".to_string(), Value::String("MseLoss".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("target".to_string(), Value::from(*target as u64));
        }
        IrOp::BceWithLogitsLoss { input, target } => {
            obj.insert(
                "kind".to_string(),
                Value::String("BceWithLogitsLoss".to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("target".to_string(), Value::from(*target as u64));
        }
        IrOp::KlDivLoss {
            input,
            target,
            batchmean,
            log_target,
        } => {
            obj.insert("kind".to_string(), Value::String("KlDivLoss".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("target".to_string(), Value::from(*target as u64));
            obj.insert("batchmean".to_string(), Value::Bool(*batchmean));
            obj.insert("log_target".to_string(), Value::Bool(*log_target));
        }
        IrOp::Permute { input, dims } => {
            obj.insert("kind".to_string(), Value::String("Permute".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dims".to_string(), usize_vec_to_json(dims));
        }
        IrOp::Slice {
            input,
            dim,
            start,
            end,
            step,
        } => {
            obj.insert("kind".to_string(), Value::String("Slice".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
            obj.insert("start".to_string(), Value::from(*start as u64));
            obj.insert("end".to_string(), Value::from(*end as u64));
            obj.insert("step".to_string(), Value::from(*step as u64));
        }
        IrOp::Select { input, dim, index } => {
            obj.insert("kind".to_string(), Value::String("Select".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
            obj.insert("index".to_string(), Value::from(*index as u64));
        }
        IrOp::Unsqueeze { input, dim } => {
            obj.insert("kind".to_string(), Value::String("Unsqueeze".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
        }
        IrOp::Squeeze { input, dim } => {
            obj.insert("kind".to_string(), Value::String("Squeeze".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), opt_usize_to_json(*dim));
        }
        IrOp::Cat { inputs, dim } => {
            obj.insert("kind".to_string(), Value::String("Cat".to_string()));
            obj.insert("inputs".to_string(), usize_vec_to_json(inputs));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
        }
        IrOp::Stack { inputs, dim } => {
            obj.insert("kind".to_string(), Value::String("Stack".to_string()));
            obj.insert("inputs".to_string(), usize_vec_to_json(inputs));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
        }
        IrOp::LogSoftmax { input, dim } => {
            obj.insert("kind".to_string(), Value::String("LogSoftmax".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
        }
        IrOp::LogSumExp {
            input,
            dims,
            keepdim,
        } => {
            obj.insert("kind".to_string(), Value::String("LogSumExp".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dims".to_string(), usize_vec_to_json(dims));
            obj.insert("keepdim".to_string(), Value::Bool(*keepdim));
        }
        IrOp::Amax {
            input,
            dims,
            keepdim,
        } => {
            obj.insert("kind".to_string(), Value::String("Amax".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dims".to_string(), usize_vec_to_json(dims));
            obj.insert("keepdim".to_string(), Value::Bool(*keepdim));
        }
        IrOp::Amin {
            input,
            dims,
            keepdim,
        } => {
            obj.insert("kind".to_string(), Value::String("Amin".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dims".to_string(), usize_vec_to_json(dims));
            obj.insert("keepdim".to_string(), Value::Bool(*keepdim));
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
            obj.insert("kind".to_string(), Value::String("Conv3d".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("stride".to_string(), usize_triple_to_json(*stride));
            obj.insert("padding".to_string(), usize_triple_to_json(*padding));
            obj.insert("dilation".to_string(), usize_triple_to_json(*dilation));
            obj.insert("groups".to_string(), Value::from(*groups as u64));
        }
        IrOp::Interpolate {
            input,
            out_h,
            out_w,
            mode,
            align_corners,
        } => {
            obj.insert("kind".to_string(), Value::String("Interpolate".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("out_h".to_string(), Value::from(*out_h as u64));
            obj.insert("out_w".to_string(), Value::from(*out_w as u64));
            obj.insert("mode".to_string(), Value::from(u64::from(*mode)));
            obj.insert("align_corners".to_string(), Value::Bool(*align_corners));
        }
        IrOp::GridSample {
            input,
            grid,
            mode,
            padding_mode,
            align_corners,
        } => {
            obj.insert("kind".to_string(), Value::String("GridSample".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("grid".to_string(), Value::from(*grid as u64));
            obj.insert("mode".to_string(), Value::from(u64::from(*mode)));
            obj.insert(
                "padding_mode".to_string(),
                Value::from(u64::from(*padding_mode)),
            );
            obj.insert("align_corners".to_string(), Value::Bool(*align_corners));
        }
        IrOp::Addcmul {
            input,
            tensor1,
            tensor2,
            value,
        } => {
            obj.insert("kind".to_string(), Value::String("Addcmul".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("tensor1".to_string(), Value::from(*tensor1 as u64));
            obj.insert("tensor2".to_string(), Value::from(*tensor2 as u64));
            obj.insert("value".to_string(), f64_to_json(*value)?);
        }
        IrOp::GroupedMm { a, b, offs, bias } => {
            obj.insert("kind".to_string(), Value::String("GroupedMm".to_string()));
            obj.insert("a".to_string(), Value::from(*a as u64));
            obj.insert("b".to_string(), Value::from(*b as u64));
            obj.insert("offs".to_string(), opt_usize_to_json(*offs));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
        }
        IrOp::ScaledGroupedMm {
            a,
            b,
            scale_a,
            scale_b,
            offs,
            bias,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("ScaledGroupedMm".to_string()),
            );
            obj.insert("a".to_string(), Value::from(*a as u64));
            obj.insert("b".to_string(), Value::from(*b as u64));
            obj.insert("scale_a".to_string(), Value::from(*scale_a as u64));
            obj.insert("scale_b".to_string(), Value::from(*scale_b as u64));
            obj.insert("offs".to_string(), opt_usize_to_json(*offs));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
        }
        IrOp::RoPE { x, cos, sin } => {
            obj.insert("kind".to_string(), Value::String("RoPE".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
            obj.insert("cos".to_string(), Value::from(*cos as u64));
            obj.insert("sin".to_string(), Value::from(*sin as u64));
        }
        IrOp::LinearCrossEntropy {
            hidden,
            weight,
            bias,
            targets,
            ignore_index,
            label_smoothing,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("LinearCrossEntropy".to_string()),
            );
            obj.insert("hidden".to_string(), Value::from(*hidden as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("targets".to_string(), Value::from(*targets as u64));
            obj.insert("ignore_index".to_string(), opt_i64_to_json(*ignore_index));
            obj.insert(
                "label_smoothing".to_string(),
                f64_to_json(*label_smoothing)?,
            );
        }
        IrOp::FlexAttention {
            q,
            k,
            v,
            score_mod_code,
            param,
            window,
            enable_gqa,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("FlexAttention".to_string()),
            );
            obj.insert("q".to_string(), Value::from(*q as u64));
            obj.insert("k".to_string(), Value::from(*k as u64));
            obj.insert("v".to_string(), Value::from(*v as u64));
            obj.insert(
                "score_mod_code".to_string(),
                Value::from(u64::from(*score_mod_code)),
            );
            obj.insert("param".to_string(), f64_ext_to_json(*param));
            obj.insert("window".to_string(), Value::from(*window as u64));
            obj.insert("enable_gqa".to_string(), Value::Bool(*enable_gqa));
        }
        IrOp::ConvTranspose1d {
            input,
            weight,
            bias,
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("ConvTranspose1d".to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("stride".to_string(), Value::from(*stride as u64));
            obj.insert("padding".to_string(), Value::from(*padding as u64));
            obj.insert(
                "output_padding".to_string(),
                Value::from(*output_padding as u64),
            );
            obj.insert("dilation".to_string(), Value::from(*dilation as u64));
            obj.insert("groups".to_string(), Value::from(*groups as u64));
        }
        IrOp::ConvTranspose2d {
            input,
            weight,
            bias,
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("ConvTranspose2d".to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("stride".to_string(), usize_pair_to_json(*stride));
            obj.insert("padding".to_string(), usize_pair_to_json(*padding));
            obj.insert(
                "output_padding".to_string(),
                usize_pair_to_json(*output_padding),
            );
            obj.insert("dilation".to_string(), usize_pair_to_json(*dilation));
            obj.insert("groups".to_string(), Value::from(*groups as u64));
        }
        IrOp::ConvTranspose3d {
            input,
            weight,
            bias,
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("ConvTranspose3d".to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("stride".to_string(), usize_triple_to_json(*stride));
            obj.insert("padding".to_string(), usize_triple_to_json(*padding));
            obj.insert(
                "output_padding".to_string(),
                usize_triple_to_json(*output_padding),
            );
            obj.insert("dilation".to_string(), usize_triple_to_json(*dilation));
            obj.insert("groups".to_string(), Value::from(*groups as u64));
        }
        IrOp::InstanceNorm {
            input,
            weight,
            bias,
            eps,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("InstanceNorm".to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), opt_usize_to_json(*weight));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("eps".to_string(), f32_to_json(*eps)?);
        }
        IrOp::AdaptiveMaxPool2d { input, output_size } => {
            obj.insert(
                "kind".to_string(),
                Value::String("AdaptiveMaxPool2d".to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("output_size".to_string(), usize_pair_to_json(*output_size));
        }
        IrOp::AffineGrid {
            theta,
            size,
            align_corners,
        } => {
            obj.insert("kind".to_string(), Value::String("AffineGrid".to_string()));
            obj.insert("theta".to_string(), Value::from(*theta as u64));
            obj.insert("size".to_string(), usize_vec_to_json(size));
            obj.insert("align_corners".to_string(), Value::Bool(*align_corners));
        }
        IrOp::Cdist { x1, x2, p } => {
            obj.insert("kind".to_string(), Value::String("Cdist".to_string()));
            obj.insert("x1".to_string(), Value::from(*x1 as u64));
            obj.insert("x2".to_string(), Value::from(*x2 as u64));
            obj.insert("p".to_string(), f64_ext_to_json(*p));
        }
        IrOp::Kron { a, b } => {
            obj.insert("kind".to_string(), Value::String("Kron".to_string()));
            obj.insert("a".to_string(), Value::from(*a as u64));
            obj.insert("b".to_string(), Value::from(*b as u64));
        }
        IrOp::Unfold {
            input,
            dim,
            size,
            step,
        } => {
            obj.insert("kind".to_string(), Value::String("Unfold".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
            obj.insert("size".to_string(), Value::from(*size as u64));
            obj.insert("step".to_string(), Value::from(*step as u64));
        }
        IrOp::Cumsum { input, dim } => {
            obj.insert("kind".to_string(), Value::String("Cumsum".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
        }
        IrOp::Topk {
            input,
            k,
            dim,
            largest,
        } => {
            obj.insert("kind".to_string(), Value::String("Topk".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("k".to_string(), Value::from(*k as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
            obj.insert("largest".to_string(), Value::Bool(*largest));
        }
        IrOp::ScatterAdd {
            input,
            dim,
            index,
            src,
        } => {
            obj.insert("kind".to_string(), Value::String("ScatterAdd".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
            obj.insert("index".to_string(), Value::from(*index as u64));
            obj.insert("src".to_string(), Value::from(*src as u64));
        }
        IrOp::Triu { input, diagonal } => {
            obj.insert("kind".to_string(), Value::String("Triu".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("diagonal".to_string(), Value::from(*diagonal as i64));
        }
        IrOp::Tril { input, diagonal } => {
            obj.insert("kind".to_string(), Value::String("Tril".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("diagonal".to_string(), Value::from(*diagonal as i64));
        }
        IrOp::MaskedFill { input, mask, value } => {
            obj.insert("kind".to_string(), Value::String("MaskedFill".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("mask".to_string(), Value::from(*mask as u64));
            obj.insert("value".to_string(), f64_ext_to_json(*value));
        }
        IrOp::Roll {
            input,
            shifts,
            dims,
        } => {
            obj.insert("kind".to_string(), Value::String("Roll".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("shifts".to_string(), isize_vec_to_json(shifts));
            obj.insert("dims".to_string(), usize_vec_to_json(dims));
        }
        IrOp::Flip { input, dims } => {
            obj.insert("kind".to_string(), Value::String("Flip".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dims".to_string(), usize_vec_to_json(dims));
        }
        IrOp::RepeatInterleave {
            input,
            repeats,
            dim,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("RepeatInterleave".to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("repeats".to_string(), Value::from(*repeats as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
        }
        IrOp::Addcdiv {
            input,
            tensor1,
            tensor2,
            value,
        } => {
            obj.insert("kind".to_string(), Value::String("Addcdiv".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("tensor1".to_string(), Value::from(*tensor1 as u64));
            obj.insert("tensor2".to_string(), Value::from(*tensor2 as u64));
            obj.insert("value".to_string(), f64_to_json(*value)?);
        }
    }
    Ok(Value::Object(obj))
}

fn serialize_fused_step(step: FusedStep) -> FireResult<Value> {
    let mut obj = Map::new();
    match step {
        FusedStep::LoadInput(idx) => {
            obj.insert("kind".to_string(), Value::String("LoadInput".to_string()));
            obj.insert("index".to_string(), Value::from(idx as u64));
        }
        FusedStep::AddConst(c) => {
            obj.insert("kind".to_string(), Value::String("AddConst".to_string()));
            obj.insert("value".to_string(), f32_to_json(c)?);
        }
        FusedStep::MulConst(c) => {
            obj.insert("kind".to_string(), Value::String("MulConst".to_string()));
            obj.insert("value".to_string(), f32_to_json(c)?);
        }
        FusedStep::Unary(uop) => {
            obj.insert("kind".to_string(), Value::String("Unary".to_string()));
            obj.insert(
                "op".to_string(),
                Value::String(unary_op_to_str(uop).to_string()),
            );
        }
        FusedStep::BinaryWithInput(bop, idx) => {
            obj.insert(
                "kind".to_string(),
                Value::String("BinaryWithInput".to_string()),
            );
            obj.insert(
                "op".to_string(),
                Value::String(binary_op_to_str(bop).to_string()),
            );
            obj.insert("index".to_string(), Value::from(idx as u64));
        }
    }
    Ok(Value::Object(obj))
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

fn deserialize_ir_op(val: &Value) -> FireResult<IrOp> {
    let obj = val
        .as_object()
        .ok_or_else(|| FireError::IoError("IR op must be a JSON object".into()))?;
    let kind = req_str(obj, "kind")?;
    match kind {
        "Input" => Ok(IrOp::Input(req_usize(obj, "slot")?)),
        "Unary" => Ok(IrOp::Unary {
            op: str_to_unary_op(req_str(obj, "op")?)?,
            x: req_usize(obj, "x")?,
        }),
        "Binary" => Ok(IrOp::Binary {
            op: str_to_binary_op(req_str(obj, "op")?)?,
            a: req_usize(obj, "a")?,
            b: req_usize(obj, "b")?,
        }),
        "FusedChain" => {
            let steps = req_array(obj, "steps")?
                .iter()
                .map(deserialize_fused_step)
                .collect::<FireResult<Vec<_>>>()?;
            let inputs = req_array(obj, "inputs")?
                .iter()
                .map(|v| json_to_usize(v, "FusedChain.inputs"))
                .collect::<FireResult<Vec<_>>>()?;
            Ok(IrOp::FusedChain { steps, inputs })
        }
        "Matmul" => Ok(IrOp::Matmul {
            a: req_usize(obj, "a")?,
            b: req_usize(obj, "b")?,
        }),
        "MatmulEpilogue" => {
            let bias = match obj.get("bias") {
                Some(v) if !v.is_null() => Some(json_to_usize(v, "MatmulEpilogue.bias")?),
                _ => None,
            };
            let activation = match obj.get("activation") {
                Some(v) if !v.is_null() => {
                    let s = v.as_str().ok_or_else(|| {
                        FireError::IoError(
                            "MatmulEpilogue.activation must be string or null".into(),
                        )
                    })?;
                    Some(str_to_unary_op(s)?)
                }
                _ => None,
            };
            Ok(IrOp::MatmulEpilogue {
                lhs: req_usize(obj, "lhs")?,
                rhs: req_usize(obj, "rhs")?,
                bias,
                activation,
            })
        }
        "RmsNorm" => Ok(IrOp::RmsNorm {
            x: req_usize(obj, "x")?,
            weight: req_usize(obj, "weight")?,
            eps: req_f32(obj, "eps")?,
        }),
        "LayerNorm" => Ok(IrOp::LayerNorm {
            input: req_usize(obj, "input")?,
            weight: req_usize(obj, "weight")?,
            bias: req_usize(obj, "bias")?,
            eps: req_f32(obj, "eps")?,
        }),
        "Softmax" => Ok(IrOp::Softmax {
            x: req_usize(obj, "x")?,
            dim: req_isize(obj, "dim")?,
        }),
        "Reshape" => {
            let target_shape = req_array(obj, "target_shape")?
                .iter()
                .map(|v| json_to_isize(v, "Reshape.target_shape"))
                .collect::<FireResult<Vec<_>>>()?;
            Ok(IrOp::Reshape {
                input: req_usize(obj, "input")?,
                target_shape,
            })
        }
        "Transpose" => Ok(IrOp::Transpose {
            input: req_usize(obj, "input")?,
            dim0: req_isize(obj, "dim0")?,
            dim1: req_isize(obj, "dim1")?,
        }),
        "Reduce" => {
            let dims = req_array(obj, "dims")?
                .iter()
                .map(|v| json_to_isize(v, "Reduce.dims"))
                .collect::<FireResult<Vec<_>>>()?;
            Ok(IrOp::Reduce {
                op: str_to_reduce_op(req_str(obj, "op")?)?,
                input: req_usize(obj, "input")?,
                dims,
                keepdim: req_bool(obj, "keepdim")?,
            })
        }
        "Embedding" => Ok(IrOp::Embedding {
            weight: req_usize(obj, "weight")?,
            indices: req_usize(obj, "indices")?,
        }),
        "Sdpa" => Ok(IrOp::Sdpa {
            q: req_usize(obj, "q")?,
            k: req_usize(obj, "k")?,
            v: req_usize(obj, "v")?,
            is_causal: req_bool(obj, "is_causal")?,
            enable_gqa: req_bool(obj, "enable_gqa")?,
        }),
        "CrossEntropy" => Ok(IrOp::CrossEntropy {
            logits: req_usize(obj, "logits")?,
            targets: req_usize(obj, "targets")?,
        }),
        "Conv1d" => Ok(IrOp::Conv1d {
            input: req_usize(obj, "input")?,
            weight: req_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            stride: req_usize(obj, "stride")?,
            padding: req_usize(obj, "padding")?,
            dilation: req_usize(obj, "dilation")?,
            groups: req_usize(obj, "groups")?,
        }),
        "Conv2d" => Ok(IrOp::Conv2d {
            input: req_usize(obj, "input")?,
            weight: req_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            stride: req_usize_pair(obj, "stride")?,
            padding: req_usize_pair(obj, "padding")?,
            dilation: req_usize_pair(obj, "dilation")?,
            groups: req_usize(obj, "groups")?,
        }),
        "MaxPool2d" => Ok(IrOp::MaxPool2d {
            input: req_usize(obj, "input")?,
            kernel_size: req_usize_pair(obj, "kernel_size")?,
            stride: req_usize_pair(obj, "stride")?,
            padding: req_usize_pair(obj, "padding")?,
        }),
        "AvgPool2d" => Ok(IrOp::AvgPool2d {
            input: req_usize(obj, "input")?,
            kernel_size: req_usize_pair(obj, "kernel_size")?,
            stride: req_usize_pair(obj, "stride")?,
            padding: req_usize_pair(obj, "padding")?,
        }),
        "AdaptiveAvgPool2d" => Ok(IrOp::AdaptiveAvgPool2d {
            input: req_usize(obj, "input")?,
            output_size: req_usize_pair(obj, "output_size")?,
        }),
        "BatchNorm2d" => Ok(IrOp::BatchNorm2d {
            input: req_usize(obj, "input")?,
            weight: opt_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            running_mean: opt_usize(obj, "running_mean")?,
            running_var: opt_usize(obj, "running_var")?,
            training: req_bool(obj, "training")?,
            momentum: req_f32(obj, "momentum")?,
            eps: req_f32(obj, "eps")?,
        }),
        "GroupNorm" => Ok(IrOp::GroupNorm {
            input: req_usize(obj, "input")?,
            weight: opt_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            num_groups: req_usize(obj, "num_groups")?,
            eps: req_f32(obj, "eps")?,
        }),
        "Pad" => {
            let pad = req_array(obj, "pad")?
                .iter()
                .map(|v| json_to_isize(v, "Pad.pad"))
                .collect::<FireResult<Vec<_>>>()?;
            Ok(IrOp::Pad {
                input: req_usize(obj, "input")?,
                pad,
                mode: str_to_pad_mode(req_str(obj, "mode")?)?,
                value: req_f64(obj, "value")?,
            })
        }
        "Clamp" => Ok(IrOp::Clamp {
            input: req_usize(obj, "input")?,
            min: opt_f64(obj, "min")?,
            max: opt_f64(obj, "max")?,
        }),
        "Where" => Ok(IrOp::Where {
            condition: req_usize(obj, "condition")?,
            x: req_usize(obj, "x")?,
            y: req_usize(obj, "y")?,
        }),
        "Gather" => Ok(IrOp::Gather {
            input: req_usize(obj, "input")?,
            dim: req_isize(obj, "dim")?,
            index: req_usize(obj, "index")?,
        }),
        "IndexSelect" => Ok(IrOp::IndexSelect {
            input: req_usize(obj, "input")?,
            dim: req_isize(obj, "dim")?,
            index: req_usize(obj, "index")?,
        }),
        "LeakyRelu" => Ok(IrOp::LeakyRelu {
            x: req_usize(obj, "x")?,
            negative_slope: req_f64(obj, "negative_slope")?,
        }),
        "Elu" => Ok(IrOp::Elu {
            x: req_usize(obj, "x")?,
            alpha: req_f64(obj, "alpha")?,
        }),
        "Selu" => Ok(IrOp::Selu {
            x: req_usize(obj, "x")?,
        }),
        "Mish" => Ok(IrOp::Mish {
            x: req_usize(obj, "x")?,
        }),
        "Hardswish" => Ok(IrOp::Hardswish {
            x: req_usize(obj, "x")?,
        }),
        "Hardsigmoid" => Ok(IrOp::Hardsigmoid {
            x: req_usize(obj, "x")?,
        }),
        "Softplus" => Ok(IrOp::Softplus {
            x: req_usize(obj, "x")?,
            beta: req_f64(obj, "beta")?,
            threshold: req_f64(obj, "threshold")?,
        }),
        "MseLoss" => Ok(IrOp::MseLoss {
            input: req_usize(obj, "input")?,
            target: req_usize(obj, "target")?,
        }),
        "BceWithLogitsLoss" => Ok(IrOp::BceWithLogitsLoss {
            input: req_usize(obj, "input")?,
            target: req_usize(obj, "target")?,
        }),
        "KlDivLoss" => Ok(IrOp::KlDivLoss {
            input: req_usize(obj, "input")?,
            target: req_usize(obj, "target")?,
            batchmean: req_bool(obj, "batchmean")?,
            log_target: req_bool(obj, "log_target")?,
        }),
        "Permute" => Ok(IrOp::Permute {
            input: req_usize(obj, "input")?,
            dims: req_usize_vec(obj, "dims")?,
        }),
        "Slice" => Ok(IrOp::Slice {
            input: req_usize(obj, "input")?,
            dim: req_usize(obj, "dim")?,
            start: req_usize(obj, "start")?,
            end: req_usize(obj, "end")?,
            step: req_usize(obj, "step")?,
        }),
        "Select" => Ok(IrOp::Select {
            input: req_usize(obj, "input")?,
            dim: req_usize(obj, "dim")?,
            index: req_usize(obj, "index")?,
        }),
        "Unsqueeze" => Ok(IrOp::Unsqueeze {
            input: req_usize(obj, "input")?,
            dim: req_usize(obj, "dim")?,
        }),
        "Squeeze" => Ok(IrOp::Squeeze {
            input: req_usize(obj, "input")?,
            dim: opt_usize(obj, "dim")?,
        }),
        "Cat" => Ok(IrOp::Cat {
            inputs: req_usize_vec(obj, "inputs")?,
            dim: req_usize(obj, "dim")?,
        }),
        "Stack" => Ok(IrOp::Stack {
            inputs: req_usize_vec(obj, "inputs")?,
            dim: req_usize(obj, "dim")?,
        }),
        "LogSoftmax" => Ok(IrOp::LogSoftmax {
            input: req_usize(obj, "input")?,
            dim: req_usize(obj, "dim")?,
        }),
        "LogSumExp" => Ok(IrOp::LogSumExp {
            input: req_usize(obj, "input")?,
            dims: req_usize_vec(obj, "dims")?,
            keepdim: req_bool(obj, "keepdim")?,
        }),
        "Amax" => Ok(IrOp::Amax {
            input: req_usize(obj, "input")?,
            dims: req_usize_vec(obj, "dims")?,
            keepdim: req_bool(obj, "keepdim")?,
        }),
        "Amin" => Ok(IrOp::Amin {
            input: req_usize(obj, "input")?,
            dims: req_usize_vec(obj, "dims")?,
            keepdim: req_bool(obj, "keepdim")?,
        }),
        "Conv3d" => Ok(IrOp::Conv3d {
            input: req_usize(obj, "input")?,
            weight: req_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            stride: req_usize_triple(obj, "stride")?,
            padding: req_usize_triple(obj, "padding")?,
            dilation: req_usize_triple(obj, "dilation")?,
            groups: req_usize(obj, "groups")?,
        }),
        "Interpolate" => Ok(IrOp::Interpolate {
            input: req_usize(obj, "input")?,
            out_h: req_usize(obj, "out_h")?,
            out_w: req_usize(obj, "out_w")?,
            mode: req_u8(obj, "mode")?,
            align_corners: req_bool(obj, "align_corners")?,
        }),
        "GridSample" => Ok(IrOp::GridSample {
            input: req_usize(obj, "input")?,
            grid: req_usize(obj, "grid")?,
            mode: req_u8(obj, "mode")?,
            padding_mode: req_u8(obj, "padding_mode")?,
            align_corners: req_bool(obj, "align_corners")?,
        }),
        "Addcmul" => Ok(IrOp::Addcmul {
            input: req_usize(obj, "input")?,
            tensor1: req_usize(obj, "tensor1")?,
            tensor2: req_usize(obj, "tensor2")?,
            value: req_f64(obj, "value")?,
        }),
        "GroupedMm" => Ok(IrOp::GroupedMm {
            a: req_usize(obj, "a")?,
            b: req_usize(obj, "b")?,
            offs: opt_usize(obj, "offs")?,
            bias: opt_usize(obj, "bias")?,
        }),
        "ScaledGroupedMm" => Ok(IrOp::ScaledGroupedMm {
            a: req_usize(obj, "a")?,
            b: req_usize(obj, "b")?,
            scale_a: req_usize(obj, "scale_a")?,
            scale_b: req_usize(obj, "scale_b")?,
            offs: opt_usize(obj, "offs")?,
            bias: opt_usize(obj, "bias")?,
        }),
        "RoPE" => Ok(IrOp::RoPE {
            x: req_usize(obj, "x")?,
            cos: req_usize(obj, "cos")?,
            sin: req_usize(obj, "sin")?,
        }),
        "LinearCrossEntropy" => Ok(IrOp::LinearCrossEntropy {
            hidden: req_usize(obj, "hidden")?,
            weight: req_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            targets: req_usize(obj, "targets")?,
            ignore_index: opt_i64(obj, "ignore_index")?,
            label_smoothing: req_f64(obj, "label_smoothing")?,
        }),
        "FlexAttention" => Ok(IrOp::FlexAttention {
            q: req_usize(obj, "q")?,
            k: req_usize(obj, "k")?,
            v: req_usize(obj, "v")?,
            score_mod_code: req_u8(obj, "score_mod_code")?,
            param: req_f64_ext(obj, "param")?,
            window: req_usize(obj, "window")?,
            enable_gqa: req_bool(obj, "enable_gqa")?,
        }),
        "ConvTranspose1d" => Ok(IrOp::ConvTranspose1d {
            input: req_usize(obj, "input")?,
            weight: req_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            stride: req_usize(obj, "stride")?,
            padding: req_usize(obj, "padding")?,
            output_padding: req_usize(obj, "output_padding")?,
            dilation: req_usize(obj, "dilation")?,
            groups: req_usize(obj, "groups")?,
        }),
        "ConvTranspose2d" => Ok(IrOp::ConvTranspose2d {
            input: req_usize(obj, "input")?,
            weight: req_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            stride: req_usize_pair(obj, "stride")?,
            padding: req_usize_pair(obj, "padding")?,
            output_padding: req_usize_pair(obj, "output_padding")?,
            dilation: req_usize_pair(obj, "dilation")?,
            groups: req_usize(obj, "groups")?,
        }),
        "ConvTranspose3d" => Ok(IrOp::ConvTranspose3d {
            input: req_usize(obj, "input")?,
            weight: req_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            stride: req_usize_triple(obj, "stride")?,
            padding: req_usize_triple(obj, "padding")?,
            output_padding: req_usize_triple(obj, "output_padding")?,
            dilation: req_usize_triple(obj, "dilation")?,
            groups: req_usize(obj, "groups")?,
        }),
        "InstanceNorm" => Ok(IrOp::InstanceNorm {
            input: req_usize(obj, "input")?,
            weight: opt_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            eps: req_f32(obj, "eps")?,
        }),
        "AdaptiveMaxPool2d" => Ok(IrOp::AdaptiveMaxPool2d {
            input: req_usize(obj, "input")?,
            output_size: req_usize_pair(obj, "output_size")?,
        }),
        "AffineGrid" => Ok(IrOp::AffineGrid {
            theta: req_usize(obj, "theta")?,
            size: req_usize_vec(obj, "size")?,
            align_corners: req_bool(obj, "align_corners")?,
        }),
        "Cdist" => Ok(IrOp::Cdist {
            x1: req_usize(obj, "x1")?,
            x2: req_usize(obj, "x2")?,
            p: req_f64_ext(obj, "p")?,
        }),
        "Kron" => Ok(IrOp::Kron {
            a: req_usize(obj, "a")?,
            b: req_usize(obj, "b")?,
        }),
        "Unfold" => Ok(IrOp::Unfold {
            input: req_usize(obj, "input")?,
            dim: req_usize(obj, "dim")?,
            size: req_usize(obj, "size")?,
            step: req_usize(obj, "step")?,
        }),
        "Cumsum" => Ok(IrOp::Cumsum {
            input: req_usize(obj, "input")?,
            dim: req_usize(obj, "dim")?,
        }),
        "Topk" => Ok(IrOp::Topk {
            input: req_usize(obj, "input")?,
            k: req_usize(obj, "k")?,
            dim: req_usize(obj, "dim")?,
            largest: req_bool(obj, "largest")?,
        }),
        "ScatterAdd" => Ok(IrOp::ScatterAdd {
            input: req_usize(obj, "input")?,
            dim: req_usize(obj, "dim")?,
            index: req_usize(obj, "index")?,
            src: req_usize(obj, "src")?,
        }),
        "Triu" => Ok(IrOp::Triu {
            input: req_usize(obj, "input")?,
            diagonal: req_isize(obj, "diagonal")?,
        }),
        "Tril" => Ok(IrOp::Tril {
            input: req_usize(obj, "input")?,
            diagonal: req_isize(obj, "diagonal")?,
        }),
        "MaskedFill" => Ok(IrOp::MaskedFill {
            input: req_usize(obj, "input")?,
            mask: req_usize(obj, "mask")?,
            value: req_f64_ext(obj, "value")?,
        }),
        "Roll" => Ok(IrOp::Roll {
            input: req_usize(obj, "input")?,
            shifts: req_isize_vec(obj, "shifts")?,
            dims: req_usize_vec(obj, "dims")?,
        }),
        "Flip" => Ok(IrOp::Flip {
            input: req_usize(obj, "input")?,
            dims: req_usize_vec(obj, "dims")?,
        }),
        "RepeatInterleave" => Ok(IrOp::RepeatInterleave {
            input: req_usize(obj, "input")?,
            repeats: req_usize(obj, "repeats")?,
            dim: req_usize(obj, "dim")?,
        }),
        "Addcdiv" => Ok(IrOp::Addcdiv {
            input: req_usize(obj, "input")?,
            tensor1: req_usize(obj, "tensor1")?,
            tensor2: req_usize(obj, "tensor2")?,
            value: req_f64(obj, "value")?,
        }),
        other => Err(FireError::UnknownOp(format!(
            "Unknown IR op kind '{other}' in program.json"
        ))),
    }
}

fn deserialize_fused_step(val: &Value) -> FireResult<FusedStep> {
    let obj = val
        .as_object()
        .ok_or_else(|| FireError::IoError("FusedStep must be a JSON object".into()))?;
    match req_str(obj, "kind")? {
        "LoadInput" => Ok(FusedStep::LoadInput(req_usize(obj, "index")?)),
        "AddConst" => Ok(FusedStep::AddConst(req_f32(obj, "value")?)),
        "MulConst" => Ok(FusedStep::MulConst(req_f32(obj, "value")?)),
        "Unary" => Ok(FusedStep::Unary(str_to_unary_op(req_str(obj, "op")?)?)),
        "BinaryWithInput" => Ok(FusedStep::BinaryWithInput(
            str_to_binary_op(req_str(obj, "op")?)?,
            req_usize(obj, "index")?,
        )),
        other => Err(FireError::UnknownOp(format!(
            "Unknown FusedStep kind '{other}' in program.json"
        ))),
    }
}

fn unary_op_to_str(op: UnaryOp) -> &'static str {
    match op {
        UnaryOp::Neg => "Neg",
        UnaryOp::Abs => "Abs",
        UnaryOp::Exp => "Exp",
        UnaryOp::Log => "Log",
        UnaryOp::Sqrt => "Sqrt",
        UnaryOp::Rsqrt => "Rsqrt",
        UnaryOp::Silu => "Silu",
        UnaryOp::Gelu => "Gelu",
        UnaryOp::Relu => "Relu",
        UnaryOp::Tanh => "Tanh",
        UnaryOp::Sigmoid => "Sigmoid",
        UnaryOp::Sin => "Sin",
        UnaryOp::Cos => "Cos",
        UnaryOp::Square => "Square",
        UnaryOp::Reciprocal => "Reciprocal",
        UnaryOp::Asin => "Asin",
        UnaryOp::Acos => "Acos",
        UnaryOp::Atan => "Atan",
        UnaryOp::Sinh => "Sinh",
        UnaryOp::Cosh => "Cosh",
        UnaryOp::Erf => "Erf",
        UnaryOp::Erfc => "Erfc",
        UnaryOp::Expm1 => "Expm1",
        UnaryOp::Log1p => "Log1p",
        UnaryOp::Floor => "Floor",
        UnaryOp::Ceil => "Ceil",
        UnaryOp::Round => "Round",
        UnaryOp::Trunc => "Trunc",
        UnaryOp::Sign => "Sign",
        UnaryOp::Acosh => "Acosh",
        UnaryOp::Asinh => "Asinh",
        UnaryOp::Atanh => "Atanh",
    }
}

fn str_to_unary_op(s: &str) -> FireResult<UnaryOp> {
    match s {
        "Neg" => Ok(UnaryOp::Neg),
        "Abs" => Ok(UnaryOp::Abs),
        "Exp" => Ok(UnaryOp::Exp),
        "Log" => Ok(UnaryOp::Log),
        "Sqrt" => Ok(UnaryOp::Sqrt),
        "Rsqrt" => Ok(UnaryOp::Rsqrt),
        "Silu" => Ok(UnaryOp::Silu),
        "Gelu" => Ok(UnaryOp::Gelu),
        "Relu" => Ok(UnaryOp::Relu),
        "Tanh" => Ok(UnaryOp::Tanh),
        "Sigmoid" => Ok(UnaryOp::Sigmoid),
        "Sin" => Ok(UnaryOp::Sin),
        "Cos" => Ok(UnaryOp::Cos),
        "Square" => Ok(UnaryOp::Square),
        "Reciprocal" => Ok(UnaryOp::Reciprocal),
        "Asin" => Ok(UnaryOp::Asin),
        "Acos" => Ok(UnaryOp::Acos),
        "Atan" => Ok(UnaryOp::Atan),
        "Sinh" => Ok(UnaryOp::Sinh),
        "Cosh" => Ok(UnaryOp::Cosh),
        "Erf" => Ok(UnaryOp::Erf),
        "Erfc" => Ok(UnaryOp::Erfc),
        "Expm1" => Ok(UnaryOp::Expm1),
        "Log1p" => Ok(UnaryOp::Log1p),
        "Floor" => Ok(UnaryOp::Floor),
        "Ceil" => Ok(UnaryOp::Ceil),
        "Round" => Ok(UnaryOp::Round),
        "Trunc" => Ok(UnaryOp::Trunc),
        "Sign" => Ok(UnaryOp::Sign),
        "Acosh" => Ok(UnaryOp::Acosh),
        "Asinh" => Ok(UnaryOp::Asinh),
        "Atanh" => Ok(UnaryOp::Atanh),
        other => Err(FireError::UnknownOp(format!("Unknown UnaryOp '{other}'"))),
    }
}

fn binary_op_to_str(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "Add",
        BinaryOp::Sub => "Sub",
        BinaryOp::Mul => "Mul",
        BinaryOp::Div => "Div",
        BinaryOp::Maximum => "Maximum",
        BinaryOp::Minimum => "Minimum",
    }
}

fn str_to_binary_op(s: &str) -> FireResult<BinaryOp> {
    match s {
        "Add" => Ok(BinaryOp::Add),
        "Sub" => Ok(BinaryOp::Sub),
        "Mul" => Ok(BinaryOp::Mul),
        "Div" => Ok(BinaryOp::Div),
        "Maximum" => Ok(BinaryOp::Maximum),
        "Minimum" => Ok(BinaryOp::Minimum),
        other => Err(FireError::UnknownOp(format!("Unknown BinaryOp '{other}'"))),
    }
}

fn reduce_op_to_str(op: ReduceOp) -> &'static str {
    match op {
        ReduceOp::Sum => "Sum",
        ReduceOp::Mean => "Mean",
        ReduceOp::Var => "Var",
        ReduceOp::Max => "Max",
    }
}

fn str_to_reduce_op(s: &str) -> FireResult<ReduceOp> {
    match s {
        "Sum" => Ok(ReduceOp::Sum),
        "Mean" => Ok(ReduceOp::Mean),
        "Var" => Ok(ReduceOp::Var),
        "Max" => Ok(ReduceOp::Max),
        other => Err(FireError::UnknownOp(format!("Unknown ReduceOp '{other}'"))),
    }
}

fn req_str<'a>(obj: &'a Map<String, Value>, key: &str) -> FireResult<&'a str> {
    obj.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| FireError::IoError(format!("Missing or non-string field '{key}'")))
}

fn req_array<'a>(obj: &'a Map<String, Value>, key: &str) -> FireResult<&'a Vec<Value>> {
    obj.get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| FireError::IoError(format!("Missing or non-array field '{key}'")))
}

fn req_u64(obj: &Map<String, Value>, key: &str) -> FireResult<u64> {
    obj.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| FireError::IoError(format!("Missing or non-integer field '{key}'")))
}

fn req_usize(obj: &Map<String, Value>, key: &str) -> FireResult<usize> {
    let raw = req_u64(obj, key)?;
    usize::try_from(raw)
        .map_err(|_| FireError::IoError(format!("Field '{key}' value {raw} overflows usize")))
}

fn req_isize(obj: &Map<String, Value>, key: &str) -> FireResult<isize> {
    let raw = obj
        .get(key)
        .and_then(Value::as_i64)
        .ok_or_else(|| FireError::IoError(format!("Missing or non-i64 field '{key}'")))?;
    isize::try_from(raw)
        .map_err(|_| FireError::IoError(format!("Field '{key}' value {raw} overflows isize")))
}

fn req_bool(obj: &Map<String, Value>, key: &str) -> FireResult<bool> {
    obj.get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| FireError::IoError(format!("Missing or non-bool field '{key}'")))
}

fn req_f32(obj: &Map<String, Value>, key: &str) -> FireResult<f32> {
    let raw = obj
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| FireError::IoError(format!("Missing or non-numeric field '{key}'")))?;
    let val = raw as f32;
    if !val.is_finite() {
        return Err(FireError::IoError(format!(
            "Field '{key}' decoded to non-finite f32"
        )));
    }
    Ok(val)
}

fn req_f64(obj: &Map<String, Value>, key: &str) -> FireResult<f64> {
    let val = obj
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| FireError::IoError(format!("Missing or non-numeric field '{key}'")))?;
    if !val.is_finite() {
        return Err(FireError::IoError(format!(
            "Field '{key}' decoded to non-finite f64"
        )));
    }
    Ok(val)
}

fn opt_f64(obj: &Map<String, Value>, key: &str) -> FireResult<Option<f64>> {
    match obj.get(key) {
        Some(v) if !v.is_null() => req_f64(obj, key).map(Some),
        _ => Ok(None),
    }
}

fn opt_usize(obj: &Map<String, Value>, key: &str) -> FireResult<Option<usize>> {
    match obj.get(key) {
        Some(v) if !v.is_null() => json_to_usize(v, key).map(Some),
        _ => Ok(None),
    }
}

fn opt_i64(obj: &Map<String, Value>, key: &str) -> FireResult<Option<i64>> {
    match obj.get(key) {
        Some(v) if !v.is_null() => v
            .as_i64()
            .ok_or_else(|| FireError::IoError(format!("Expected integer or null for '{key}'")))
            .map(Some),
        _ => Ok(None),
    }
}

fn req_f64_ext(obj: &Map<String, Value>, key: &str) -> FireResult<f64> {
    let val = obj
        .get(key)
        .ok_or_else(|| FireError::IoError(format!("Missing field '{key}'")))?;
    if let Some(num) = val.as_f64() {
        return Ok(num);
    }
    if let Some(s) = val.as_str() {
        return match s {
            "inf" | "+inf" | "Infinity" => Ok(f64::INFINITY),
            "-inf" | "-Infinity" => Ok(f64::NEG_INFINITY),
            "nan" | "NaN" => Ok(f64::NAN),
            other => Err(FireError::IoError(format!(
                "Invalid non-finite float string '{other}' for '{key}'"
            ))),
        };
    }
    Err(FireError::IoError(format!(
        "Field '{key}' must be numeric or 'inf'/'-inf'/'nan'"
    )))
}

fn req_isize_vec(obj: &Map<String, Value>, key: &str) -> FireResult<Vec<isize>> {
    req_array(obj, key)?
        .iter()
        .map(|v| json_to_isize(v, key))
        .collect()
}

fn req_usize_pair(obj: &Map<String, Value>, key: &str) -> FireResult<[usize; 2]> {
    let arr = req_array(obj, key)?;
    if arr.len() != 2 {
        return Err(FireError::IoError(format!(
            "Field '{key}' expected 2-element array, got {}",
            arr.len()
        )));
    }
    Ok([json_to_usize(&arr[0], key)?, json_to_usize(&arr[1], key)?])
}

fn req_usize_triple(obj: &Map<String, Value>, key: &str) -> FireResult<[usize; 3]> {
    let arr = req_array(obj, key)?;
    if arr.len() != 3 {
        return Err(FireError::IoError(format!(
            "Field '{key}' expected 3-element array, got {}",
            arr.len()
        )));
    }
    Ok([
        json_to_usize(&arr[0], key)?,
        json_to_usize(&arr[1], key)?,
        json_to_usize(&arr[2], key)?,
    ])
}

fn req_usize_vec(obj: &Map<String, Value>, key: &str) -> FireResult<Vec<usize>> {
    req_array(obj, key)?
        .iter()
        .map(|v| json_to_usize(v, key))
        .collect()
}

fn req_u8(obj: &Map<String, Value>, key: &str) -> FireResult<u8> {
    let raw = req_u64(obj, key)?;
    u8::try_from(raw)
        .map_err(|_| FireError::IoError(format!("Field '{key}' value {raw} overflows u8")))
}

fn json_to_usize(val: &Value, ctx: &str) -> FireResult<usize> {
    let raw = val
        .as_u64()
        .ok_or_else(|| FireError::IoError(format!("Expected non-negative integer for {ctx}")))?;
    usize::try_from(raw)
        .map_err(|_| FireError::IoError(format!("Value {raw} for {ctx} overflows usize")))
}

fn json_to_isize(val: &Value, ctx: &str) -> FireResult<isize> {
    let raw = val
        .as_i64()
        .ok_or_else(|| FireError::IoError(format!("Expected signed integer for {ctx}")))?;
    isize::try_from(raw)
        .map_err(|_| FireError::IoError(format!("Value {raw} for {ctx} overflows isize")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fire_compile::GraphBuilder;

    fn build_linear_relu_program() -> ExportedProgram {
        let mut gb = GraphBuilder::new();
        let x = gb.input(Shape::new(&[2, 4]), DType::F32);
        let w = gb.input(Shape::new(&[4, 3]), DType::F32);
        let b = gb.input(Shape::new(&[3]), DType::F32);
        let mm = gb.matmul(x, w).expect("matmul");
        let add = gb.binary(BinaryOp::Add, mm, b).expect("add");
        let act = gb.unary(UnaryOp::Relu, add);
        let graph = gb.finish(act).expect("finish");

        // Weight [4, 3] and bias [3]
        let w_data: Vec<f32> = (0..12).map(|i| (i as f32) * 0.25 - 1.0).collect();
        let b_data = vec![0.5f32, -0.25, 1.0];
        let weight = Tensor::from_f32(&w_data, &[4, 3], Device::Cpu).expect("weight");
        let bias = Tensor::from_f32(&b_data, &[3], Device::Cpu).expect("bias");

        let specs = vec![TensorSpec {
            name: "x".to_string(),
            shape: vec![SymDim::Symbolic("B".to_string()), SymDim::Static(4)],
            dtype: DType::F32,
        }];
        let constraints = vec![DimConstraint {
            input_index: 0,
            dim: 0,
            name: "B".to_string(),
            min: 1,
            max: 8,
        }];

        ExportedProgram::export_program(
            graph,
            vec![("weight".to_string(), weight), ("bias".to_string(), bias)],
            specs,
            constraints,
        )
        .expect("export linear relu")
    }

    #[test]
    fn dynamic_batch_execution_and_constraint_validation() {
        let prog = build_linear_relu_program();
        assert_eq!(
            prog.output_specs()[0].shape,
            vec![SymDim::Symbolic("B".to_string()), SymDim::Static(3)]
        );

        // Execute with dynamic batch B=3 (exported from example B=2).
        let x_data: Vec<f32> = (0..12).map(|i| (i as f32) * 0.5 - 2.0).collect();
        let x = Tensor::from_f32(&x_data, &[3, 4], Device::Cpu).expect("x [3,4]");
        let bindings = prog
            .validate_inputs(std::slice::from_ref(&x))
            .expect("valid [3,4]");
        assert_eq!(bindings.get("B"), Some(&3));

        let outs = prog.run(std::slice::from_ref(&x)).expect("run [3,4]");
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].dims(), &[3, 3]);

        // Verify numerical exactness against eager Fire Tensor execution.
        let eager = x
            .matmul(&prog.params[0])
            .expect("eager mm")
            .add(&prog.params[1])
            .expect("eager add")
            .relu()
            .expect("eager relu");
        let got = outs[0].to_f32_vec().expect("got");
        let expected = eager.to_f32_vec().expect("expected");
        assert_eq!(got.len(), expected.len());
        for (a, b) in got.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-5, "mismatch: {a} vs {b}");
        }

        // Reject batch B=9 outside constraint [1..=8] with InvalidArgument.
        let x_too_big = Tensor::zeros(&[9, 4], DType::F32, Device::Cpu).expect("x [9,4]");
        let err = prog
            .validate_inputs(&[x_too_big])
            .expect_err("B=9 must fail constraint");
        assert!(matches!(err, FireError::InvalidArgument(_)));

        // Reject static dim mismatch [3, 5] with ShapeMismatch.
        let x_bad_feat = Tensor::zeros(&[3, 5], DType::F32, Device::Cpu).expect("x [3,5]");
        let err = prog
            .validate_inputs(&[x_bad_feat])
            .expect_err("feat=5 must fail static dim");
        assert!(matches!(err, FireError::ShapeMismatch(_)));

        // Reject wrong rank [3, 4, 1] with ShapeMismatch.
        let x_bad_rank = Tensor::zeros(&[3, 4, 1], DType::F32, Device::Cpu).expect("x [3,4,1]");
        let err = prog
            .validate_inputs(&[x_bad_rank])
            .expect_err("rank=3 must fail");
        assert!(matches!(err, FireError::ShapeMismatch(_)));

        // Reject wrong dtype with DTypeMismatch.
        let x_bad_dtype = Tensor::zeros(&[3, 4], DType::I32, Device::Cpu).expect("x i32");
        let err = prog
            .validate_inputs(&[x_bad_dtype])
            .expect_err("i32 must fail");
        assert!(matches!(err, FireError::DTypeMismatch(_)));
    }

    #[test]
    fn bundle_save_and_load_roundtrip_preserves_dynamic_execution() {
        let prog = build_linear_relu_program();
        let bundle_dir =
            std::env::temp_dir().join(format!("fire_export_bundle_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&bundle_dir);

        prog.save_bundle(&bundle_dir).expect("save bundle");
        assert!(bundle_dir.join("program.json").is_file());
        assert!(bundle_dir.join("weights.safetensors").is_file());

        let reloaded = ExportedProgram::load_bundle(&bundle_dir).expect("load bundle");
        assert_eq!(reloaded.param_names, prog.param_names);
        assert_eq!(reloaded.user_input_specs, prog.user_input_specs);
        assert_eq!(reloaded.output_specs, prog.output_specs);
        assert_eq!(reloaded.constraints, prog.constraints);

        let x_data: Vec<f32> = (0..20).map(|i| (i as f32) * 0.1 - 0.5).collect();
        let x = Tensor::from_f32(&x_data, &[5, 4], Device::Cpu).expect("x [5,4]");

        let orig_out = prog.run(std::slice::from_ref(&x)).expect("orig run")[0]
            .to_f32_vec()
            .expect("orig vec");
        let reload_out = reloaded.run(&[x]).expect("reloaded run")[0]
            .to_f32_vec()
            .expect("reload vec");
        assert_eq!(orig_out.len(), reload_out.len());
        for (a, b) in orig_out.iter().zip(&reload_out) {
            assert!((a - b).abs() < 1e-6);
        }

        // Constraint enforcement persists after reload.
        let too_big = Tensor::zeros(&[9, 4], DType::F32, Device::Cpu).expect("too big");
        assert!(matches!(
            reloaded.run(&[too_big]),
            Err(FireError::InvalidArgument(_))
        ));

        let _ = fs::remove_dir_all(&bundle_dir);
    }

    #[test]
    fn rejects_invalid_constraint_ranges_and_cross_input_symbol_mismatch() {
        let mut gb = GraphBuilder::new();
        let a = gb.input(Shape::new(&[2, 4]), DType::F32);
        let b = gb.input(Shape::new(&[2, 4]), DType::F32);
        let sum = gb.binary(BinaryOp::Add, a, b).expect("add");
        let graph = gb.finish(sum).expect("finish");

        let specs = vec![
            TensorSpec {
                name: "a".to_string(),
                shape: vec![SymDim::Symbolic("B".to_string()), SymDim::Static(4)],
                dtype: DType::F32,
            },
            TensorSpec {
                name: "b".to_string(),
                shape: vec![SymDim::Symbolic("B".to_string()), SymDim::Static(4)],
                dtype: DType::F32,
            },
        ];

        // min > max must fail at export time.
        let bad_range = vec![DimConstraint {
            input_index: 0,
            dim: 0,
            name: "B".to_string(),
            min: 8,
            max: 2,
        }];
        assert!(matches!(
            export_program(graph.clone(), Vec::new(), specs.clone(), bad_range),
            Err(FireError::InvalidArgument(_))
        ));

        // dim >= rank must fail at export time.
        let bad_dim = vec![DimConstraint {
            input_index: 0,
            dim: 2,
            name: "B".to_string(),
            min: 1,
            max: 8,
        }];
        assert!(matches!(
            export_program(graph.clone(), Vec::new(), specs.clone(), bad_dim),
            Err(FireError::InvalidArgument(_))
        ));

        // Valid export rejects mismatched runtime B across inputs a and b.
        let prog = export_program(graph, Vec::new(), specs, Vec::new()).expect("valid export");
        let ta = Tensor::zeros(&[3, 4], DType::F32, Device::Cpu).expect("ta");
        let tb = Tensor::zeros(&[5, 4], DType::F32, Device::Cpu).expect("tb");
        assert!(matches!(
            prog.validate_inputs(&[ta, tb]),
            Err(FireError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn slice_squeeze_and_cat_preserve_symbolic_specs_and_clamping() {
        // 1. Clamped & empty Slice on static dim.
        let mut gb = GraphBuilder::new();
        let x = gb.input(Shape::new(&[2, 6]), DType::F32);
        let sl_clamped = gb.slice(x, 1, 2, 100, 2).expect("clamped slice");
        let sl_empty = gb.slice(x, 1, 5, 2, 1).expect("empty slice");
        let graph = gb.finish_multi(vec![sl_clamped, sl_empty]).expect("finish");
        let prog = export_program(
            graph,
            Vec::new(),
            vec![TensorSpec {
                name: "x".into(),
                shape: vec![SymDim::Symbolic("B".into()), SymDim::Static(6)],
                dtype: DType::F32,
            }],
            Vec::new(),
        )
        .expect("export slice");
        assert_eq!(
            prog.output_specs()[0].shape,
            vec![SymDim::Symbolic("B".into()), SymDim::Static(2)]
        );
        assert_eq!(
            prog.output_specs()[1].shape,
            vec![SymDim::Symbolic("B".into()), SymDim::Static(0)]
        );

        // 2. Squeeze keeps SymDim::Symbolic("B") even when trace example has B = 1,
        //    and only drops SymDim::Static(1).
        let mut gb_sq = GraphBuilder::new();
        let xs = gb_sq.input(Shape::new(&[1, 1, 4]), DType::F32);
        let sq_all = gb_sq.squeeze(xs, None).expect("squeeze all");
        let sq_sym = gb_sq.squeeze(xs, Some(0)).expect("squeeze sym");
        let sq_stat = gb_sq.squeeze(xs, Some(1)).expect("squeeze static 1");
        let g_sq = gb_sq
            .finish_multi(vec![sq_all, sq_sym, sq_stat])
            .expect("finish sq");
        let prog_sq = export_program(
            g_sq,
            Vec::new(),
            vec![TensorSpec {
                name: "xs".into(),
                shape: vec![
                    SymDim::Symbolic("B".into()),
                    SymDim::Static(1),
                    SymDim::Static(4),
                ],
                dtype: DType::F32,
            }],
            Vec::new(),
        )
        .expect("export squeeze");
        assert_eq!(
            prog_sq.output_specs()[0].shape,
            vec![SymDim::Symbolic("B".into()), SymDim::Static(4)]
        );
        assert_eq!(
            prog_sq.output_specs()[1].shape,
            vec![
                SymDim::Symbolic("B".into()),
                SymDim::Static(1),
                SymDim::Static(4),
            ]
        );
        assert_eq!(
            prog_sq.output_specs()[2].shape,
            vec![SymDim::Symbolic("B".into()), SymDim::Static(4)]
        );

        // 3. Cat merges non-cat dims across ALL inputs, preferring Symbolic over Static.
        let mut gb_cat = GraphBuilder::new();
        let a = gb_cat.input(Shape::new(&[2, 3]), DType::F32);
        let b = gb_cat.input(Shape::new(&[2, 4]), DType::F32);
        let c = gb_cat.cat(vec![a, b], 1).expect("cat");
        let g_cat = gb_cat.finish(c).expect("finish cat");
        let prog_cat = export_program(
            g_cat,
            Vec::new(),
            vec![
                TensorSpec {
                    name: "a".into(),
                    shape: vec![SymDim::Static(2), SymDim::Static(3)],
                    dtype: DType::F32,
                },
                TensorSpec {
                    name: "b".into(),
                    shape: vec![SymDim::Symbolic("B".into()), SymDim::Static(4)],
                    dtype: DType::F32,
                },
            ],
            Vec::new(),
        )
        .expect("export cat");
        assert_eq!(
            prog_cat.output_specs()[0].shape,
            vec![SymDim::Symbolic("B".into()), SymDim::Static(7)]
        );
    }
}
