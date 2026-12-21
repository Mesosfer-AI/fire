use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use fire_compile::{CompiledGraph, IrGraph, SymDim};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

use super::sym_propagation::derive_output_specs;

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
    pub(super) compiled_cache: Mutex<HashMap<Device, CompiledGraph>>,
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
