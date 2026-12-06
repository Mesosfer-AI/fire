//! Stateless module evaluation (`functional_call`, `FunctionalModule`) and ensemble parameter
//! stacking (`stack_module_state`, `vmap_functional_call`) matching `torch.func`.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};

use fire_nn::conv_norm::{batch_norm2d_fn, group_norm_fn};
use fire_nn::{
    BatchNorm2d, Conv1d, Conv2d, Dropout, Embedding, GroupNorm, LayerNorm, Linear, Module, RMSNorm,
    MLP,
};
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

/// Ordered map of named parameter or buffer tensors (matching PyTorch `state_dict` / `ParamMap`).
pub type ParamMap = BTreeMap<String, Tensor>;

fn stack_named_entries(all_maps: &[Vec<(String, Tensor)>], kind: &str) -> FireResult<ParamMap> {
    let first = &all_maps[0];
    let mut grouped: BTreeMap<String, Vec<Tensor>> = BTreeMap::new();
    let mut first_seen: BTreeSet<&str> = BTreeSet::new();
    for (name, t) in first {
        if !first_seen.insert(name.as_str()) {
            return Err(FireError::InvalidArgument(format!(
                "stack_module_state: model[0] has duplicate {kind} key '{name}'"
            )));
        }
        grouped.insert(name.clone(), vec![t.clone()]);
    }

    for (model_idx, entries) in all_maps.iter().enumerate().skip(1) {
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for (name, t) in entries {
            if !seen.insert(name.as_str()) {
                return Err(FireError::InvalidArgument(format!(
                    "stack_module_state: model[{model_idx}] has duplicate {kind} key '{name}'"
                )));
            }
            let Some(vec_t) = grouped.get_mut(name) else {
                return Err(FireError::InvalidArgument(format!(
                    "stack_module_state: model[{model_idx}] has unexpected {kind} key '{name}'"
                )));
            };
            let ref_t = &vec_t[0];
            if t.shape() != ref_t.shape() {
                return Err(FireError::ShapeMismatch(format!(
                    "stack_module_state: {kind} '{name}' shape mismatch on model[{model_idx}] (expected {}, got {})",
                    ref_t.shape(),
                    t.shape()
                )));
            }
            if t.dtype() != ref_t.dtype() {
                return Err(FireError::DTypeMismatch(format!(
                    "stack_module_state: {kind} '{name}' dtype mismatch on model[{model_idx}] (expected {}, got {})",
                    ref_t.dtype(),
                    t.dtype()
                )));
            }
            if t.device() != ref_t.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "stack_module_state: {kind} '{name}' device mismatch on model[{model_idx}] (expected {}, got {})",
                    ref_t.device(),
                    t.device()
                )));
            }
            vec_t.push(t.clone());
        }
        if seen.len() != grouped.len() {
            return Err(FireError::InvalidArgument(format!(
                "stack_module_state: model[{model_idx}] has {} {kind}s, expected {}",
                seen.len(),
                grouped.len()
            )));
        }
    }

    let mut stacked = ParamMap::new();
    for (name, tensors) in grouped {
        let refs: Vec<&Tensor> = tensors.iter().collect();
        stacked.insert(name, Tensor::stack(&refs, 0)?);
    }
    Ok(stacked)
}

/// Stacks parameters and buffers from a homogeneous slice of `K` models along dim `0` into
/// `[K, ...]` tensors, returning `(stacked_params, stacked_buffers)` matching
/// `torch.func.stack_module_state`.
pub fn stack_module_state<M: Module + ?Sized>(models: &[&M]) -> FireResult<(ParamMap, ParamMap)> {
    if models.is_empty() {
        return Err(FireError::InvalidArgument(
            "stack_module_state requires at least one model".into(),
        ));
    }
    let all_params: Vec<Vec<(String, Tensor)>> =
        models.iter().map(|m| m.named_parameters()).collect();
    let all_buffers: Vec<Vec<(String, Tensor)>> =
        models.iter().map(|m| m.named_buffers()).collect();

    let stacked_params = stack_named_entries(&all_params, "parameter")?;
    let stacked_buffers = stack_named_entries(&all_buffers, "buffer")?;
    Ok((stacked_params, stacked_buffers))
}

/// Trait for modules that support 100% stateless functional evaluation with full reverse-mode
/// autograd wrt the supplied `params`, `buffers`, and `input` without touching `self`'s storage.
pub trait FunctionalModule: Module {
    /// Evaluates this module using overridden tensors in `params` and `buffers` (falling back to
    /// `self`'s tensors for any omitted key), leaving `self` completely untouched.
    fn forward_functional(
        &self,
        params: &ParamMap,
        buffers: &ParamMap,
        input: &Tensor,
    ) -> FireResult<Tensor>;
}

fn resolve_param(
    params: &ParamMap,
    key: &str,
    default: &Tensor,
    layer: &str,
) -> FireResult<Tensor> {
    if let Some(t) = params.get(key) {
        if t.shape() != default.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "{layer} functional_call: parameter '{key}' expected shape {}, got {}",
                default.shape(),
                t.shape()
            )));
        }
        Ok(t.clone())
    } else {
        Ok(default.clone())
    }
}

fn resolve_opt_param(
    params: &ParamMap,
    key: &str,
    default: Option<&Tensor>,
    layer: &str,
) -> FireResult<Option<Tensor>> {
    match default {
        Some(orig) => Ok(Some(resolve_param(params, key, orig, layer)?)),
        None => Ok(params.get(key).cloned()),
    }
}

fn resolve_buffer(
    buffers: &ParamMap,
    params: &ParamMap,
    key: &str,
    default: &Tensor,
    layer: &str,
) -> FireResult<Tensor> {
    let src = buffers
        .get(key)
        .or_else(|| params.get(key))
        .unwrap_or(default);
    if src.shape() != default.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "{layer} functional_call: buffer '{key}' expected shape {}, got {}",
            default.shape(),
            src.shape()
        )));
    }
    Ok(src.clone())
}

fn strip_prefix(map: &ParamMap, prefix: &str) -> ParamMap {
    let mut sub = ParamMap::new();
    for (k, v) in map {
        if let Some(rest) = k.strip_prefix(prefix) {
            sub.insert(rest.to_string(), v.clone());
        }
    }
    sub
}

fn merge_maps(params: &ParamMap, buffers: &ParamMap) -> ParamMap {
    let mut merged = buffers.clone();
    for (k, v) in params {
        merged.insert(k.clone(), v.clone());
    }
    merged
}

impl FunctionalModule for Linear {
    fn forward_functional(
        &self,
        params: &ParamMap,
        _buffers: &ParamMap,
        input: &Tensor,
    ) -> FireResult<Tensor> {
        let weight = resolve_param(params, "weight", self.weight(), "Linear")?;
        let bias = resolve_opt_param(params, "bias", self.bias(), "Linear")?;
        Linear::from_tensors(weight, bias)?.forward(input)
    }
}

impl FunctionalModule for MLP {
    fn forward_functional(
        &self,
        params: &ParamMap,
        _buffers: &ParamMap,
        input: &Tensor,
    ) -> FireResult<Tensor> {
        let build_linear = |lin: &Linear, prefix: &str| -> FireResult<Linear> {
            let sub = strip_prefix(params, prefix);
            let w = resolve_param(&sub, "weight", lin.weight(), "MLP")?;
            let b = resolve_opt_param(&sub, "bias", lin.bias(), "MLP")?;
            Linear::from_tensors(w, b)
        };
        let gate = match self.gate_proj() {
            Some(g) => Some(build_linear(g, "gate_proj.")?),
            None => None,
        };
        let up = build_linear(self.up_proj(), "up_proj.")?;
        let down = build_linear(self.down_proj(), "down_proj.")?;
        MLP::from_parts(gate, up, down, self.activation())?.forward(input)
    }
}

impl FunctionalModule for LayerNorm {
    fn forward_functional(
        &self,
        params: &ParamMap,
        _buffers: &ParamMap,
        input: &Tensor,
    ) -> FireResult<Tensor> {
        let w = resolve_param(params, "weight", self.weight(), "LayerNorm")?;
        let b = resolve_param(params, "bias", self.bias(), "LayerNorm")?;
        LayerNorm::from_tensors(w, b, self.eps())?.forward(input)
    }
}

impl FunctionalModule for RMSNorm {
    fn forward_functional(
        &self,
        params: &ParamMap,
        _buffers: &ParamMap,
        input: &Tensor,
    ) -> FireResult<Tensor> {
        if input.rank() == 0 || input.dims()[input.rank() - 1] != self.dim() {
            return Err(FireError::ShapeMismatch(format!(
                "RMSNorm expected trailing dim {}, got shape {}",
                self.dim(),
                input.shape()
            )));
        }
        let w = resolve_opt_param(params, "weight", self.weight(), "RMSNorm")?;
        input.rms_norm_opt(w.as_ref(), self.eps())
    }
}

impl FunctionalModule for Conv1d {
    fn forward_functional(
        &self,
        params: &ParamMap,
        _buffers: &ParamMap,
        input: &Tensor,
    ) -> FireResult<Tensor> {
        let w = resolve_param(params, "weight", &self.weight, "Conv1d")?;
        let b = resolve_opt_param(params, "bias", self.bias.as_ref(), "Conv1d")?;
        Conv1d::from_weights(w, b, self.stride, self.padding, self.dilation, self.groups)?
            .forward(input)
    }
}

impl FunctionalModule for Conv2d {
    fn forward_functional(
        &self,
        params: &ParamMap,
        _buffers: &ParamMap,
        input: &Tensor,
    ) -> FireResult<Tensor> {
        let w = resolve_param(params, "weight", &self.weight, "Conv2d")?;
        let b = resolve_opt_param(params, "bias", self.bias.as_ref(), "Conv2d")?;
        Conv2d::from_weights(w, b, self.stride, self.padding, self.dilation, self.groups)?
            .forward(input)
    }
}

impl FunctionalModule for BatchNorm2d {
    fn forward_functional(
        &self,
        params: &ParamMap,
        buffers: &ParamMap,
        input: &Tensor,
    ) -> FireResult<Tensor> {
        let w = resolve_param(params, "weight", &self.weight, "BatchNorm2d")?;
        let b = resolve_param(params, "bias", &self.bias, "BatchNorm2d")?;
        let rm_src = resolve_buffer(
            buffers,
            params,
            "running_mean",
            &self.running_mean,
            "BatchNorm2d",
        )?;
        let rv_src = resolve_buffer(
            buffers,
            params,
            "running_var",
            &self.running_var,
            "BatchNorm2d",
        )?;
        // Clone running stats so training-mode updates never mutate `self` or caller maps.
        let (rm, rv) = no_grad(|| -> FireResult<(Tensor, Tensor)> {
            Ok((rm_src.clone_tensor()?, rv_src.clone_tensor()?))
        })?;
        batch_norm2d_fn(
            input,
            &rm,
            &rv,
            Some(&w),
            Some(&b),
            self.is_training(),
            self.momentum,
            self.eps,
        )
    }
}

impl FunctionalModule for GroupNorm {
    fn forward_functional(
        &self,
        params: &ParamMap,
        _buffers: &ParamMap,
        input: &Tensor,
    ) -> FireResult<Tensor> {
        let w = resolve_param(params, "weight", &self.weight, "GroupNorm")?;
        let b = resolve_param(params, "bias", &self.bias, "GroupNorm")?;
        if input.rank() < 2 || input.dims()[1] != self.num_channels {
            return Err(FireError::ShapeMismatch(format!(
                "GroupNorm expected [N, {}, ...], got {}",
                self.num_channels,
                input.shape()
            )));
        }
        group_norm_fn(input, self.num_groups, Some(&w), Some(&b), self.eps)
    }
}

impl FunctionalModule for Embedding {
    fn forward_functional(
        &self,
        params: &ParamMap,
        _buffers: &ParamMap,
        input: &Tensor,
    ) -> FireResult<Tensor> {
        let w = resolve_param(params, "weight", self.weight(), "Embedding")?;
        Embedding::from_weight(w)?.forward_indices(input)
    }
}

impl FunctionalModule for Dropout {
    fn forward_functional(
        &self,
        _params: &ParamMap,
        _buffers: &ParamMap,
        input: &Tensor,
    ) -> FireResult<Tensor> {
        self.forward(input)
    }
}

/// Stateless sequential container whose children implement [`FunctionalModule`], preserving
/// 100% stateless reverse-mode autograd across all `"0.*"`, `"1.*"`, ... layers without any
/// in-place parameter swapping.
pub struct FunctionalSequential {
    modules: Vec<Box<dyn FunctionalModule + Send + Sync>>,
    training: bool,
}

impl FunctionalSequential {
    /// Creates an empty [`FunctionalSequential`] pipeline in training mode.
    pub fn new() -> Self {
        Self {
            modules: Vec::new(),
            training: true,
        }
    }

    /// Appends a concrete [`FunctionalModule`] child layer.
    pub fn push<M: FunctionalModule + Send + Sync + 'static>(&mut self, module: M) {
        self.modules.push(Box::new(module));
    }

    /// Returns the number of child modules.
    #[inline]
    pub fn len(&self) -> usize {
        self.modules.len()
    }

    /// Returns `true` if this container is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }
}

impl Default for FunctionalSequential {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for FunctionalSequential {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let mut cur = x.clone();
        for m in &self.modules {
            cur = m.forward(&cur)?;
        }
        Ok(cur)
    }

    fn parameters(&self) -> Vec<Tensor> {
        let mut out = Vec::new();
        for m in &self.modules {
            out.extend(m.parameters());
        }
        out
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (idx, m) in self.modules.iter().enumerate() {
            for (name, t) in m.named_parameters() {
                out.push((format!("{idx}.{name}"), t));
            }
        }
        out
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (idx, m) in self.modules.iter().enumerate() {
            for (name, t) in m.named_buffers() {
                out.push((format!("{idx}.{name}"), t));
            }
        }
        out
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        for m in &mut self.modules {
            m.train(mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        for m in &mut self.modules {
            m.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

impl FunctionalModule for FunctionalSequential {
    fn forward_functional(
        &self,
        params: &ParamMap,
        buffers: &ParamMap,
        input: &Tensor,
    ) -> FireResult<Tensor> {
        let mut cur = input.clone();
        for (idx, child) in self.modules.iter().enumerate() {
            let prefix = format!("{idx}.");
            let sub_p = strip_prefix(params, &prefix);
            let sub_b = strip_prefix(buffers, &prefix);
            cur = child.forward_functional(&sub_p, &sub_b, &cur)?;
        }
        Ok(cur)
    }
}

/// RAII guard restoring every snapshotted module parameter/buffer and its `.grad()` slot
/// bit-for-bit on drop (including early returns, errors, and panics).
struct StateRestoreGuard {
    entries: Vec<(Tensor, Tensor, Option<Tensor>)>,
}

impl Drop for StateRestoreGuard {
    fn drop(&mut self) {
        let _ = no_grad(|| -> FireResult<()> {
            for (dst, backup, saved_grad) in &self.entries {
                let _ = dst.copy_(backup);
                dst.set_grad(saved_grad.clone());
            }
            Ok(())
        });
    }
}

/// Evaluates any generic [`Module`] with overridden `params_and_buffers` by pre-validating all
/// override shapes/dtypes/devices, temporarily swapping storage under an RAII restore guard, and
/// restoring original parameters, buffers, and `.grad()` bit-for-bit on exit or error.
///
/// For stateless autograd wrt `params_and_buffers` without touching `module` storage, use
/// [`functional_call`] on any built-in layer (`Linear`, `MLP`, `LayerNorm`, `RMSNorm`, `Conv1d`,
/// `Conv2d`, `BatchNorm2d`, `GroupNorm`, `Embedding`, `Dropout`, `FunctionalSequential`) or
/// implement [`FunctionalModule`] and call [`functional_call_stateless`].
pub fn functional_call_module<M: Module + ?Sized>(
    module: &M,
    params_and_buffers: &ParamMap,
    input: &Tensor,
) -> FireResult<Tensor> {
    let current = module.state_dict();
    if current.is_empty() {
        // Parameterless/bufferless module (e.g. activation or Dropout): no swap needed, keep autograd!
        return module.forward(input);
    }

    // Pre-validate every matching override before mutating any tensor.
    for (key, dst) in &current {
        if let Some(src) = params_and_buffers.get(key) {
            if dst.shape() != src.shape() {
                return Err(FireError::ShapeMismatch(format!(
                    "functional_call: shape mismatch for key '{key}': expected {}, got {}",
                    dst.shape(),
                    src.shape()
                )));
            }
            if dst.dtype() != src.dtype() {
                return Err(FireError::DTypeMismatch(format!(
                    "functional_call: dtype mismatch for key '{key}': expected {}, got {}",
                    dst.dtype(),
                    src.dtype()
                )));
            }
            if (src.device() == Device::Meta) != (dst.device() == Device::Meta) {
                return Err(FireError::DeviceMismatch(format!(
                    "functional_call: Meta device mismatch for key '{key}': target is {}, override is {}",
                    dst.device(),
                    src.device()
                )));
            }
        }
    }

    // Snapshot all parameters and buffers (since buffers like BatchNorm running stats may mutate).
    let mut entries = Vec::with_capacity(current.len());
    no_grad(|| -> FireResult<()> {
        for dst in current.values() {
            let backup = dst.clone_tensor()?;
            let saved_grad = dst.grad();
            entries.push((dst.clone(), backup, saved_grad));
        }
        Ok(())
    })?;
    let _restore_guard = StateRestoreGuard { entries };

    no_grad(|| -> FireResult<()> {
        for (key, dst) in &current {
            if let Some(src) = params_and_buffers.get(key) {
                dst.copy_(src)?;
            }
        }
        Ok(())
    })?;

    // Run forward under `no_grad` so restoring `dst` in `StateRestoreGuard::drop` cannot
    // invalidate any `SavedTensor` storage versions if the caller runs backward later.
    no_grad(|| module.forward(input))
}

/// Evaluates any [`FunctionalModule`] 100% statelessly with full reverse-mode autograd wrt
/// `params`, `buffers`, and `input`, never mutating `module`.
pub fn functional_call_stateless<M: FunctionalModule + ?Sized>(
    module: &M,
    params: &ParamMap,
    buffers: &ParamMap,
    input: &Tensor,
) -> FireResult<Tensor> {
    module.forward_functional(params, buffers, input)
}

/// Dispatches `module` to its stateless [`FunctionalModule`] implementation when `M` is a
/// built-in `fire-nn` / `fire-func` layer, or falls back to [`functional_call_module`] with an
/// RAII restore guard for arbitrary custom `Module` implementations.
pub fn functional_call_with_buffers<M: Module + 'static>(
    module: &M,
    params: &ParamMap,
    buffers: &ParamMap,
    input: &Tensor,
) -> FireResult<Tensor> {
    let any_mod: &dyn Any = module;
    if let Some(m) = any_mod.downcast_ref::<Linear>() {
        return m.forward_functional(params, buffers, input);
    }
    if let Some(m) = any_mod.downcast_ref::<MLP>() {
        return m.forward_functional(params, buffers, input);
    }
    if let Some(m) = any_mod.downcast_ref::<LayerNorm>() {
        return m.forward_functional(params, buffers, input);
    }
    if let Some(m) = any_mod.downcast_ref::<RMSNorm>() {
        return m.forward_functional(params, buffers, input);
    }
    if let Some(m) = any_mod.downcast_ref::<Conv1d>() {
        return m.forward_functional(params, buffers, input);
    }
    if let Some(m) = any_mod.downcast_ref::<Conv2d>() {
        return m.forward_functional(params, buffers, input);
    }
    if let Some(m) = any_mod.downcast_ref::<BatchNorm2d>() {
        return m.forward_functional(params, buffers, input);
    }
    if let Some(m) = any_mod.downcast_ref::<GroupNorm>() {
        return m.forward_functional(params, buffers, input);
    }
    if let Some(m) = any_mod.downcast_ref::<Embedding>() {
        return m.forward_functional(params, buffers, input);
    }
    if let Some(m) = any_mod.downcast_ref::<Dropout>() {
        return m.forward_functional(params, buffers, input);
    }
    if let Some(m) = any_mod.downcast_ref::<FunctionalSequential>() {
        return m.forward_functional(params, buffers, input);
    }

    let merged = merge_maps(params, buffers);
    functional_call_module(module, &merged, input)
}

/// Evaluates `module` functionally with overridden `params_and_buffers` without mutating
/// `module`'s original parameters or buffers, matching `torch.func.functional_call`.
///
/// Built-in modules (`Linear`, `MLP`, `LayerNorm`, `RMSNorm`, `Conv1d`, `Conv2d`, `BatchNorm2d`,
/// `GroupNorm`, `Embedding`, `Dropout`, `FunctionalSequential`) execute 100% statelessly with
/// full reverse-mode autograd wrt both `params_and_buffers` and `input`. Arbitrary generic
/// `Module` types (including `fire_nn::Sequential`) use an RAII restore guard so `module` is
/// guaranteed bit-for-bit untouched on return or error.
pub fn functional_call<M: Module + 'static>(
    module: &M,
    params_and_buffers: &ParamMap,
    input: &Tensor,
) -> FireResult<Tensor> {
    functional_call_with_buffers(module, params_and_buffers, params_and_buffers, input)
}

/// Evaluates a `K`-model ensemble via `vmap(functional_call)` over stacked parameter and buffer
/// dictionaries produced by [`stack_module_state`].
///
/// - `input_in_dim = None` broadcasts the same `input` to all `K` ensemble members.
/// - `input_in_dim = Some(d)` slices `input` along dimension `d` (which must have size `K`).
/// - Outputs are stacked along `out_dim` (e.g. `0` -> `[K, ...out_shape]`).
pub fn vmap_functional_call<M: Module + 'static>(
    module: &M,
    stacked_params: &ParamMap,
    stacked_buffers: &ParamMap,
    input: &Tensor,
    input_in_dim: Option<isize>,
    out_dim: isize,
) -> FireResult<Tensor> {
    let mut ensemble_k: Option<usize> = None;

    for (name, t) in stacked_params {
        if t.rank() == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "vmap_functional_call: stacked parameter '{name}' must have rank >= 1, got scalar"
            )));
        }
        let k = t.dims()[0];
        if let Some(prev) = ensemble_k {
            if prev != k {
                return Err(FireError::ShapeMismatch(format!(
                    "vmap_functional_call: parameter '{name}' ensemble size {k} != {prev}"
                )));
            }
        } else {
            ensemble_k = Some(k);
        }
    }

    for (name, t) in stacked_buffers {
        if t.rank() == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "vmap_functional_call: stacked buffer '{name}' must have rank >= 1, got scalar"
            )));
        }
        let k = t.dims()[0];
        if let Some(prev) = ensemble_k {
            if prev != k {
                return Err(FireError::ShapeMismatch(format!(
                    "vmap_functional_call: buffer '{name}' ensemble size {k} != {prev}"
                )));
            }
        } else {
            ensemble_k = Some(k);
        }
    }

    let resolved_in_dim = match input_in_dim {
        Some(d) => {
            let rd = input.shape().resolve_dim(d)?;
            let k = input.dims()[rd];
            if let Some(prev) = ensemble_k {
                if prev != k {
                    return Err(FireError::ShapeMismatch(format!(
                        "vmap_functional_call: input dim {rd} size {k} != ensemble size {prev}"
                    )));
                }
            } else {
                ensemble_k = Some(k);
            }
            Some(rd)
        }
        None => None,
    };

    let Some(k_total) = ensemble_k else {
        return Err(FireError::InvalidArgument(
            "vmap_functional_call requires at least one stacked parameter, buffer, or mapped input"
                .into(),
        ));
    };
    if k_total == 0 {
        return Err(FireError::InvalidArgument(
            "vmap_functional_call: ensemble size must be > 0".into(),
        ));
    }

    let mut param_slices: Vec<(String, Vec<Tensor>)> = Vec::with_capacity(stacked_params.len());
    for (name, t) in stacked_params {
        param_slices.push((name.clone(), t.unbind(0)?));
    }
    let mut buf_slices: Vec<(String, Vec<Tensor>)> = Vec::with_capacity(stacked_buffers.len());
    for (name, t) in stacked_buffers {
        buf_slices.push((name.clone(), t.unbind(0)?));
    }
    let input_slices = match resolved_in_dim {
        Some(rd) => Some(input.unbind(rd as isize)?),
        None => None,
    };

    let mut outputs = Vec::with_capacity(k_total);
    for idx in 0..k_total {
        let mut p_k = ParamMap::new();
        for (name, slices) in &param_slices {
            p_k.insert(name.clone(), slices[idx].clone());
        }
        let mut b_k = ParamMap::new();
        for (name, slices) in &buf_slices {
            b_k.insert(name.clone(), slices[idx].clone());
        }
        let x_k = match &input_slices {
            Some(xs) => &xs[idx],
            None => input,
        };
        outputs.push(functional_call_with_buffers(module, &p_k, &b_k, x_k)?);
    }

    let target = outputs[0].shape().resolve_insertion_dim(out_dim)?;
    let refs: Vec<&Tensor> = outputs.iter().collect();
    Tensor::stack(&refs, target as isize)
}
