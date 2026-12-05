//! Core [`Module`] trait, module hook registry (`ModuleHooks`, `RemovableHandle`,
//! `call_with_hooks`), and state-dict lifecycle utilities for `fire-nn`.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex, Weak};

use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::{is_grad_enabled, no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

/// Forward pre-hook callback invoked before `Module::forward(x)`.
///
/// Returning `Ok(None)` leaves the input unchanged; returning `Ok(Some(new_x))` replaces the
/// tensor passed to subsequent pre-hooks and to `Module::forward`.
pub type ForwardPreHook = Arc<dyn Fn(&Tensor) -> FireResult<Option<Tensor>> + Send + Sync>;

/// Forward post-hook callback invoked after `Module::forward(x)` with `(input, output)`.
///
/// Returning `Ok(None)` leaves the output unchanged; returning `Ok(Some(new_out))` replaces
/// the module output.
pub type ForwardHook = Arc<dyn Fn(&Tensor, &Tensor) -> FireResult<Option<Tensor>> + Send + Sync>;

/// Full backward hook callback invoked during `backward()` on the module's `grad_input`.
///
/// Returning `Ok(None)` leaves `grad_input` unchanged; returning `Ok(Some(new_grad))` replaces
/// the gradient flowing out of the module to its upstream input while leaving gradients on the
/// module's own parameters (`weight`, `bias`) untouched (matching PyTorch
/// `nn.Module.register_full_backward_hook`).
pub type FullBackwardHook = Arc<dyn Fn(&Tensor) -> FireResult<Option<Tensor>> + Send + Sync>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HookKind {
    ForwardPre,
    Forward,
    FullBackward,
}

struct ModuleHooksInner {
    next_id: u64,
    forward_pre_hooks: Vec<(u64, ForwardPreHook)>,
    forward_hooks: Vec<(u64, ForwardHook)>,
    full_backward_hooks: Vec<(u64, FullBackwardHook)>,
}

impl ModuleHooksInner {
    fn new() -> Self {
        Self {
            next_id: 1,
            forward_pre_hooks: Vec::new(),
            forward_hooks: Vec::new(),
            full_backward_hooks: Vec::new(),
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }
}

/// Handle returned by [`ModuleHooks`] registration methods for removing a registered hook.
///
/// Dropping a `RemovableHandle` leaves the hook registered (matching PyTorch
/// `torch.utils.hooks.RemovableHandle`); call [`Self::remove`] to unregister it.
#[derive(Clone)]
pub struct RemovableHandle {
    id: u64,
    kind: HookKind,
    registry: Weak<Mutex<ModuleHooksInner>>,
}

impl RemovableHandle {
    /// Returns the unique hook registration identifier.
    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Unregisters the associated hook from its [`ModuleHooks`] registry.
    ///
    /// Safe and idempotent to call multiple times or from inside a running hook.
    pub fn remove(&self) {
        if let Some(lock) = self.registry.upgrade() {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            match self.kind {
                HookKind::ForwardPre => guard.forward_pre_hooks.retain(|(id, _)| *id != self.id),
                HookKind::Forward => guard.forward_hooks.retain(|(id, _)| *id != self.id),
                HookKind::FullBackward => {
                    guard.full_backward_hooks.retain(|(id, _)| *id != self.id)
                }
            }
        }
    }
}

impl fmt::Debug for RemovableHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RemovableHandle")
            .field("id", &self.id)
            .field("kind", &self.kind)
            .finish()
    }
}

/// Thread-safe per-module hook container supporting forward pre-hooks, forward post-hooks,
/// and full backward hooks matching PyTorch `torch.nn.Module`.
#[derive(Clone)]
pub struct ModuleHooks {
    inner: Arc<Mutex<ModuleHooksInner>>,
}

impl ModuleHooks {
    /// Creates an empty [`ModuleHooks`] registry.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(ModuleHooksInner::new())),
        }
    }

    /// Returns `true` if no forward pre-hooks, forward hooks, or backward hooks are registered.
    pub fn is_empty(&self) -> bool {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.forward_pre_hooks.is_empty()
            && guard.forward_hooks.is_empty()
            && guard.full_backward_hooks.is_empty()
    }

    /// Registers a forward pre-hook executed before `Module::forward(x)`.
    pub fn register_forward_pre_hook<F>(&self, hook: F) -> RemovableHandle
    where
        F: Fn(&Tensor) -> FireResult<Option<Tensor>> + Send + Sync + 'static,
    {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let id = guard.alloc_id();
        guard.forward_pre_hooks.push((id, Arc::new(hook)));
        RemovableHandle {
            id,
            kind: HookKind::ForwardPre,
            registry: Arc::downgrade(&self.inner),
        }
    }

    /// Registers a forward hook executed after `Module::forward(x)` with `(input, output)`.
    pub fn register_forward_hook<F>(&self, hook: F) -> RemovableHandle
    where
        F: Fn(&Tensor, &Tensor) -> FireResult<Option<Tensor>> + Send + Sync + 'static,
    {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let id = guard.alloc_id();
        guard.forward_hooks.push((id, Arc::new(hook)));
        RemovableHandle {
            id,
            kind: HookKind::Forward,
            registry: Arc::downgrade(&self.inner),
        }
    }

    /// Registers a full backward hook transforming the gradient flowing out to the module input
    /// (`grad_input`) while preserving unscaled parameter gradients inside the module.
    pub fn register_full_backward_hook<F>(&self, hook: F) -> RemovableHandle
    where
        F: Fn(&Tensor) -> FireResult<Option<Tensor>> + Send + Sync + 'static,
    {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let id = guard.alloc_id();
        guard.full_backward_hooks.push((id, Arc::new(hook)));
        RemovableHandle {
            id,
            kind: HookKind::FullBackward,
            registry: Arc::downgrade(&self.inner),
        }
    }

    #[allow(clippy::type_complexity)]
    fn snapshot(
        &self,
    ) -> (
        Vec<(u64, ForwardPreHook)>,
        Vec<(u64, ForwardHook)>,
        Vec<FullBackwardHook>,
    ) {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let pre = guard.forward_pre_hooks.clone();
        let fwd = guard.forward_hooks.clone();
        let bwd = guard
            .full_backward_hooks
            .iter()
            .map(|(_, h)| Arc::clone(h))
            .collect();
        (pre, fwd, bwd)
    }

    fn is_active(&self, kind: HookKind, hook_id: u64) -> bool {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match kind {
            HookKind::ForwardPre => guard.forward_pre_hooks.iter().any(|(id, _)| *id == hook_id),
            HookKind::Forward => guard.forward_hooks.iter().any(|(id, _)| *id == hook_id),
            HookKind::FullBackward => guard
                .full_backward_hooks
                .iter()
                .any(|(id, _)| *id == hook_id),
        }
    }
}

impl Default for ModuleHooks {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for ModuleHooks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        f.debug_struct("ModuleHooks")
            .field("forward_pre_hooks", &guard.forward_pre_hooks.len())
            .field("forward_hooks", &guard.forward_hooks.len())
            .field("full_backward_hooks", &guard.full_backward_hooks.len())
            .finish()
    }
}

fn run_full_backward_hooks(
    bwd_hooks: &[FullBackwardHook],
    grad: &Tensor,
) -> FireResult<Vec<Option<Tensor>>> {
    let mut g = grad.clone();
    for hook in bwd_hooks {
        if let Some(new_g) = hook(&g)? {
            if new_g.shape() != g.shape() {
                return Err(FireError::ShapeMismatch(format!(
                    "full_backward_hook returned grad with shape {}, expected {}",
                    new_g.shape(),
                    g.shape()
                )));
            }
            if new_g.dtype() != g.dtype() {
                return Err(FireError::DTypeMismatch(format!(
                    "full_backward_hook returned grad with dtype {}, expected {}",
                    new_g.dtype(),
                    g.dtype()
                )));
            }
            if new_g.device() != g.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "full_backward_hook returned grad on device {}, expected {}",
                    new_g.device(),
                    g.device()
                )));
            }
            g = new_g;
        }
    }
    Ok(vec![Some(g)])
}

/// Executes `forward_fn` wrapped with `hooks` following PyTorch `Module._call_impl` ordering:
/// `forward_pre_hooks` -> input backward hook wrapper -> `forward_fn` -> `forward_hooks` ->
/// output backward hook fallback (when input does not require grad but output does).
pub(crate) fn run_with_hooks<F>(
    hooks: &ModuleHooks,
    x: &Tensor,
    forward_fn: F,
) -> FireResult<Tensor>
where
    F: FnOnce(&Tensor) -> FireResult<Tensor>,
{
    let (pre_hooks, fwd_hooks, bwd_hooks) = hooks.snapshot();
    if pre_hooks.is_empty() && fwd_hooks.is_empty() && bwd_hooks.is_empty() {
        return forward_fn(x);
    }

    let mut cur_x = x.clone();
    for (idx, (hook_id, hook)) in pre_hooks.iter().enumerate() {
        if idx > 0 && !hooks.is_active(HookKind::ForwardPre, *hook_id) {
            continue;
        }
        if let Some(new_x) = hook(&cur_x)? {
            cur_x = new_x;
        }
    }

    let mut pending_bwd_hooks = if bwd_hooks.is_empty() {
        None
    } else {
        Some(bwd_hooks)
    };

    let module_in = if is_grad_enabled()
        && cur_x.requires_grad()
        && cur_x.dtype().is_floating_point()
        && pending_bwd_hooks.is_some()
    {
        let hooks_for_in = pending_bwd_hooks.take().unwrap_or_default();
        let raw_in = cur_x.detach();
        apply_custom_function(
            std::slice::from_ref(&cur_x),
            raw_in,
            &[],
            move |_saved, grad_input| run_full_backward_hooks(&hooks_for_in, grad_input),
        )?
    } else {
        cur_x
    };

    let mut out = forward_fn(&module_in)?;

    for (hook_id, hook) in &fwd_hooks {
        if !hooks.is_active(HookKind::Forward, *hook_id) {
            continue;
        }
        if let Some(new_out) = hook(&module_in, &out)? {
            out = new_out;
        }
    }

    // Even when `x.requires_grad() == false` (e.g., first layer with frozen input and trainable
    // parameters), attach the backward hook node to `out` when `out.requires_grad() == true` so
    // registered `full_backward_hooks` still fire during `backward()`.
    if is_grad_enabled() && out.requires_grad() && out.dtype().is_floating_point() {
        if let Some(hooks_for_out) = pending_bwd_hooks.take() {
            let raw_out = out.detach();
            out = apply_custom_function(
                std::slice::from_ref(&out),
                raw_out,
                &[],
                move |_saved, grad_output| run_full_backward_hooks(&hooks_for_out, grad_output),
            )?;
        }
    }

    Ok(out)
}

/// Invokes `module.forward(x)` with `hooks` applied in exact PyTorch `Module._call_impl` order:
///
/// 1. `forward_pre_hooks` transform `x` before entering the module.
/// 2. If `full_backward_hooks` are active and `x` requires gradients, a zero-copy identity
///    custom autograd node wraps the pre-hooked input so `full_backward_hooks` transform
///    `grad_input` as gradients exit the module toward `x` while internal parameter gradients
///    (`grad_w`, `grad_b`) see the unscaled output gradient.
/// 3. `module.forward` runs on the (wrapped) pre-hooked input.
/// 4. `forward_hooks` inspect/transform `(input, output)`.
/// 5. If `full_backward_hooks` are active and `x` did not require gradients (e.g., frozen first
///    layer input with trainable weights) while `out` requires gradients, a zero-copy identity
///    custom autograd node wraps `out` so `full_backward_hooks` fire on `grad_output` during
///    `backward()`.
pub fn call_with_hooks<M: Module + ?Sized>(
    module: &M,
    hooks: &ModuleHooks,
    x: &Tensor,
) -> FireResult<Tensor> {
    run_with_hooks(hooks, x, |inp| module.forward(inp))
}

/// Summary of missing and unexpected keys returned by [`Module::load_state_dict`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadStateDictReport {
    pub missing_keys: Vec<String>,
    pub unexpected_keys: Vec<String>,
}

/// Common interface for differentiable neural network modules.
pub trait Module {
    /// Runs the layer forward pass on input tensor `x`.
    fn forward(&self, x: &Tensor) -> FireResult<Tensor>;

    /// Returns all trainable parameter tensors owned by this module.
    fn parameters(&self) -> Vec<Tensor>;

    /// Returns `(parameter_name, tensor)` pairs suitable for checkpoints and state dicts.
    fn named_parameters(&self) -> Vec<(String, Tensor)>;

    /// Returns `(buffer_name, tensor)` pairs for persistent non-parameter state (e.g. running stats).
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    /// Returns all persistent non-parameter buffer tensors owned by this module.
    fn buffers(&self) -> Vec<Tensor> {
        self.named_buffers().into_iter().map(|(_, t)| t).collect()
    }

    /// Returns a dictionary mapping parameter and buffer names to their backing tensors.
    fn state_dict(&self) -> BTreeMap<String, Tensor> {
        let mut state = BTreeMap::new();
        for (name, tensor) in self.named_parameters() {
            state.insert(name, tensor);
        }
        for (name, tensor) in self.named_buffers() {
            state.insert(name, tensor);
        }
        state
    }

    /// Copies parameters and buffers from `state` into this module in place under `no_grad`.
    ///
    /// When `strict` is `true`, any missing or unexpected keys return `FireError::InvalidArgument`.
    /// Shape mismatches (`FireError::ShapeMismatch`) and Meta-to-materialized device mismatches
    /// (`FireError::InvalidArgument`) are pre-validated across all keys without mutating any tensor.
    fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        let current = self.state_dict();
        load_state_dict_into(&current, state, strict)
    }

    /// Sets this module (and any child submodules) to training (`true`) or evaluation (`false`) mode.
    fn train(&mut self, _mode: bool) {}

    /// Sets this module (and any child submodules) to evaluation mode (`self.train(false)`).
    fn eval(&mut self) {
        self.train(false);
    }

    /// Returns `true` if this module is currently in training mode.
    fn is_training(&self) -> bool {
        true
    }

    /// Clears accumulated gradients on all parameters of this module.
    fn zero_grad(&self) {
        for p in self.parameters() {
            p.zero_grad();
        }
    }

    /// Moves and/or casts all parameters and buffers owned by this module to `device` and `dtype`.
    fn to_device_dtype(
        &mut self,
        _device: Option<Device>,
        _dtype: Option<DType>,
    ) -> FireResult<()> {
        Ok(())
    }
}

impl<M: Module + ?Sized> Module for Box<M> {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        (**self).forward(x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        (**self).parameters()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        (**self).named_parameters()
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        (**self).named_buffers()
    }

    fn buffers(&self) -> Vec<Tensor> {
        (**self).buffers()
    }

    fn state_dict(&self) -> BTreeMap<String, Tensor> {
        (**self).state_dict()
    }

    fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        (**self).load_state_dict(state, strict)
    }

    fn train(&mut self, mode: bool) {
        (**self).train(mode);
    }

    fn eval(&mut self) {
        (**self).eval();
    }

    fn is_training(&self) -> bool {
        (**self).is_training()
    }

    fn zero_grad(&self) {
        (**self).zero_grad();
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        (**self).to_device_dtype(device, dtype)
    }
}

/// Validates and copies matching entries from `state` into `current` in place under `no_grad`.
pub(crate) fn load_state_dict_into(
    current: &BTreeMap<String, Tensor>,
    state: &BTreeMap<String, Tensor>,
    strict: bool,
) -> FireResult<LoadStateDictReport> {
    let mut missing_keys = Vec::new();
    for key in current.keys() {
        if !state.contains_key(key) {
            missing_keys.push(key.clone());
        }
    }

    let mut unexpected_keys = Vec::new();
    for key in state.keys() {
        if !current.contains_key(key) {
            unexpected_keys.push(key.clone());
        }
    }

    if strict && (!missing_keys.is_empty() || !unexpected_keys.is_empty()) {
        return Err(FireError::InvalidArgument(format!(
            "load_state_dict(strict=true) failed: missing_keys={missing_keys:?}, unexpected_keys={unexpected_keys:?}"
        )));
    }

    for (key, dst) in current {
        if let Some(src) = state.get(key) {
            if dst.shape() != src.shape() {
                return Err(FireError::ShapeMismatch(format!(
                    "load_state_dict: shape mismatch for key '{key}': expected {}, got {}",
                    dst.shape(),
                    src.shape()
                )));
            }
            if src.device() == Device::Meta && dst.device() != Device::Meta {
                return Err(FireError::InvalidArgument(format!(
                    "load_state_dict: cannot copy Meta tensor for key '{key}' into materialized {} tensor",
                    dst.device()
                )));
            }
        }
    }

    no_grad(|| -> FireResult<()> {
        for (key, dst) in current {
            if let Some(src) = state.get(key) {
                dst.copy_(src)?;
            }
        }
        Ok(())
    })?;

    Ok(LoadStateDictReport {
        missing_keys,
        unexpected_keys,
    })
}

/// Moves and/or casts a parameter or buffer tensor inside `no_grad`, preserving `requires_grad`
/// when `preserve_grad` is `true` and the destination dtype is floating-point.
pub(crate) fn convert_tensor(
    t: &Tensor,
    device: Option<Device>,
    dtype: Option<DType>,
    preserve_grad: bool,
) -> FireResult<Tensor> {
    let need_dev = device.is_some_and(|d| d != t.device());
    let need_dt = dtype.is_some_and(|dt| dt != t.dtype());
    if !need_dev && !need_dt {
        return Ok(t.clone());
    }
    let req = preserve_grad && t.requires_grad();
    no_grad(|| {
        let mut out = t.detach();
        if matches!(device, Some(Device::Meta | Device::Cpu)) {
            if let Some(dev) = device {
                out = out.to_device(dev)?;
            }
            if let Some(dt) = dtype {
                out = out.to_dtype(dt)?;
            }
        } else {
            if let Some(dt) = dtype {
                out = out.to_dtype(dt)?;
            }
            if let Some(dev) = device {
                out = out.to_device(dev)?;
            }
        }
        if req && out.dtype().is_floating_point() {
            out.with_requires_grad_checked(true)
        } else {
            Ok(out)
        }
    })
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use fire_tensor::Tensor;
    use fire_types::{DType, Device, FireError, FireResult};

    use super::{call_with_hooks, ModuleHooks};
    use crate::linear::Linear;

    fn deterministic_weight(shape: &[usize], device: Device) -> FireResult<Tensor> {
        let numel: usize = shape.iter().product();
        let vals: Vec<f32> = (0..numel)
            .map(|i| (((i + 1) as f64) * 0.37 + 77.0 * 1.13).sin() as f32)
            .collect();
        Tensor::from_f32(&vals, shape, device)
    }

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "idx {i}: actual {a} != expected {e} (tol {tol})"
            );
        }
    }

    #[test]
    fn module_hooks_match_pytorch_linear_forward_and_backward() -> FireResult<()> {
        // Exact setup of `hp_nn_module_hooks` in synthetic-cases.jsonl:
        // x [2, 3] seed=456 scale=0.8, w [4, 3] seed=457 scale=0.5, b [4] seed=458 scale=0.2
        // pre_scale=0.5, post_add=0.25, bwd_scale=2.0
        let x =
            Tensor::deterministic_sin(&[2, 3], 456.0, 0.8, Device::Cpu)?.with_requires_grad(true);
        let w =
            Tensor::deterministic_sin(&[4, 3], 457.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let b = Tensor::deterministic_sin(&[4], 458.0, 0.2, Device::Cpu)?.with_requires_grad(true);
        let lin = Linear::from_tensors(w.clone(), Some(b.clone()))?;

        let hooks = ModuleHooks::new();
        let _h_pre = hooks.register_forward_pre_hook(|inp| {
            let s = Tensor::full(&[1], 0.5, inp.device())?;
            Ok(Some(inp.mul(&s)?))
        });
        let _h_fwd = hooks.register_forward_hook(|_inp, out| {
            let add = Tensor::full(&[1], 0.25, out.device())?;
            Ok(Some(out.add(&add)?))
        });
        let _h_bwd = hooks.register_full_backward_hook(|grad_in| {
            let s = Tensor::full(&[1], 2.0, grad_in.device())?;
            Ok(Some(grad_in.mul(&s)?))
        });

        let out = call_with_hooks(&lin, &hooks, &x)?;
        let loss_w = deterministic_weight(out.dims(), Device::Cpu)?;
        out.mul(&loss_w)?.sum_dims(&[], false)?.backward()?;

        // Reference math without hooks:
        // out = (x * 0.5) @ w^T + b + 0.25
        // grad_b = sum(loss_w, dim=0)  (unscaled by bwd_scale!)
        // grad_w = loss_w^T @ (x * 0.5)  (unscaled by bwd_scale!)
        // grad_x = (loss_w @ w) * bwd_scale(2.0) * pre_scale(0.5) = loss_w @ w
        let x_ref = x.detach().with_requires_grad(true);
        let w_ref = w.detach().with_requires_grad(true);
        let b_ref = b.detach().with_requires_grad(true);
        let half = Tensor::full(&[1], 0.5, Device::Cpu)?;
        let quarter = Tensor::full(&[1], 0.25, Device::Cpu)?;
        let ref_out = x_ref
            .mul(&half)?
            .matmul(&w_ref.t()?)?
            .add(&b_ref)?
            .add(&quarter)?;
        ref_out.mul(&loss_w)?.sum_dims(&[], false)?.backward()?;

        assert_close(&out.to_f32_vec()?, &ref_out.to_f32_vec()?, 1e-5);
        assert_close(
            &w.grad().expect("grad_w").to_f32_vec()?,
            &w_ref.grad().expect("ref grad_w").to_f32_vec()?,
            1e-5,
        );
        assert_close(
            &b.grad().expect("grad_b").to_f32_vec()?,
            &b_ref.grad().expect("ref grad_b").to_f32_vec()?,
            1e-5,
        );
        // grad_x in hooked case is 2.0 * ref_grad_x because bwd_scale = 2.0.
        let expected_gx: Vec<f32> = x_ref
            .grad()
            .expect("ref grad_x")
            .to_f32_vec()?
            .into_iter()
            .map(|v| v * 2.0)
            .collect();
        assert_close(&x.grad().expect("grad_x").to_f32_vec()?, &expected_gx, 1e-5);

        // Also assert exact PyTorch 2.14.1 golden baseline values (`hp_nn_module_hooks`).
        assert_close(
            &out.to_f32_vec()?,
            &[0.692, 0.271, -0.158, -0.189, 0.828, 0.337, -0.234, -0.323],
            2e-3,
        );
        assert_close(
            &x.grad().expect("grad_x").to_f32_vec()?,
            &[-0.617, -0.549, -0.406, -0.136, -0.395, -0.6],
            2e-3,
        );
        assert_close(
            &w.grad().expect("grad_w").to_f32_vec()?,
            &[
                0.22, 0.136, 0.034, 0.346, 0.299, 0.211, 0.425, 0.421, 0.36, 0.446, 0.486, 0.46,
            ],
            2e-3,
        );
        assert_close(
            &b.grad().expect("grad_b").to_f32_vec()?,
            &[0.229, 0.741, 1.153, 1.409],
            2e-3,
        );
        Ok(())
    }

    #[test]
    fn module_hooks_removal_ordering_and_validation() -> FireResult<()> {
        let w =
            Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let lin = Linear::from_tensors(w, None)?;
        let hooks = ModuleHooks::new();

        let trace = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let t1 = Arc::clone(&trace);
        let h1 = hooks.register_forward_pre_hook(move |inp| {
            t1.lock().unwrap().push("pre1");
            let two = Tensor::full(&[1], 2.0, inp.device())?;
            Ok(Some(inp.mul(&two)?))
        });
        let h2 = hooks.register_forward_pre_hook(|inp| {
            let ten = Tensor::full(&[1], 10.0, inp.device())?;
            Ok(Some(inp.add(&ten)?))
        });
        h2.remove();
        h2.remove(); // idempotent

        let t3 = Arc::clone(&trace);
        let _h3 = hooks.register_forward_hook(move |_inp, _out| {
            t3.lock().unwrap().push("fwd_inspect");
            Ok(None)
        });

        let x = Tensor::from_f32(&[3.0, -4.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);
        let y = call_with_hooks(&lin, &hooks, &x)?;
        assert_close(&y.to_f32_vec()?, &[6.0, -8.0], 1e-6);
        assert_eq!(*trace.lock().unwrap(), vec!["pre1", "fwd_inspect"]);

        h1.remove();
        assert!(!hooks.is_empty());

        // Invalid backward hook shape returns ShapeMismatch during backward.
        let bad_hooks = ModuleHooks::new();
        let _hb = bad_hooks
            .register_full_backward_hook(|_| Tensor::ones(&[3], DType::F32, Device::Cpu).map(Some));
        let x2 = Tensor::from_f32(&[1.0, 2.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);
        let y2 = call_with_hooks(&lin, &bad_hooks, &x2)?;
        assert!(matches!(
            y2.sum_dims(&[], false)?.backward(),
            Err(FireError::ShapeMismatch(_))
        ));
        Ok(())
    }

    #[test]
    fn forward_pre_hook_removing_first_forward_hook_and_frozen_input_backward_hook(
    ) -> FireResult<()> {
        // Part 1 ([M10]): A forward_pre_hook removing the FIRST registered forward_hook (idx == 0)
        // must prevent that forward_hook from executing.
        let w =
            Tensor::from_f32(&[2.0, 0.0, 0.0, 3.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let b = Tensor::from_f32(&[0.5, -0.5], &[2], Device::Cpu)?.with_requires_grad(true);
        let lin = Linear::from_tensors(w.clone(), Some(b.clone()))?;

        let hooks = ModuleHooks::new();
        let fwd0_ran = Arc::new(Mutex::new(false));
        let fwd0_ran_clone = Arc::clone(&fwd0_ran);
        let h_fwd0 = hooks.register_forward_hook(move |_inp, out| {
            *fwd0_ran_clone.lock().unwrap() = true;
            let hundred = Tensor::full(&[1], 100.0, out.device())?;
            Ok(Some(out.add(&hundred)?))
        });
        let h_fwd0_to_remove = h_fwd0.clone();
        let _h_pre = hooks.register_forward_pre_hook(move |_inp| {
            h_fwd0_to_remove.remove();
            Ok(None)
        });
        let _h_fwd1 = hooks.register_forward_hook(|_inp, out| {
            let one = Tensor::full(&[1], 1.0, out.device())?;
            Ok(Some(out.add(&one)?))
        });

        // Part 2 ([M4]): Frozen input (x.requires_grad() == false) with trainable weights
        // (out.requires_grad() == true) must still fire full_backward_hook during backward().
        let bwd_seen = Arc::new(Mutex::new(Vec::<f32>::new()));
        let bwd_seen_clone = Arc::clone(&bwd_seen);
        let _h_bwd = hooks.register_full_backward_hook(move |grad_out| {
            *bwd_seen_clone.lock().unwrap() = grad_out.to_f32_vec()?;
            let three = Tensor::full(&[1], 3.0, grad_out.device())?;
            Ok(Some(grad_out.mul(&three)?))
        });

        let x = Tensor::from_f32(&[1.0, 2.0], &[1, 2], Device::Cpu)?;
        assert!(!x.requires_grad());

        let out = call_with_hooks(&lin, &hooks, &x)?;
        assert!(
            !*fwd0_ran.lock().unwrap(),
            "first forward_hook removed by forward_pre_hook must not run"
        );
        // lin([1, 2]) = [2.5, 5.5]; h_fwd1 adds +1.0 -> [3.5, 6.5] (NOT +100.0).
        assert_close(&out.to_f32_vec()?, &[3.5, 6.5], 1e-5);
        assert!(out.requires_grad());

        out.sum_dims(&[], false)?.backward()?;
        assert_close(&bwd_seen.lock().unwrap(), &[1.0, 1.0], 1e-5);
        assert!(x.grad().is_none());
        // grad_out scaled by 3.0 -> grad_b = [3.0, 3.0], grad_w = [[3.0, 6.0], [3.0, 6.0]].
        assert_close(&b.grad().expect("grad_b").to_f32_vec()?, &[3.0, 3.0], 1e-5);
        assert_close(
            &w.grad().expect("grad_w").to_f32_vec()?,
            &[3.0, 6.0, 3.0, 6.0],
            1e-5,
        );
        Ok(())
    }
}
