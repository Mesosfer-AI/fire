//! Core [`Module`] trait and state-dict lifecycle utilities for `fire-nn`.

use std::collections::BTreeMap;

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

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
