//! Composable module containers (`Sequential`, `ModuleList`, `ModuleDict`).

use std::collections::BTreeMap;
use std::fmt;

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireResult};

use crate::module::{
    load_state_dict_into, run_with_hooks, LoadStateDictReport, Module, ModuleHooks, RemovableHandle,
};

/// Sequential pipeline container forwarding outputs from each child module to the next.
///
/// Child parameters and buffers are keyed as `"0.<name>"`, `"1.<name>"`, etc.
pub struct Sequential {
    modules: Vec<Box<dyn Module + Send + Sync>>,
    training: bool,
    hooks: ModuleHooks,
}

impl Sequential {
    /// Creates an empty `Sequential` container in training mode.
    pub fn new() -> Self {
        Self {
            modules: Vec::new(),
            training: true,
            hooks: ModuleHooks::new(),
        }
    }

    /// Returns a reference to this container's [`ModuleHooks`] registry.
    #[inline]
    pub fn hooks(&self) -> &ModuleHooks {
        &self.hooks
    }

    /// Registers a forward pre-hook executed before `Sequential::forward`.
    pub fn register_forward_pre_hook<F>(&self, hook: F) -> RemovableHandle
    where
        F: Fn(&Tensor) -> FireResult<Option<Tensor>> + Send + Sync + 'static,
    {
        self.hooks.register_forward_pre_hook(hook)
    }

    /// Registers a forward hook executed after `Sequential::forward` with `(input, output)`.
    pub fn register_forward_hook<F>(&self, hook: F) -> RemovableHandle
    where
        F: Fn(&Tensor, &Tensor) -> FireResult<Option<Tensor>> + Send + Sync + 'static,
    {
        self.hooks.register_forward_hook(hook)
    }

    /// Registers a full backward hook transforming `grad_input` exiting this `Sequential`
    /// while leaving parameter gradients inside child modules unscaled.
    pub fn register_full_backward_hook<F>(&self, hook: F) -> RemovableHandle
    where
        F: Fn(&Tensor) -> FireResult<Option<Tensor>> + Send + Sync + 'static,
    {
        self.hooks.register_full_backward_hook(hook)
    }

    /// Appends a concrete module to the end of the pipeline.
    pub fn push<M: Module + Send + Sync + 'static>(&mut self, module: M) {
        self.modules.push(Box::new(module));
    }

    /// Appends a pre-boxed trait-object module to the end of the pipeline.
    pub fn push_boxed(&mut self, module: Box<dyn Module + Send + Sync>) {
        self.modules.push(module);
    }

    /// Returns the number of child modules in this container.
    #[inline]
    pub fn len(&self) -> usize {
        self.modules.len()
    }

    /// Returns `true` if this container holds no modules.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    /// Returns a shared reference to the child module at `index`, if present.
    pub fn get(&self, index: usize) -> Option<&(dyn Module + Send + Sync)> {
        self.modules.get(index).map(|m| m.as_ref())
    }

    /// Returns a mutable reference to the child module at `index`, if present.
    pub fn get_mut(&mut self, index: usize) -> Option<&mut (dyn Module + Send + Sync + 'static)> {
        self.modules.get_mut(index).map(|m| m.as_mut())
    }
}

impl Default for Sequential {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for Sequential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sequential")
            .field("len", &self.modules.len())
            .field("training", &self.training)
            .field("hooks", &self.hooks)
            .finish()
    }
}

impl Module for Sequential {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        run_with_hooks(&self.hooks, x, |inp| {
            let mut cur = inp.clone();
            for m in &self.modules {
                cur = m.forward(&cur)?;
            }
            Ok(cur)
        })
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
            for (name, tensor) in m.named_parameters() {
                out.push((format!("{idx}.{name}"), tensor));
            }
        }
        out
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (idx, m) in self.modules.iter().enumerate() {
            for (name, tensor) in m.named_buffers() {
                out.push((format!("{idx}.{name}"), tensor));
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

/// Ordered list of registered submodules without an implicit `forward` composition.
pub struct ModuleList {
    modules: Vec<Box<dyn Module + Send + Sync>>,
    training: bool,
}

impl ModuleList {
    /// Creates an empty `ModuleList` in training mode.
    pub fn new() -> Self {
        Self {
            modules: Vec::new(),
            training: true,
        }
    }

    /// Appends a concrete module to the list.
    pub fn push<M: Module + Send + Sync + 'static>(&mut self, module: M) {
        self.modules.push(Box::new(module));
    }

    /// Appends a pre-boxed trait-object module to the list.
    pub fn push_boxed(&mut self, module: Box<dyn Module + Send + Sync>) {
        self.modules.push(module);
    }

    /// Returns a shared reference to the module at `index`, if present.
    pub fn get(&self, index: usize) -> Option<&(dyn Module + Send + Sync)> {
        self.modules.get(index).map(|m| m.as_ref())
    }

    /// Returns a mutable reference to the module at `index`, if present.
    pub fn get_mut(&mut self, index: usize) -> Option<&mut (dyn Module + Send + Sync + 'static)> {
        self.modules.get_mut(index).map(|m| m.as_mut())
    }

    /// Returns the number of modules stored in this list.
    #[inline]
    pub fn len(&self) -> usize {
        self.modules.len()
    }

    /// Returns `true` if this list contains no modules.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    /// Iterates over shared references to all child modules in index order.
    pub fn iter(&self) -> impl Iterator<Item = &(dyn Module + Send + Sync)> {
        self.modules.iter().map(|m| m.as_ref())
    }

    /// Iterates over mutable references to all child modules in index order.
    pub fn iter_mut(
        &mut self,
    ) -> impl Iterator<Item = &mut (dyn Module + Send + Sync + 'static)> + '_ {
        self.modules.iter_mut().map(|m| m.as_mut())
    }

    /// Returns all parameter tensors across child modules in index order.
    pub fn parameters(&self) -> Vec<Tensor> {
        let mut out = Vec::new();
        for m in &self.modules {
            out.extend(m.parameters());
        }
        out
    }

    /// Returns `(name, tensor)` parameter pairs prefixed by child index (`"0.<name>"`, ...).
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (idx, m) in self.modules.iter().enumerate() {
            for (name, tensor) in m.named_parameters() {
                out.push((format!("{idx}.{name}"), tensor));
            }
        }
        out
    }

    /// Returns all buffer tensors across child modules in index order.
    pub fn buffers(&self) -> Vec<Tensor> {
        self.named_buffers().into_iter().map(|(_, t)| t).collect()
    }

    /// Returns `(name, tensor)` buffer pairs prefixed by child index (`"0.<name>"`, ...).
    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (idx, m) in self.modules.iter().enumerate() {
            for (name, tensor) in m.named_buffers() {
                out.push((format!("{idx}.{name}"), tensor));
            }
        }
        out
    }

    /// Returns a state dict merging all child parameters and buffers.
    pub fn state_dict(&self) -> BTreeMap<String, Tensor> {
        let mut state = BTreeMap::new();
        for (name, tensor) in self.named_parameters() {
            state.insert(name, tensor);
        }
        for (name, tensor) in self.named_buffers() {
            state.insert(name, tensor);
        }
        state
    }

    /// Loads matching parameters and buffers from `state` in place under `no_grad`.
    pub fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        let current = self.state_dict();
        load_state_dict_into(&current, state, strict)
    }

    /// Propagates training/evaluation mode to all child modules.
    pub fn train(&mut self, mode: bool) {
        self.training = mode;
        for m in &mut self.modules {
            m.train(mode);
        }
    }

    /// Sets this container and all child modules to evaluation mode.
    pub fn eval(&mut self) {
        self.train(false);
    }

    /// Returns `true` if this container is currently in training mode.
    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }

    /// Moves and/or casts all child modules to `device` and `dtype`.
    pub fn to_device_dtype(
        &mut self,
        device: Option<Device>,
        dtype: Option<DType>,
    ) -> FireResult<()> {
        for m in &mut self.modules {
            m.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

impl Default for ModuleList {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for ModuleList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModuleList")
            .field("len", &self.modules.len())
            .field("training", &self.training)
            .finish()
    }
}

/// Insertion-ordered dictionary of named submodules.
pub struct ModuleDict {
    modules: Vec<(String, Box<dyn Module + Send + Sync>)>,
    training: bool,
}

impl ModuleDict {
    /// Creates an empty `ModuleDict` in training mode.
    pub fn new() -> Self {
        Self {
            modules: Vec::new(),
            training: true,
        }
    }

    /// Inserts or replaces a named module while preserving insertion order.
    pub fn insert<M: Module + Send + Sync + 'static>(
        &mut self,
        name: impl Into<String>,
        module: M,
    ) {
        self.insert_boxed(name, Box::new(module));
    }

    /// Inserts or replaces a pre-boxed trait-object module while preserving insertion order.
    pub fn insert_boxed(&mut self, name: impl Into<String>, module: Box<dyn Module + Send + Sync>) {
        let key = name.into();
        if let Some((_, slot)) = self.modules.iter_mut().find(|(k, _)| k == &key) {
            *slot = module;
        } else {
            self.modules.push((key, module));
        }
    }

    /// Returns a shared reference to the module stored under `name`, if present.
    pub fn get(&self, name: &str) -> Option<&(dyn Module + Send + Sync)> {
        self.modules
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, m)| m.as_ref())
    }

    /// Returns a mutable reference to the module stored under `name`, if present.
    pub fn get_mut(&mut self, name: &str) -> Option<&mut (dyn Module + Send + Sync + 'static)> {
        self.modules
            .iter_mut()
            .find(|(k, _)| k == name)
            .map(|(_, m)| m.as_mut())
    }

    /// Returns the number of named modules stored in this dictionary.
    #[inline]
    pub fn len(&self) -> usize {
        self.modules.len()
    }

    /// Returns `true` if this dictionary contains no modules.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    /// Iterates over registered module keys in insertion order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.modules.iter().map(|(k, _)| k.as_str())
    }

    /// Returns all parameter tensors across child modules in insertion order.
    pub fn parameters(&self) -> Vec<Tensor> {
        let mut out = Vec::new();
        for (_, m) in &self.modules {
            out.extend(m.parameters());
        }
        out
    }

    /// Returns `(name, tensor)` parameter pairs prefixed by key (`"<key>.<name>"`).
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (key, m) in &self.modules {
            for (name, tensor) in m.named_parameters() {
                out.push((format!("{key}.{name}"), tensor));
            }
        }
        out
    }

    /// Returns all buffer tensors across child modules in insertion order.
    pub fn buffers(&self) -> Vec<Tensor> {
        self.named_buffers().into_iter().map(|(_, t)| t).collect()
    }

    /// Returns `(name, tensor)` buffer pairs prefixed by key (`"<key>.<name>"`).
    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (key, m) in &self.modules {
            for (name, tensor) in m.named_buffers() {
                out.push((format!("{key}.{name}"), tensor));
            }
        }
        out
    }

    /// Returns a state dict merging all child parameters and buffers.
    pub fn state_dict(&self) -> BTreeMap<String, Tensor> {
        let mut state = BTreeMap::new();
        for (name, tensor) in self.named_parameters() {
            state.insert(name, tensor);
        }
        for (name, tensor) in self.named_buffers() {
            state.insert(name, tensor);
        }
        state
    }

    /// Loads matching parameters and buffers from `state` in place under `no_grad`.
    pub fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        let current = self.state_dict();
        load_state_dict_into(&current, state, strict)
    }

    /// Propagates training/evaluation mode to all child modules.
    pub fn train(&mut self, mode: bool) {
        self.training = mode;
        for (_, m) in &mut self.modules {
            m.train(mode);
        }
    }

    /// Sets this container and all child modules to evaluation mode.
    pub fn eval(&mut self) {
        self.train(false);
    }

    /// Returns `true` if this container is currently in training mode.
    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }

    /// Moves and/or casts all child modules to `device` and `dtype`.
    pub fn to_device_dtype(
        &mut self,
        device: Option<Device>,
        dtype: Option<DType>,
    ) -> FireResult<()> {
        for (_, m) in &mut self.modules {
            m.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

impl Default for ModuleDict {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for ModuleDict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let keys: Vec<&str> = self.keys().collect();
        f.debug_struct("ModuleDict")
            .field("keys", &keys)
            .field("training", &self.training)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use fire_tensor::Tensor;
    use fire_types::{Device, FireResult};

    use super::Sequential;
    use crate::linear::Linear;
    use crate::module::Module;

    #[test]
    fn sequential_hooks_forward_and_full_backward() -> FireResult<()> {
        let w =
            Tensor::from_f32(&[2.0, 0.0, 0.0, 3.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let b = Tensor::from_f32(&[0.5, -0.5], &[2], Device::Cpu)?.with_requires_grad(true);
        let lin = Linear::from_tensors(w.clone(), Some(b.clone()))?;

        let mut seq = Sequential::new();
        seq.push(lin);

        let _h_pre = seq.register_forward_pre_hook(|inp| {
            let s = Tensor::full(&[1], 0.5, inp.device())?;
            Ok(Some(inp.mul(&s)?))
        });
        let _h_fwd = seq.register_forward_hook(|_inp, out| {
            let off = Tensor::full(&[1], 1.0, out.device())?;
            Ok(Some(out.add(&off)?))
        });
        let h_removed = seq.register_forward_hook(|_inp, out| {
            let big = Tensor::full(&[1], 100.0, out.device())?;
            Ok(Some(out.add(&big)?))
        });
        h_removed.remove();
        let _h_bwd = seq.register_full_backward_hook(|grad_in| {
            let s = Tensor::full(&[1], 4.0, grad_in.device())?;
            Ok(Some(grad_in.mul(&s)?))
        });

        let x = Tensor::from_f32(&[2.0, 4.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);
        let out = seq.forward(&x)?;
        // x_pre = [1.0, 2.0] -> lin = [2.5, 5.5] -> post_add(+1.0) = [3.5, 6.5]
        let out_v = out.to_f32_vec()?;
        assert!((out_v[0] - 3.5).abs() < 1e-5);
        assert!((out_v[1] - 6.5).abs() < 1e-5);

        out.sum_dims(&[], false)?.backward()?;
        // grad_b = [1.0, 1.0] (unscaled)
        let gb = b.grad().expect("grad_b").to_f32_vec()?;
        assert!((gb[0] - 1.0).abs() < 1e-5 && (gb[1] - 1.0).abs() < 1e-5);
        // grad_w = [[1.0, 2.0], [1.0, 2.0]] (unscaled)
        let gw = w.grad().expect("grad_w").to_f32_vec()?;
        assert!((gw[0] - 1.0).abs() < 1e-5 && (gw[1] - 2.0).abs() < 1e-5);
        assert!((gw[2] - 1.0).abs() < 1e-5 && (gw[3] - 2.0).abs() < 1e-5);
        // grad_module_in = [2.0, 3.0] -> bwd_hook(*4.0) = [8.0, 12.0] -> pre_hook(*0.5) = [4.0, 6.0]
        let gx = x.grad().expect("grad_x").to_f32_vec()?;
        assert!((gx[0] - 4.0).abs() < 1e-5 && (gx[1] - 6.0).abs() < 1e-5);
        Ok(())
    }
}
