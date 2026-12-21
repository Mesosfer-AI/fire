use std::collections::BTreeMap;

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

use crate::module::{convert_tensor, Module};

/// Ordered container of trainable parameter tensors matching `torch.nn.ParameterList`.
#[derive(Debug, Clone)]
pub struct ParameterList {
    params: Vec<Tensor>,
    training: bool,
}

impl ParameterList {
    /// Creates an empty `ParameterList`.
    pub fn new() -> Self {
        Self {
            params: Vec::new(),
            training: true,
        }
    }

    /// Creates a `ParameterList` initialized from `params`.
    pub fn from_vec(params: Vec<Tensor>) -> Self {
        Self {
            params,
            training: true,
        }
    }

    /// Appends a parameter tensor to the list.
    pub fn push(&mut self, param: Tensor) {
        self.params.push(param);
    }

    /// Extends the list with parameter tensors from an iterator.
    pub fn extend<I: IntoIterator<Item = Tensor>>(&mut self, iter: I) {
        self.params.extend(iter);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.params.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.params.is_empty()
    }

    #[inline]
    pub fn get(&self, index: usize) -> Option<&Tensor> {
        self.params.get(index)
    }

    #[inline]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut Tensor> {
        self.params.get_mut(index)
    }

    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, Tensor> {
        self.params.iter()
    }

    #[inline]
    pub fn as_slice(&self) -> &[Tensor] {
        &self.params
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.params.clone()
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.params
            .iter()
            .enumerate()
            .map(|(i, t)| (i.to_string(), t.clone()))
            .collect()
    }
}

impl Default for ParameterList {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for ParameterList {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "ParameterList does not implement forward()".into(),
        ))
    }

    fn parameters(&self) -> Vec<Tensor> {
        ParameterList::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        ParameterList::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        for p in &mut self.params {
            *p = convert_tensor(p, device, dtype, true)?;
        }
        Ok(())
    }
}

/// Ordered string-keyed dictionary of trainable parameter tensors matching `torch.nn.ParameterDict`.
#[derive(Debug, Clone)]
pub struct ParameterDict {
    params: BTreeMap<String, Tensor>,
    training: bool,
}

impl ParameterDict {
    /// Creates an empty `ParameterDict`.
    pub fn new() -> Self {
        Self {
            params: BTreeMap::new(),
            training: true,
        }
    }

    /// Creates a `ParameterDict` initialized from an existing `BTreeMap`.
    pub fn from_map(params: BTreeMap<String, Tensor>) -> Self {
        Self {
            params,
            training: true,
        }
    }

    /// Inserts or replaces a named parameter, returning the previous tensor if present.
    pub fn insert(&mut self, name: impl Into<String>, param: Tensor) -> Option<Tensor> {
        self.params.insert(name.into(), param)
    }

    /// Removes and returns the parameter stored under `name`, if present.
    pub fn remove(&mut self, name: &str) -> Option<Tensor> {
        self.params.remove(name)
    }

    #[inline]
    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.params.get(name)
    }

    #[inline]
    pub fn get_mut(&mut self, name: &str) -> Option<&mut Tensor> {
        self.params.get_mut(name)
    }

    #[inline]
    pub fn contains_key(&self, name: &str) -> bool {
        self.params.contains_key(name)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.params.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.params.is_empty()
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.params.keys().map(String::as_str)
    }

    pub fn values(&self) -> impl Iterator<Item = &Tensor> {
        self.params.values()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.params.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.params.values().cloned().collect()
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.params
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }
}

impl Default for ParameterDict {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for ParameterDict {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "ParameterDict does not implement forward()".into(),
        ))
    }

    fn parameters(&self) -> Vec<Tensor> {
        ParameterDict::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        ParameterDict::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        for p in self.params.values_mut() {
            *p = convert_tensor(p, device, dtype, true)?;
        }
        Ok(())
    }
}
