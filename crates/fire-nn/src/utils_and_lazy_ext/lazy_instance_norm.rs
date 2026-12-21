//! Thread-safe lazy instance normalization (`LazyInstanceNorm1d/2d/3d`) matching
//! PyTorch 2.14.1.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Mutex;

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

use super::missing_unexpected_report;
use crate::module::{load_state_dict_into, LoadStateDictReport, Module};
use crate::spatial_layers::{InstanceNorm1d, InstanceNorm2d};
use crate::vision_metric_layers::InstanceNorm3d;

fn infer_instance_norm_features(
    layer_name: &str,
    affine: bool,
    track_running_stats: bool,
    state: &BTreeMap<String, Tensor>,
) -> FireResult<Option<usize>> {
    let mut keys: Vec<&str> = Vec::with_capacity(4);
    if affine {
        keys.push("weight");
        keys.push("bias");
    }
    if track_running_stats {
        keys.push("running_mean");
        keys.push("running_var");
    }
    for key in keys {
        if let Some(t) = state.get(key) {
            if t.rank() != 1 {
                return Err(FireError::ShapeMismatch(format!(
                    "{layer_name}::load_state_dict: expected 1D tensor for '{key}', got {}",
                    t.shape()
                )));
            }
            return Ok(Some(t.dims()[0]));
        }
    }
    Ok(None)
}

fn expected_instance_norm_keys(affine: bool, track_running_stats: bool) -> Vec<&'static str> {
    let mut keys = Vec::with_capacity(4);
    if affine {
        keys.push("weight");
        keys.push("bias");
    }
    if track_running_stats {
        keys.push("running_mean");
        keys.push("running_var");
    }
    keys
}

/// 1D Instance Normalization layer whose `num_features` is inferred lazily on the first `forward`
/// or `load_state_dict`, matching `torch.nn.LazyInstanceNorm1d`.
pub struct LazyInstanceNorm1d {
    pub eps: f32,
    pub momentum: f32,
    pub affine: bool,
    pub track_running_stats: bool,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<InstanceNorm1d>>,
}

impl LazyInstanceNorm1d {
    pub fn new(
        eps: f32,
        momentum: f32,
        affine: bool,
        track_running_stats: bool,
        device: Device,
    ) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LazyInstanceNorm1d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "LazyInstanceNorm1d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        Ok(Self {
            eps,
            momentum,
            affine,
            track_running_stats,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    fn build_inner(&self, num_features: usize) -> FireResult<InstanceNorm1d> {
        let mut norm = InstanceNorm1d::new(
            num_features,
            self.eps,
            self.momentum,
            self.affine,
            self.track_running_stats,
            self.device,
        )?;
        Module::train(&mut norm, self.training);
        if self.dtype != DType::F32 {
            Module::to_device_dtype(&mut norm, None, Some(self.dtype))?;
        }
        Ok(norm)
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn num_features(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|n| n.num_features)
    }

    /// Explicitly materializes the inner [`InstanceNorm1d`] for `num_features`.
    pub fn materialize(&self, num_features: usize) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref existing) = *guard {
            if existing.num_features != num_features {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyInstanceNorm1d already materialized with num_features={}, cannot re-materialize with {num_features}",
                    existing.num_features
                )));
            }
            return Ok(());
        }
        *guard = Some(self.build_inner(num_features)?);
        Ok(())
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let channels = match x.rank() {
            2 => x.dims()[0],
            3 => x.dims()[1],
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyInstanceNorm1d expects 2D [C, L] or 3D [N, C, L] input, got {}",
                    x.shape()
                )));
            }
        };
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(self.build_inner(channels)?);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyInstanceNorm1d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm1d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm1d::named_parameters)
    }

    pub fn buffers(&self) -> Vec<Tensor> {
        self.named_buffers().into_iter().map(|(_, t)| t).collect()
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm1d::named_buffers)
    }

    pub fn state_dict(&self) -> BTreeMap<String, Tensor> {
        Module::state_dict(self)
    }

    pub fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        Module::load_state_dict(self, state, strict)
    }

    pub fn to_device(&mut self, device: Device) -> FireResult<()> {
        Module::to_device_dtype(self, Some(device), None)
    }
}

impl Clone for LazyInstanceNorm1d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            eps: self.eps,
            momentum: self.momentum,
            affine: self.affine,
            track_running_stats: self.track_running_stats,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyInstanceNorm1d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (num_features, initialized) = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (guard.as_ref().map(|n| n.num_features), guard.is_some())
        };
        f.debug_struct("LazyInstanceNorm1d")
            .field("num_features", &num_features)
            .field("eps", &self.eps)
            .field("momentum", &self.momentum)
            .field("initialized", &initialized)
            .finish()
    }
}

impl Module for LazyInstanceNorm1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyInstanceNorm1d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyInstanceNorm1d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyInstanceNorm1d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        LazyInstanceNorm1d::named_buffers(self)
    }

    fn state_dict(&self) -> BTreeMap<String, Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(BTreeMap::new, Module::state_dict)
    }

    fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref inner) = *guard {
            return load_state_dict_into(&Module::state_dict(inner), state, strict);
        }
        let Some(num_features) = infer_instance_norm_features(
            "LazyInstanceNorm1d",
            self.affine,
            self.track_running_stats,
            state,
        )?
        else {
            let expected = expected_instance_norm_keys(self.affine, self.track_running_stats);
            return missing_unexpected_report(&expected, state, strict, "LazyInstanceNorm1d");
        };
        let candidate = self.build_inner(num_features)?;
        let report = load_state_dict_into(&Module::state_dict(&candidate), state, strict)?;
        *guard = Some(candidate);
        Ok(report)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut norm) = *guard {
            Module::train(norm, mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut norm) = *guard {
            Module::to_device_dtype(norm, device, dtype)?;
        }
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        Ok(())
    }
}

/// 2D Instance Normalization layer whose `num_features` is inferred lazily on the first `forward`
/// or `load_state_dict`, matching `torch.nn.LazyInstanceNorm2d`.
pub struct LazyInstanceNorm2d {
    pub eps: f32,
    pub momentum: f32,
    pub affine: bool,
    pub track_running_stats: bool,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<InstanceNorm2d>>,
}

impl LazyInstanceNorm2d {
    pub fn new(
        eps: f32,
        momentum: f32,
        affine: bool,
        track_running_stats: bool,
        device: Device,
    ) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LazyInstanceNorm2d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "LazyInstanceNorm2d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        Ok(Self {
            eps,
            momentum,
            affine,
            track_running_stats,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    fn build_inner(&self, num_features: usize) -> FireResult<InstanceNorm2d> {
        let mut norm = InstanceNorm2d::new(
            num_features,
            self.eps,
            self.momentum,
            self.affine,
            self.track_running_stats,
            self.device,
        )?;
        Module::train(&mut norm, self.training);
        if self.dtype != DType::F32 {
            Module::to_device_dtype(&mut norm, None, Some(self.dtype))?;
        }
        Ok(norm)
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn num_features(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|n| n.num_features)
    }

    /// Explicitly materializes the inner [`InstanceNorm2d`] for `num_features`.
    pub fn materialize(&self, num_features: usize) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref existing) = *guard {
            if existing.num_features != num_features {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyInstanceNorm2d already materialized with num_features={}, cannot re-materialize with {num_features}",
                    existing.num_features
                )));
            }
            return Ok(());
        }
        *guard = Some(self.build_inner(num_features)?);
        Ok(())
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let channels = match x.rank() {
            3 => x.dims()[0],
            4 => x.dims()[1],
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyInstanceNorm2d expects 3D [C, H, W] or 4D [N, C, H, W] input, got {}",
                    x.shape()
                )));
            }
        };
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(self.build_inner(channels)?);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyInstanceNorm2d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm2d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm2d::named_parameters)
    }

    pub fn buffers(&self) -> Vec<Tensor> {
        self.named_buffers().into_iter().map(|(_, t)| t).collect()
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm2d::named_buffers)
    }

    pub fn state_dict(&self) -> BTreeMap<String, Tensor> {
        Module::state_dict(self)
    }

    pub fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        Module::load_state_dict(self, state, strict)
    }

    pub fn to_device(&mut self, device: Device) -> FireResult<()> {
        Module::to_device_dtype(self, Some(device), None)
    }
}

impl Clone for LazyInstanceNorm2d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            eps: self.eps,
            momentum: self.momentum,
            affine: self.affine,
            track_running_stats: self.track_running_stats,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyInstanceNorm2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (num_features, initialized) = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (guard.as_ref().map(|n| n.num_features), guard.is_some())
        };
        f.debug_struct("LazyInstanceNorm2d")
            .field("num_features", &num_features)
            .field("eps", &self.eps)
            .field("momentum", &self.momentum)
            .field("initialized", &initialized)
            .finish()
    }
}

impl Module for LazyInstanceNorm2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyInstanceNorm2d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyInstanceNorm2d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyInstanceNorm2d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        LazyInstanceNorm2d::named_buffers(self)
    }

    fn state_dict(&self) -> BTreeMap<String, Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(BTreeMap::new, Module::state_dict)
    }

    fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref inner) = *guard {
            return load_state_dict_into(&Module::state_dict(inner), state, strict);
        }
        let Some(num_features) = infer_instance_norm_features(
            "LazyInstanceNorm2d",
            self.affine,
            self.track_running_stats,
            state,
        )?
        else {
            let expected = expected_instance_norm_keys(self.affine, self.track_running_stats);
            return missing_unexpected_report(&expected, state, strict, "LazyInstanceNorm2d");
        };
        let candidate = self.build_inner(num_features)?;
        let report = load_state_dict_into(&Module::state_dict(&candidate), state, strict)?;
        *guard = Some(candidate);
        Ok(report)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut norm) = *guard {
            Module::train(norm, mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut norm) = *guard {
            Module::to_device_dtype(norm, device, dtype)?;
        }
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        Ok(())
    }
}

/// 3D Instance Normalization layer whose `num_features` is inferred lazily on the first `forward`
/// or `load_state_dict`, matching `torch.nn.LazyInstanceNorm3d`.
pub struct LazyInstanceNorm3d {
    pub eps: f64,
    pub momentum: f64,
    pub affine: bool,
    pub track_running_stats: bool,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<InstanceNorm3d>>,
}

impl LazyInstanceNorm3d {
    pub fn new(
        eps: f64,
        momentum: f64,
        affine: bool,
        track_running_stats: bool,
        device: Device,
    ) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LazyInstanceNorm3d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "LazyInstanceNorm3d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        Ok(Self {
            eps,
            momentum,
            affine,
            track_running_stats,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    fn build_inner(&self, num_features: usize) -> FireResult<InstanceNorm3d> {
        let mut norm = InstanceNorm3d::new(
            num_features,
            self.eps,
            self.momentum,
            self.affine,
            self.track_running_stats,
            self.device,
        )?;
        Module::train(&mut norm, self.training);
        if self.dtype != DType::F32 {
            Module::to_device_dtype(&mut norm, None, Some(self.dtype))?;
        }
        Ok(norm)
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn num_features(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|n| n.num_features)
    }

    /// Explicitly materializes the inner [`InstanceNorm3d`] for `num_features`.
    pub fn materialize(&self, num_features: usize) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref existing) = *guard {
            if existing.num_features != num_features {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyInstanceNorm3d already materialized with num_features={}, cannot re-materialize with {num_features}",
                    existing.num_features
                )));
            }
            return Ok(());
        }
        *guard = Some(self.build_inner(num_features)?);
        Ok(())
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let channels = match x.rank() {
            4 => x.dims()[0],
            5 => x.dims()[1],
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyInstanceNorm3d expects 4D [C, D, H, W] or 5D [N, C, D, H, W] input, got {}",
                    x.shape()
                )));
            }
        };
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(self.build_inner(channels)?);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyInstanceNorm3d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm3d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm3d::named_parameters)
    }

    pub fn buffers(&self) -> Vec<Tensor> {
        self.named_buffers().into_iter().map(|(_, t)| t).collect()
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm3d::named_buffers)
    }

    pub fn state_dict(&self) -> BTreeMap<String, Tensor> {
        Module::state_dict(self)
    }

    pub fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        Module::load_state_dict(self, state, strict)
    }

    pub fn to_device(&mut self, device: Device) -> FireResult<()> {
        Module::to_device_dtype(self, Some(device), None)
    }
}

impl Clone for LazyInstanceNorm3d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            eps: self.eps,
            momentum: self.momentum,
            affine: self.affine,
            track_running_stats: self.track_running_stats,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyInstanceNorm3d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (num_features, initialized) = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (guard.as_ref().map(|n| n.num_features), guard.is_some())
        };
        f.debug_struct("LazyInstanceNorm3d")
            .field("num_features", &num_features)
            .field("eps", &self.eps)
            .field("momentum", &self.momentum)
            .field("initialized", &initialized)
            .finish()
    }
}

impl Module for LazyInstanceNorm3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyInstanceNorm3d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyInstanceNorm3d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyInstanceNorm3d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        LazyInstanceNorm3d::named_buffers(self)
    }

    fn state_dict(&self) -> BTreeMap<String, Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(BTreeMap::new, Module::state_dict)
    }

    fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref inner) = *guard {
            return load_state_dict_into(&Module::state_dict(inner), state, strict);
        }
        let Some(num_features) = infer_instance_norm_features(
            "LazyInstanceNorm3d",
            self.affine,
            self.track_running_stats,
            state,
        )?
        else {
            let expected = expected_instance_norm_keys(self.affine, self.track_running_stats);
            return missing_unexpected_report(&expected, state, strict, "LazyInstanceNorm3d");
        };
        let candidate = self.build_inner(num_features)?;
        let report = load_state_dict_into(&Module::state_dict(&candidate), state, strict)?;
        *guard = Some(candidate);
        Ok(report)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut norm) = *guard {
            Module::train(norm, mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut norm) = *guard {
            Module::to_device_dtype(norm, device, dtype)?;
        }
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        Ok(())
    }
}
