//! Thread-safe lazy transposed convolutions (`LazyConvTranspose1d/2d/3d`) matching
//! PyTorch 2.14.1.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Mutex;

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

use super::missing_unexpected_report;
use crate::module::{load_state_dict_into, LoadStateDictReport, Module};
use crate::spatial_layers::{ConvTranspose1d, ConvTranspose2d, ConvTranspose3d};

fn load_uninitialized_conv_transpose_without_weight(
    layer_name: &str,
    out_channels: usize,
    has_bias: bool,
    device: Device,
    state: &BTreeMap<String, Tensor>,
    strict: bool,
) -> FireResult<LoadStateDictReport> {
    let expected: &[&str] = if has_bias {
        &["weight", "bias"]
    } else {
        &["weight"]
    };
    let report = missing_unexpected_report(expected, state, strict, layer_name)?;
    if has_bias {
        if let Some(b) = state.get("bias") {
            if b.rank() != 1 || b.dims()[0] != out_channels {
                return Err(FireError::ShapeMismatch(format!(
                    "{layer_name}::load_state_dict: shape mismatch for key 'bias': expected [{out_channels}], got {}",
                    b.shape()
                )));
            }
            if b.device() == Device::Meta && device != Device::Meta {
                return Err(FireError::InvalidArgument(format!(
                    "{layer_name}::load_state_dict: cannot copy Meta tensor for key 'bias' into materialized {device} tensor"
                )));
            }
            return Err(FireError::InvalidArgument(format!(
                "{layer_name}::load_state_dict: cannot load 'bias' into an uninitialized module without 'weight'"
            )));
        }
    }
    Ok(report)
}

/// 1D transposed convolution layer whose `in_channels` is inferred lazily on the first `forward`
/// or `load_state_dict`, matching `torch.nn.LazyConvTranspose1d`.
pub struct LazyConvTranspose1d {
    pub out_channels: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub padding: usize,
    pub output_padding: usize,
    pub groups: usize,
    pub bias: bool,
    pub dilation: usize,
    seed: u64,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<ConvTranspose1d>>,
}

impl LazyConvTranspose1d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        output_padding: usize,
        groups: usize,
        bias: bool,
        dilation: usize,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if out_channels == 0 || kernel_size == 0 || stride == 0 || groups == 0 || dilation == 0 {
            return Err(FireError::InvalidArgument(
                "LazyConvTranspose1d out_channels, kernel_size, stride, groups, dilation must be > 0"
                    .into(),
            ));
        }
        if !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "LazyConvTranspose1d out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }
        if output_padding >= stride && output_padding >= dilation {
            return Err(FireError::InvalidArgument(format!(
                "LazyConvTranspose1d output_padding ({output_padding}) must be < stride ({stride}) or dilation ({dilation})"
            )));
        }
        Ok(Self {
            out_channels,
            kernel_size,
            stride,
            padding,
            output_padding,
            groups,
            bias,
            dilation,
            seed,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    fn build_inner(&self, in_channels: usize) -> FireResult<ConvTranspose1d> {
        let mut conv = ConvTranspose1d::new(
            in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups,
            self.bias,
            self.dilation,
            self.seed,
            self.device,
        )?;
        Module::train(&mut conv, self.training);
        if self.dtype != DType::F32 {
            Module::to_device_dtype(&mut conv, None, Some(self.dtype))?;
        }
        Ok(conv)
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn in_channels(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|c| c.weight.dims()[0])
    }

    /// Explicitly materializes the inner [`ConvTranspose1d`] for `in_channels`.
    pub fn materialize(&self, in_channels: usize) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref existing) = *guard {
            let cur = existing.weight.dims()[0];
            if cur != in_channels {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyConvTranspose1d already materialized with in_channels={cur}, cannot re-materialize with {in_channels}"
                )));
            }
            return Ok(());
        }
        *guard = Some(self.build_inner(in_channels)?);
        Ok(())
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConvTranspose1d expects 3D [N, C_in, L] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(self.build_inner(x.dims()[1])?);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyConvTranspose1d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, ConvTranspose1d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, ConvTranspose1d::named_parameters)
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

impl Clone for LazyConvTranspose1d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            out_channels: self.out_channels,
            kernel_size: self.kernel_size,
            stride: self.stride,
            padding: self.padding,
            output_padding: self.output_padding,
            groups: self.groups,
            bias: self.bias,
            dilation: self.dilation,
            seed: self.seed,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyConvTranspose1d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (in_channels, initialized) = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (guard.as_ref().map(|c| c.weight.dims()[0]), guard.is_some())
        };
        f.debug_struct("LazyConvTranspose1d")
            .field("in_channels", &in_channels)
            .field("out_channels", &self.out_channels)
            .field("kernel_size", &self.kernel_size)
            .field("initialized", &initialized)
            .finish()
    }
}

impl Module for LazyConvTranspose1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyConvTranspose1d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyConvTranspose1d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyConvTranspose1d::named_parameters(self)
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
        let Some(w) = state.get("weight") else {
            return load_uninitialized_conv_transpose_without_weight(
                "LazyConvTranspose1d",
                self.out_channels,
                self.bias,
                self.device,
                state,
                strict,
            );
        };
        if w.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConvTranspose1d::load_state_dict: expected 3D 'weight' [C_in, C_out/g, K], got {}",
                w.shape()
            )));
        }
        let candidate = self.build_inner(w.dims()[0])?;
        let report = load_state_dict_into(&Module::state_dict(&candidate), state, strict)?;
        *guard = Some(candidate);
        Ok(report)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            Module::train(conv, mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            Module::to_device_dtype(conv, device, dtype)?;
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

/// 2D transposed convolution layer whose `in_channels` is inferred lazily on the first `forward`
/// or `load_state_dict`, matching `torch.nn.LazyConvTranspose2d`.
pub struct LazyConvTranspose2d {
    pub out_channels: usize,
    pub kernel_size: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub output_padding: [usize; 2],
    pub groups: usize,
    pub bias: bool,
    pub dilation: [usize; 2],
    seed: u64,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<ConvTranspose2d>>,
}

impl LazyConvTranspose2d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        out_channels: usize,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        output_padding: [usize; 2],
        groups: usize,
        bias: bool,
        dilation: [usize; 2],
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if out_channels == 0
            || kernel_size.contains(&0)
            || stride.contains(&0)
            || groups == 0
            || dilation.contains(&0)
        {
            return Err(FireError::InvalidArgument(
                "LazyConvTranspose2d out_channels, kernel_size, stride, groups, dilation must be > 0"
                    .into(),
            ));
        }
        if !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "LazyConvTranspose2d out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }
        for i in 0..2 {
            if output_padding[i] >= stride[i] && output_padding[i] >= dilation[i] {
                return Err(FireError::InvalidArgument(format!(
                    "LazyConvTranspose2d output_padding[{i}]={} must be < stride ({}) or dilation ({})",
                    output_padding[i], stride[i], dilation[i]
                )));
            }
        }
        Ok(Self {
            out_channels,
            kernel_size,
            stride,
            padding,
            output_padding,
            groups,
            bias,
            dilation,
            seed,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    fn build_inner(&self, in_channels: usize) -> FireResult<ConvTranspose2d> {
        let mut conv = ConvTranspose2d::new(
            in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups,
            self.bias,
            self.dilation,
            self.seed,
            self.device,
        )?;
        Module::train(&mut conv, self.training);
        if self.dtype != DType::F32 {
            Module::to_device_dtype(&mut conv, None, Some(self.dtype))?;
        }
        Ok(conv)
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn in_channels(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|c| c.weight.dims()[0])
    }

    /// Explicitly materializes the inner [`ConvTranspose2d`] for `in_channels`.
    pub fn materialize(&self, in_channels: usize) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref existing) = *guard {
            let cur = existing.weight.dims()[0];
            if cur != in_channels {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyConvTranspose2d already materialized with in_channels={cur}, cannot re-materialize with {in_channels}"
                )));
            }
            return Ok(());
        }
        *guard = Some(self.build_inner(in_channels)?);
        Ok(())
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConvTranspose2d expects 4D [N, C_in, H, W] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(self.build_inner(x.dims()[1])?);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyConvTranspose2d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, ConvTranspose2d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, ConvTranspose2d::named_parameters)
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

impl Clone for LazyConvTranspose2d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            out_channels: self.out_channels,
            kernel_size: self.kernel_size,
            stride: self.stride,
            padding: self.padding,
            output_padding: self.output_padding,
            groups: self.groups,
            bias: self.bias,
            dilation: self.dilation,
            seed: self.seed,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyConvTranspose2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (in_channels, initialized) = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (guard.as_ref().map(|c| c.weight.dims()[0]), guard.is_some())
        };
        f.debug_struct("LazyConvTranspose2d")
            .field("in_channels", &in_channels)
            .field("out_channels", &self.out_channels)
            .field("kernel_size", &self.kernel_size)
            .field("initialized", &initialized)
            .finish()
    }
}

impl Module for LazyConvTranspose2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyConvTranspose2d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyConvTranspose2d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyConvTranspose2d::named_parameters(self)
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
        let Some(w) = state.get("weight") else {
            return load_uninitialized_conv_transpose_without_weight(
                "LazyConvTranspose2d",
                self.out_channels,
                self.bias,
                self.device,
                state,
                strict,
            );
        };
        if w.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConvTranspose2d::load_state_dict: expected 4D 'weight' [C_in, C_out/g, KH, KW], got {}",
                w.shape()
            )));
        }
        let candidate = self.build_inner(w.dims()[0])?;
        let report = load_state_dict_into(&Module::state_dict(&candidate), state, strict)?;
        *guard = Some(candidate);
        Ok(report)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            Module::train(conv, mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            Module::to_device_dtype(conv, device, dtype)?;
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

/// 3D transposed convolution layer whose `in_channels` is inferred lazily on the first `forward`
/// or `load_state_dict`, matching `torch.nn.LazyConvTranspose3d`.
pub struct LazyConvTranspose3d {
    pub out_channels: usize,
    pub kernel_size: [usize; 3],
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub output_padding: [usize; 3],
    pub groups: usize,
    pub bias: bool,
    pub dilation: [usize; 3],
    seed: u64,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<ConvTranspose3d>>,
}

impl LazyConvTranspose3d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        out_channels: usize,
        kernel_size: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        output_padding: [usize; 3],
        groups: usize,
        bias: bool,
        dilation: [usize; 3],
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if out_channels == 0
            || kernel_size.contains(&0)
            || stride.contains(&0)
            || groups == 0
            || dilation.contains(&0)
        {
            return Err(FireError::InvalidArgument(
                "LazyConvTranspose3d out_channels, kernel_size, stride, groups, dilation must be > 0"
                    .into(),
            ));
        }
        if !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "LazyConvTranspose3d out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }
        for i in 0..3 {
            if output_padding[i] >= stride[i] && output_padding[i] >= dilation[i] {
                return Err(FireError::InvalidArgument(format!(
                    "LazyConvTranspose3d output_padding[{i}]={} must be < stride ({}) or dilation ({})",
                    output_padding[i], stride[i], dilation[i]
                )));
            }
        }
        Ok(Self {
            out_channels,
            kernel_size,
            stride,
            padding,
            output_padding,
            groups,
            bias,
            dilation,
            seed,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    fn build_inner(&self, in_channels: usize) -> FireResult<ConvTranspose3d> {
        let mut conv = ConvTranspose3d::new(
            in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups,
            self.bias,
            self.dilation,
            self.seed,
            self.device,
        )?;
        Module::train(&mut conv, self.training);
        if self.dtype != DType::F32 {
            Module::to_device_dtype(&mut conv, None, Some(self.dtype))?;
        }
        Ok(conv)
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn in_channels(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|c| c.weight.dims()[0])
    }

    /// Explicitly materializes the inner [`ConvTranspose3d`] for `in_channels`.
    pub fn materialize(&self, in_channels: usize) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref existing) = *guard {
            let cur = existing.weight.dims()[0];
            if cur != in_channels {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyConvTranspose3d already materialized with in_channels={cur}, cannot re-materialize with {in_channels}"
                )));
            }
            return Ok(());
        }
        *guard = Some(self.build_inner(in_channels)?);
        Ok(())
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 5 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConvTranspose3d expects 5D [N, C_in, D, H, W] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(self.build_inner(x.dims()[1])?);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyConvTranspose3d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, ConvTranspose3d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, ConvTranspose3d::named_parameters)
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

impl Clone for LazyConvTranspose3d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            out_channels: self.out_channels,
            kernel_size: self.kernel_size,
            stride: self.stride,
            padding: self.padding,
            output_padding: self.output_padding,
            groups: self.groups,
            bias: self.bias,
            dilation: self.dilation,
            seed: self.seed,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyConvTranspose3d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (in_channels, initialized) = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (guard.as_ref().map(|c| c.weight.dims()[0]), guard.is_some())
        };
        f.debug_struct("LazyConvTranspose3d")
            .field("in_channels", &in_channels)
            .field("out_channels", &self.out_channels)
            .field("kernel_size", &self.kernel_size)
            .field("initialized", &initialized)
            .finish()
    }
}

impl Module for LazyConvTranspose3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyConvTranspose3d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyConvTranspose3d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyConvTranspose3d::named_parameters(self)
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
        let Some(w) = state.get("weight") else {
            return load_uninitialized_conv_transpose_without_weight(
                "LazyConvTranspose3d",
                self.out_channels,
                self.bias,
                self.device,
                state,
                strict,
            );
        };
        if w.rank() != 5 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConvTranspose3d::load_state_dict: expected 5D 'weight' [C_in, C_out/g, KD, KH, KW], got {}",
                w.shape()
            )));
        }
        let candidate = self.build_inner(w.dims()[0])?;
        let report = load_state_dict_into(&Module::state_dict(&candidate), state, strict)?;
        *guard = Some(candidate);
        Ok(report)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            Module::train(conv, mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            Module::to_device_dtype(conv, device, dtype)?;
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
