use std::fmt;
use std::sync::Mutex;

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

use crate::conv_norm::{BatchNorm2d, Conv1d, Conv2d};
use crate::linear::Linear;
use crate::module::Module;
use crate::spatial_layers::{BatchNorm1d, Conv3d};
use crate::vision_metric_layers::BatchNorm3d;

/// Linear layer whose `in_features` is inferred lazily on the first `forward(&x)`,
/// matching `torch.nn.LazyLinear`.
pub struct LazyLinear {
    pub out_features: usize,
    pub bias: bool,
    seed: u64,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<Linear>>,
}

impl LazyLinear {
    pub fn new(out_features: usize, bias: bool, seed: u64, device: Device) -> FireResult<Self> {
        if out_features == 0 {
            return Err(FireError::InvalidArgument(
                "LazyLinear out_features must be > 0".into(),
            ));
        }
        Ok(Self {
            out_features,
            bias,
            seed,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn in_features(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(Linear::in_features)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyLinear expects rank >= 2 input [..., in_features], got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let in_features = x.dims()[x.rank() - 1];
                let mut lin = Linear::new(
                    in_features,
                    self.out_features,
                    self.bias,
                    self.seed,
                    self.device,
                )?;
                if self.dtype != DType::F32 {
                    lin.to_device_dtype(None, Some(self.dtype))?;
                }
                *guard = Some(lin);
            }
            guard
                .as_ref()
                .cloned()
                .ok_or_else(|| FireError::BackendError("LazyLinear initialization failed".into()))?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, Linear::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, Linear::named_parameters)
    }
}

impl Clone for LazyLinear {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            out_features: self.out_features,
            bias: self.bias,
            seed: self.seed,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyLinear {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyLinear")
            .field("in_features", &self.in_features())
            .field("out_features", &self.out_features)
            .field("bias", &self.bias)
            .field("initialized", &self.is_initialized())
            .finish()
    }
}

impl Module for LazyLinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyLinear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyLinear::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyLinear::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut lin) = *guard {
            lin.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

/// 1D convolution layer whose `in_channels` is inferred lazily on the first `forward(&x)`,
/// matching `torch.nn.LazyConv1d`.
pub struct LazyConv1d {
    pub out_channels: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
    pub bias: bool,
    seed: u64,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<Conv1d>>,
}

impl LazyConv1d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
        bias: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if out_channels == 0 || kernel_size == 0 || stride == 0 || dilation == 0 || groups == 0 {
            return Err(FireError::InvalidArgument(
                "LazyConv1d out_channels, kernel_size, stride, dilation, and groups must be > 0"
                    .into(),
            ));
        }
        if !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "LazyConv1d out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }
        Ok(Self {
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            seed,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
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
            .map(|c| c.weight.dims()[1] * c.groups)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConv1d expects 3D [N, C_in, L] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let in_channels = x.dims()[1];
                let mut conv = Conv1d::new(
                    in_channels,
                    self.out_channels,
                    self.kernel_size,
                    self.stride,
                    self.padding,
                    self.dilation,
                    self.groups,
                    self.bias,
                    self.seed,
                    self.device,
                )?;
                if self.dtype != DType::F32 {
                    conv.to_device_dtype(None, Some(self.dtype))?;
                }
                *guard = Some(conv);
            }
            guard
                .as_ref()
                .cloned()
                .ok_or_else(|| FireError::BackendError("LazyConv1d initialization failed".into()))?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, Conv1d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, Conv1d::named_parameters)
    }
}

impl Clone for LazyConv1d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            out_channels: self.out_channels,
            kernel_size: self.kernel_size,
            stride: self.stride,
            padding: self.padding,
            dilation: self.dilation,
            groups: self.groups,
            bias: self.bias,
            seed: self.seed,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyConv1d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyConv1d")
            .field("in_channels", &self.in_channels())
            .field("out_channels", &self.out_channels)
            .field("kernel_size", &self.kernel_size)
            .field("initialized", &self.is_initialized())
            .finish()
    }
}

impl Module for LazyConv1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyConv1d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyConv1d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyConv1d::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            conv.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

/// 2D convolution layer whose `in_channels` is inferred lazily on the first `forward(&x)`,
/// matching `torch.nn.LazyConv2d`.
pub struct LazyConv2d {
    pub out_channels: usize,
    pub kernel_size: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
    pub bias: bool,
    seed: u64,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<Conv2d>>,
}

impl LazyConv2d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        out_channels: usize,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
        bias: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if out_channels == 0
            || kernel_size.contains(&0)
            || stride.contains(&0)
            || dilation.contains(&0)
            || groups == 0
        {
            return Err(FireError::InvalidArgument(
                "LazyConv2d out_channels, kernel_size, stride, dilation, and groups must be > 0"
                    .into(),
            ));
        }
        if !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "LazyConv2d out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }
        Ok(Self {
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            seed,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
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
            .map(|c| c.weight.dims()[1] * c.groups)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConv2d expects 4D [N, C_in, H, W] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let in_channels = x.dims()[1];
                let mut conv = Conv2d::new(
                    in_channels,
                    self.out_channels,
                    self.kernel_size,
                    self.stride,
                    self.padding,
                    self.dilation,
                    self.groups,
                    self.bias,
                    self.seed,
                    self.device,
                )?;
                if self.dtype != DType::F32 {
                    conv.to_device_dtype(None, Some(self.dtype))?;
                }
                *guard = Some(conv);
            }
            guard
                .as_ref()
                .cloned()
                .ok_or_else(|| FireError::BackendError("LazyConv2d initialization failed".into()))?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, Conv2d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, Conv2d::named_parameters)
    }
}

impl Clone for LazyConv2d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            out_channels: self.out_channels,
            kernel_size: self.kernel_size,
            stride: self.stride,
            padding: self.padding,
            dilation: self.dilation,
            groups: self.groups,
            bias: self.bias,
            seed: self.seed,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyConv2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyConv2d")
            .field("in_channels", &self.in_channels())
            .field("out_channels", &self.out_channels)
            .field("kernel_size", &self.kernel_size)
            .field("initialized", &self.is_initialized())
            .finish()
    }
}

impl Module for LazyConv2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyConv2d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyConv2d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyConv2d::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            conv.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

/// 3D convolution layer whose `in_channels` is inferred lazily on the first `forward(&x)`,
/// matching `torch.nn.LazyConv3d`.
pub struct LazyConv3d {
    pub out_channels: usize,
    pub kernel_size: [usize; 3],
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub dilation: [usize; 3],
    pub groups: usize,
    pub bias: bool,
    seed: u64,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<Conv3d>>,
}

impl LazyConv3d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        out_channels: usize,
        kernel_size: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        groups: usize,
        bias: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if out_channels == 0
            || kernel_size.contains(&0)
            || stride.contains(&0)
            || dilation.contains(&0)
            || groups == 0
        {
            return Err(FireError::InvalidArgument(
                "LazyConv3d out_channels, kernel_size, stride, dilation, and groups must be > 0"
                    .into(),
            ));
        }
        if !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "LazyConv3d out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }
        Ok(Self {
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            seed,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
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
            .map(|c| c.weight.dims()[1] * c.groups)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 5 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConv3d expects 5D [N, C_in, D, H, W] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let in_channels = x.dims()[1];
                let mut conv = Conv3d::new(
                    in_channels,
                    self.out_channels,
                    self.kernel_size,
                    self.stride,
                    self.padding,
                    self.dilation,
                    self.groups,
                    self.bias,
                    self.seed,
                    self.device,
                )?;
                conv.train(self.training);
                if self.dtype != DType::F32 {
                    conv.to_device_dtype(None, Some(self.dtype))?;
                }
                *guard = Some(conv);
            }
            guard
                .as_ref()
                .cloned()
                .ok_or_else(|| FireError::BackendError("LazyConv3d initialization failed".into()))?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, Conv3d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, Conv3d::named_parameters)
    }
}

impl Clone for LazyConv3d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            out_channels: self.out_channels,
            kernel_size: self.kernel_size,
            stride: self.stride,
            padding: self.padding,
            dilation: self.dilation,
            groups: self.groups,
            bias: self.bias,
            seed: self.seed,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyConv3d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyConv3d")
            .field("in_channels", &self.in_channels())
            .field("out_channels", &self.out_channels)
            .field("kernel_size", &self.kernel_size)
            .field("initialized", &self.is_initialized())
            .finish()
    }
}

impl Module for LazyConv3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyConv3d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyConv3d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyConv3d::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            conv.train(mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            conv.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

/// 1D Batch Normalization layer whose `num_features` is inferred lazily on the first `forward(&x)`,
/// matching `torch.nn.LazyBatchNorm1d`.
pub struct LazyBatchNorm1d {
    pub eps: f32,
    pub momentum: f32,
    pub affine: bool,
    pub track_running_stats: bool,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<BatchNorm1d>>,
}

impl LazyBatchNorm1d {
    pub fn new(
        eps: f32,
        momentum: f32,
        affine: bool,
        track_running_stats: bool,
        device: Device,
    ) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LazyBatchNorm1d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "LazyBatchNorm1d momentum must be in [0.0, 1.0], got {momentum}"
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
            .map(|bn| bn.num_features)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 2 && x.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyBatchNorm1d expects 2D [N, C] or 3D [N, C, L] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let num_features = x.dims()[1];
                let mut bn = BatchNorm1d::new(
                    num_features,
                    self.eps,
                    self.momentum,
                    self.affine,
                    self.track_running_stats,
                    self.device,
                )?;
                bn.train(self.training);
                if self.dtype != DType::F32 {
                    bn.to_device_dtype(None, Some(self.dtype))?;
                }
                *guard = Some(bn);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyBatchNorm1d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm1d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm1d::named_parameters)
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm1d::named_buffers)
    }
}

impl Clone for LazyBatchNorm1d {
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

impl fmt::Debug for LazyBatchNorm1d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyBatchNorm1d")
            .field("num_features", &self.num_features())
            .field("eps", &self.eps)
            .field("momentum", &self.momentum)
            .field("initialized", &self.is_initialized())
            .finish()
    }
}

impl Module for LazyBatchNorm1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyBatchNorm1d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyBatchNorm1d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyBatchNorm1d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        LazyBatchNorm1d::named_buffers(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut bn) = *guard {
            bn.train(mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut bn) = *guard {
            bn.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

/// 2D Batch Normalization layer whose `num_features` is inferred lazily on the first `forward(&x)`,
/// matching `torch.nn.LazyBatchNorm2d`.
pub struct LazyBatchNorm2d {
    pub eps: f32,
    pub momentum: f32,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<BatchNorm2d>>,
}

impl LazyBatchNorm2d {
    pub fn new(eps: f32, momentum: f32, device: Device) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LazyBatchNorm2d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "LazyBatchNorm2d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        Ok(Self {
            eps,
            momentum,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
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
            .map(BatchNorm2d::num_features)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyBatchNorm2d expects 4D [N, C, H, W] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let num_features = x.dims()[1];
                let mut bn = BatchNorm2d::new(num_features, self.eps, self.momentum, self.device)?;
                bn.train(self.training);
                if self.dtype != DType::F32 {
                    bn.to_device_dtype(None, Some(self.dtype))?;
                }
                *guard = Some(bn);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyBatchNorm2d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm2d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm2d::named_parameters)
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm2d::named_buffers)
    }
}

impl Clone for LazyBatchNorm2d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            eps: self.eps,
            momentum: self.momentum,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyBatchNorm2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyBatchNorm2d")
            .field("num_features", &self.num_features())
            .field("eps", &self.eps)
            .field("momentum", &self.momentum)
            .field("initialized", &self.is_initialized())
            .finish()
    }
}

impl Module for LazyBatchNorm2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyBatchNorm2d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyBatchNorm2d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyBatchNorm2d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        LazyBatchNorm2d::named_buffers(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut bn) = *guard {
            bn.train(mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut bn) = *guard {
            bn.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

/// 3D Batch Normalization layer whose `num_features` is inferred lazily on the first `forward(&x)`,
/// matching `torch.nn.LazyBatchNorm3d`.
pub struct LazyBatchNorm3d {
    pub eps: f64,
    pub momentum: f64,
    pub affine: bool,
    pub track_running_stats: bool,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<BatchNorm3d>>,
}

impl LazyBatchNorm3d {
    pub fn new(
        eps: f64,
        momentum: f64,
        affine: bool,
        track_running_stats: bool,
        device: Device,
    ) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LazyBatchNorm3d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "LazyBatchNorm3d momentum must be in [0.0, 1.0], got {momentum}"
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
            .map(|bn| bn.num_features)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 5 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyBatchNorm3d expects 5D [N, C, D, H, W] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let num_features = x.dims()[1];
                let mut bn = BatchNorm3d::new(
                    num_features,
                    self.eps,
                    self.momentum,
                    self.affine,
                    self.track_running_stats,
                    self.device,
                )?;
                bn.train(self.training);
                if self.dtype != DType::F32 {
                    bn.to_device_dtype(None, Some(self.dtype))?;
                }
                *guard = Some(bn);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyBatchNorm3d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm3d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm3d::named_parameters)
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm3d::named_buffers)
    }
}

impl Clone for LazyBatchNorm3d {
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

impl fmt::Debug for LazyBatchNorm3d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyBatchNorm3d")
            .field("num_features", &self.num_features())
            .field("eps", &self.eps)
            .field("momentum", &self.momentum)
            .field("initialized", &self.is_initialized())
            .finish()
    }
}

impl Module for LazyBatchNorm3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyBatchNorm3d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyBatchNorm3d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyBatchNorm3d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        LazyBatchNorm3d::named_buffers(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut bn) = *guard {
            bn.train(mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut bn) = *guard {
            bn.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}
