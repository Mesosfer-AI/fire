//! 3D normalization (`BatchNorm3d`, `InstanceNorm3d`), vision structural layers
//! (`LocalResponseNorm`, `ChannelShuffle`), and general structural modules
//! (`Bilinear`, `Flatten`, `Unflatten`, `Identity`).

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

use crate::module::{convert_tensor, Module};

fn validate_1d_channel_tensor(
    op: &str,
    name: &str,
    t: &Tensor,
    num_features: usize,
    expected_dev: Option<Device>,
) -> FireResult<()> {
    if !t.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op} {name} requires floating-point dtype, got {}",
            t.dtype()
        )));
    }
    if t.rank() != 1 || t.dims()[0] != num_features {
        return Err(FireError::ShapeMismatch(format!(
            "{op} {name} expected shape [{num_features}], got {}",
            t.shape()
        )));
    }
    if let Some(dev) = expected_dev {
        if t.device() != dev {
            return Err(FireError::DeviceMismatch(format!(
                "{op} {name} on {} differs from expected device {dev}",
                t.device()
            )));
        }
    }
    Ok(())
}

/// 3D Batch Normalization over `[N, C, D, H, W]` matching `torch.nn.BatchNorm3d`.
#[derive(Debug, Clone)]
pub struct BatchNorm3d {
    pub num_features: usize,
    pub eps: f64,
    pub momentum: f64,
    pub affine: bool,
    pub track_running_stats: bool,
    pub weight: Option<Tensor>,
    pub bias: Option<Tensor>,
    pub running_mean: Option<Tensor>,
    pub running_var: Option<Tensor>,
    pub num_batches_tracked: Option<Tensor>,
    training: bool,
}

impl BatchNorm3d {
    /// Creates a `BatchNorm3d` layer initialized to `weight=1`, `bias=0`, `running_mean=0`,
    /// `running_var=1`, and `num_batches_tracked=0` (`I64` scalar buffer).
    pub fn new(
        num_features: usize,
        eps: f64,
        momentum: f64,
        affine: bool,
        track_running_stats: bool,
        device: Device,
    ) -> FireResult<Self> {
        if num_features == 0 {
            return Err(FireError::InvalidArgument(
                "BatchNorm3d num_features must be > 0".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm3d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm3d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        let (weight, bias) = if affine {
            (
                Some(Tensor::ones(&[num_features], DType::F32, device)?.with_requires_grad(true)),
                Some(Tensor::zeros(&[num_features], DType::F32, device)?.with_requires_grad(true)),
            )
        } else {
            (None, None)
        };
        let (running_mean, running_var, num_batches_tracked) = if track_running_stats {
            (
                Some(Tensor::zeros(&[num_features], DType::F32, device)?),
                Some(Tensor::ones(&[num_features], DType::F32, device)?),
                Some(Tensor::zeros(&[], DType::I64, device)?),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            num_features,
            eps,
            momentum,
            affine,
            track_running_stats,
            weight,
            bias,
            running_mean,
            running_var,
            num_batches_tracked,
            training: true,
        })
    }

    /// Constructs a `BatchNorm3d` layer from explicit optional parameter and buffer tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        num_features: usize,
        weight: Option<Tensor>,
        bias: Option<Tensor>,
        running_mean: Option<Tensor>,
        running_var: Option<Tensor>,
        eps: f64,
        momentum: f64,
        training: bool,
    ) -> FireResult<Self> {
        if num_features == 0 {
            return Err(FireError::InvalidArgument(
                "BatchNorm3d num_features must be > 0".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm3d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm3d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        if running_mean.is_some() != running_var.is_some() {
            return Err(FireError::InvalidArgument(
                "BatchNorm3d running_mean and running_var must either both be Some or both be None"
                    .into(),
            ));
        }
        let expected_dev = weight
            .as_ref()
            .or(bias.as_ref())
            .or(running_mean.as_ref())
            .or(running_var.as_ref())
            .map(Tensor::device);
        if let Some(ref w) = weight {
            validate_1d_channel_tensor("BatchNorm3d", "weight", w, num_features, expected_dev)?;
        }
        if let Some(ref b) = bias {
            validate_1d_channel_tensor("BatchNorm3d", "bias", b, num_features, expected_dev)?;
        }
        if let Some(ref rm) = running_mean {
            validate_1d_channel_tensor(
                "BatchNorm3d",
                "running_mean",
                rm,
                num_features,
                expected_dev,
            )?;
        }
        if let Some(ref rv) = running_var {
            validate_1d_channel_tensor(
                "BatchNorm3d",
                "running_var",
                rv,
                num_features,
                expected_dev,
            )?;
        }
        let affine = weight.is_some() || bias.is_some();
        let track_running_stats = running_mean.is_some();
        let num_batches_tracked = if track_running_stats {
            let dev = expected_dev.unwrap_or(Device::Cpu);
            Some(Tensor::zeros(&[], DType::I64, dev)?)
        } else {
            None
        };
        Ok(Self {
            num_features,
            eps,
            momentum,
            affine,
            track_running_stats,
            weight,
            bias,
            running_mean: running_mean.map(|t| t.detach()),
            running_var: running_var.map(|t| t.detach()),
            num_batches_tracked,
            training,
        })
    }

    /// Applies 3D batch normalization to `x [N, C, D, H, W]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 5 || x.dims()[1] != self.num_features {
            return Err(FireError::ShapeMismatch(format!(
                "BatchNorm3d expects 5D [N, {}, D, H, W], got {}",
                self.num_features,
                x.shape()
            )));
        }
        let use_batch_stats = self.training || !self.track_running_stats;
        let out = x.batch_norm3d(
            self.running_mean.as_ref(),
            self.running_var.as_ref(),
            self.weight.as_ref(),
            self.bias.as_ref(),
            use_batch_stats,
            self.momentum,
            self.eps,
        )?;
        if self.training && self.track_running_stats {
            if let Some(ref nbt) = self.num_batches_tracked {
                if nbt.device() != Device::Meta {
                    no_grad(|| -> FireResult<()> {
                        let cur = nbt.to_i64_vec()?.first().copied().unwrap_or(0);
                        let next = Tensor::from_i64(&[cur.saturating_add(1)], &[], nbt.device())?;
                        nbt.copy_(&next)
                    })?;
                }
            }
        }
        Ok(out)
    }

    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    pub fn eval(&mut self) {
        self.training = false;
    }

    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut p = Vec::new();
        if let Some(ref w) = self.weight {
            p.push(w.clone());
        }
        if let Some(ref b) = self.bias {
            p.push(b.clone());
        }
        p
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = Vec::new();
        if let Some(ref w) = self.weight {
            p.push(("weight".to_string(), w.clone()));
        }
        if let Some(ref b) = self.bias {
            p.push(("bias".to_string(), b.clone()));
        }
        p
    }

    pub fn buffers(&self) -> Vec<Tensor> {
        self.named_buffers().into_iter().map(|(_, t)| t).collect()
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut b = Vec::new();
        if let Some(ref rm) = self.running_mean {
            b.push(("running_mean".to_string(), rm.clone()));
        }
        if let Some(ref rv) = self.running_var {
            b.push(("running_var".to_string(), rv.clone()));
        }
        if let Some(ref nbt) = self.num_batches_tracked {
            b.push(("num_batches_tracked".to_string(), nbt.clone()));
        }
        b
    }
}

impl Module for BatchNorm3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        BatchNorm3d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        BatchNorm3d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        BatchNorm3d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        BatchNorm3d::named_buffers(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(ref w) = self.weight {
            self.weight = Some(convert_tensor(w, device, dtype, true)?);
        }
        if let Some(ref b) = self.bias {
            self.bias = Some(convert_tensor(b, device, dtype, true)?);
        }
        if let Some(ref rm) = self.running_mean {
            self.running_mean = Some(convert_tensor(rm, device, dtype, false)?);
        }
        if let Some(ref rv) = self.running_var {
            self.running_var = Some(convert_tensor(rv, device, dtype, false)?);
        }
        // Keep `num_batches_tracked` as integer I64 when moving across devices.
        if let Some(ref nbt) = self.num_batches_tracked {
            self.num_batches_tracked = Some(convert_tensor(nbt, device, None, false)?);
        }
        Ok(())
    }
}

/// 3D Instance Normalization over `[N, C, D, H, W]` or `[C, D, H, W]` matching `torch.nn.InstanceNorm3d`.
#[derive(Debug, Clone)]
pub struct InstanceNorm3d {
    pub num_features: usize,
    pub eps: f64,
    pub momentum: f64,
    pub affine: bool,
    pub track_running_stats: bool,
    pub weight: Option<Tensor>,
    pub bias: Option<Tensor>,
    pub running_mean: Option<Tensor>,
    pub running_var: Option<Tensor>,
    training: bool,
}

impl InstanceNorm3d {
    /// Creates an `InstanceNorm3d` layer with configurable `affine` and `track_running_stats`.
    pub fn new(
        num_features: usize,
        eps: f64,
        momentum: f64,
        affine: bool,
        track_running_stats: bool,
        device: Device,
    ) -> FireResult<Self> {
        if num_features == 0 {
            return Err(FireError::InvalidArgument(
                "InstanceNorm3d num_features must be > 0".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "InstanceNorm3d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "InstanceNorm3d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        let (weight, bias) = if affine {
            (
                Some(Tensor::ones(&[num_features], DType::F32, device)?.with_requires_grad(true)),
                Some(Tensor::zeros(&[num_features], DType::F32, device)?.with_requires_grad(true)),
            )
        } else {
            (None, None)
        };
        let (running_mean, running_var) = if track_running_stats {
            (
                Some(Tensor::zeros(&[num_features], DType::F32, device)?),
                Some(Tensor::ones(&[num_features], DType::F32, device)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            num_features,
            eps,
            momentum,
            affine,
            track_running_stats,
            weight,
            bias,
            running_mean,
            running_var,
            training: true,
        })
    }

    /// Constructs an `InstanceNorm3d` layer from explicit optional parameter and buffer tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        num_features: usize,
        weight: Option<Tensor>,
        bias: Option<Tensor>,
        running_mean: Option<Tensor>,
        running_var: Option<Tensor>,
        eps: f64,
        momentum: f64,
        training: bool,
    ) -> FireResult<Self> {
        if num_features == 0 {
            return Err(FireError::InvalidArgument(
                "InstanceNorm3d num_features must be > 0".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "InstanceNorm3d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "InstanceNorm3d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        if running_mean.is_some() != running_var.is_some() {
            return Err(FireError::InvalidArgument(
                "InstanceNorm3d running_mean and running_var must either both be Some or both be None"
                    .into(),
            ));
        }
        let expected_dev = weight
            .as_ref()
            .or(bias.as_ref())
            .or(running_mean.as_ref())
            .or(running_var.as_ref())
            .map(Tensor::device);
        if let Some(ref w) = weight {
            validate_1d_channel_tensor("InstanceNorm3d", "weight", w, num_features, expected_dev)?;
        }
        if let Some(ref b) = bias {
            validate_1d_channel_tensor("InstanceNorm3d", "bias", b, num_features, expected_dev)?;
        }
        if let Some(ref rm) = running_mean {
            validate_1d_channel_tensor(
                "InstanceNorm3d",
                "running_mean",
                rm,
                num_features,
                expected_dev,
            )?;
        }
        if let Some(ref rv) = running_var {
            validate_1d_channel_tensor(
                "InstanceNorm3d",
                "running_var",
                rv,
                num_features,
                expected_dev,
            )?;
        }
        Ok(Self {
            num_features,
            eps,
            momentum,
            affine: weight.is_some() || bias.is_some(),
            track_running_stats: running_mean.is_some(),
            weight,
            bias,
            running_mean: running_mean.map(|t| t.detach()),
            running_var: running_var.map(|t| t.detach()),
            training,
        })
    }

    /// Applies 3D instance normalization to `[N, C, D, H, W]` or `[C, D, H, W]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let ch = match x.rank() {
            4 => x.dims()[0],
            5 => x.dims()[1],
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "InstanceNorm3d expects 4D [C, D, H, W] or 5D [N, C, D, H, W], got {}",
                    x.shape()
                )));
            }
        };
        if ch != self.num_features {
            return Err(FireError::ShapeMismatch(format!(
                "InstanceNorm3d expected C={}, got {}",
                self.num_features,
                x.shape()
            )));
        }
        let use_input_stats = self.training || !self.track_running_stats;
        x.instance_norm3d(
            self.running_mean.as_ref(),
            self.running_var.as_ref(),
            self.weight.as_ref(),
            self.bias.as_ref(),
            use_input_stats,
            self.momentum,
            self.eps,
        )
    }

    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    pub fn eval(&mut self) {
        self.training = false;
    }

    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut p = Vec::new();
        if let Some(ref w) = self.weight {
            p.push(w.clone());
        }
        if let Some(ref b) = self.bias {
            p.push(b.clone());
        }
        p
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = Vec::new();
        if let Some(ref w) = self.weight {
            p.push(("weight".to_string(), w.clone()));
        }
        if let Some(ref b) = self.bias {
            p.push(("bias".to_string(), b.clone()));
        }
        p
    }

    pub fn buffers(&self) -> Vec<Tensor> {
        self.named_buffers().into_iter().map(|(_, t)| t).collect()
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut b = Vec::new();
        if let Some(ref rm) = self.running_mean {
            b.push(("running_mean".to_string(), rm.clone()));
        }
        if let Some(ref rv) = self.running_var {
            b.push(("running_var".to_string(), rv.clone()));
        }
        b
    }
}

impl Module for InstanceNorm3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        InstanceNorm3d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        InstanceNorm3d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        InstanceNorm3d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        InstanceNorm3d::named_buffers(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(ref w) = self.weight {
            self.weight = Some(convert_tensor(w, device, dtype, true)?);
        }
        if let Some(ref b) = self.bias {
            self.bias = Some(convert_tensor(b, device, dtype, true)?);
        }
        if let Some(ref rm) = self.running_mean {
            self.running_mean = Some(convert_tensor(rm, device, dtype, false)?);
        }
        if let Some(ref rv) = self.running_var {
            self.running_var = Some(convert_tensor(rv, device, dtype, false)?);
        }
        Ok(())
    }
}

/// Local Response Normalization across neighboring channels matching `torch.nn.LocalResponseNorm`.
#[derive(Debug, Clone)]
pub struct LocalResponseNorm {
    pub size: usize,
    pub alpha: f64,
    pub beta: f64,
    pub k: f64,
    training: bool,
}

impl LocalResponseNorm {
    /// Creates a `LocalResponseNorm` layer with window `size > 0`, `alpha`, `beta`, and `k`.
    pub fn new(size: usize, alpha: f64, beta: f64, k: f64) -> FireResult<Self> {
        if size == 0 {
            return Err(FireError::InvalidArgument(
                "LocalResponseNorm size must be > 0".into(),
            ));
        }
        if !alpha.is_finite() || !beta.is_finite() || !k.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "LocalResponseNorm alpha ({alpha}), beta ({beta}), k ({k}) must be finite"
            )));
        }
        Ok(Self {
            size,
            alpha,
            beta,
            k,
            training: true,
        })
    }

    /// Applies local response normalization to `x` (`rank >= 3`).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.local_response_norm(self.size, self.alpha, self.beta, self.k)
    }
}

impl Module for LocalResponseNorm {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LocalResponseNorm::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Channel shuffle layer matching `torch.nn.ChannelShuffle`.
#[derive(Debug, Clone)]
pub struct ChannelShuffle {
    pub groups: usize,
    training: bool,
}

impl ChannelShuffle {
    /// Creates a `ChannelShuffle` module with `groups > 0`.
    pub fn new(groups: usize) -> FireResult<Self> {
        if groups == 0 {
            return Err(FireError::InvalidArgument(
                "ChannelShuffle groups must be > 0".into(),
            ));
        }
        Ok(Self {
            groups,
            training: true,
        })
    }

    /// Shuffles channels along dim 1 into `self.groups` interleaved groups.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.channel_shuffle(self.groups)
    }
}

impl Module for ChannelShuffle {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ChannelShuffle::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Bilinear transformation `y = x1^T A x2 + b` matching `torch.nn.Bilinear`.
#[derive(Debug, Clone)]
pub struct Bilinear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub in1_features: usize,
    pub in2_features: usize,
    pub out_features: usize,
    training: bool,
}

impl Bilinear {
    /// Creates a `Bilinear` layer with PyTorch uniform `[-1/sqrt(in1_features), 1/sqrt(in1_features)]`
    /// initialization for `weight [out, in1, in2]` and optional `bias [out]`.
    pub fn new(
        in1_features: usize,
        in2_features: usize,
        out_features: usize,
        bias: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if in1_features == 0 || in2_features == 0 || out_features == 0 {
            return Err(FireError::InvalidArgument(format!(
                "Bilinear dimensions must be > 0, got in1={in1_features}, in2={in2_features}, out={out_features}"
            )));
        }
        let mut rng = Generator::new(seed);
        let bound = 1.0 / (in1_features as f32).sqrt();
        let w_numel = out_features
            .checked_mul(in1_features)
            .and_then(|v| v.checked_mul(in2_features))
            .ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "Bilinear weight size overflow: {out_features} * {in1_features} * {in2_features}"
                ))
            })?;
        let weight = if device == Device::Meta {
            Tensor::zeros(
                &[out_features, in1_features, in2_features],
                DType::F32,
                device,
            )?
            .with_requires_grad(true)
        } else {
            let mut vals = Vec::with_capacity(w_numel);
            for _ in 0..w_numel {
                vals.push(rng.next_uniform_f32(-bound, bound));
            }
            Tensor::from_f32(&vals, &[out_features, in1_features, in2_features], device)?
                .with_requires_grad(true)
        };
        let bias_tensor = if bias {
            let b = if device == Device::Meta {
                Tensor::zeros(&[out_features], DType::F32, device)?.with_requires_grad(true)
            } else {
                let mut vals = Vec::with_capacity(out_features);
                for _ in 0..out_features {
                    vals.push(rng.next_uniform_f32(-bound, bound));
                }
                Tensor::from_f32(&vals, &[out_features], device)?.with_requires_grad(true)
            };
            Some(b)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias: bias_tensor,
            in1_features,
            in2_features,
            out_features,
            training: true,
        })
    }

    /// Constructs a `Bilinear` layer from explicit `weight [out, in1, in2]` and optional `bias [out]`.
    pub fn from_tensors(weight: Tensor, bias: Option<Tensor>) -> FireResult<Self> {
        if !weight.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Bilinear weight requires floating-point dtype, got {}",
                weight.dtype()
            )));
        }
        if weight.rank() != 3 || weight.dims().contains(&0) {
            return Err(FireError::ShapeMismatch(format!(
                "Bilinear weight must be non-empty 3D [out, in1, in2], got {}",
                weight.shape()
            )));
        }
        let out_features = weight.dims()[0];
        let in1_features = weight.dims()[1];
        let in2_features = weight.dims()[2];
        if let Some(ref b) = bias {
            if b.rank() != 1 || b.dims()[0] != out_features {
                return Err(FireError::ShapeMismatch(format!(
                    "Bilinear bias expected shape [{out_features}], got {}",
                    b.shape()
                )));
            }
            if b.device() != weight.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "Bilinear bias device {} differs from weight device {}",
                    b.device(),
                    weight.device()
                )));
            }
            if b.dtype() != weight.dtype() {
                return Err(FireError::DTypeMismatch(format!(
                    "Bilinear bias dtype {} differs from weight dtype {}",
                    b.dtype(),
                    weight.dtype()
                )));
            }
        }
        Ok(Self {
            weight,
            bias,
            in1_features,
            in2_features,
            out_features,
            training: true,
        })
    }

    /// Computes bilinear transformation `x1.bilinear(x2, &self.weight, self.bias.as_ref())`.
    pub fn forward(&self, x1: &Tensor, x2: &Tensor) -> FireResult<Tensor> {
        x1.bilinear(x2, &self.weight, self.bias.as_ref())
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut p = vec![self.weight.clone()];
        if let Some(ref b) = self.bias {
            p.push(b.clone());
        }
        p
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![("weight".to_string(), self.weight.clone())];
        if let Some(ref b) = self.bias {
            p.push(("bias".to_string(), b.clone()));
        }
        p
    }

    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    pub fn eval(&mut self) {
        self.training = false;
    }

    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }
}

impl Module for Bilinear {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "Bilinear requires (x1, x2); call Bilinear::forward(&x1, &x2)".into(),
        ))
    }

    fn parameters(&self) -> Vec<Tensor> {
        Bilinear::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Bilinear::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight = convert_tensor(&self.weight, device, dtype, true)?;
        if let Some(ref b) = self.bias {
            self.bias = Some(convert_tensor(b, device, dtype, true)?);
        }
        Ok(())
    }
}

/// Flattens a contiguous range of dims `[start_dim, end_dim]` matching `torch.nn.Flatten`.
#[derive(Debug, Clone)]
pub struct Flatten {
    pub start_dim: isize,
    pub end_dim: isize,
    training: bool,
}

impl Flatten {
    /// Creates a `Flatten` module over `[start_dim, end_dim]` (defaults: `1`, `-1`).
    pub fn new(start_dim: isize, end_dim: isize) -> Self {
        Self {
            start_dim,
            end_dim,
            training: true,
        }
    }

    /// Flattens `x` along `[self.start_dim, self.end_dim]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.flatten(self.start_dim, self.end_dim)
    }
}

impl Default for Flatten {
    fn default() -> Self {
        Self::new(1, -1)
    }
}

impl Module for Flatten {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Flatten::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Expands a single dimension `dim` into `unflattened_size` matching `torch.nn.Unflatten`.
#[derive(Debug, Clone)]
pub struct Unflatten {
    pub dim: isize,
    pub unflattened_size: Vec<usize>,
    training: bool,
}

impl Unflatten {
    /// Creates an `Unflatten` module expanding dimension `dim` into `unflattened_size`.
    pub fn new(dim: isize, unflattened_size: Vec<usize>) -> FireResult<Self> {
        if unflattened_size.is_empty() {
            return Err(FireError::InvalidArgument(
                "Unflatten unflattened_size must be non-empty".into(),
            ));
        }
        Ok(Self {
            dim,
            unflattened_size,
            training: true,
        })
    }

    /// Reshapes dimension `self.dim` of `x` into `self.unflattened_size`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() == 0 {
            return Err(FireError::ShapeMismatch(
                "Unflatten cannot be applied to a 0-dim scalar tensor".into(),
            ));
        }
        let d = x.shape().resolve_dim(self.dim)?;
        let mut prod = 1usize;
        for &sz in &self.unflattened_size {
            prod = prod.checked_mul(sz).ok_or_else(|| {
                FireError::InvalidArgument("Unflatten unflattened_size product overflow".into())
            })?;
        }
        let target_dim = x.dims()[d];
        if prod != target_dim {
            return Err(FireError::ShapeMismatch(format!(
                "Unflatten: unflattened_size {:?} (product {prod}) does not match dim {d} size {target_dim}",
                self.unflattened_size
            )));
        }
        let mut new_dims = Vec::with_capacity(x.rank() - 1 + self.unflattened_size.len());
        new_dims.extend_from_slice(&x.dims()[..d]);
        new_dims.extend_from_slice(&self.unflattened_size);
        new_dims.extend_from_slice(&x.dims()[d + 1..]);
        x.reshape(&new_dims)
    }
}

impl Module for Unflatten {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Unflatten::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Placeholder identity operator returning its input unchanged, matching `torch.nn.Identity`.
#[derive(Debug, Clone)]
pub struct Identity {
    training: bool,
}

impl Identity {
    /// Creates an `Identity` module.
    pub fn new() -> Self {
        Self { training: true }
    }

    /// Returns a cheap handle clone of `x` preserving autograd.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(x.clone())
    }
}

impl Default for Identity {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Identity {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Identity::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}
