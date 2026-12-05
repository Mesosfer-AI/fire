//! Convolutional (`Conv1d`, `Conv2d`) and channel/group normalization (`BatchNorm2d`, `GroupNorm`)
//! layers with exact PyTorch forward, running-statistics, and backward semantics.

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

use crate::init::{calculate_fan_in_and_fan_out, kaiming_uniform_, uniform_};
use crate::module::{convert_tensor, Module};

/// 1D convolution layer over `[N, C_in, L]` inputs matching `torch.nn.Conv1d`.
#[derive(Debug, Clone)]
pub struct Conv1d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
}

impl Conv1d {
    /// Creates a `Conv1d` layer with PyTorch default Kaiming-uniform (`a = sqrt(5)`) weight
    /// initialization and `U(-1/sqrt(fan_in), 1/sqrt(fan_in))` bias initialization.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: usize,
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
        if in_channels == 0 || out_channels == 0 || kernel_size == 0 {
            return Err(FireError::InvalidArgument(format!(
                "Conv1d requires in_channels, out_channels, kernel_size > 0, got ({in_channels}, {out_channels}, {kernel_size})"
            )));
        }
        if stride == 0 || dilation == 0 || groups == 0 {
            return Err(FireError::InvalidArgument(format!(
                "Conv1d requires stride, dilation, groups > 0, got stride={stride}, dilation={dilation}, groups={groups}"
            )));
        }
        if !in_channels.is_multiple_of(groups) || !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "Conv1d in_channels ({in_channels}) and out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }

        let mut rng = Generator::new(seed);
        let weight = Tensor::zeros(
            &[out_channels, in_channels / groups, kernel_size],
            DType::F32,
            device,
        )?
        .with_requires_grad(true);
        kaiming_uniform_(&weight, 5.0_f32.sqrt(), false, &mut rng)?;

        let bias_tensor = if bias {
            let b = Tensor::zeros(&[out_channels], DType::F32, device)?.with_requires_grad(true);
            let (fan_in, _) = calculate_fan_in_and_fan_out(&weight)?;
            let bound = 1.0 / (fan_in as f32).sqrt();
            uniform_(&b, -bound, bound, &mut rng)?;
            Some(b)
        } else {
            None
        };

        Ok(Self {
            weight,
            bias: bias_tensor,
            stride,
            padding,
            dilation,
            groups,
        })
    }

    /// Constructs a `Conv1d` layer from pre-existing `weight [C_out, C_in/groups, K]` and optional `bias [C_out]`.
    pub fn from_weights(
        weight: Tensor,
        bias: Option<Tensor>,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> FireResult<Self> {
        if weight.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "Conv1d weight must be 3D [C_out, C_in/groups, K], got {}",
                weight.shape()
            )));
        }
        let dims = weight.dims();
        if dims[0] == 0 || dims[1] == 0 || dims[2] == 0 {
            return Err(FireError::InvalidArgument(format!(
                "Conv1d weight dimensions must be > 0, got {}",
                weight.shape()
            )));
        }
        if stride == 0 || dilation == 0 || groups == 0 {
            return Err(FireError::InvalidArgument(format!(
                "Conv1d requires stride, dilation, groups > 0, got stride={stride}, dilation={dilation}, groups={groups}"
            )));
        }
        if !dims[0].is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "Conv1d out_channels ({}) must be divisible by groups ({groups})",
                dims[0]
            )));
        }
        if let Some(ref b) = bias {
            if b.rank() != 1 || b.dims()[0] != dims[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "Conv1d bias expected shape [{}], got {}",
                    dims[0],
                    b.shape()
                )));
            }
            if b.device() != weight.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "Conv1d bias device {} differs from weight device {}",
                    b.device(),
                    weight.device()
                )));
            }
            if b.dtype() != weight.dtype() {
                return Err(FireError::DTypeMismatch(format!(
                    "Conv1d bias dtype {} differs from weight dtype {}",
                    b.dtype(),
                    weight.dtype()
                )));
            }
        }
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
        })
    }

    /// Runs 1D convolution on `x [N, C_in, L]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.conv1d(
            &self.weight,
            self.bias.as_ref(),
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
    }

    /// Moves weight and optional bias to `dev`, preserving `requires_grad`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        let weight = convert_tensor(&self.weight, Some(dev), None, true)?;
        let bias = match &self.bias {
            Some(b) => Some(convert_tensor(b, Some(dev), None, true)?),
            None => None,
        };
        Ok(Self {
            weight,
            bias,
            stride: self.stride,
            padding: self.padding,
            dilation: self.dilation,
            groups: self.groups,
        })
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut params = Vec::with_capacity(2);
        params.push(self.weight.clone());
        if let Some(ref b) = self.bias {
            params.push(b.clone());
        }
        params
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut params = Vec::with_capacity(2);
        params.push(("weight".to_string(), self.weight.clone()));
        if let Some(ref b) = self.bias {
            params.push(("bias".to_string(), b.clone()));
        }
        params
    }
}

impl Module for Conv1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Conv1d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Conv1d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Conv1d::named_parameters(self)
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight = convert_tensor(&self.weight, device, dtype, true)?;
        if let Some(ref b) = self.bias {
            self.bias = Some(convert_tensor(b, device, dtype, true)?);
        }
        Ok(())
    }
}

/// 2D convolution layer over `[N, C_in, H, W]` inputs matching `torch.nn.Conv2d`.
#[derive(Debug, Clone)]
pub struct Conv2d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
}

impl Conv2d {
    /// Creates a `Conv2d` layer with PyTorch default Kaiming-uniform (`a = sqrt(5)`) weight
    /// initialization and `U(-1/sqrt(fan_in), 1/sqrt(fan_in))` bias initialization.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: usize,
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
        if in_channels == 0 || out_channels == 0 || kernel_size[0] == 0 || kernel_size[1] == 0 {
            return Err(FireError::InvalidArgument(format!(
                "Conv2d requires in_channels, out_channels, kernel_size > 0, got ({in_channels}, {out_channels}, {kernel_size:?})"
            )));
        }
        if stride[0] == 0 || stride[1] == 0 || dilation[0] == 0 || dilation[1] == 0 || groups == 0 {
            return Err(FireError::InvalidArgument(format!(
                "Conv2d requires stride, dilation, groups > 0, got stride={stride:?}, dilation={dilation:?}, groups={groups}"
            )));
        }
        if !in_channels.is_multiple_of(groups) || !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "Conv2d in_channels ({in_channels}) and out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }

        let mut rng = Generator::new(seed);
        let weight = Tensor::zeros(
            &[
                out_channels,
                in_channels / groups,
                kernel_size[0],
                kernel_size[1],
            ],
            DType::F32,
            device,
        )?
        .with_requires_grad(true);
        kaiming_uniform_(&weight, 5.0_f32.sqrt(), false, &mut rng)?;

        let bias_tensor = if bias {
            let b = Tensor::zeros(&[out_channels], DType::F32, device)?.with_requires_grad(true);
            let (fan_in, _) = calculate_fan_in_and_fan_out(&weight)?;
            let bound = 1.0 / (fan_in as f32).sqrt();
            uniform_(&b, -bound, bound, &mut rng)?;
            Some(b)
        } else {
            None
        };

        Ok(Self {
            weight,
            bias: bias_tensor,
            stride,
            padding,
            dilation,
            groups,
        })
    }

    /// Constructs a `Conv2d` layer from pre-existing `weight [C_out, C_in/groups, KH, KW]` and optional `bias [C_out]`.
    pub fn from_weights(
        weight: Tensor,
        bias: Option<Tensor>,
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> FireResult<Self> {
        if weight.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "Conv2d weight must be 4D [C_out, C_in/groups, KH, KW], got {}",
                weight.shape()
            )));
        }
        let dims = weight.dims();
        if dims[0] == 0 || dims[1] == 0 || dims[2] == 0 || dims[3] == 0 {
            return Err(FireError::InvalidArgument(format!(
                "Conv2d weight dimensions must be > 0, got {}",
                weight.shape()
            )));
        }
        if stride[0] == 0 || stride[1] == 0 || dilation[0] == 0 || dilation[1] == 0 || groups == 0 {
            return Err(FireError::InvalidArgument(format!(
                "Conv2d requires stride, dilation, groups > 0, got stride={stride:?}, dilation={dilation:?}, groups={groups}"
            )));
        }
        if !dims[0].is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "Conv2d out_channels ({}) must be divisible by groups ({groups})",
                dims[0]
            )));
        }
        if let Some(ref b) = bias {
            if b.rank() != 1 || b.dims()[0] != dims[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "Conv2d bias expected shape [{}], got {}",
                    dims[0],
                    b.shape()
                )));
            }
            if b.device() != weight.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "Conv2d bias device {} differs from weight device {}",
                    b.device(),
                    weight.device()
                )));
            }
            if b.dtype() != weight.dtype() {
                return Err(FireError::DTypeMismatch(format!(
                    "Conv2d bias dtype {} differs from weight dtype {}",
                    b.dtype(),
                    weight.dtype()
                )));
            }
        }
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
        })
    }

    /// Runs 2D convolution on `x [N, C_in, H, W]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.conv2d(
            &self.weight,
            self.bias.as_ref(),
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
    }

    /// Moves weight and optional bias to `dev`, preserving `requires_grad`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        let weight = convert_tensor(&self.weight, Some(dev), None, true)?;
        let bias = match &self.bias {
            Some(b) => Some(convert_tensor(b, Some(dev), None, true)?),
            None => None,
        };
        Ok(Self {
            weight,
            bias,
            stride: self.stride,
            padding: self.padding,
            dilation: self.dilation,
            groups: self.groups,
        })
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut params = Vec::with_capacity(2);
        params.push(self.weight.clone());
        if let Some(ref b) = self.bias {
            params.push(b.clone());
        }
        params
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut params = Vec::with_capacity(2);
        params.push(("weight".to_string(), self.weight.clone()));
        if let Some(ref b) = self.bias {
            params.push(("bias".to_string(), b.clone()));
        }
        params
    }
}

impl Module for Conv2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Conv2d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Conv2d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Conv2d::named_parameters(self)
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight = convert_tensor(&self.weight, device, dtype, true)?;
        if let Some(ref b) = self.bias {
            self.bias = Some(convert_tensor(b, device, dtype, true)?);
        }
        Ok(())
    }
}

/// Functional 2D Batch Normalization matching `torch.nn.functional.batch_norm`.
///
/// - **Training mode:** normalizes using batch per-channel mean and biased variance (`correction=0`)
///   over `[N, H, W]`, and updates `running_mean` / `running_var` in place under `no_grad` using the
///   unbiased Bessel-corrected variance `biased_var * (m / (m - 1))`.
/// - **Evaluation mode:** normalizes using `running_mean` and `running_var` without modifying them.
#[allow(clippy::too_many_arguments)]
pub fn batch_norm2d_fn(
    x: &Tensor,
    running_mean: &Tensor,
    running_var: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    training: bool,
    momentum: f32,
    eps: f32,
) -> FireResult<Tensor> {
    if x.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "batch_norm2d_fn expects 4D input [N, C, H, W], got {}",
            x.shape()
        )));
    }
    if !x.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "batch_norm2d_fn requires floating-point input, got {}",
            x.dtype()
        )));
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "batch_norm2d_fn eps must be finite and >= 0, got {eps}"
        )));
    }
    if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
        return Err(FireError::InvalidArgument(format!(
            "batch_norm2d_fn momentum must be in [0.0, 1.0], got {momentum}"
        )));
    }

    let x_dtype = x.dtype();
    let acc_dtype = norm_acc_dtype(x_dtype);
    let (n, c, h, w) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
    validate_norm_channel_tensor(
        "batch_norm2d_fn",
        "running_mean",
        running_mean,
        c,
        x,
        acc_dtype,
    )?;
    validate_norm_channel_tensor(
        "batch_norm2d_fn",
        "running_var",
        running_var,
        c,
        x,
        acc_dtype,
    )?;
    if let Some(wt) = weight {
        validate_norm_channel_tensor("batch_norm2d_fn", "weight", wt, c, x, acc_dtype)?;
    }
    if let Some(bi) = bias {
        validate_norm_channel_tensor("batch_norm2d_fn", "bias", bi, c, x, acc_dtype)?;
    }

    let m = n.saturating_mul(h).saturating_mul(w);
    if training && (m <= 1 || c == 0) {
        return Err(FireError::InvalidArgument(format!(
            "batch_norm2d_fn requires N*H*W > 1 and C > 0 during training, got shape {}",
            x.shape()
        )));
    }
    if x.numel() == 0 {
        return Ok(x.clone());
    }

    let x_acc = cast_for_norm(x, acc_dtype)?;
    let eps_t = Tensor::full_with_dtype(&[1], f64::from(eps), acc_dtype, x.device())?;

    let (mean_4d, invstd_4d) = if training {
        let x_ch = x_acc.permute(&[1, 0, 2, 3])?.reshape(&[c, m])?;
        let mean_c = x_ch.mean_dim(1, false)?;
        let centered = x_ch.sub(&mean_c.unsqueeze(1)?)?;
        let biased_var_c = centered.mul(&centered)?.mean_dim(1, false)?;

        no_grad(|| -> FireResult<()> {
            let mean_det = mean_c.detach();
            let var_det = biased_var_c.detach();
            let bessel = (m as f64) / ((m - 1) as f64);
            let bessel_t = Tensor::full_with_dtype(&[1], bessel, acc_dtype, var_det.device())?;
            let unbiased_var = var_det.mul(&bessel_t)?;

            let rm_acc = cast_for_norm(&running_mean.detach(), acc_dtype)?;
            let rv_acc = cast_for_norm(&running_var.detach(), acc_dtype)?;
            let mom_t = Tensor::full_with_dtype(
                &[1],
                f64::from(momentum),
                acc_dtype,
                running_mean.device(),
            )?;
            let keep_t = Tensor::full_with_dtype(
                &[1],
                1.0 - f64::from(momentum),
                acc_dtype,
                running_mean.device(),
            )?;

            let next_mean = rm_acc.mul(&keep_t)?.add(&mean_det.mul(&mom_t)?)?;
            let next_var = rv_acc.mul(&keep_t)?.add(&unbiased_var.mul(&mom_t)?)?;

            let next_mean_dst = cast_for_norm(&next_mean, running_mean.dtype())?;
            let next_var_dst = cast_for_norm(&next_var, running_var.dtype())?;
            running_mean.copy_(&next_mean_dst)?;
            running_var.copy_(&next_var_dst)?;
            Ok(())
        })?;

        let invstd_c = biased_var_c.add(&eps_t)?.rsqrt()?;
        (
            mean_c.reshape(&[1, c, 1, 1])?,
            invstd_c.reshape(&[1, c, 1, 1])?,
        )
    } else {
        let rm_acc = cast_for_norm(&running_mean.detach(), acc_dtype)?;
        let rv_acc = cast_for_norm(&running_var.detach(), acc_dtype)?;
        let mean_4d = rm_acc.reshape(&[1, c, 1, 1])?;
        let invstd_4d = rv_acc.add(&eps_t)?.rsqrt()?.reshape(&[1, c, 1, 1])?;
        (mean_4d, invstd_4d)
    };

    let mut out = x_acc.sub(&mean_4d)?.mul(&invstd_4d)?;
    if let Some(wt) = weight {
        let wt_acc = cast_for_norm(wt, acc_dtype)?;
        out = out.mul(&wt_acc.reshape(&[1, c, 1, 1])?)?;
    }
    if let Some(bi) = bias {
        let bi_acc = cast_for_norm(bi, acc_dtype)?;
        out = out.add(&bi_acc.reshape(&[1, c, 1, 1])?)?;
    }
    cast_for_norm(&out, x_dtype)
}

/// 2D Batch Normalization layer matching `torch.nn.BatchNorm2d`.
#[derive(Debug, Clone)]
pub struct BatchNorm2d {
    pub weight: Tensor,
    pub bias: Tensor,
    pub running_mean: Tensor,
    pub running_var: Tensor,
    pub momentum: f32,
    pub eps: f32,
    training: bool,
}

impl BatchNorm2d {
    /// Creates a `BatchNorm2d` layer for `num_features` channels initialized to `weight=1`,
    /// `bias=0`, `running_mean=0`, `running_var=1` in training mode.
    pub fn new(num_features: usize, eps: f32, momentum: f32, device: Device) -> FireResult<Self> {
        if num_features == 0 {
            return Err(FireError::InvalidArgument(
                "BatchNorm2d num_features must be > 0".to_string(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm2d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm2d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        let weight = Tensor::ones(&[num_features], DType::F32, device)?.with_requires_grad(true);
        let bias = Tensor::zeros(&[num_features], DType::F32, device)?.with_requires_grad(true);
        let running_mean = Tensor::zeros(&[num_features], DType::F32, device)?;
        let running_var = Tensor::ones(&[num_features], DType::F32, device)?;
        Ok(Self {
            weight,
            bias,
            running_mean,
            running_var,
            momentum,
            eps,
            training: true,
        })
    }

    /// Constructs a `BatchNorm2d` layer from explicit parameter and running-buffer tensors.
    pub fn from_parts(
        weight: Tensor,
        bias: Tensor,
        running_mean: Tensor,
        running_var: Tensor,
        eps: f32,
        momentum: f32,
        training: bool,
    ) -> FireResult<Self> {
        if weight.rank() != 1 || weight.dims()[0] == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "BatchNorm2d weight must be non-empty 1D [C], got {}",
                weight.shape()
            )));
        }
        if !weight.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "BatchNorm2d requires floating-point tensors, got {}",
                weight.dtype()
            )));
        }
        let c = weight.dims()[0];
        validate_channel_tensor("BatchNorm2d", "bias", &bias, c, &weight)?;
        validate_channel_tensor("BatchNorm2d", "running_mean", &running_mean, c, &weight)?;
        validate_channel_tensor("BatchNorm2d", "running_var", &running_var, c, &weight)?;
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm2d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm2d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        Ok(Self {
            weight,
            bias,
            running_mean: running_mean.detach(),
            running_var: running_var.detach(),
            momentum,
            eps,
            training,
        })
    }

    #[inline]
    pub fn num_features(&self) -> usize {
        self.weight.dims()[0]
    }

    /// Applies 2D batch normalization to `x [N, C, H, W]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        batch_norm2d_fn(
            x,
            &self.running_mean,
            &self.running_var,
            Some(&self.weight),
            Some(&self.bias),
            self.training,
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

    /// Moves parameters and running buffers to `dev`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        Ok(Self {
            weight: convert_tensor(&self.weight, Some(dev), None, true)?,
            bias: convert_tensor(&self.bias, Some(dev), None, true)?,
            running_mean: convert_tensor(&self.running_mean, Some(dev), None, false)?,
            running_var: convert_tensor(&self.running_var, Some(dev), None, false)?,
            momentum: self.momentum,
            eps: self.eps,
            training: self.training,
        })
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.bias.clone()]
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![
            ("weight".to_string(), self.weight.clone()),
            ("bias".to_string(), self.bias.clone()),
        ]
    }

    pub fn buffers(&self) -> Vec<Tensor> {
        vec![self.running_mean.clone(), self.running_var.clone()]
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![
            ("running_mean".to_string(), self.running_mean.clone()),
            ("running_var".to_string(), self.running_var.clone()),
        ]
    }
}

impl Module for BatchNorm2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        BatchNorm2d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        BatchNorm2d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        BatchNorm2d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        BatchNorm2d::named_buffers(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight = convert_tensor(&self.weight, device, dtype, true)?;
        self.bias = convert_tensor(&self.bias, device, dtype, true)?;
        self.running_mean = convert_tensor(&self.running_mean, device, dtype, false)?;
        self.running_var = convert_tensor(&self.running_var, device, dtype, false)?;
        Ok(())
    }
}

/// Functional Group Normalization matching `torch.nn.functional.group_norm`.
///
/// Reshapes `[N, C, ...]` into `[N, G, (C / G) * spatial]`, normalizes along the last axis
/// with biased variance (`correction=0`) + `eps`, reshapes back, and applies optional
/// per-channel `weight` and `bias`.
pub fn group_norm_fn(
    x: &Tensor,
    num_groups: usize,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f32,
) -> FireResult<Tensor> {
    if x.rank() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "group_norm_fn expects rank >= 2 input [N, C, ...], got {}",
            x.shape()
        )));
    }
    if !x.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "group_norm_fn requires floating-point input, got {}",
            x.dtype()
        )));
    }
    if num_groups == 0 {
        return Err(FireError::InvalidArgument(
            "group_norm_fn num_groups must be > 0".to_string(),
        ));
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "group_norm_fn eps must be finite and >= 0, got {eps}"
        )));
    }

    let x_dtype = x.dtype();
    let acc_dtype = norm_acc_dtype(x_dtype);
    let n = x.dims()[0];
    let c = x.dims()[1];
    if c == 0 || !c.is_multiple_of(num_groups) {
        return Err(FireError::InvalidArgument(format!(
            "group_norm_fn num_channels ({c}) must be > 0 and divisible by num_groups ({num_groups})"
        )));
    }
    if let Some(wt) = weight {
        validate_norm_channel_tensor("group_norm_fn", "weight", wt, c, x, acc_dtype)?;
    }
    if let Some(bi) = bias {
        validate_norm_channel_tensor("group_norm_fn", "bias", bi, c, x, acc_dtype)?;
    }
    if x.numel() == 0 {
        return Ok(x.clone());
    }

    let spatial: usize = x.dims()[2..].iter().copied().product();
    let group_elems = (c / num_groups) * spatial;

    let x_acc = cast_for_norm(x, acc_dtype)?;
    let x_grouped = x_acc.reshape(&[n, num_groups, group_elems])?;
    let mean = x_grouped.mean_dim(2, true)?;
    let centered = x_grouped.sub(&mean)?;
    let var = centered.mul(&centered)?.mean_dim(2, true)?;
    let eps_t = Tensor::full_with_dtype(&[1], f64::from(eps), acc_dtype, x.device())?;
    let invstd = var.add(&eps_t)?.rsqrt()?;
    let mut out = centered.mul(&invstd)?.reshape(x.dims())?;

    if weight.is_some() || bias.is_some() {
        let mut affine_dims = vec![1usize; x.rank()];
        affine_dims[1] = c;
        if let Some(wt) = weight {
            let wt_acc = cast_for_norm(wt, acc_dtype)?;
            out = out.mul(&wt_acc.reshape(&affine_dims)?)?;
        }
        if let Some(bi) = bias {
            let bi_acc = cast_for_norm(bi, acc_dtype)?;
            out = out.add(&bi_acc.reshape(&affine_dims)?)?;
        }
    }
    cast_for_norm(&out, x_dtype)
}

/// Group Normalization layer matching `torch.nn.GroupNorm`.
#[derive(Debug, Clone)]
pub struct GroupNorm {
    pub num_groups: usize,
    pub num_channels: usize,
    pub weight: Tensor,
    pub bias: Tensor,
    pub eps: f32,
}

impl GroupNorm {
    /// Creates a `GroupNorm` layer splitting `num_channels` into `num_groups` groups,
    /// with `weight` initialized to ones and `bias` initialized to zeros.
    pub fn new(
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        device: Device,
    ) -> FireResult<Self> {
        if num_groups == 0 || num_channels == 0 || !num_channels.is_multiple_of(num_groups) {
            return Err(FireError::InvalidArgument(format!(
                "GroupNorm requires num_groups > 0, num_channels > 0, and num_channels % num_groups == 0 (got num_groups={num_groups}, num_channels={num_channels})"
            )));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "GroupNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        let weight = Tensor::ones(&[num_channels], DType::F32, device)?.with_requires_grad(true);
        let bias = Tensor::zeros(&[num_channels], DType::F32, device)?.with_requires_grad(true);
        Ok(Self {
            num_groups,
            num_channels,
            weight,
            bias,
            eps,
        })
    }

    /// Constructs a `GroupNorm` layer from `num_groups`, 1D `weight [C]`, 1D `bias [C]`, and `eps`.
    pub fn from_parts(
        num_groups: usize,
        weight: Tensor,
        bias: Tensor,
        eps: f32,
    ) -> FireResult<Self> {
        if weight.rank() != 1 || weight.dims()[0] == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "GroupNorm weight must be non-empty 1D [C], got {}",
                weight.shape()
            )));
        }
        if !weight.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "GroupNorm requires floating-point tensors, got {}",
                weight.dtype()
            )));
        }
        let num_channels = weight.dims()[0];
        if num_groups == 0 || !num_channels.is_multiple_of(num_groups) {
            return Err(FireError::InvalidArgument(format!(
                "GroupNorm num_channels ({num_channels}) must be divisible by num_groups ({num_groups}) > 0"
            )));
        }
        validate_channel_tensor("GroupNorm", "bias", &bias, num_channels, &weight)?;
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "GroupNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        Ok(Self {
            num_groups,
            num_channels,
            weight,
            bias,
            eps,
        })
    }

    /// Applies GroupNorm to `x [N, num_channels, ...]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() < 2 || x.dims()[1] != self.num_channels {
            return Err(FireError::ShapeMismatch(format!(
                "GroupNorm expected [N, {}, ...], got {}",
                self.num_channels,
                x.shape()
            )));
        }
        group_norm_fn(
            x,
            self.num_groups,
            Some(&self.weight),
            Some(&self.bias),
            self.eps,
        )
    }

    /// Moves weight and bias to `dev`, preserving `requires_grad`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        Ok(Self {
            num_groups: self.num_groups,
            num_channels: self.num_channels,
            weight: convert_tensor(&self.weight, Some(dev), None, true)?,
            bias: convert_tensor(&self.bias, Some(dev), None, true)?,
            eps: self.eps,
        })
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.bias.clone()]
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![
            ("weight".to_string(), self.weight.clone()),
            ("bias".to_string(), self.bias.clone()),
        ]
    }
}

impl Module for GroupNorm {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        GroupNorm::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        GroupNorm::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        GroupNorm::named_parameters(self)
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight = convert_tensor(&self.weight, device, dtype, true)?;
        self.bias = convert_tensor(&self.bias, device, dtype, true)?;
        Ok(())
    }
}

#[inline]
fn norm_acc_dtype(x_dtype: DType) -> DType {
    match x_dtype {
        DType::F16 | DType::BF16 => DType::F32,
        other => other,
    }
}

#[inline]
fn cast_for_norm(t: &Tensor, target_dtype: DType) -> FireResult<Tensor> {
    if t.dtype() == target_dtype {
        Ok(t.clone())
    } else {
        t.to_dtype(target_dtype)
    }
}

fn validate_norm_channel_tensor(
    op: &str,
    name: &str,
    tensor: &Tensor,
    channels: usize,
    reference: &Tensor,
    acc_dtype: DType,
) -> FireResult<()> {
    if tensor.rank() != 1 || tensor.dims()[0] != channels {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: {name} expected shape [{channels}], got {}",
            tensor.shape()
        )));
    }
    if tensor.device() != reference.device() {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: {name} device {} differs from reference device {}",
            tensor.device(),
            reference.device()
        )));
    }
    if tensor.dtype() != reference.dtype() && tensor.dtype() != acc_dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: {name} dtype {} incompatible with input dtype {} (expected {} or {acc_dtype})",
            tensor.dtype(),
            reference.dtype(),
            reference.dtype()
        )));
    }
    Ok(())
}

fn validate_channel_tensor(
    op: &str,
    name: &str,
    tensor: &Tensor,
    channels: usize,
    reference: &Tensor,
) -> FireResult<()> {
    if tensor.rank() != 1 || tensor.dims()[0] != channels {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: {name} expected shape [{channels}], got {}",
            tensor.shape()
        )));
    }
    if tensor.device() != reference.device() {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: {name} device {} differs from reference device {}",
            tensor.device(),
            reference.device()
        )));
    }
    if tensor.dtype() != reference.dtype() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: {name} dtype {} differs from reference dtype {}",
            tensor.dtype(),
            reference.dtype()
        )));
    }
    Ok(())
}
