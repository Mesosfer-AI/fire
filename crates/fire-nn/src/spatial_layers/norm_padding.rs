//! 1D batch/instance normalization (`BatchNorm1d`, `InstanceNorm1d`, `InstanceNorm2d`) and
//! 1D/2D reflection, replication, and circular padding layers.

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use super::{cast_dtype, validate_float_tensor};
use crate::module::{convert_tensor, Module};

#[inline]
fn norm_acc_dtype(dtype: DType) -> DType {
    match dtype {
        DType::F64 => DType::F64,
        _ => DType::F32,
    }
}

/// 1D Batch Normalization over `[N, C]` or `[N, C, L]` matching `torch.nn.BatchNorm1d`.
#[derive(Debug, Clone)]
pub struct BatchNorm1d {
    pub num_features: usize,
    pub eps: f32,
    pub momentum: f32,
    pub affine: bool,
    pub track_running_stats: bool,
    pub weight: Option<Tensor>,
    pub bias: Option<Tensor>,
    pub running_mean: Option<Tensor>,
    pub running_var: Option<Tensor>,
    training: bool,
}

impl BatchNorm1d {
    /// Creates a `BatchNorm1d` layer with configurable `affine` and `track_running_stats`.
    pub fn new(
        num_features: usize,
        eps: f32,
        momentum: f32,
        affine: bool,
        track_running_stats: bool,
        device: Device,
    ) -> FireResult<Self> {
        if num_features == 0 {
            return Err(FireError::InvalidArgument(
                "BatchNorm1d num_features must be > 0".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm1d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm1d momentum must be in [0.0, 1.0], got {momentum}"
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

    /// Applies 1D Batch Normalization to 2D `[N, C]` or 3D `[N, C, L]` input.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("BatchNorm1d", x)?;
        if x.rank() != 2 && x.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "BatchNorm1d expects 2D [N, C] or 3D [N, C, L] input, got {}",
                x.shape()
            )));
        }
        let n = x.dims()[0];
        let c = x.dims()[1];
        if c != self.num_features {
            return Err(FireError::ShapeMismatch(format!(
                "BatchNorm1d expected C={}, got {}",
                self.num_features,
                x.shape()
            )));
        }
        let l = if x.rank() == 3 { x.dims()[2] } else { 1 };
        let m = n.saturating_mul(l);
        let use_batch_stats = self.training || !self.track_running_stats;
        if use_batch_stats && m <= 1 {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm1d requires more than 1 element per channel during training, got {}",
                x.shape()
            )));
        }
        if x.numel() == 0 {
            return Ok(x.clone());
        }

        let x_dtype = x.dtype();
        let acc_dtype = norm_acc_dtype(x_dtype);
        let x_acc = cast_dtype(x, acc_dtype)?;
        let eps_t = Tensor::full_with_dtype(&[1], f64::from(self.eps), acc_dtype, x.device())?;

        let bcast_shape: Vec<usize> = if x.rank() == 2 {
            vec![1, c]
        } else {
            vec![1, c, 1]
        };

        let (mean_b, invstd_b) = if use_batch_stats {
            let x_ch = if x.rank() == 2 {
                x_acc.transpose(0, 1)?
            } else {
                x_acc.permute(&[1, 0, 2])?.reshape(&[c, m])?
            };
            let mean_c = x_ch.mean_dim(1, false)?;
            let centered = x_ch.sub(&mean_c.unsqueeze(1)?)?;
            let biased_var_c = centered.mul(&centered)?.mean_dim(1, false)?;

            if self.training && self.track_running_stats {
                if let (Some(ref rm), Some(ref rv)) = (&self.running_mean, &self.running_var) {
                    no_grad(|| -> FireResult<()> {
                        let mean_det = mean_c.detach();
                        let var_det = biased_var_c.detach();
                        let bessel = (m as f64) / ((m - 1) as f64);
                        let bessel_t =
                            Tensor::full_with_dtype(&[1], bessel, acc_dtype, x.device())?;
                        let unbiased_var = var_det.mul(&bessel_t)?;

                        let rm_acc = cast_dtype(&rm.detach(), acc_dtype)?;
                        let rv_acc = cast_dtype(&rv.detach(), acc_dtype)?;
                        let mom_t = Tensor::full_with_dtype(
                            &[1],
                            f64::from(self.momentum),
                            acc_dtype,
                            x.device(),
                        )?;
                        let keep_t = Tensor::full_with_dtype(
                            &[1],
                            1.0 - f64::from(self.momentum),
                            acc_dtype,
                            x.device(),
                        )?;
                        let next_m = rm_acc.mul(&keep_t)?.add(&mean_det.mul(&mom_t)?)?;
                        let next_v = rv_acc.mul(&keep_t)?.add(&unbiased_var.mul(&mom_t)?)?;
                        rm.copy_(&cast_dtype(&next_m, rm.dtype())?)?;
                        rv.copy_(&cast_dtype(&next_v, rv.dtype())?)?;
                        Ok(())
                    })?;
                }
            }

            let invstd_c = biased_var_c.add(&eps_t)?.rsqrt()?;
            (
                mean_c.reshape(&bcast_shape)?,
                invstd_c.reshape(&bcast_shape)?,
            )
        } else {
            let rm = self.running_mean.as_ref().ok_or_else(|| {
                FireError::InvalidArgument("BatchNorm1d missing running_mean".into())
            })?;
            let rv = self.running_var.as_ref().ok_or_else(|| {
                FireError::InvalidArgument("BatchNorm1d missing running_var".into())
            })?;
            let rm_acc = cast_dtype(&rm.detach(), acc_dtype)?;
            let rv_acc = cast_dtype(&rv.detach(), acc_dtype)?;
            (
                rm_acc.reshape(&bcast_shape)?,
                rv_acc.add(&eps_t)?.rsqrt()?.reshape(&bcast_shape)?,
            )
        };

        let mut out = x_acc.sub(&mean_b)?.mul(&invstd_b)?;
        if let Some(ref w) = self.weight {
            out = out.mul(&cast_dtype(w, acc_dtype)?.reshape(&bcast_shape)?)?;
        }
        if let Some(ref b) = self.bias {
            out = out.add(&cast_dtype(b, acc_dtype)?.reshape(&bcast_shape)?)?;
        }
        cast_dtype(&out, x_dtype)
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

impl Module for BatchNorm1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        BatchNorm1d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        BatchNorm1d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        BatchNorm1d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        BatchNorm1d::named_buffers(self)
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

/// Shared differentiable InstanceNorm implementation over `[N, C, spatial...]`.
#[allow(clippy::too_many_arguments)]
fn instance_norm_nd(
    op: &str,
    x: &Tensor,
    num_features: usize,
    eps: f32,
    momentum: f32,
    training: bool,
    track_running_stats: bool,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
) -> FireResult<Tensor> {
    let n = x.dims()[0];
    let c = x.dims()[1];
    if c != num_features {
        return Err(FireError::ShapeMismatch(format!(
            "{op} expected C={num_features}, got {}",
            x.shape()
        )));
    }
    let spatial: usize = x.dims()[2..].iter().copied().product();
    let use_instance_stats = training || !track_running_stats;
    if use_instance_stats && spatial <= 1 {
        return Err(FireError::InvalidArgument(format!(
            "{op} requires spatial size > 1 when computing instance statistics, got {}",
            x.shape()
        )));
    }
    if x.numel() == 0 {
        return Ok(x.clone());
    }

    let x_dtype = x.dtype();
    let acc_dtype = norm_acc_dtype(x_dtype);
    let x_acc = cast_dtype(x, acc_dtype)?;
    let eps_t = Tensor::full_with_dtype(&[1], f64::from(eps), acc_dtype, x.device())?;

    let mut ch_bcast = vec![1usize; x.rank()];
    ch_bcast[1] = c;

    let mut out = if use_instance_stats {
        let x_flat = x_acc.reshape(&[n, c, spatial])?;
        let mean_nc = x_flat.mean_dim(2, true)?;
        let centered = x_flat.sub(&mean_nc)?;
        let var_nc = centered.mul(&centered)?.mean_dim(2, true)?;

        if training && track_running_stats {
            if let (Some(rm), Some(rv)) = (running_mean, running_var) {
                no_grad(|| -> FireResult<()> {
                    let bessel = (spatial as f64) / ((spatial - 1) as f64);
                    let bessel_t = Tensor::full_with_dtype(&[1], bessel, acc_dtype, x.device())?;
                    let batch_mean_c = mean_nc.detach().squeeze_dim(2)?.mean_dim(0, false)?;
                    let batch_var_c = var_nc
                        .detach()
                        .squeeze_dim(2)?
                        .mul(&bessel_t)?
                        .mean_dim(0, false)?;
                    let rm_acc = cast_dtype(&rm.detach(), acc_dtype)?;
                    let rv_acc = cast_dtype(&rv.detach(), acc_dtype)?;
                    let mom_t =
                        Tensor::full_with_dtype(&[1], f64::from(momentum), acc_dtype, x.device())?;
                    let keep_t = Tensor::full_with_dtype(
                        &[1],
                        1.0 - f64::from(momentum),
                        acc_dtype,
                        x.device(),
                    )?;
                    let next_m = rm_acc.mul(&keep_t)?.add(&batch_mean_c.mul(&mom_t)?)?;
                    let next_v = rv_acc.mul(&keep_t)?.add(&batch_var_c.mul(&mom_t)?)?;
                    rm.copy_(&cast_dtype(&next_m, rm.dtype())?)?;
                    rv.copy_(&cast_dtype(&next_v, rv.dtype())?)?;
                    Ok(())
                })?;
            }
        }

        let invstd_nc = var_nc.add(&eps_t)?.rsqrt()?;
        centered.mul(&invstd_nc)?.reshape(x.dims())?
    } else {
        let rm = running_mean
            .ok_or_else(|| FireError::InvalidArgument(format!("{op} missing running_mean")))?;
        let rv = running_var
            .ok_or_else(|| FireError::InvalidArgument(format!("{op} missing running_var")))?;
        let rm_b = cast_dtype(&rm.detach(), acc_dtype)?.reshape(&ch_bcast)?;
        let invstd_b = cast_dtype(&rv.detach(), acc_dtype)?
            .add(&eps_t)?
            .rsqrt()?
            .reshape(&ch_bcast)?;
        x_acc.sub(&rm_b)?.mul(&invstd_b)?
    };

    if let Some(w) = weight {
        out = out.mul(&cast_dtype(w, acc_dtype)?.reshape(&ch_bcast)?)?;
    }
    if let Some(b) = bias {
        out = out.add(&cast_dtype(b, acc_dtype)?.reshape(&ch_bcast)?)?;
    }
    cast_dtype(&out, x_dtype)
}

/// 1D Instance Normalization over `[N, C, L]` (or unbatched `[C, L]`) matching `torch.nn.InstanceNorm1d`.
#[derive(Debug, Clone)]
pub struct InstanceNorm1d {
    pub num_features: usize,
    pub eps: f32,
    pub momentum: f32,
    pub affine: bool,
    pub track_running_stats: bool,
    pub weight: Option<Tensor>,
    pub bias: Option<Tensor>,
    pub running_mean: Option<Tensor>,
    pub running_var: Option<Tensor>,
    training: bool,
}

impl InstanceNorm1d {
    /// Creates an `InstanceNorm1d` layer.
    pub fn new(
        num_features: usize,
        eps: f32,
        momentum: f32,
        affine: bool,
        track_running_stats: bool,
        device: Device,
    ) -> FireResult<Self> {
        if num_features == 0 {
            return Err(FireError::InvalidArgument(
                "InstanceNorm1d num_features must be > 0".into(),
            ));
        }
        if !eps.is_finite()
            || eps < 0.0
            || !momentum.is_finite()
            || !(0.0..=1.0).contains(&momentum)
        {
            return Err(FireError::InvalidArgument(format!(
                "InstanceNorm1d invalid eps={eps} or momentum={momentum}"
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

    /// Applies 1D Instance Normalization to `[N, C, L]` or `[C, L]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("InstanceNorm1d", x)?;
        let unbatched = match x.rank() {
            2 => true,
            3 => false,
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "InstanceNorm1d expects 2D [C, L] or 3D [N, C, L], got {}",
                    x.shape()
                )));
            }
        };
        let x3 = if unbatched {
            x.unsqueeze(0)?
        } else {
            x.clone()
        };
        let y3 = instance_norm_nd(
            "InstanceNorm1d",
            &x3,
            self.num_features,
            self.eps,
            self.momentum,
            self.training,
            self.track_running_stats,
            self.weight.as_ref(),
            self.bias.as_ref(),
            self.running_mean.as_ref(),
            self.running_var.as_ref(),
        )?;
        if unbatched {
            y3.squeeze_dim(0)
        } else {
            Ok(y3)
        }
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

impl Module for InstanceNorm1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        InstanceNorm1d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        InstanceNorm1d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        InstanceNorm1d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        InstanceNorm1d::named_buffers(self)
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

/// 2D Instance Normalization over `[N, C, H, W]` (or `[C, H, W]`) matching `torch.nn.InstanceNorm2d`.
#[derive(Debug, Clone)]
pub struct InstanceNorm2d {
    pub num_features: usize,
    pub eps: f32,
    pub momentum: f32,
    pub affine: bool,
    pub track_running_stats: bool,
    pub weight: Option<Tensor>,
    pub bias: Option<Tensor>,
    pub running_mean: Option<Tensor>,
    pub running_var: Option<Tensor>,
    training: bool,
}

impl InstanceNorm2d {
    /// Creates an `InstanceNorm2d` layer.
    pub fn new(
        num_features: usize,
        eps: f32,
        momentum: f32,
        affine: bool,
        track_running_stats: bool,
        device: Device,
    ) -> FireResult<Self> {
        if num_features == 0 {
            return Err(FireError::InvalidArgument(
                "InstanceNorm2d num_features must be > 0".into(),
            ));
        }
        if !eps.is_finite()
            || eps < 0.0
            || !momentum.is_finite()
            || !(0.0..=1.0).contains(&momentum)
        {
            return Err(FireError::InvalidArgument(format!(
                "InstanceNorm2d invalid eps={eps} or momentum={momentum}"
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

    /// Applies 2D Instance Normalization to `[N, C, H, W]` or `[C, H, W]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("InstanceNorm2d", x)?;
        let unbatched = match x.rank() {
            3 => true,
            4 => false,
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "InstanceNorm2d expects 3D [C, H, W] or 4D [N, C, H, W], got {}",
                    x.shape()
                )));
            }
        };
        let x4 = if unbatched {
            x.unsqueeze(0)?
        } else {
            x.clone()
        };
        let y4 = instance_norm_nd(
            "InstanceNorm2d",
            &x4,
            self.num_features,
            self.eps,
            self.momentum,
            self.training,
            self.track_running_stats,
            self.weight.as_ref(),
            self.bias.as_ref(),
            self.running_mean.as_ref(),
            self.running_var.as_ref(),
        )?;
        if unbatched {
            y4.squeeze_dim(0)
        } else {
            Ok(y4)
        }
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

impl Module for InstanceNorm2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        InstanceNorm2d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        InstanceNorm2d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        InstanceNorm2d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        InstanceNorm2d::named_buffers(self)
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PadMode {
    Reflect,
    Replicate,
    Circular,
}

fn pad_axis_mode(
    op: &str,
    x: &Tensor,
    dim: usize,
    pad_l: usize,
    pad_r: usize,
    mode: PadMode,
) -> FireResult<Tensor> {
    if pad_l == 0 && pad_r == 0 {
        return Ok(x.clone());
    }
    let len = x.dims()[dim];
    match mode {
        PadMode::Reflect => {
            if len == 0 || pad_l >= len || pad_r >= len {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: reflection padding ({pad_l}, {pad_r}) must be strictly less than input dim size {len}"
                )));
            }
        }
        PadMode::Replicate => {
            if len == 0 {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: replication padding requires non-empty input dim"
                )));
            }
        }
        PadMode::Circular => {
            if len == 0 || pad_l > len || pad_r > len {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: circular padding ({pad_l}, {pad_r}) must be <= input dim size {len} > 0"
                )));
            }
        }
    }

    let out_len = pad_l + len + pad_r;
    if x.device() == Device::Meta {
        let mut dims = x.dims().to_vec();
        dims[dim] = out_len;
        return Tensor::zeros(&dims, x.dtype(), Device::Meta);
    }

    let mut idxs = Vec::with_capacity(out_len);
    for o in 0..out_len {
        let src = match mode {
            PadMode::Reflect => {
                if o < pad_l {
                    pad_l - o
                } else if o < pad_l + len {
                    o - pad_l
                } else {
                    let d = o - (pad_l + len) + 1;
                    len - 1 - d
                }
            }
            PadMode::Replicate => {
                if o < pad_l {
                    0
                } else if o < pad_l + len {
                    o - pad_l
                } else {
                    len - 1
                }
            }
            PadMode::Circular => ((o as isize - pad_l as isize).rem_euclid(len as isize)) as usize,
        };
        idxs.push(src as i32);
    }
    let idx_t = Tensor::from_i32(&idxs, &[out_len], x.device())?;
    x.index_select(dim as isize, &idx_t)
}

fn pad_1d_impl(op: &str, x: &Tensor, padding: [usize; 2], mode: PadMode) -> FireResult<Tensor> {
    if x.rank() != 2 && x.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "{op} expects 2D [C, L] or 3D [N, C, L] input, got {}",
            x.shape()
        )));
    }
    let dim = x.rank() - 1;
    pad_axis_mode(op, x, dim, padding[0], padding[1], mode)
}

fn pad_2d_impl(op: &str, x: &Tensor, padding: [usize; 4], mode: PadMode) -> FireResult<Tensor> {
    if x.rank() != 3 && x.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "{op} expects 3D [C, H, W] or 4D [N, C, H, W] input, got {}",
            x.shape()
        )));
    }
    let h_dim = x.rank() - 2;
    let w_dim = x.rank() - 1;
    let w_padded = pad_axis_mode(op, x, w_dim, padding[0], padding[1], mode)?;
    pad_axis_mode(op, &w_padded, h_dim, padding[2], padding[3], mode)
}

/// 1D reflection padding (`[left, right]`) matching `torch.nn.ReflectionPad1d`.
#[derive(Debug, Clone)]
pub struct ReflectionPad1d {
    pub padding: [usize; 2],
    training: bool,
}

impl ReflectionPad1d {
    pub fn new(padding: [usize; 2]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad, pad])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_1d_impl("ReflectionPad1d", x, self.padding, PadMode::Reflect)
    }
}

impl Module for ReflectionPad1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ReflectionPad1d::forward(self, x)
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

/// 2D reflection padding (`[left, right, top, bottom]`) matching `torch.nn.ReflectionPad2d`.
#[derive(Debug, Clone)]
pub struct ReflectionPad2d {
    pub padding: [usize; 4],
    training: bool,
}

impl ReflectionPad2d {
    pub fn new(padding: [usize; 4]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad, pad, pad, pad])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_2d_impl("ReflectionPad2d", x, self.padding, PadMode::Reflect)
    }
}

impl Module for ReflectionPad2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ReflectionPad2d::forward(self, x)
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

/// 1D replication padding (`[left, right]`) matching `torch.nn.ReplicationPad1d`.
#[derive(Debug, Clone)]
pub struct ReplicationPad1d {
    pub padding: [usize; 2],
    training: bool,
}

impl ReplicationPad1d {
    pub fn new(padding: [usize; 2]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad, pad])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_1d_impl("ReplicationPad1d", x, self.padding, PadMode::Replicate)
    }
}

impl Module for ReplicationPad1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ReplicationPad1d::forward(self, x)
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

/// 2D replication padding (`[left, right, top, bottom]`) matching `torch.nn.ReplicationPad2d`.
#[derive(Debug, Clone)]
pub struct ReplicationPad2d {
    pub padding: [usize; 4],
    training: bool,
}

impl ReplicationPad2d {
    pub fn new(padding: [usize; 4]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad, pad, pad, pad])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_2d_impl("ReplicationPad2d", x, self.padding, PadMode::Replicate)
    }
}

impl Module for ReplicationPad2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ReplicationPad2d::forward(self, x)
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

/// 1D circular wrap-around padding (`[left, right]`) matching `torch.nn.CircularPad1d`.
#[derive(Debug, Clone)]
pub struct CircularPad1d {
    pub padding: [usize; 2],
    training: bool,
}

impl CircularPad1d {
    pub fn new(padding: [usize; 2]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad, pad])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_1d_impl("CircularPad1d", x, self.padding, PadMode::Circular)
    }
}

impl Module for CircularPad1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        CircularPad1d::forward(self, x)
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

/// 2D circular wrap-around padding (`[left, right, top, bottom]`) matching `torch.nn.CircularPad2d`.
#[derive(Debug, Clone)]
pub struct CircularPad2d {
    pub padding: [usize; 4],
    training: bool,
}

impl CircularPad2d {
    pub fn new(padding: [usize; 4]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad, pad, pad, pad])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_2d_impl("CircularPad2d", x, self.padding, PadMode::Circular)
    }
}

impl Module for CircularPad2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        CircularPad2d::forward(self, x)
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
