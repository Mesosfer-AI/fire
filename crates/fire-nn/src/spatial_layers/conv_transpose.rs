//! 3D convolution (`Conv3d`) and 1D/2D/3D transposed convolution (`ConvTranspose1d/2d/3d`)
//! layers matching PyTorch 2.14.1 semantics.

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Generator};

use super::{conv_out_size, validate_float_tensor};
use crate::init::{calculate_fan_in_and_fan_out, kaiming_uniform_, uniform_};
use crate::module::{convert_tensor, Module};

fn conv_transpose_out_size(
    op: &str,
    in_len: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    output_padding: usize,
    dilation: usize,
) -> FireResult<usize> {
    if in_len == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: input spatial dimension cannot be 0"
        )));
    }
    let full = (in_len - 1) as isize * (stride as isize)
        + (dilation as isize) * ((kernel - 1) as isize)
        + 1;
    let out = full - 2 * (padding as isize) + (output_padding as isize);
    if out <= 0 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: computed non-positive output size {out}"
        )));
    }
    Ok(out as usize)
}

/// Inserts `stride - 1` zeros between consecutive elements along `dim`.
fn dilate_axis(x: &Tensor, dim: usize, stride: usize) -> FireResult<Tensor> {
    let len = x.dims()[dim];
    if stride <= 1 || len <= 1 {
        return Ok(x.clone());
    }
    let rank = x.rank();
    let expanded = x.unsqueeze((dim + 1) as isize)?;
    let r1 = rank + 1;
    let pad_axis = dim + 1;
    let mut pad_pairs = vec![0isize; 2 * (r1 - pad_axis)];
    let pair_idx = pad_pairs.len() - 2;
    pad_pairs[pair_idx + 1] = isize::try_from(stride - 1)
        .map_err(|_| FireError::InvalidArgument("stride exceeds isize::MAX".into()))?;
    let padded = expanded.pad(&pad_pairs, 0.0)?;
    let mut flat_dims = x.dims().to_vec();
    flat_dims[dim] = len
        .checked_mul(stride)
        .ok_or_else(|| FireError::InvalidArgument("dilated dimension overflow".into()))?;
    let reshaped = padded.reshape(&flat_dims)?;
    reshaped.narrow(dim as isize, 0, (len - 1) * stride + 1)
}

/// Applies `ConvTranspose` left/right padding crop and `output_padding` zero extension along `dim`.
fn crop_and_pad_transpose_axis(
    t: &Tensor,
    dim: usize,
    padding: usize,
    output_padding: usize,
) -> FireResult<Tensor> {
    let full_len = t.dims()[dim];
    let right_crop = padding.saturating_sub(output_padding);
    let right_pad = output_padding.saturating_sub(padding);
    let end = full_len.saturating_sub(right_crop);
    let out_len = (full_len as isize - 2 * padding as isize + output_padding as isize) as usize;
    if padding >= end {
        let mut zdims = t.dims().to_vec();
        zdims[dim] = out_len;
        return Tensor::zeros(&zdims, t.dtype(), t.device());
    }
    let mut cur = if padding == 0 && end == full_len {
        t.clone()
    } else {
        t.narrow(dim as isize, padding, end - padding)?
    };
    if right_pad > 0 {
        let rank = cur.rank();
        let mut pad_pairs = vec![0isize; 2 * (rank - dim)];
        let pair_idx = pad_pairs.len() - 2;
        pad_pairs[pair_idx + 1] = isize::try_from(right_pad)
            .map_err(|_| FireError::InvalidArgument("output_padding exceeds isize::MAX".into()))?;
        cur = cur.pad(&pad_pairs, 0.0)?;
    }
    Ok(cur)
}

/// Transforms a ConvTranspose weight `[C_in, C_out / g, K...]` into a standard Conv weight
/// `[C_out, C_in / g, K...]` with group-local channel transpose and spatially flipped kernels.
fn flip_transpose_conv_weight(
    weight: &Tensor,
    groups: usize,
    spatial_dims: &[isize],
) -> FireResult<Tensor> {
    let dims = weight.dims();
    let c_in = dims[0];
    let c_out_per_g = dims[1];
    let c_in_per_g = c_in / groups;
    let c_out = c_out_per_g * groups;

    let mut grouped = Vec::with_capacity(dims.len() + 1);
    grouped.push(groups);
    grouped.push(c_in_per_g);
    grouped.push(c_out_per_g);
    grouped.extend_from_slice(&dims[2..]);

    let mut flat = Vec::with_capacity(dims.len());
    flat.push(c_out);
    flat.push(c_in_per_g);
    flat.extend_from_slice(&dims[2..]);

    weight
        .reshape(&grouped)?
        .transpose(1, 2)?
        .contiguous()?
        .reshape(&flat)?
        .flip(spatial_dims)
}

/// Differentiable 3D convolution over `x [N, C_in, D, H, W]` composed from native `conv2d`
/// batched over `(N * D_out)` for each depth tap `kd in 0..kD`.
#[allow(clippy::too_many_arguments)]
fn conv3d_functional(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: [usize; 3],
    padding: [usize; 3],
    dilation: [usize; 3],
    groups: usize,
) -> FireResult<Tensor> {
    if x.rank() != 5 || weight.rank() != 5 {
        return Err(FireError::ShapeMismatch(format!(
            "Conv3d expects 5D input [N, C_in, D, H, W] and 5D weight, got {} and {}",
            x.shape(),
            weight.shape()
        )));
    }
    validate_float_tensor("Conv3d", x)?;
    if x.device() != weight.device() {
        return Err(FireError::DeviceMismatch(format!(
            "Conv3d input on {} differs from weight on {}",
            x.device(),
            weight.device()
        )));
    }
    if x.dtype() != weight.dtype() {
        return Err(FireError::DTypeMismatch(format!(
            "Conv3d input dtype {} differs from weight dtype {}",
            x.dtype(),
            weight.dtype()
        )));
    }

    let (n, c_in, d_in, h_in, w_in) = (
        x.dims()[0],
        x.dims()[1],
        x.dims()[2],
        x.dims()[3],
        x.dims()[4],
    );
    let (c_out, c_in_g, kd, kh, kw) = (
        weight.dims()[0],
        weight.dims()[1],
        weight.dims()[2],
        weight.dims()[3],
        weight.dims()[4],
    );
    if c_in != c_in_g * groups {
        return Err(FireError::ShapeMismatch(format!(
            "Conv3d input channels {c_in} != weight in_channels ({}) * groups ({groups})",
            c_in_g
        )));
    }

    let d_out = conv_out_size("Conv3d", d_in, kd, stride[0], padding[0], dilation[0])?;
    let h_out = conv_out_size("Conv3d", h_in, kh, stride[1], padding[1], dilation[1])?;
    let w_out = conv_out_size("Conv3d", w_in, kw, stride[2], padding[2], dilation[2])?;

    if x.device() == Device::Meta || n == 0 {
        return Tensor::zeros(&[n, c_out, d_out, h_out, w_out], x.dtype(), x.device());
    }

    let x_dpad = if padding[0] > 0 {
        let pd = padding[0] as isize;
        x.pad(&[0, 0, 0, 0, pd, pd], 0.0)?
    } else {
        x.clone()
    };

    let mut acc: Option<Tensor> = None;
    for kdi in 0..kd {
        let start = kdi * dilation[0];
        let end = start + (d_out - 1) * stride[0] + 1;
        let x_slice = x_dpad
            .slice(2, Some(start as isize), Some(end as isize), stride[0])?
            .permute(&[0, 2, 1, 3, 4])?
            .contiguous()?
            .reshape(&[n * d_out, c_in, h_in, w_in])?;
        let w_2d = weight.select(2, kdi as isize)?.contiguous()?;
        let y_2d = x_slice.conv2d(
            &w_2d,
            None,
            [stride[1], stride[2]],
            [padding[1], padding[2]],
            [dilation[1], dilation[2]],
            groups,
        )?;
        acc = Some(match acc {
            None => y_2d,
            Some(prev) => prev.add(&y_2d)?,
        });
    }

    let mut out = acc
        .ok_or_else(|| FireError::InvalidArgument("Conv3d kernel depth must be > 0".into()))?
        .reshape(&[n, d_out, c_out, h_out, w_out])?
        .permute(&[0, 2, 1, 3, 4])?
        .contiguous()?;

    if let Some(b) = bias {
        out = out.add(&b.reshape(&[1, c_out, 1, 1, 1])?)?;
    }
    Ok(out)
}

/// 3D convolution layer over `[N, C_in, D, H, W]` inputs matching `torch.nn.Conv3d`.
#[derive(Debug, Clone)]
pub struct Conv3d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub dilation: [usize; 3],
    pub groups: usize,
    training: bool,
}

impl Conv3d {
    /// Creates a `Conv3d` layer with PyTorch default Kaiming-uniform (`a = sqrt(5)`) weight init.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: usize,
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
        if in_channels == 0
            || out_channels == 0
            || kernel_size.contains(&0)
            || stride.contains(&0)
            || dilation.contains(&0)
            || groups == 0
        {
            return Err(FireError::InvalidArgument(
                "Conv3d channels, kernel_size, stride, dilation, and groups must all be > 0".into(),
            ));
        }
        if !in_channels.is_multiple_of(groups) || !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "Conv3d in_channels ({in_channels}) and out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }
        let mut rng = Generator::new(seed);
        let weight = Tensor::zeros(
            &[
                out_channels,
                in_channels / groups,
                kernel_size[0],
                kernel_size[1],
                kernel_size[2],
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
            training: true,
        })
    }

    /// Constructs a `Conv3d` layer from pre-existing `weight [C_out, C_in/groups, kD, kH, kW]`.
    pub fn from_weights(
        weight: Tensor,
        bias: Option<Tensor>,
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        groups: usize,
    ) -> FireResult<Self> {
        if weight.rank() != 5 || weight.dims().contains(&0) {
            return Err(FireError::ShapeMismatch(format!(
                "Conv3d weight must be non-empty 5D [C_out, C_in/g, kD, kH, kW], got {}",
                weight.shape()
            )));
        }
        if stride.contains(&0) || dilation.contains(&0) || groups == 0 {
            return Err(FireError::InvalidArgument(
                "Conv3d stride, dilation, and groups must be > 0".into(),
            ));
        }
        if !weight.dims()[0].is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "Conv3d out_channels ({}) must be divisible by groups ({groups})",
                weight.dims()[0]
            )));
        }
        if let Some(ref b) = bias {
            if b.rank() != 1 || b.dims()[0] != weight.dims()[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "Conv3d bias expected [{}], got {}",
                    weight.dims()[0],
                    b.shape()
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
            training: true,
        })
    }

    /// Runs 3D convolution on `x [N, C_in, D, H, W]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        conv3d_functional(
            x,
            &self.weight,
            self.bias.as_ref(),
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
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
}

impl Module for Conv3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Conv3d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Conv3d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Conv3d::named_parameters(self)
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

/// 1D transposed convolution matching `torch.nn.ConvTranspose1d`
/// (weight shape `[in_channels, out_channels / groups, K]`).
#[derive(Debug, Clone)]
pub struct ConvTranspose1d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub stride: usize,
    pub padding: usize,
    pub output_padding: usize,
    pub groups: usize,
    pub dilation: usize,
    training: bool,
}

impl ConvTranspose1d {
    /// Creates a `ConvTranspose1d` layer with PyTorch default initialization.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: usize,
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
        if in_channels == 0
            || out_channels == 0
            || kernel_size == 0
            || stride == 0
            || groups == 0
            || dilation == 0
        {
            return Err(FireError::InvalidArgument(
                "ConvTranspose1d channels, kernel_size, stride, groups, dilation must be > 0"
                    .into(),
            ));
        }
        if !in_channels.is_multiple_of(groups) || !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "ConvTranspose1d in_channels ({in_channels}) and out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }
        if output_padding >= stride && output_padding >= dilation {
            return Err(FireError::InvalidArgument(format!(
                "ConvTranspose1d output_padding ({output_padding}) must be smaller than either stride ({stride}) or dilation ({dilation})"
            )));
        }

        let mut rng = Generator::new(seed);
        let weight = Tensor::zeros(
            &[in_channels, out_channels / groups, kernel_size],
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
            output_padding,
            groups,
            dilation,
            training: true,
        })
    }

    /// Constructs a `ConvTranspose1d` from explicit `weight [C_in, C_out/groups, K]` and optional `bias`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        weight: Tensor,
        bias: Option<Tensor>,
        stride: usize,
        padding: usize,
        output_padding: usize,
        groups: usize,
        dilation: usize,
    ) -> FireResult<Self> {
        if weight.rank() != 3 || weight.dims().contains(&0) {
            return Err(FireError::ShapeMismatch(format!(
                "ConvTranspose1d weight must be non-empty 3D [C_in, C_out/g, K], got {}",
                weight.shape()
            )));
        }
        if stride == 0 || groups == 0 || dilation == 0 {
            return Err(FireError::InvalidArgument(
                "ConvTranspose1d stride, groups, dilation must be > 0".into(),
            ));
        }
        if !weight.dims()[0].is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "ConvTranspose1d in_channels ({}) must be divisible by groups ({groups})",
                weight.dims()[0]
            )));
        }
        if output_padding >= stride && output_padding >= dilation {
            return Err(FireError::InvalidArgument(format!(
                "ConvTranspose1d output_padding ({output_padding}) must be < stride ({stride}) or dilation ({dilation})"
            )));
        }
        let c_out = weight.dims()[1] * groups;
        if let Some(ref b) = bias {
            if b.rank() != 1 || b.dims()[0] != c_out {
                return Err(FireError::ShapeMismatch(format!(
                    "ConvTranspose1d bias expected [{c_out}], got {}",
                    b.shape()
                )));
            }
        }
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            output_padding,
            groups,
            dilation,
            training: true,
        })
    }

    /// Runs 1D transposed convolution on `x [N, C_in, L]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 3 || x.dims()[1] != self.weight.dims()[0] {
            return Err(FireError::ShapeMismatch(format!(
                "ConvTranspose1d expects [N, {}, L], got {}",
                self.weight.dims()[0],
                x.shape()
            )));
        }
        let k = self.weight.dims()[2];
        let c_out = self.weight.dims()[1] * self.groups;
        let l_out = conv_transpose_out_size(
            "ConvTranspose1d",
            x.dims()[2],
            k,
            self.stride,
            self.padding,
            self.output_padding,
            self.dilation,
        )?;
        if x.device() == Device::Meta || x.dims()[0] == 0 {
            return Tensor::zeros(&[x.dims()[0], c_out, l_out], x.dtype(), x.device());
        }

        let x_dil = dilate_axis(x, 2, self.stride)?;
        let w_conv = flip_transpose_conv_weight(&self.weight, self.groups, &[2])?;
        let full_pad = self.dilation * (k - 1);
        let out_full = x_dil.conv1d(&w_conv, None, 1, full_pad, self.dilation, self.groups)?;
        let mut out = crop_and_pad_transpose_axis(&out_full, 2, self.padding, self.output_padding)?;
        if let Some(ref b) = self.bias {
            out = out.add(&b.reshape(&[1, c_out, 1])?)?;
        }
        Ok(out)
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
}

impl Module for ConvTranspose1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ConvTranspose1d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        ConvTranspose1d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        ConvTranspose1d::named_parameters(self)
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

/// 2D transposed convolution matching `torch.nn.ConvTranspose2d`
/// (weight shape `[in_channels, out_channels / groups, KH, KW]`).
#[derive(Debug, Clone)]
pub struct ConvTranspose2d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub output_padding: [usize; 2],
    pub groups: usize,
    pub dilation: [usize; 2],
    training: bool,
}

impl ConvTranspose2d {
    /// Creates a `ConvTranspose2d` layer with PyTorch default initialization.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: usize,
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
        if in_channels == 0
            || out_channels == 0
            || kernel_size.contains(&0)
            || stride.contains(&0)
            || groups == 0
            || dilation.contains(&0)
        {
            return Err(FireError::InvalidArgument(
                "ConvTranspose2d channels, kernel_size, stride, groups, dilation must be > 0"
                    .into(),
            ));
        }
        if !in_channels.is_multiple_of(groups) || !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "ConvTranspose2d in_channels ({in_channels}) and out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }
        for i in 0..2 {
            if output_padding[i] >= stride[i] && output_padding[i] >= dilation[i] {
                return Err(FireError::InvalidArgument(format!(
                    "ConvTranspose2d output_padding[{i}]={} must be < stride ({}) or dilation ({})",
                    output_padding[i], stride[i], dilation[i]
                )));
            }
        }

        let mut rng = Generator::new(seed);
        let weight = Tensor::zeros(
            &[
                in_channels,
                out_channels / groups,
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
            output_padding,
            groups,
            dilation,
            training: true,
        })
    }

    /// Constructs a `ConvTranspose2d` from explicit `weight [C_in, C_out/groups, KH, KW]`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        weight: Tensor,
        bias: Option<Tensor>,
        stride: [usize; 2],
        padding: [usize; 2],
        output_padding: [usize; 2],
        groups: usize,
        dilation: [usize; 2],
    ) -> FireResult<Self> {
        if weight.rank() != 4 || weight.dims().contains(&0) {
            return Err(FireError::ShapeMismatch(format!(
                "ConvTranspose2d weight must be non-empty 4D [C_in, C_out/g, KH, KW], got {}",
                weight.shape()
            )));
        }
        if stride.contains(&0) || groups == 0 || dilation.contains(&0) {
            return Err(FireError::InvalidArgument(
                "ConvTranspose2d stride, groups, dilation must be > 0".into(),
            ));
        }
        if !weight.dims()[0].is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "ConvTranspose2d in_channels ({}) must be divisible by groups ({groups})",
                weight.dims()[0]
            )));
        }
        for i in 0..2 {
            if output_padding[i] >= stride[i] && output_padding[i] >= dilation[i] {
                return Err(FireError::InvalidArgument(format!(
                    "ConvTranspose2d output_padding[{i}]={} must be < stride ({}) or dilation ({})",
                    output_padding[i], stride[i], dilation[i]
                )));
            }
        }
        let c_out = weight.dims()[1] * groups;
        if let Some(ref b) = bias {
            if b.rank() != 1 || b.dims()[0] != c_out {
                return Err(FireError::ShapeMismatch(format!(
                    "ConvTranspose2d bias expected [{c_out}], got {}",
                    b.shape()
                )));
            }
        }
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            output_padding,
            groups,
            dilation,
            training: true,
        })
    }

    /// Runs 2D transposed convolution on `x [N, C_in, H, W]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 4 || x.dims()[1] != self.weight.dims()[0] {
            return Err(FireError::ShapeMismatch(format!(
                "ConvTranspose2d expects [N, {}, H, W], got {}",
                self.weight.dims()[0],
                x.shape()
            )));
        }
        let (kh, kw) = (self.weight.dims()[2], self.weight.dims()[3]);
        let c_out = self.weight.dims()[1] * self.groups;
        let h_out = conv_transpose_out_size(
            "ConvTranspose2d",
            x.dims()[2],
            kh,
            self.stride[0],
            self.padding[0],
            self.output_padding[0],
            self.dilation[0],
        )?;
        let w_out = conv_transpose_out_size(
            "ConvTranspose2d",
            x.dims()[3],
            kw,
            self.stride[1],
            self.padding[1],
            self.output_padding[1],
            self.dilation[1],
        )?;
        if x.device() == Device::Meta || x.dims()[0] == 0 {
            return Tensor::zeros(&[x.dims()[0], c_out, h_out, w_out], x.dtype(), x.device());
        }

        let x_dil = dilate_axis(&dilate_axis(x, 2, self.stride[0])?, 3, self.stride[1])?;
        let w_conv = flip_transpose_conv_weight(&self.weight, self.groups, &[2, 3])?;
        let full_pad = [self.dilation[0] * (kh - 1), self.dilation[1] * (kw - 1)];
        let out_full = x_dil.conv2d(&w_conv, None, [1, 1], full_pad, self.dilation, self.groups)?;
        let out_h =
            crop_and_pad_transpose_axis(&out_full, 2, self.padding[0], self.output_padding[0])?;
        let mut out =
            crop_and_pad_transpose_axis(&out_h, 3, self.padding[1], self.output_padding[1])?;
        if let Some(ref b) = self.bias {
            out = out.add(&b.reshape(&[1, c_out, 1, 1])?)?;
        }
        Ok(out)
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
}

impl Module for ConvTranspose2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ConvTranspose2d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        ConvTranspose2d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        ConvTranspose2d::named_parameters(self)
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

/// 3D transposed convolution matching `torch.nn.ConvTranspose3d`
/// (weight shape `[in_channels, out_channels / groups, KD, KH, KW]`).
#[derive(Debug, Clone)]
pub struct ConvTranspose3d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub output_padding: [usize; 3],
    pub groups: usize,
    pub dilation: [usize; 3],
    training: bool,
}

impl ConvTranspose3d {
    /// Creates a `ConvTranspose3d` layer with PyTorch default initialization.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: usize,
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
        if in_channels == 0
            || out_channels == 0
            || kernel_size.contains(&0)
            || stride.contains(&0)
            || groups == 0
            || dilation.contains(&0)
        {
            return Err(FireError::InvalidArgument(
                "ConvTranspose3d channels, kernel_size, stride, groups, dilation must be > 0"
                    .into(),
            ));
        }
        if !in_channels.is_multiple_of(groups) || !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "ConvTranspose3d in_channels ({in_channels}) and out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }
        for i in 0..3 {
            if output_padding[i] >= stride[i] && output_padding[i] >= dilation[i] {
                return Err(FireError::InvalidArgument(format!(
                    "ConvTranspose3d output_padding[{i}]={} must be < stride ({}) or dilation ({})",
                    output_padding[i], stride[i], dilation[i]
                )));
            }
        }

        let mut rng = Generator::new(seed);
        let weight = Tensor::zeros(
            &[
                in_channels,
                out_channels / groups,
                kernel_size[0],
                kernel_size[1],
                kernel_size[2],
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
            output_padding,
            groups,
            dilation,
            training: true,
        })
    }

    /// Constructs a `ConvTranspose3d` from explicit `weight [C_in, C_out/groups, KD, KH, KW]`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        weight: Tensor,
        bias: Option<Tensor>,
        stride: [usize; 3],
        padding: [usize; 3],
        output_padding: [usize; 3],
        groups: usize,
        dilation: [usize; 3],
    ) -> FireResult<Self> {
        if weight.rank() != 5 || weight.dims().contains(&0) {
            return Err(FireError::ShapeMismatch(format!(
                "ConvTranspose3d weight must be non-empty 5D [C_in, C_out/g, KD, KH, KW], got {}",
                weight.shape()
            )));
        }
        if stride.contains(&0) || groups == 0 || dilation.contains(&0) {
            return Err(FireError::InvalidArgument(
                "ConvTranspose3d stride, groups, dilation must be > 0".into(),
            ));
        }
        if !weight.dims()[0].is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "ConvTranspose3d in_channels ({}) must be divisible by groups ({groups})",
                weight.dims()[0]
            )));
        }
        for i in 0..3 {
            if output_padding[i] >= stride[i] && output_padding[i] >= dilation[i] {
                return Err(FireError::InvalidArgument(format!(
                    "ConvTranspose3d output_padding[{i}]={} must be < stride ({}) or dilation ({})",
                    output_padding[i], stride[i], dilation[i]
                )));
            }
        }
        let c_out = weight.dims()[1] * groups;
        if let Some(ref b) = bias {
            if b.rank() != 1 || b.dims()[0] != c_out {
                return Err(FireError::ShapeMismatch(format!(
                    "ConvTranspose3d bias expected [{c_out}], got {}",
                    b.shape()
                )));
            }
        }
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            output_padding,
            groups,
            dilation,
            training: true,
        })
    }

    /// Runs 3D transposed convolution on `x [N, C_in, D, H, W]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 5 || x.dims()[1] != self.weight.dims()[0] {
            return Err(FireError::ShapeMismatch(format!(
                "ConvTranspose3d expects [N, {}, D, H, W], got {}",
                self.weight.dims()[0],
                x.shape()
            )));
        }
        let (kd, kh, kw) = (
            self.weight.dims()[2],
            self.weight.dims()[3],
            self.weight.dims()[4],
        );
        let c_out = self.weight.dims()[1] * self.groups;
        let d_out = conv_transpose_out_size(
            "ConvTranspose3d",
            x.dims()[2],
            kd,
            self.stride[0],
            self.padding[0],
            self.output_padding[0],
            self.dilation[0],
        )?;
        let h_out = conv_transpose_out_size(
            "ConvTranspose3d",
            x.dims()[3],
            kh,
            self.stride[1],
            self.padding[1],
            self.output_padding[1],
            self.dilation[1],
        )?;
        let w_out = conv_transpose_out_size(
            "ConvTranspose3d",
            x.dims()[4],
            kw,
            self.stride[2],
            self.padding[2],
            self.output_padding[2],
            self.dilation[2],
        )?;
        if x.device() == Device::Meta || x.dims()[0] == 0 {
            return Tensor::zeros(
                &[x.dims()[0], c_out, d_out, h_out, w_out],
                x.dtype(),
                x.device(),
            );
        }

        let x_d = dilate_axis(x, 2, self.stride[0])?;
        let x_dh = dilate_axis(&x_d, 3, self.stride[1])?;
        let x_dil = dilate_axis(&x_dh, 4, self.stride[2])?;
        let w_conv = flip_transpose_conv_weight(&self.weight, self.groups, &[2, 3, 4])?;
        let full_pad = [
            self.dilation[0] * (kd - 1),
            self.dilation[1] * (kh - 1),
            self.dilation[2] * (kw - 1),
        ];
        let out_full = conv3d_functional(
            &x_dil,
            &w_conv,
            None,
            [1, 1, 1],
            full_pad,
            self.dilation,
            self.groups,
        )?;
        let out_d =
            crop_and_pad_transpose_axis(&out_full, 2, self.padding[0], self.output_padding[0])?;
        let out_dh =
            crop_and_pad_transpose_axis(&out_d, 3, self.padding[1], self.output_padding[1])?;
        let mut out =
            crop_and_pad_transpose_axis(&out_dh, 4, self.padding[2], self.output_padding[2])?;
        if let Some(ref b) = self.bias {
            out = out.add(&b.reshape(&[1, c_out, 1, 1, 1])?)?;
        }
        Ok(out)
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
}

impl Module for ConvTranspose3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ConvTranspose3d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        ConvTranspose3d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        ConvTranspose3d::named_parameters(self)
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
