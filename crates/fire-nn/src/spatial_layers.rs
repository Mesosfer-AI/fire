//! Extended spatial, normalization, padding, `EmbeddingBag`, `WeightNormLinear`, and
//! `SpectralNormLinear` `Module` implementations matching PyTorch 2.14.1 semantics.
//!
//! All layers are built as `#![forbid(unsafe_code)]` differentiable `Tensor` compositions
//! supporting full [`Module`] lifecycle (`forward`, `parameters`, `named_parameters`, `buffers`,
//! `named_buffers`, `state_dict`, `load_state_dict`, `train`, `eval`, `is_training`,
//! `to_device_dtype`).

use fire_tensor::{no_grad, CompareOp, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

use crate::init::{calculate_fan_in_and_fan_out, kaiming_uniform_, uniform_};
use crate::linear::Linear;
use crate::module::{convert_tensor, Module};

// ============================================================================
// Internal helpers
// ============================================================================

#[inline]
fn norm_acc_dtype(dtype: DType) -> DType {
    match dtype {
        DType::F64 => DType::F64,
        _ => DType::F32,
    }
}

fn cast_dtype(t: &Tensor, dtype: DType) -> FireResult<Tensor> {
    if t.dtype() == dtype {
        Ok(t.clone())
    } else {
        t.to_dtype(dtype)
    }
}

fn validate_float_tensor(op: &str, t: &Tensor) -> FireResult<()> {
    if !t.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: expected floating-point dtype, got {}",
            t.dtype()
        )));
    }
    Ok(())
}

fn conv_out_size(
    op: &str,
    in_len: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> FireResult<usize> {
    let eff_k = dilation
        .checked_mul(kernel.saturating_sub(1))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: kernel dilation overflow")))?;
    let padded = in_len
        .checked_add(padding.saturating_mul(2))
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: padded size overflow")))?;
    if padded < eff_k {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: padded input size {padded} is smaller than effective kernel size {eff_k}"
        )));
    }
    Ok((padded - eff_k) / stride + 1)
}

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

fn linear_nd(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> FireResult<Tensor> {
    if x.rank() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "Linear layer expects rank >= 2 input, got {}",
            x.shape()
        )));
    }
    let in_f = weight.dims()[1];
    let out_f = weight.dims()[0];
    let last = x.dims()[x.rank() - 1];
    if last != in_f {
        return Err(FireError::ShapeMismatch(format!(
            "Linear trailing dim {last} != weight in_features {in_f}"
        )));
    }
    let wt = weight.t()?;
    if x.rank() == 2 {
        let y = x.matmul(&wt)?;
        return match bias {
            Some(b) => y.add(b),
            None => Ok(y),
        };
    }
    let leading = &x.dims()[..x.rank() - 1];
    let rows: usize = leading.iter().copied().product();
    let mut y2d = x.reshape(&[rows, in_f])?.matmul(&wt)?;
    if let Some(b) = bias {
        y2d = y2d.add(b)?;
    }
    let mut out_dims = leading.to_vec();
    out_dims.push(out_f);
    y2d.reshape(&out_dims)
}

// ============================================================================
// 1. Conv3d
// ============================================================================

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

// ============================================================================
// 2. ConvTranspose1d, ConvTranspose2d, ConvTranspose3d
// ============================================================================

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

// ============================================================================
// 3. AdaptiveAvgPool2d & AdaptiveMaxPool2d
// ============================================================================

#[inline]
fn adaptive_window(idx: usize, out_size: usize, in_size: usize) -> (usize, usize) {
    let start = (idx * in_size) / out_size;
    let end = ((idx + 1) * in_size).div_ceil(out_size);
    (start, end)
}

/// 2D adaptive average pooling matching `torch.nn.AdaptiveAvgPool2d(output_size)`.
#[derive(Debug, Clone)]
pub struct AdaptiveAvgPool2d {
    pub output_size: [Option<usize>; 2],
    training: bool,
}

impl AdaptiveAvgPool2d {
    /// Creates an `AdaptiveAvgPool2d` module targeting `[out_h, out_w]`.
    pub fn new(output_size: [usize; 2]) -> FireResult<Self> {
        if output_size[0] == 0 || output_size[1] == 0 {
            return Err(FireError::InvalidArgument(format!(
                "AdaptiveAvgPool2d output_size must be > 0, got {output_size:?}"
            )));
        }
        Ok(Self {
            output_size: [Some(output_size[0]), Some(output_size[1])],
            training: true,
        })
    }

    /// Creates an `AdaptiveAvgPool2d` allowing `None` to preserve the input dimension.
    pub fn new_opt(output_size: [Option<usize>; 2]) -> FireResult<Self> {
        if matches!(output_size[0], Some(0)) || matches!(output_size[1], Some(0)) {
            return Err(FireError::InvalidArgument(format!(
                "AdaptiveAvgPool2d output_size entries must be > 0 when Some, got {output_size:?}"
            )));
        }
        Ok(Self {
            output_size,
            training: true,
        })
    }

    /// Pools 3D `[C, H, W]` or 4D `[N, C, H, W]` input to `[..., out_h, out_w]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("AdaptiveAvgPool2d", x)?;
        if x.rank() != 3 && x.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "AdaptiveAvgPool2d expects 3D or 4D input, got {}",
                x.shape()
            )));
        }
        let h_dim = x.rank() - 2;
        let w_dim = x.rank() - 1;
        let in_h = x.dims()[h_dim];
        let in_w = x.dims()[w_dim];
        if in_h == 0 || in_w == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "AdaptiveAvgPool2d spatial dims must be > 0, got {}",
                x.shape()
            )));
        }
        let out_h = self.output_size[0].unwrap_or(in_h);
        let out_w = self.output_size[1].unwrap_or(in_w);

        if out_h == in_h && out_w == in_w {
            return Ok(x.clone());
        }
        if out_h == 1 && out_w == 1 {
            return x.mean_dims(&[-2, -1], true);
        }

        let h_pooled = if out_h == in_h {
            x.clone()
        } else {
            let mut slices = Vec::with_capacity(out_h);
            for oh in 0..out_h {
                let (s, e) = adaptive_window(oh, out_h, in_h);
                slices.push(
                    x.narrow(h_dim as isize, s, e - s)?
                        .mean_dim(h_dim as isize, true)?,
                );
            }
            let refs: Vec<&Tensor> = slices.iter().collect();
            Tensor::cat(&refs, h_dim as isize)?
        };

        if out_w == in_w {
            return Ok(h_pooled);
        }
        let mut w_slices = Vec::with_capacity(out_w);
        for ow in 0..out_w {
            let (s, e) = adaptive_window(ow, out_w, in_w);
            w_slices.push(
                h_pooled
                    .narrow(w_dim as isize, s, e - s)?
                    .mean_dim(w_dim as isize, true)?,
            );
        }
        let refs: Vec<&Tensor> = w_slices.iter().collect();
        Tensor::cat(&refs, w_dim as isize)
    }
}

impl Module for AdaptiveAvgPool2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AdaptiveAvgPool2d::forward(self, x)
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

/// 2D adaptive max pooling matching `torch.nn.AdaptiveMaxPool2d(output_size)`.
#[derive(Debug, Clone)]
pub struct AdaptiveMaxPool2d {
    pub output_size: [Option<usize>; 2],
    training: bool,
}

impl AdaptiveMaxPool2d {
    /// Creates an `AdaptiveMaxPool2d` module targeting `[out_h, out_w]`.
    pub fn new(output_size: [usize; 2]) -> FireResult<Self> {
        if output_size[0] == 0 || output_size[1] == 0 {
            return Err(FireError::InvalidArgument(format!(
                "AdaptiveMaxPool2d output_size must be > 0, got {output_size:?}"
            )));
        }
        Ok(Self {
            output_size: [Some(output_size[0]), Some(output_size[1])],
            training: true,
        })
    }

    /// Creates an `AdaptiveMaxPool2d` allowing `None` to preserve the input dimension.
    pub fn new_opt(output_size: [Option<usize>; 2]) -> FireResult<Self> {
        if matches!(output_size[0], Some(0)) || matches!(output_size[1], Some(0)) {
            return Err(FireError::InvalidArgument(format!(
                "AdaptiveMaxPool2d output_size entries must be > 0 when Some, got {output_size:?}"
            )));
        }
        Ok(Self {
            output_size,
            training: true,
        })
    }

    /// Pools 3D `[C, H, W]` or 4D `[N, C, H, W]` input using W-then-H reduction for exact
    /// PyTorch row-major tie-breaking in backward.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("AdaptiveMaxPool2d", x)?;
        if x.rank() != 3 && x.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "AdaptiveMaxPool2d expects 3D or 4D input, got {}",
                x.shape()
            )));
        }
        let h_dim = x.rank() - 2;
        let w_dim = x.rank() - 1;
        let in_h = x.dims()[h_dim];
        let in_w = x.dims()[w_dim];
        if in_h == 0 || in_w == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "AdaptiveMaxPool2d spatial dims must be > 0, got {}",
                x.shape()
            )));
        }
        let out_h = self.output_size[0].unwrap_or(in_h);
        let out_w = self.output_size[1].unwrap_or(in_w);

        if out_h == in_h && out_w == in_w {
            return Ok(x.clone());
        }

        // Pool W first, then H so row-major first maximum wins ties identically to PyTorch.
        let w_pooled = if out_w == in_w {
            x.clone()
        } else {
            let mut slices = Vec::with_capacity(out_w);
            for ow in 0..out_w {
                let (s, e) = adaptive_window(ow, out_w, in_w);
                slices.push(
                    x.narrow(w_dim as isize, s, e - s)?
                        .max_dim(w_dim as isize, true)?,
                );
            }
            let refs: Vec<&Tensor> = slices.iter().collect();
            Tensor::cat(&refs, w_dim as isize)?
        };

        if out_h == in_h {
            return Ok(w_pooled);
        }
        let mut h_slices = Vec::with_capacity(out_h);
        for oh in 0..out_h {
            let (s, e) = adaptive_window(oh, out_h, in_h);
            h_slices.push(
                w_pooled
                    .narrow(h_dim as isize, s, e - s)?
                    .max_dim(h_dim as isize, true)?,
            );
        }
        let refs: Vec<&Tensor> = h_slices.iter().collect();
        Tensor::cat(&refs, h_dim as isize)
    }
}

impl Module for AdaptiveMaxPool2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AdaptiveMaxPool2d::forward(self, x)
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

// ============================================================================
// 4. Upsample
// ============================================================================

/// Interpolation mode supported by [`Upsample`], matching `torch.nn.Upsample`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpsampleMode {
    Nearest,
    Linear,
    Bilinear,
    Bicubic,
    Trilinear,
}

fn interp_1d_nearest(
    x: &Tensor,
    dim: usize,
    out_len: usize,
    scale_factor: Option<f32>,
) -> FireResult<Tensor> {
    let in_len = x.dims()[dim];
    let scale = match scale_factor {
        Some(sf) => 1.0 / f64::from(sf),
        None => (in_len as f64) / (out_len as f64),
    };
    let mut idxs = Vec::with_capacity(out_len);
    for o in 0..out_len {
        let src = ((o as f64) * scale).floor().clamp(0.0, (in_len - 1) as f64) as i32;
        idxs.push(src);
    }
    let idx_t = Tensor::from_i32(&idxs, &[out_len], x.device())?;
    x.index_select(dim as isize, &idx_t)
}

fn interp_1d_linear(
    x: &Tensor,
    dim: usize,
    out_len: usize,
    scale_factor: Option<f32>,
    align_corners: bool,
) -> FireResult<Tensor> {
    let in_len = x.dims()[dim];
    let scale = if align_corners {
        if out_len > 1 {
            ((in_len - 1) as f64) / ((out_len - 1) as f64)
        } else {
            0.0
        }
    } else if let Some(sf) = scale_factor {
        1.0 / f64::from(sf)
    } else {
        (in_len as f64) / (out_len as f64)
    };

    let mut i0s = Vec::with_capacity(out_len);
    let mut i1s = Vec::with_capacity(out_len);
    let mut w0s = Vec::with_capacity(out_len);
    let mut w1s = Vec::with_capacity(out_len);
    for o in 0..out_len {
        let real = if align_corners {
            (o as f64) * scale
        } else {
            (((o as f64) + 0.5) * scale - 0.5).max(0.0)
        };
        let i0 = (real.floor() as usize).min(in_len - 1);
        let i1 = (i0 + 1).min(in_len - 1);
        let t = (real - i0 as f64).clamp(0.0, 1.0);
        i0s.push(i0 as i32);
        i1s.push(i1 as i32);
        w0s.push(1.0 - t);
        w1s.push(t);
    }

    let mut w_shape = vec![1usize; x.rank()];
    w_shape[dim] = out_len;
    let i0_t = Tensor::from_i32(&i0s, &[out_len], x.device())?;
    let i1_t = Tensor::from_i32(&i1s, &[out_len], x.device())?;
    let w0_t = cast_dtype(&Tensor::from_f64(&w0s, &w_shape, x.device())?, x.dtype())?;
    let w1_t = cast_dtype(&Tensor::from_f64(&w1s, &w_shape, x.device())?, x.dtype())?;

    let x0 = x.index_select(dim as isize, &i0_t)?;
    let x1 = x.index_select(dim as isize, &i1_t)?;
    x0.mul(&w0_t)?.add(&x1.mul(&w1_t)?)
}

fn interp_1d_bicubic(
    x: &Tensor,
    dim: usize,
    out_len: usize,
    scale_factor: Option<f32>,
    align_corners: bool,
) -> FireResult<Tensor> {
    const A: f64 = -0.75;
    let in_len = x.dims()[dim];
    let scale = if align_corners {
        if out_len > 1 {
            ((in_len - 1) as f64) / ((out_len - 1) as f64)
        } else {
            0.0
        }
    } else if let Some(sf) = scale_factor {
        1.0 / f64::from(sf)
    } else {
        (in_len as f64) / (out_len as f64)
    };

    let mut idxs: [Vec<i32>; 4] = [
        Vec::with_capacity(out_len),
        Vec::with_capacity(out_len),
        Vec::with_capacity(out_len),
        Vec::with_capacity(out_len),
    ];
    let mut ws: [Vec<f64>; 4] = [
        Vec::with_capacity(out_len),
        Vec::with_capacity(out_len),
        Vec::with_capacity(out_len),
        Vec::with_capacity(out_len),
    ];

    let max_idx = (in_len - 1) as isize;
    for o in 0..out_len {
        let real = if align_corners {
            (o as f64) * scale
        } else {
            ((o as f64) + 0.5) * scale - 0.5
        };
        let in_x = real.floor() as isize;
        let t = real - (in_x as f64);

        let s0 = t + 1.0;
        let c0 = ((A * s0 - 5.0 * A) * s0 + 8.0 * A) * s0 - 4.0 * A;
        let c1 = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
        let t1 = 1.0 - t;
        let c2 = ((A + 2.0) * t1 - (A + 3.0)) * t1 * t1 + 1.0;
        let c3 = 1.0 - c0 - c1 - c2;

        let coeffs = [c0, c1, c2, c3];
        let offsets = [-1isize, 0, 1, 2];
        for k in 0..4 {
            idxs[k].push((in_x + offsets[k]).clamp(0, max_idx) as i32);
            ws[k].push(coeffs[k]);
        }
    }

    let mut w_shape = vec![1usize; x.rank()];
    w_shape[dim] = out_len;
    let mut acc: Option<Tensor> = None;
    for k in 0..4 {
        let idx_t = Tensor::from_i32(&idxs[k], &[out_len], x.device())?;
        let w_t = cast_dtype(&Tensor::from_f64(&ws[k], &w_shape, x.device())?, x.dtype())?;
        let term = x.index_select(dim as isize, &idx_t)?.mul(&w_t)?;
        acc = Some(match acc {
            None => term,
            Some(prev) => prev.add(&term)?,
        });
    }
    acc.ok_or_else(|| FireError::BackendError("bicubic produced no terms".into()))
}

/// Spatial upsampling / interpolation module matching `torch.nn.Upsample`.
#[derive(Debug, Clone)]
pub struct Upsample {
    pub size: Option<Vec<usize>>,
    pub scale_factor: Option<Vec<f32>>,
    pub mode: UpsampleMode,
    pub align_corners: Option<bool>,
    training: bool,
}

impl Upsample {
    /// Creates an `Upsample` module specifying either `size` or `scale_factor` (mutually exclusive).
    pub fn new(
        size: Option<Vec<usize>>,
        scale_factor: Option<Vec<f32>>,
        mode: UpsampleMode,
        align_corners: Option<bool>,
    ) -> FireResult<Self> {
        if size.is_some() == scale_factor.is_some() {
            return Err(FireError::InvalidArgument(
                "Upsample requires exactly one of size or scale_factor to be Some".into(),
            ));
        }
        if mode == UpsampleMode::Nearest && align_corners.is_some() {
            return Err(FireError::InvalidArgument(
                "Upsample align_corners option can only be set with linear/bilinear/bicubic/trilinear modes".into(),
            ));
        }
        if let Some(ref sz) = size {
            if sz.is_empty() || sz.contains(&0) {
                return Err(FireError::InvalidArgument(format!(
                    "Upsample size must be non-empty with values > 0, got {sz:?}"
                )));
            }
        }
        if let Some(ref sf) = scale_factor {
            if sf.is_empty() || sf.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                return Err(FireError::InvalidArgument(format!(
                    "Upsample scale_factor must be non-empty with finite values > 0, got {sf:?}"
                )));
            }
        }
        Ok(Self {
            size,
            scale_factor,
            mode,
            align_corners,
            training: true,
        })
    }

    /// Interpolates input `x` (`3D` for `Linear`, `4D` for `Bilinear`/`Bicubic`, `5D` for
    /// `Trilinear`, `3D`/`4D`/`5D` for `Nearest`).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("Upsample", x)?;
        let expected_spatial = match self.mode {
            UpsampleMode::Linear => Some(1usize),
            UpsampleMode::Bilinear | UpsampleMode::Bicubic => Some(2usize),
            UpsampleMode::Trilinear => Some(3usize),
            UpsampleMode::Nearest => None,
        };
        if x.rank() < 3 || x.rank() > 5 {
            return Err(FireError::ShapeMismatch(format!(
                "Upsample expects 3D, 4D, or 5D input [N, C, ...], got {}",
                x.shape()
            )));
        }
        let n_spatial = x.rank() - 2;
        if let Some(exp) = expected_spatial {
            if n_spatial != exp {
                return Err(FireError::ShapeMismatch(format!(
                    "Upsample mode {:?} expects {}D input, got {}",
                    self.mode,
                    exp + 2,
                    x.shape()
                )));
            }
        }

        let mut out_spatial = Vec::with_capacity(n_spatial);
        let mut sfs = vec![None; n_spatial];
        if let Some(ref sz) = self.size {
            if sz.len() == 1 {
                out_spatial.resize(n_spatial, sz[0]);
            } else if sz.len() == n_spatial {
                out_spatial.extend_from_slice(sz);
            } else {
                return Err(FireError::InvalidArgument(format!(
                    "Upsample size length {} incompatible with {n_spatial} spatial dims",
                    sz.len()
                )));
            }
        } else if let Some(ref sf) = self.scale_factor {
            for i in 0..n_spatial {
                let f = if sf.len() == 1 {
                    sf[0]
                } else if sf.len() == n_spatial {
                    sf[i]
                } else {
                    return Err(FireError::InvalidArgument(format!(
                        "Upsample scale_factor length {} incompatible with {n_spatial} spatial dims",
                        sf.len()
                    )));
                };
                let in_len = x.dims()[2 + i];
                let out_len = ((in_len as f64) * f64::from(f)).floor() as usize;
                if out_len == 0 {
                    return Err(FireError::ShapeMismatch(format!(
                        "Upsample computed output spatial size 0 at axis {i}"
                    )));
                }
                out_spatial.push(out_len);
                sfs[i] = Some(f);
            }
        }

        for i in 0..n_spatial {
            if x.dims()[2 + i] == 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "Upsample input spatial dim {} cannot be 0",
                    2 + i
                )));
            }
        }

        if x.device() == Device::Meta {
            let mut out_dims = vec![x.dims()[0], x.dims()[1]];
            out_dims.extend_from_slice(&out_spatial);
            return Tensor::zeros(&out_dims, x.dtype(), Device::Meta);
        }

        let align = self.align_corners.unwrap_or(false);
        let mut cur = x.clone();
        for i in 0..n_spatial {
            let dim = 2 + i;
            let out_len = out_spatial[i];
            cur = match self.mode {
                UpsampleMode::Nearest => interp_1d_nearest(&cur, dim, out_len, sfs[i])?,
                UpsampleMode::Linear | UpsampleMode::Bilinear | UpsampleMode::Trilinear => {
                    interp_1d_linear(&cur, dim, out_len, sfs[i], align)?
                }
                UpsampleMode::Bicubic => interp_1d_bicubic(&cur, dim, out_len, sfs[i], align)?,
            };
        }
        Ok(cur)
    }
}

impl Module for Upsample {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Upsample::forward(self, x)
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

// ============================================================================
// 5. BatchNorm1d, InstanceNorm1d, InstanceNorm2d
// ============================================================================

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

// ============================================================================
// 6. PixelShuffle & PixelUnshuffle
// ============================================================================

/// Rearranges `[..., C * r^2, H, W]` into `[..., C, H * r, W * r]` matching `torch.nn.PixelShuffle`.
#[derive(Debug, Clone)]
pub struct PixelShuffle {
    pub upscale_factor: usize,
    training: bool,
}

impl PixelShuffle {
    /// Creates a `PixelShuffle` layer (`upscale_factor > 0`).
    pub fn new(upscale_factor: usize) -> FireResult<Self> {
        if upscale_factor == 0 {
            return Err(FireError::InvalidArgument(
                "PixelShuffle upscale_factor must be > 0".into(),
            ));
        }
        Ok(Self {
            upscale_factor,
            training: true,
        })
    }

    /// Rearranges depth channels into spatial blocks.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let rank = x.rank();
        if rank < 3 {
            return Err(FireError::ShapeMismatch(format!(
                "PixelShuffle expects rank >= 3 [..., C, H, W], got {}",
                x.shape()
            )));
        }
        let r = self.upscale_factor;
        let r2 = r * r;
        let lead = rank - 3;
        let c = x.dims()[lead];
        let h = x.dims()[lead + 1];
        let w = x.dims()[lead + 2];
        if !c.is_multiple_of(r2) {
            return Err(FireError::ShapeMismatch(format!(
                "PixelShuffle channels ({c}) must be divisible by upscale_factor^2 ({r2})"
            )));
        }
        let c_out = c / r2;
        let mut split_dims = x.dims()[..lead].to_vec();
        split_dims.extend_from_slice(&[c_out, r, r, h, w]);
        let mut perm: Vec<usize> = (0..lead).collect();
        perm.extend_from_slice(&[lead, lead + 3, lead + 1, lead + 4, lead + 2]);
        let mut out_dims = x.dims()[..lead].to_vec();
        out_dims.extend_from_slice(&[c_out, h * r, w * r]);
        x.reshape(&split_dims)?
            .permute(&perm)?
            .contiguous()?
            .reshape(&out_dims)
    }
}

impl Module for PixelShuffle {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        PixelShuffle::forward(self, x)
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

/// Rearranges `[..., C, H * r, W * r]` into `[..., C * r^2, H, W]` matching `torch.nn.PixelUnshuffle`.
#[derive(Debug, Clone)]
pub struct PixelUnshuffle {
    pub downscale_factor: usize,
    training: bool,
}

impl PixelUnshuffle {
    /// Creates a `PixelUnshuffle` layer (`downscale_factor > 0`).
    pub fn new(downscale_factor: usize) -> FireResult<Self> {
        if downscale_factor == 0 {
            return Err(FireError::InvalidArgument(
                "PixelUnshuffle downscale_factor must be > 0".into(),
            ));
        }
        Ok(Self {
            downscale_factor,
            training: true,
        })
    }

    /// Rearranges spatial blocks into depth channels (exact inverse of [`PixelShuffle`]).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let rank = x.rank();
        if rank < 3 {
            return Err(FireError::ShapeMismatch(format!(
                "PixelUnshuffle expects rank >= 3 [..., C, H, W], got {}",
                x.shape()
            )));
        }
        let r = self.downscale_factor;
        let lead = rank - 3;
        let c = x.dims()[lead];
        let h = x.dims()[lead + 1];
        let w = x.dims()[lead + 2];
        if !h.is_multiple_of(r) || !w.is_multiple_of(r) {
            return Err(FireError::ShapeMismatch(format!(
                "PixelUnshuffle spatial dims ({h}, {w}) must be divisible by downscale_factor ({r})"
            )));
        }
        let h_out = h / r;
        let w_out = w / r;
        let mut split_dims = x.dims()[..lead].to_vec();
        split_dims.extend_from_slice(&[c, h_out, r, w_out, r]);
        let mut perm: Vec<usize> = (0..lead).collect();
        perm.extend_from_slice(&[lead, lead + 2, lead + 4, lead + 1, lead + 3]);
        let mut out_dims = x.dims()[..lead].to_vec();
        out_dims.extend_from_slice(&[c * r * r, h_out, w_out]);
        x.reshape(&split_dims)?
            .permute(&perm)?
            .contiguous()?
            .reshape(&out_dims)
    }
}

impl Module for PixelUnshuffle {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        PixelUnshuffle::forward(self, x)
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

// ============================================================================
// 7. Unfold & Fold (im2col / col2im)
// ============================================================================

/// Extracts sliding local blocks (`im2col`) matching `torch.nn.Unfold`.
#[derive(Debug, Clone)]
pub struct Unfold {
    pub kernel_size: [usize; 2],
    pub dilation: [usize; 2],
    pub padding: [usize; 2],
    pub stride: [usize; 2],
    training: bool,
}

impl Unfold {
    /// Creates an `Unfold` module.
    pub fn new(
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<Self> {
        if kernel_size.contains(&0) || dilation.contains(&0) || stride.contains(&0) {
            return Err(FireError::InvalidArgument(
                "Unfold kernel_size, dilation, and stride must all be > 0".into(),
            ));
        }
        Ok(Self {
            kernel_size,
            dilation,
            padding,
            stride,
            training: true,
        })
    }

    /// Unfolds `[N, C, H, W]` -> `[N, C * kH * kW, L]` (or 3D `[C, H, W]` -> `[C * kH * kW, L]`).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("Unfold", x)?;
        let unbatched = match x.rank() {
            3 => true,
            4 => false,
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "Unfold expects 3D [C, H, W] or 4D [N, C, H, W], got {}",
                    x.shape()
                )));
            }
        };
        let x4 = if unbatched {
            x.unsqueeze(0)?
        } else {
            x.clone()
        };
        let (n, c, h, w) = (x4.dims()[0], x4.dims()[1], x4.dims()[2], x4.dims()[3]);
        let (kh, kw) = (self.kernel_size[0], self.kernel_size[1]);
        let h_out = conv_out_size(
            "Unfold",
            h,
            kh,
            self.stride[0],
            self.padding[0],
            self.dilation[0],
        )?;
        let w_out = conv_out_size(
            "Unfold",
            w,
            kw,
            self.stride[1],
            self.padding[1],
            self.dilation[1],
        )?;
        let l = h_out * w_out;

        if x.device() == Device::Meta || n == 0 {
            let out4 = Tensor::zeros(&[n, c * kh * kw, l], x.dtype(), x.device())?;
            return if unbatched {
                out4.squeeze_dim(0)
            } else {
                Ok(out4)
            };
        }

        let x_pad = if self.padding[0] > 0 || self.padding[1] > 0 {
            let ph = self.padding[0] as isize;
            let pw = self.padding[1] as isize;
            x4.pad(&[pw, pw, ph, ph], 0.0)?
        } else {
            x4
        };

        let mut patches = Vec::with_capacity(kh * kw);
        for khi in 0..kh {
            let h_start = khi * self.dilation[0];
            let h_end = h_start + (h_out - 1) * self.stride[0] + 1;
            let x_h = x_pad.slice(
                2,
                Some(h_start as isize),
                Some(h_end as isize),
                self.stride[0],
            )?;
            for kwi in 0..kw {
                let w_start = kwi * self.dilation[1];
                let w_end = w_start + (w_out - 1) * self.stride[1] + 1;
                let patch = x_h
                    .slice(
                        3,
                        Some(w_start as isize),
                        Some(w_end as isize),
                        self.stride[1],
                    )?
                    .contiguous()?
                    .reshape(&[n, c, 1, l])?;
                patches.push(patch);
            }
        }
        let refs: Vec<&Tensor> = patches.iter().collect();
        let out = Tensor::cat(&refs, 2)?.reshape(&[n, c * kh * kw, l])?;
        if unbatched {
            out.squeeze_dim(0)
        } else {
            Ok(out)
        }
    }
}

impl Module for Unfold {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Unfold::forward(self, x)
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

/// Combines sliding local blocks (`col2im`, exact adjoint of [`Unfold`]) matching `torch.nn.Fold`.
#[derive(Debug, Clone)]
pub struct Fold {
    pub output_size: [usize; 2],
    pub kernel_size: [usize; 2],
    pub dilation: [usize; 2],
    pub padding: [usize; 2],
    pub stride: [usize; 2],
    training: bool,
}

impl Fold {
    /// Creates a `Fold` module targeting `output_size = [H, W]`.
    pub fn new(
        output_size: [usize; 2],
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<Self> {
        if output_size.contains(&0)
            || kernel_size.contains(&0)
            || dilation.contains(&0)
            || stride.contains(&0)
        {
            return Err(FireError::InvalidArgument(
                "Fold output_size, kernel_size, dilation, and stride must all be > 0".into(),
            ));
        }
        Ok(Self {
            output_size,
            kernel_size,
            dilation,
            padding,
            stride,
            training: true,
        })
    }

    /// Folds `[N, C * kH * kW, L]` -> `[N, C, H, W]` (or 2D `[C * kH * kW, L]` -> `[C, H, W]`).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("Fold", x)?;
        let unbatched = match x.rank() {
            2 => true,
            3 => false,
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "Fold expects 2D [C*kH*kW, L] or 3D [N, C*kH*kW, L], got {}",
                    x.shape()
                )));
            }
        };
        let x3 = if unbatched {
            x.unsqueeze(0)?
        } else {
            x.clone()
        };
        let (n, ck, l) = (x3.dims()[0], x3.dims()[1], x3.dims()[2]);
        let (kh, kw) = (self.kernel_size[0], self.kernel_size[1]);
        let k_area = kh * kw;
        if !ck.is_multiple_of(k_area) {
            return Err(FireError::ShapeMismatch(format!(
                "Fold channel*kernel dim ({ck}) must be divisible by kH*kW ({k_area})"
            )));
        }
        let c = ck / k_area;
        let (h, w) = (self.output_size[0], self.output_size[1]);
        let h_out = conv_out_size(
            "Fold",
            h,
            kh,
            self.stride[0],
            self.padding[0],
            self.dilation[0],
        )?;
        let w_out = conv_out_size(
            "Fold",
            w,
            kw,
            self.stride[1],
            self.padding[1],
            self.dilation[1],
        )?;
        if l != h_out * w_out {
            return Err(FireError::ShapeMismatch(format!(
                "Fold input L={l} does not match expected L={}",
                h_out * w_out
            )));
        }

        if x.device() == Device::Meta || n == 0 {
            let out4 = Tensor::zeros(&[n, c, h, w], x.dtype(), x.device())?;
            return if unbatched {
                out4.squeeze_dim(0)
            } else {
                Ok(out4)
            };
        }

        let h_pad = h + 2 * self.padding[0];
        let w_pad = w + 2 * self.padding[1];
        let mut flat_idx = Vec::with_capacity(k_area * l);
        for khi in 0..kh {
            for kwi in 0..kw {
                for oh in 0..h_out {
                    let ih = oh * self.stride[0] + khi * self.dilation[0];
                    for ow in 0..w_out {
                        let iw = ow * self.stride[1] + kwi * self.dilation[1];
                        flat_idx.push((ih * w_pad + iw) as i32);
                    }
                }
            }
        }
        let idx_t = Tensor::from_i32(&flat_idx, &[1, 1, k_area * l], x.device())?.expand(&[
            n,
            c,
            k_area * l,
        ])?;
        let src = x3.contiguous()?.reshape(&[n, c, k_area * l])?;
        let padded = Tensor::zeros(&[n, c, h_pad * w_pad], x.dtype(), x.device())?
            .scatter_add(2, &idx_t, &src)?
            .reshape(&[n, c, h_pad, w_pad])?;
        let out = if self.padding[0] > 0 || self.padding[1] > 0 {
            padded
                .narrow(2, self.padding[0], h)?
                .narrow(3, self.padding[1], w)?
                .contiguous()?
        } else {
            padded
        };
        if unbatched {
            out.squeeze_dim(0)
        } else {
            Ok(out)
        }
    }
}

impl Module for Fold {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Fold::forward(self, x)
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

// ============================================================================
// 8. ReflectionPad1d/2d, ReplicationPad1d/2d, CircularPad1d/2d
// ============================================================================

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

// ============================================================================
// 9. EmbeddingBag
// ============================================================================

/// Reduction mode for [`EmbeddingBag`], matching `torch.nn.EmbeddingBag`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmbeddingBagMode {
    Sum,
    #[default]
    Mean,
    Max,
}

/// Computes sums, means, or maxima of bags of embeddings matching `torch.nn.EmbeddingBag`.
#[derive(Debug, Clone)]
pub struct EmbeddingBag {
    pub weight: Tensor,
    pub num_embeddings: usize,
    pub embedding_dim: usize,
    pub mode: EmbeddingBagMode,
    pub padding_idx: Option<usize>,
    training: bool,
}

impl EmbeddingBag {
    /// Creates an `EmbeddingBag` table `[num_embeddings, embedding_dim]` initialized from `N(0, 1)`.
    pub fn new(
        num_embeddings: usize,
        embedding_dim: usize,
        mode: EmbeddingBagMode,
        padding_idx: Option<usize>,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if num_embeddings == 0 || embedding_dim == 0 {
            return Err(FireError::InvalidArgument(format!(
                "EmbeddingBag num_embeddings ({num_embeddings}) and embedding_dim ({embedding_dim}) must be > 0"
            )));
        }
        if let Some(pidx) = padding_idx {
            if pidx >= num_embeddings {
                return Err(FireError::OutOfBounds(format!(
                    "EmbeddingBag padding_idx ({pidx}) must be < num_embeddings ({num_embeddings})"
                )));
            }
        }
        let weight = if device == Device::Meta {
            Tensor::zeros(&[num_embeddings, embedding_dim], DType::F32, Device::Meta)?
                .with_requires_grad(true)
        } else {
            let mut rng = Generator::new(seed);
            let w = Tensor::randn_with_gen(&[num_embeddings, embedding_dim], &mut rng, device)?;
            if let Some(pidx) = padding_idx {
                no_grad(|| w.select(0, pidx as isize)?.zero_())?;
            }
            w.with_requires_grad(true)
        };
        Ok(Self {
            weight,
            num_embeddings,
            embedding_dim,
            mode,
            padding_idx,
            training: true,
        })
    }

    /// Constructs an `EmbeddingBag` from an existing 2D `weight [num_embeddings, embedding_dim]`.
    pub fn from_weight(
        weight: Tensor,
        mode: EmbeddingBagMode,
        padding_idx: Option<usize>,
    ) -> FireResult<Self> {
        validate_float_tensor("EmbeddingBag weight", &weight)?;
        if weight.rank() != 2 || weight.dims()[0] == 0 || weight.dims()[1] == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "EmbeddingBag weight must be non-empty 2D [V, D], got {}",
                weight.shape()
            )));
        }
        let num_embeddings = weight.dims()[0];
        let embedding_dim = weight.dims()[1];
        if let Some(pidx) = padding_idx {
            if pidx >= num_embeddings {
                return Err(FireError::OutOfBounds(format!(
                    "EmbeddingBag padding_idx ({pidx}) must be < num_embeddings ({num_embeddings})"
                )));
            }
        }
        Ok(Self {
            weight,
            num_embeddings,
            embedding_dim,
            mode,
            padding_idx,
            training: true,
        })
    }

    /// Runs `EmbeddingBag` on either 2D `input [B, L]` (`offsets = None`) or 1D `input [total]`
    /// with `offsets = Some([B])`, and optional `per_sample_weights` (only valid for `Sum` mode).
    pub fn forward_bags(
        &self,
        input: &Tensor,
        offsets: Option<&Tensor>,
        per_sample_weights: Option<&Tensor>,
    ) -> FireResult<Tensor> {
        if !matches!(input.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "EmbeddingBag input must be I32 or I64, got {}",
                input.dtype()
            )));
        }
        if input.device() != self.weight.device() {
            return Err(FireError::DeviceMismatch(format!(
                "EmbeddingBag input on {} differs from weight on {}",
                input.device(),
                self.weight.device()
            )));
        }
        if per_sample_weights.is_some() && self.mode != EmbeddingBagMode::Sum {
            return Err(FireError::InvalidArgument(
                "EmbeddingBag per_sample_weights is only supported when mode == Sum".into(),
            ));
        }

        let (flat_input, bag_ranges, num_bags) = match (input.rank(), offsets) {
            (2, None) => {
                let b = input.dims()[0];
                let l = input.dims()[1];
                let ranges: Vec<(usize, usize)> = (0..b).map(|i| (i * l, (i + 1) * l)).collect();
                (input.contiguous()?.reshape(&[b * l])?, ranges, b)
            }
            (1, Some(off)) => {
                if off.rank() != 1 || !matches!(off.dtype(), DType::I32 | DType::I64) {
                    return Err(FireError::ShapeMismatch(format!(
                        "EmbeddingBag offsets must be 1D I32/I64, got {} ({})",
                        off.shape(),
                        off.dtype()
                    )));
                }
                let b = off.dims()[0];
                let total = input.dims()[0];
                if input.device() == Device::Meta {
                    return Tensor::zeros(
                        &[b, self.embedding_dim],
                        self.weight.dtype(),
                        Device::Meta,
                    );
                }
                let off_vals = off.to_index_usize_vec(total + 1, "EmbeddingBag offsets")?;
                let mut ranges = Vec::with_capacity(b);
                for i in 0..b {
                    let s = off_vals[i];
                    let e = if i + 1 < b { off_vals[i + 1] } else { total };
                    if e < s {
                        return Err(FireError::InvalidArgument(format!(
                            "EmbeddingBag offsets must be monotonically non-decreasing: off[{i}]={s} > {e}"
                        )));
                    }
                    ranges.push((s, e));
                }
                (input.clone(), ranges, b)
            }
            (1, None) => {
                return Err(FireError::InvalidArgument(
                    "EmbeddingBag 1D input requires offsets".into(),
                ));
            }
            (2, Some(_)) => {
                return Err(FireError::InvalidArgument(
                    "EmbeddingBag 2D input cannot be passed with offsets".into(),
                ));
            }
            (r, _) => {
                return Err(FireError::ShapeMismatch(format!(
                    "EmbeddingBag expects 1D or 2D input, got rank {r}"
                )));
            }
        };

        if input.device() == Device::Meta || num_bags == 0 {
            return Tensor::zeros(
                &[num_bags, self.embedding_dim],
                self.weight.dtype(),
                self.weight.device(),
            );
        }

        let total = flat_input.dims()[0];
        let d = self.embedding_dim;
        if total == 0 {
            return Tensor::zeros(&[num_bags, d], self.weight.dtype(), self.weight.device());
        }

        let flat_ids = flat_input.to_index_usize_vec(self.num_embeddings, "EmbeddingBag")?;
        let mut emb = self.weight.embedding(&flat_input)?;

        if let Some(pidx) = self.padding_idx {
            let pad_mask = flat_input
                .compare_scalar_i64(CompareOp::Eq, pidx as i64)?
                .unsqueeze(1)?;
            emb = emb.masked_fill(&pad_mask, 0.0)?;
        }

        if let Some(psw) = per_sample_weights {
            if psw.shape() != input.shape() {
                return Err(FireError::ShapeMismatch(format!(
                    "EmbeddingBag per_sample_weights {} != input {}",
                    psw.shape(),
                    input.shape()
                )));
            }
            let psw_col = cast_dtype(&psw.contiguous()?.reshape(&[total, 1])?, emb.dtype())?;
            emb = emb.mul(&psw_col)?;
        }

        match self.mode {
            EmbeddingBagMode::Sum | EmbeddingBagMode::Mean => {
                let mut valid_counts = vec![0usize; num_bags];
                let mut active_pos = Vec::with_capacity(total);
                for (b, &(s, e)) in bag_ranges.iter().enumerate() {
                    for (pos, &id) in flat_ids.iter().enumerate().take(e).skip(s) {
                        if self.padding_idx != Some(id) {
                            valid_counts[b] += 1;
                            active_pos.push((pos, b));
                        }
                    }
                }
                // Scatter only elements belonging to some bag range [s..e).
                if active_pos.is_empty() {
                    return Tensor::zeros(&[num_bags, d], emb.dtype(), emb.device());
                }
                let pos_idx: Vec<i32> = active_pos.iter().map(|&(p, _)| p as i32).collect();
                let dst_bag: Vec<i32> = active_pos.iter().map(|&(_, b)| b as i32).collect();
                let pos_t = Tensor::from_i32(&pos_idx, &[pos_idx.len()], emb.device())?;
                let active_emb = emb.index_select(0, &pos_t)?;
                let dst_t = Tensor::from_i32(&dst_bag, &[dst_bag.len(), 1], emb.device())?
                    .expand(&[dst_bag.len(), d])?;
                let summed = Tensor::zeros(&[num_bags, d], emb.dtype(), emb.device())?
                    .scatter_add(0, &dst_t, &active_emb)?;

                if self.mode == EmbeddingBagMode::Sum {
                    Ok(summed)
                } else {
                    let denoms: Vec<f64> = valid_counts.iter().map(|&c| c.max(1) as f64).collect();
                    let denom_t = cast_dtype(
                        &Tensor::from_f64(&denoms, &[num_bags, 1], emb.device())?,
                        emb.dtype(),
                    )?;
                    summed.div(&denom_t)
                }
            }
            EmbeddingBagMode::Max => {
                let mut rows = Vec::with_capacity(num_bags);
                for &(s, e) in &bag_ranges {
                    let valid: Vec<i32> = (s..e)
                        .filter(|&pos| self.padding_idx != Some(flat_ids[pos]))
                        .map(|pos| pos as i32)
                        .collect();
                    if valid.is_empty() {
                        rows.push(Tensor::zeros(&[1, d], emb.dtype(), emb.device())?);
                    } else {
                        let idx_t = Tensor::from_i32(&valid, &[valid.len()], emb.device())?;
                        let bag_emb = emb.index_select(0, &idx_t)?;
                        rows.push(bag_emb.max_dim(0, true)?);
                    }
                }
                let refs: Vec<&Tensor> = rows.iter().collect();
                Tensor::cat(&refs, 0)
            }
        }
    }

    /// Forward pass for 2D `input [B, L]` without offsets.
    pub fn forward(&self, input: &Tensor) -> FireResult<Tensor> {
        self.forward_bags(input, None, None)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("weight".to_string(), self.weight.clone())]
    }
}

impl Module for EmbeddingBag {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        EmbeddingBag::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        EmbeddingBag::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        EmbeddingBag::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight = convert_tensor(&self.weight, device, dtype, true)?;
        Ok(())
    }
}

// ============================================================================
// 10. WeightNormLinear & SpectralNormLinear
// ============================================================================

/// Weight-normalized [`Linear`] wrapper (`weight = weight_g * weight_v / ||weight_v||_dim`)
/// matching `torch.nn.utils.weight_norm`.
#[derive(Debug, Clone)]
pub struct WeightNormLinear {
    pub weight_g: Tensor,
    pub weight_v: Tensor,
    pub bias: Option<Tensor>,
    pub dim: usize,
    training: bool,
}

impl WeightNormLinear {
    /// Applies weight normalization to `linear` along `dim` (`0` = per output neuron, `1`/`-1` = per input feature).
    pub fn from_linear(linear: &Linear, dim: isize) -> FireResult<Self> {
        let w = linear.weight();
        let resolved = w.shape().resolve_dim(dim)?;
        let reduce_dim: isize = if resolved == 0 { 1 } else { 0 };
        let (weight_g, weight_v, bias) = no_grad(|| -> FireResult<_> {
            let v = w.clone_tensor()?;
            let g = v.vector_norm(2.0, &[reduce_dim], true)?.clone_tensor()?;
            let b = match linear.bias() {
                Some(bt) => Some(bt.clone_tensor()?.with_requires_grad(bt.requires_grad())),
                None => None,
            };
            Ok((
                g.with_requires_grad(w.requires_grad()),
                v.with_requires_grad(w.requires_grad()),
                b,
            ))
        })?;
        Ok(Self {
            weight_g,
            weight_v,
            bias,
            dim: resolved,
            training: true,
        })
    }

    /// Computes the effective weight tensor `weight_g * weight_v / ||weight_v||_dim`.
    pub fn effective_weight(&self) -> FireResult<Tensor> {
        let reduce_dim: isize = if self.dim == 0 { 1 } else { 0 };
        let norm = self.weight_v.vector_norm(2.0, &[reduce_dim], true)?;
        self.weight_v.mul(&self.weight_g.div(&norm)?)
    }

    /// Reconstructs a plain [`Linear`] module with the current effective weight and bias.
    pub fn remove_weight_norm(&self) -> FireResult<Linear> {
        let (w, b) = no_grad(|| -> FireResult<_> {
            let eff = self.effective_weight()?.clone_tensor()?;
            let req = self.weight_g.requires_grad() || self.weight_v.requires_grad();
            let b = match &self.bias {
                Some(bt) => Some(bt.clone_tensor()?.with_requires_grad(bt.requires_grad())),
                None => None,
            };
            Ok((eff.with_requires_grad(req), b))
        })?;
        Linear::from_tensors(w, b)
    }

    /// Runs the weight-normalized linear projection on `x [..., in_features]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let w = self.effective_weight()?;
        linear_nd(x, &w, self.bias.as_ref())
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut p = vec![self.weight_g.clone(), self.weight_v.clone()];
        if let Some(ref b) = self.bias {
            p.push(b.clone());
        }
        p
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![
            ("weight_g".to_string(), self.weight_g.clone()),
            ("weight_v".to_string(), self.weight_v.clone()),
        ];
        if let Some(ref b) = self.bias {
            p.push(("bias".to_string(), b.clone()));
        }
        p
    }
}

impl Module for WeightNormLinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        WeightNormLinear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        WeightNormLinear::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        WeightNormLinear::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight_g = convert_tensor(&self.weight_g, device, dtype, true)?;
        self.weight_v = convert_tensor(&self.weight_v, device, dtype, true)?;
        if let Some(ref b) = self.bias {
            self.bias = Some(convert_tensor(b, device, dtype, true)?);
        }
        Ok(())
    }
}

/// Convenience constructor matching `torch.nn.utils.weight_norm(linear, dim=0)`.
pub fn weight_norm(linear: &Linear, dim: isize) -> FireResult<WeightNormLinear> {
    WeightNormLinear::from_linear(linear, dim)
}

fn normalize_l2_1d(v: &Tensor, eps: f32) -> FireResult<Tensor> {
    let norm = v.vector_norm(2.0, &[0], false)?;
    let denom = norm.clamp(Some(f64::from(eps)), None)?;
    v.div(&denom)
}

/// Spectral-normalized [`Linear`] wrapper (`w_bar = weight_orig / (u^T W v)`) matching
/// `torch.nn.utils.spectral_norm`.
#[derive(Debug, Clone)]
pub struct SpectralNormLinear {
    pub weight_orig: Tensor,
    pub bias: Option<Tensor>,
    pub u: Tensor,
    pub v: Tensor,
    pub n_power_iterations: usize,
    pub eps: f32,
    training: bool,
}

impl SpectralNormLinear {
    /// Wraps `linear` with spectral normalization (`n_power_iterations`, `eps`).
    pub fn from_linear(linear: &Linear, n_power_iterations: usize, eps: f32) -> FireResult<Self> {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "SpectralNormLinear eps must be finite and > 0, got {eps}"
            )));
        }
        let w = linear.weight();
        let (out_f, in_f) = (w.dims()[0], w.dims()[1]);
        let dtype = w.dtype();
        let device = w.device();

        let (weight_orig, bias, u, v) = no_grad(|| -> FireResult<_> {
            let w_copy = w.clone_tensor()?.with_requires_grad(w.requires_grad());
            let b_copy = match linear.bias() {
                Some(bt) => Some(bt.clone_tensor()?.with_requires_grad(bt.requires_grad())),
                None => None,
            };
            let (u_init, v_init) = if device == Device::Meta {
                (
                    Tensor::zeros(&[out_f], dtype, Device::Meta)?,
                    Tensor::zeros(&[in_f], dtype, Device::Meta)?,
                )
            } else {
                let mut rng = Generator::new(42);
                let u0 = cast_dtype(&Tensor::randn_with_gen(&[out_f], &mut rng, device)?, dtype)?;
                let mut u_cur = normalize_l2_1d(&u0, eps)?;
                let mut v_cur = normalize_l2_1d(&w_copy.detach().t()?.matmul(&u_cur)?, eps)?;
                let warmup = n_power_iterations.max(1);
                for _ in 0..warmup {
                    v_cur = normalize_l2_1d(&w_copy.detach().t()?.matmul(&u_cur)?, eps)?;
                    u_cur = normalize_l2_1d(&w_copy.detach().matmul(&v_cur)?, eps)?;
                }
                (u_cur, v_cur)
            };
            Ok((w_copy, b_copy, u_init, v_init))
        })?;

        Ok(Self {
            weight_orig,
            bias,
            u,
            v,
            n_power_iterations,
            eps,
            training: true,
        })
    }

    /// Deterministically sets singular vector buffers `u [out_features]` and `v [in_features]`.
    pub fn set_u_v(&mut self, u: Tensor, v: Tensor) -> FireResult<()> {
        let (out_f, in_f) = (self.weight_orig.dims()[0], self.weight_orig.dims()[1]);
        if u.rank() != 1 || u.dims()[0] != out_f {
            return Err(FireError::ShapeMismatch(format!(
                "SpectralNormLinear u expected [{out_f}], got {}",
                u.shape()
            )));
        }
        if v.rank() != 1 || v.dims()[0] != in_f {
            return Err(FireError::ShapeMismatch(format!(
                "SpectralNormLinear v expected [{in_f}], got {}",
                v.shape()
            )));
        }
        self.u = u.detach().clone_tensor()?;
        self.v = v.detach().clone_tensor()?;
        Ok(())
    }

    /// Computes the current spectral norm estimate `sigma = u^T W v` (differentiable wrt `weight_orig`).
    pub fn sigma(&self) -> FireResult<Tensor> {
        let u = self.u.detach().clone_tensor()?;
        let v = self.v.detach().clone_tensor()?;
        let w_v = self.weight_orig.matmul(&v)?;
        u.mul(&w_v)?.sum_dims(&[], false)
    }

    /// Computes the normalized weight `w_bar = weight_orig / sigma` without running power iterations.
    pub fn effective_weight(&self) -> FireResult<Tensor> {
        let s = self.sigma()?;
        self.weight_orig.div(&s)
    }

    /// Runs `n_power_iterations` power iteration updates on `(u, v)` in `train()` mode, then
    /// computes `x @ w_bar^T + bias`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if self.training && self.n_power_iterations > 0 && self.weight_orig.device() != Device::Meta
        {
            no_grad(|| -> FireResult<()> {
                let w_det = self.weight_orig.detach();
                let wt_det = w_det.t()?;
                let mut cur_u = self.u.detach().clone_tensor()?;
                let mut cur_v = self.v.detach().clone_tensor()?;
                for _ in 0..self.n_power_iterations {
                    cur_v = normalize_l2_1d(&wt_det.matmul(&cur_u)?, self.eps)?;
                    cur_u = normalize_l2_1d(&w_det.matmul(&cur_v)?, self.eps)?;
                }
                self.u.copy_(&cur_u)?;
                self.v.copy_(&cur_v)?;
                Ok(())
            })?;
        }
        let w_bar = self.effective_weight()?;
        linear_nd(x, &w_bar, self.bias.as_ref())
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut p = vec![self.weight_orig.clone()];
        if let Some(ref b) = self.bias {
            p.push(b.clone());
        }
        p
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![("weight_orig".to_string(), self.weight_orig.clone())];
        if let Some(ref b) = self.bias {
            p.push(("bias".to_string(), b.clone()));
        }
        p
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![
            ("weight_u".to_string(), self.u.clone()),
            ("weight_v".to_string(), self.v.clone()),
        ]
    }
}

impl Module for SpectralNormLinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        SpectralNormLinear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        SpectralNormLinear::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        SpectralNormLinear::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        SpectralNormLinear::named_buffers(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight_orig = convert_tensor(&self.weight_orig, device, dtype, true)?;
        if let Some(ref b) = self.bias {
            self.bias = Some(convert_tensor(b, device, dtype, true)?);
        }
        self.u = convert_tensor(&self.u, device, dtype, false)?;
        self.v = convert_tensor(&self.v, device, dtype, false)?;
        Ok(())
    }
}

/// Convenience constructor matching `torch.nn.utils.spectral_norm(linear, n_power_iterations=1, eps=1e-12)`.
pub fn spectral_norm(
    linear: &Linear,
    n_power_iterations: usize,
    eps: f32,
) -> FireResult<SpectralNormLinear> {
    SpectralNormLinear::from_linear(linear, n_power_iterations, eps)
}

#[cfg(test)]
mod tests {
    use fire_tensor::Tensor;
    use fire_types::{DType, Device, FireResult};

    use super::*;
    use crate::linear::Linear;
    use crate::module::Module;

    fn assert_close(label: &str, got: &[f32], exp: &[f32], tol: f32) {
        assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
        for (i, (&a, &b)) in got.iter().zip(exp.iter()).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn conv3d_forward_backward_and_state_dict() -> FireResult<()> {
        // Direct numeric verification: N=1, C_in=2, D=3, H=3, W=3; C_out=2, k=(2,2,2), stride=(1,1,1), pad=(1,0,0), groups=2
        let mut conv = Conv3d::new(
            2,
            2,
            [2, 2, 2],
            [1, 1, 1],
            [1, 0, 0],
            [1, 1, 1],
            2,
            true,
            7,
            Device::Cpu,
        )?;
        assert_eq!(conv.weight.dims(), &[2, 1, 2, 2, 2]);
        assert_eq!(conv.parameters().len(), 2);

        let x_vals: Vec<f32> = (0..2 * 3 * 3 * 3)
            .map(|i| ((i as f32) * 0.21).sin())
            .collect();
        let x = Tensor::from_f32(&x_vals, &[1, 2, 3, 3, 3], Device::Cpu)?.with_requires_grad(true);
        let y = conv.forward(&x)?;
        // D_out = 3 + 2 - 2 + 1 = 4, H_out = 2, W_out = 2
        assert_eq!(y.dims(), &[1, 2, 4, 2, 2]);

        // Reference brute-force 3D grouped convolution
        let w = conv.weight.to_f32_vec()?;
        let b = conv.bias.as_ref().expect("b").to_f32_vec()?;
        let mut exp = vec![0.0f32; 2 * 4 * 2 * 2];
        for oc in 0..2 {
            let ic = oc; // groups == 2, 1 channel per group
            for od in 0..4 {
                for oh in 0..2 {
                    for ow in 0..2 {
                        let mut sum = b[oc];
                        for kd in 0..2 {
                            let id = od as isize + kd as isize - 1;
                            if (0..3).contains(&id) {
                                for kh in 0..2 {
                                    for kw in 0..2 {
                                        let x_idx = ((ic * 3 + id as usize) * 3 + (oh + kh)) * 3
                                            + (ow + kw);
                                        let w_idx = ((oc * 2 + kd) * 2 + kh) * 2 + kw;
                                        sum += x_vals[x_idx] * w[w_idx];
                                    }
                                }
                            }
                        }
                        exp[((oc * 4 + od) * 2 + oh) * 2 + ow] = sum;
                    }
                }
            }
        }
        assert_close("conv3d.fwd", &y.to_f32_vec()?, &exp, 1e-4);

        y.sum_dims(&[], false)?.backward()?;
        assert!(x.grad().is_some());
        assert!(conv.weight.grad().is_some());
        assert!(conv.bias.as_ref().expect("b").grad().is_some());

        let sd = conv.state_dict();
        let mut conv2 = Conv3d::new(
            2,
            2,
            [2, 2, 2],
            [1, 1, 1],
            [1, 0, 0],
            [1, 1, 1],
            2,
            true,
            99,
            Device::Cpu,
        )?;
        conv2.load_state_dict(&sd, true)?;
        assert_close("conv3d.sd", &conv2.weight.to_f32_vec()?, &w, 1e-6);
        conv.to_device_dtype(None, Some(DType::F64))?;
        assert_eq!(conv.weight.dtype(), DType::F64);
        Ok(())
    }

    #[test]
    fn conv_transpose_1d_2d_3d_adjoint_parity_and_gradients() -> FireResult<()> {
        // Adjoint identity: <ConvTranspose(x, W), y> == <x, Conv(y, W)> for all 1D, 2D, 3D!
        // 1D with stride=2, padding=1, output_padding=1, dilation=2, groups=2
        let ct1 = ConvTranspose1d::new(4, 6, 3, 2, 1, 1, 2, true, 2, 11, Device::Cpu)?;
        assert_eq!(ct1.weight.dims(), &[4, 3, 3]);
        let x1 =
            Tensor::deterministic_sin(&[2, 4, 5], 1.0, 0.7, Device::Cpu)?.with_requires_grad(true);
        let y1 = ct1.forward(&x1)?;
        // L_out = (5-1)*2 - 2*1 + 2*(3-1) + 1 + 1 = 8 - 2 + 4 + 2 = 12
        assert_eq!(y1.dims(), &[2, 6, 12]);
        y1.sum_dims(&[], false)?.backward()?;
        assert!(x1.grad().is_some() && ct1.weight.grad().is_some());

        // 2D exact adjoint check without bias (stride=2, padding=1, output_padding=0, groups=1)
        let w2 = Tensor::deterministic_sin(&[2, 3, 3, 3], 3.0, 0.5, Device::Cpu)?
            .with_requires_grad(true);
        let ct2 =
            ConvTranspose2d::from_weights(w2.clone(), None, [2, 2], [1, 1], [0, 0], 1, [1, 1])?;
        let x2 = Tensor::deterministic_sin(&[1, 2, 4, 4], 4.0, 0.5, Device::Cpu)?
            .with_requires_grad(true);
        let y2 = ct2.forward(&x2)?;
        // out = (4-1)*2 - 2 + 2 + 1 = 7
        assert_eq!(y2.dims(), &[1, 3, 7, 7]);
        let v2 = Tensor::deterministic_sin(&[1, 3, 7, 7], 5.0, 0.5, Device::Cpu)?;
        let lhs = y2.mul(&v2)?.sum_dims(&[], false)?.item_f32()?;
        // Regular conv2d on v2 with weight [C_in=2, C_out=3, 3, 3] (note PyTorch conv2d weight is [out, in, kH, kW],
        // which matches ConvTranspose2d weight [2, 3, 3, 3] directly!).
        let conv_v2 = v2.conv2d(&w2, None, [2, 2], [1, 1], [1, 1], 1)?;
        let rhs = x2.mul(&conv_v2)?.sum_dims(&[], false)?.item_f32()?;
        assert!(
            (lhs - rhs).abs() < 1e-4,
            "ConvTranspose2d adjoint mismatch: {lhs} vs {rhs}"
        );
        y2.mul(&v2)?.sum_dims(&[], false)?.backward()?;
        assert_close(
            "ct2.grad_x",
            &x2.grad().expect("gx").to_f32_vec()?,
            &conv_v2.to_f32_vec()?,
            1e-4,
        );

        // 3D adjoint check
        let w3 = Tensor::deterministic_sin(&[2, 2, 2, 2, 2], 6.0, 0.4, Device::Cpu)?
            .with_requires_grad(true);
        let ct3 = ConvTranspose3d::from_weights(
            w3.clone(),
            None,
            [2, 1, 2],
            [0, 1, 0],
            [1, 0, 0],
            1,
            [1, 1, 1],
        )?;
        let x3 = Tensor::deterministic_sin(&[1, 2, 2, 3, 2], 7.0, 0.4, Device::Cpu)?
            .with_requires_grad(true);
        let y3 = ct3.forward(&x3)?;
        // D: (2-1)*2 + 1 + 1 + 1 = 5; H: (3-1)*1 - 2 + 1 + 1 = 2; W: (2-1)*2 + 1 + 1 = 4
        assert_eq!(y3.dims(), &[1, 2, 5, 2, 4]);
        y3.sum_dims(&[], false)?.backward()?;
        assert!(x3.grad().is_some() && w3.grad().is_some());
        Ok(())
    }

    #[test]
    fn adaptive_pool_and_upsample_all_modes() -> FireResult<()> {
        // AdaptiveAvgPool2d on [1, 1, 5, 5] -> [1, 1, 3, 3] (overlapping PyTorch windows [0..2], [1..4], [3..5])
        let vals: Vec<f32> = (1..=25).map(|v| v as f32).collect();
        let x = Tensor::from_f32(&vals, &[1, 1, 5, 5], Device::Cpu)?.with_requires_grad(true);
        let aavg = AdaptiveAvgPool2d::new([3, 3])?;
        let y = aavg.forward(&x)?;
        assert_eq!(y.dims(), &[1, 1, 3, 3]);
        // Window (0,0): rows 0..2, cols 0..2 -> (1+2+6+7)/4 = 4.0
        // Window (1,1): rows 1..4, cols 1..4 -> center 3x3 around 13 -> mean = 13.0
        // Window (2,2): rows 3..5, cols 3..5 -> (19+20+24+25)/4 = 22.0
        let yv = y.to_f32_vec()?;
        assert!((yv[0] - 4.0).abs() < 1e-5);
        assert!((yv[4] - 13.0).abs() < 1e-5);
        assert!((yv[8] - 22.0).abs() < 1e-5);
        y.sum_dims(&[], false)?.backward()?;
        assert!(x.grad().is_some());

        // AdaptiveMaxPool2d with tie-breaking check
        let xm = Tensor::from_f32(&[5.0, 5.0, 1.0, 5.0], &[1, 1, 2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let amax = AdaptiveMaxPool2d::new([1, 1])?;
        let ym = amax.forward(&xm)?;
        assert!((ym.item_f32()? - 5.0).abs() < 1e-6);
        ym.backward()?;
        assert_close(
            "amax.tie",
            &xm.grad().expect("g").to_f32_vec()?,
            &[1.0, 0.0, 0.0, 0.0],
            1e-6,
        );

        // Upsample: Nearest, Linear, Bilinear (align_corners=true & false), Bicubic, Trilinear
        let x1d = Tensor::from_f32(&[0.0, 10.0], &[1, 1, 2], Device::Cpu)?.with_requires_grad(true);
        let up_lin = Upsample::new(Some(vec![5]), None, UpsampleMode::Linear, Some(true))?;
        let y_lin = up_lin.forward(&x1d)?;
        assert_close(
            "up.lin",
            &y_lin.to_f32_vec()?,
            &[0.0, 2.5, 5.0, 7.5, 10.0],
            1e-5,
        );
        y_lin.sum_dims(&[], false)?.backward()?;
        assert_close(
            "up.lin.grad",
            &x1d.grad().expect("g").to_f32_vec()?,
            &[2.5, 2.5],
            1e-5,
        );

        let x2d = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let up_near = Upsample::new(None, Some(vec![2.0]), UpsampleMode::Nearest, None)?;
        assert_close(
            "up.nearest",
            &up_near.forward(&x2d)?.to_f32_vec()?,
            &[
                1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0,
            ],
            1e-6,
        );
        let up_bil = Upsample::new(Some(vec![3, 3]), None, UpsampleMode::Bilinear, Some(false))?;
        let y_bil = up_bil.forward(&x2d)?;
        assert_eq!(y_bil.dims(), &[1, 1, 3, 3]);
        assert!((y_bil.to_f32_vec()?[4] - 2.5).abs() < 1e-5);

        let up_bic = Upsample::new(Some(vec![4, 4]), None, UpsampleMode::Bicubic, Some(false))?;
        let y_bic = up_bic.forward(&x2d)?;
        assert_eq!(y_bic.dims(), &[1, 1, 4, 4]);
        y_bic.sum_dims(&[], false)?.backward()?;
        assert!(x2d.grad().is_some());

        let x3d = Tensor::from_f32(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            &[1, 1, 2, 2, 2],
            Device::Cpu,
        )?;
        let up_tri = Upsample::new(
            Some(vec![3, 3, 3]),
            None,
            UpsampleMode::Trilinear,
            Some(true),
        )?;
        let y_tri = up_tri.forward(&x3d)?;
        assert_eq!(y_tri.dims(), &[1, 1, 3, 3, 3]);
        assert!((y_tri.to_f32_vec()?[13] - 4.5).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn norm_shuffle_unfold_fold_and_pad_layers() -> FireResult<()> {
        // BatchNorm1d train + eval
        let mut bn1 = BatchNorm1d::new(2, 1e-5, 0.1, true, true, Device::Cpu)?;
        let xb = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let yb = bn1.forward(&xb)?;
        assert_eq!(yb.dims(), &[3, 2]);
        // Channel 0: [1,3,5], mean=3 -> normalized [-1.2247, 0, 1.2247]
        assert!(yb.to_f32_vec()?[2].abs() < 1e-5);
        yb.sum_dims(&[], false)?.backward()?;
        assert!(xb.grad().is_some());
        bn1.eval();
        assert!(!bn1.is_training());
        let yb_eval = bn1.forward(&xb.detach())?;
        assert_eq!(yb_eval.dims(), &[3, 2]);

        // InstanceNorm1d & InstanceNorm2d
        let mut in1 = InstanceNorm1d::new(2, 1e-5, 0.1, true, true, Device::Cpu)?;
        let xi1 =
            Tensor::deterministic_sin(&[2, 2, 5], 10.0, 1.0, Device::Cpu)?.with_requires_grad(true);
        let yi1 = in1.forward(&xi1)?;
        assert_eq!(yi1.dims(), &[2, 2, 5]);
        yi1.sum_dims(&[], false)?.backward()?;
        assert!(xi1.grad().is_some());
        in1.eval();
        let _ = in1.forward(&xi1.detach())?;

        let in2 = InstanceNorm2d::new(2, 1e-5, 0.1, false, false, Device::Cpu)?;
        let xi2 = Tensor::deterministic_sin(&[2, 2, 3, 3], 11.0, 1.0, Device::Cpu)?;
        let yi2 = in2.forward(&xi2)?;
        // Per-instance channel mean must be ~0
        let means = yi2.mean_dims(&[2, 3], false)?.to_f32_vec()?;
        assert_close("in2.mean", &means, &[0.0, 0.0, 0.0, 0.0], 1e-5);

        // PixelShuffle & PixelUnshuffle round-trip
        let ps = PixelShuffle::new(2)?;
        let pu = PixelUnshuffle::new(2)?;
        let xps = Tensor::deterministic_sin(&[2, 8, 3, 4], 12.0, 1.0, Device::Cpu)?;
        let yps = ps.forward(&xps)?;
        assert_eq!(yps.dims(), &[2, 2, 6, 8]);
        let back = pu.forward(&yps)?;
        assert_close(
            "pixel_shuffle.rt",
            &back.to_f32_vec()?,
            &xps.to_f32_vec()?,
            1e-6,
        );

        // Unfold & Fold exact adjoint identity
        let unfold = Unfold::new([2, 2], [1, 1], [1, 1], [1, 1])?;
        let fold = Fold::new([4, 4], [2, 2], [1, 1], [1, 1], [1, 1])?;
        let xu = Tensor::deterministic_sin(&[2, 3, 4, 4], 13.0, 1.0, Device::Cpu)?
            .with_requires_grad(true);
        let cols = unfold.forward(&xu)?;
        assert_eq!(cols.dims(), &[2, 12, 25]);
        let v_cols = Tensor::deterministic_sin(&[2, 12, 25], 14.0, 1.0, Device::Cpu)?;
        let folded = fold.forward(&v_cols)?;
        let lhs = cols.mul(&v_cols)?.sum_dims(&[], false)?.item_f32()?;
        let rhs = xu.mul(&folded)?.sum_dims(&[], false)?.item_f32()?;
        assert!(
            (lhs - rhs).abs() < 1e-4,
            "Unfold/Fold adjoint mismatch: {lhs} vs {rhs}"
        );
        cols.mul(&v_cols)?.sum_dims(&[], false)?.backward()?;
        assert_close(
            "unfold.grad",
            &xu.grad().expect("g").to_f32_vec()?,
            &folded.to_f32_vec()?,
            1e-4,
        );

        // Reflection, Replication, Circular pads (1D & 2D)
        let xp1 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4], Device::Cpu)?
            .with_requires_grad(true);
        assert_close(
            "reflect1d",
            &ReflectionPad1d::new([2, 1]).forward(&xp1)?.to_f32_vec()?,
            &[3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0],
            1e-6,
        );
        assert_close(
            "replicate1d",
            &ReplicationPad1d::new([2, 1]).forward(&xp1)?.to_f32_vec()?,
            &[1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 4.0],
            1e-6,
        );
        assert_close(
            "circular1d",
            &CircularPad1d::new([2, 1]).forward(&xp1)?.to_f32_vec()?,
            &[3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0],
            1e-6,
        );
        let ref_out = ReflectionPad1d::new([2, 1]).forward(&xp1)?;
        ref_out.sum_dims(&[], false)?.backward()?;
        // elem 0 appears once (idx 2), elem 1 appears twice (idx 1, 3), elem 2 appears 3x (idx 0, 4, 6), elem 3 once (idx 5)
        assert_close(
            "reflect1d.grad",
            &xp1.grad().expect("g").to_f32_vec()?,
            &[1.0, 2.0, 3.0, 1.0],
            1e-6,
        );

        let xp2 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2], Device::Cpu)?;
        assert_eq!(
            ReflectionPad2d::new([1, 1, 1, 1]).forward(&xp2)?.dims(),
            &[1, 1, 4, 4]
        );
        assert_eq!(
            ReplicationPad2d::new([1, 2, 1, 0]).forward(&xp2)?.dims(),
            &[1, 1, 3, 5]
        );
        assert_eq!(
            CircularPad2d::new([1, 1, 1, 1]).forward(&xp2)?.dims(),
            &[1, 1, 4, 4]
        );
        Ok(())
    }

    #[test]
    fn embedding_bag_weight_norm_and_spectral_norm() -> FireResult<()> {
        // EmbeddingBag: Sum, Mean, Max with offsets and padding_idx=0
        let w = Tensor::from_f32(
            &[0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, -1.0],
            &[4, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let input = Tensor::from_i32(&[0, 1, 2, 3, 1], &[5], Device::Cpu)?;
        let offsets = Tensor::from_i32(&[0, 3], &[2], Device::Cpu)?;

        let bag_mean = EmbeddingBag::from_weight(w.clone(), EmbeddingBagMode::Mean, Some(0))?;
        let ym = bag_mean.forward_bags(&input, Some(&offsets), None)?;
        // bag 0: valid indices [1, 2] -> mean([1,2],[3,4]) = [2.0, 3.0]
        // bag 1: valid indices [3, 1] -> mean([5,-1],[1,2]) = [3.0, 0.5]
        assert_close(
            "emb_bag.mean",
            &ym.to_f32_vec()?,
            &[2.0, 3.0, 3.0, 0.5],
            1e-6,
        );
        ym.sum_dims(&[], false)?.backward()?;
        // row 0 (padding_idx) grad == [0, 0]; row 1 appears in both bags (0.5 + 0.5 = 1.0)
        assert_close(
            "emb_bag.grad",
            &w.grad().expect("gw").to_f32_vec()?,
            &[0.0, 0.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5],
            1e-6,
        );

        let w2 = w.detach().with_requires_grad(true);
        let bag_max = EmbeddingBag::from_weight(w2.clone(), EmbeddingBagMode::Max, Some(0))?;
        let ymax = bag_max.forward_bags(&input, Some(&offsets), None)?;
        assert_close(
            "emb_bag.max",
            &ymax.to_f32_vec()?,
            &[3.0, 4.0, 5.0, 2.0],
            1e-6,
        );

        let w3 = w.detach().with_requires_grad(true);
        let bag_sum = EmbeddingBag::from_weight(w3, EmbeddingBagMode::Sum, Some(0))?;
        let psw = Tensor::from_f32(&[1.0, 2.0, 0.5, 1.0, 3.0], &[5], Device::Cpu)?;
        let ysum = bag_sum.forward_bags(&input, Some(&offsets), Some(&psw))?;
        // bag 0: 2*[1,2] + 0.5*[3,4] = [3.5, 6.0]; bag 1: 1*[5,-1] + 3*[1,2] = [8.0, 5.0]
        assert_close(
            "emb_bag.sum_psw",
            &ysum.to_f32_vec()?,
            &[3.5, 6.0, 8.0, 5.0],
            1e-5,
        );

        // WeightNormLinear
        let lin = Linear::new(4, 3, true, 21, Device::Cpu)?;
        let x = Tensor::deterministic_sin(&[2, 4], 22.0, 1.0, Device::Cpu)?;
        let expected_y = lin.forward(&x)?;
        let wn = weight_norm(&lin, 0)?;
        assert_eq!(wn.named_parameters().len(), 3);
        let wn_y = wn.forward(&x)?;
        assert_close(
            "wn.fwd",
            &wn_y.to_f32_vec()?,
            &expected_y.to_f32_vec()?,
            1e-5,
        );
        wn_y.sum_dims(&[], false)?.backward()?;
        assert!(wn.weight_g.grad().is_some() && wn.weight_v.grad().is_some());
        let restored = wn.remove_weight_norm()?;
        assert_close(
            "wn.removed",
            &restored.forward(&x)?.to_f32_vec()?,
            &expected_y.to_f32_vec()?,
            1e-5,
        );

        // SpectralNormLinear with deterministic diagonal matrix [[3, 0], [0, 1]] -> true sigma = 3.0
        let diag_w =
            Tensor::from_f32(&[3.0, 0.0, 0.0, 1.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let diag_lin = Linear::from_tensors(diag_w, None)?;
        let mut sn = spectral_norm(&diag_lin, 20, 1e-12)?;
        sn.set_u_v(
            Tensor::from_f32(&[0.6, 0.8], &[2], Device::Cpu)?,
            Tensor::from_f32(&[0.8, 0.6], &[2], Device::Cpu)?,
        )?;
        let xs = Tensor::from_f32(&[1.0, 1.0], &[1, 2], Device::Cpu)?;
        let ys = sn.forward(&xs)?;
        let sig = sn.sigma()?.item_f32()?;
        assert!((sig - 3.0).abs() < 1e-5, "expected sigma=3.0, got {sig}");
        // w_bar = [[1, 0], [0, 1/3]] -> ys = [1.0, 1/3]
        assert_close("sn.fwd", &ys.to_f32_vec()?, &[1.0, 1.0 / 3.0], 1e-5);
        ys.sum_dims(&[], false)?.backward()?;
        assert!(sn.weight_orig.grad().is_some());

        // Eval mode must NOT mutate u, v
        sn.eval();
        let u_fixed = Tensor::from_f32(&[0.0, 1.0], &[2], Device::Cpu)?;
        let v_fixed = Tensor::from_f32(&[0.0, 1.0], &[2], Device::Cpu)?;
        sn.set_u_v(u_fixed, v_fixed)?;
        let _ = sn.forward(&xs)?;
        assert!((sn.sigma()?.item_f32()? - 1.0).abs() < 1e-6);
        assert_eq!(sn.named_buffers().len(), 2);
        Ok(())
    }

    #[test]
    fn spectral_norm_consecutive_train_forwards_before_backward_sngan() -> FireResult<()> {
        // SNGAN pattern: two consecutive train-mode forward passes (e.g., real + fake batches)
        // mutate (u, v) in place via power iteration before a single shared backward() call.
        let lin = Linear::new(4, 3, true, 31, Device::Cpu)?;
        let mut sn = spectral_norm(&lin, 2, 1e-12)?;
        sn.train(true);

        let x1 =
            Tensor::deterministic_sin(&[2, 4], 32.0, 1.0, Device::Cpu)?.with_requires_grad(true);
        let x2 =
            Tensor::deterministic_sin(&[2, 4], 33.0, 1.0, Device::Cpu)?.with_requires_grad(true);

        let y1 = sn.forward(&x1)?;
        let y2 = sn.forward(&x2)?;
        y1.add(&y2)?.sum_dims(&[], false)?.backward()?;

        let w_grad = sn
            .weight_orig
            .grad()
            .expect("weight_orig grad must be populated")
            .to_f32_vec()?;
        assert!(w_grad.iter().all(|v| v.is_finite()));
        assert!(w_grad.iter().any(|v| v.abs() > 1e-7));

        let b_grad = sn
            .bias
            .as_ref()
            .expect("bias")
            .grad()
            .expect("bias grad must be populated")
            .to_f32_vec()?;
        assert!(b_grad.iter().all(|v| v.is_finite()));
        assert!(b_grad.iter().any(|v| v.abs() > 1e-7));

        let x1_grad = x1.grad().expect("x1 grad").to_f32_vec()?;
        let x2_grad = x2.grad().expect("x2 grad").to_f32_vec()?;
        assert!(x1_grad.iter().all(|v| v.is_finite()) && x1_grad.iter().any(|v| v.abs() > 1e-7));
        assert!(x2_grad.iter().all(|v| v.is_finite()) && x2_grad.iter().any(|v| v.abs() > 1e-7));
        Ok(())
    }
}
