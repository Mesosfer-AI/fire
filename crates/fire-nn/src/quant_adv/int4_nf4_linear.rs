//! Group-wise weight-only INT4 (`Int4Linear`) and QLoRA NormalFloat-4 (`Nf4Linear`) layers.

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

use crate::linear::Linear;
use crate::module::{convert_tensor, Module};

/// Validates optional 1D bias `[out_features]` against weight device and floating-point dtype.
fn validate_optional_bias(
    op: &str,
    bias: Option<&Tensor>,
    out_features: usize,
    device: Device,
) -> FireResult<()> {
    if let Some(b) = bias {
        if b.rank() != 1 || b.dims()[0] != out_features {
            return Err(FireError::ShapeMismatch(format!(
                "{op} bias expected shape [{out_features}], got {}",
                b.shape()
            )));
        }
        if b.device() != device {
            return Err(FireError::DeviceMismatch(format!(
                "{op} bias device {} differs from weight device {device}",
                b.device()
            )));
        }
        if !b.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "{op} bias must be floating-point, got {}",
                b.dtype()
            )));
        }
    }
    Ok(())
}

/// Group-wise packed 4-bit integer quantized linear layer supporting symmetric (`[-7, 7]` stored
/// as `q + 8`) and asymmetric (`[0, 15]` with per-group `U8` zero-points) quantization.
///
/// Packs 2 nibbles per `U8` byte (even column `2*j` in low nibble `u & 0x0F`, odd column
/// `2*j + 1` in high nibble `(u & 0x0F) << 4`).
#[derive(Debug, Clone)]
pub struct Int4Linear {
    w_packed: Tensor,
    scales: Tensor,
    zeros: Option<Tensor>,
    bias: Option<Tensor>,
    in_features: usize,
    out_features: usize,
    group_size: usize,
    symmetric: bool,
}

impl Int4Linear {
    /// Quantizes an FP [`Linear`] layer into group-wise packed INT4 weights.
    pub fn quantize_from_linear(
        linear: &Linear,
        group_size: usize,
        symmetric: bool,
    ) -> FireResult<Self> {
        Self::quantize_from_tensors(linear.weight(), linear.bias(), group_size, symmetric)
    }

    /// Quantizes `weight [out_features, in_features]` and optional `bias [out_features]` into
    /// group-wise packed INT4 representation (`in_features % group_size == 0`).
    pub fn quantize_from_tensors(
        weight: &Tensor,
        bias: Option<&Tensor>,
        group_size: usize,
        symmetric: bool,
    ) -> FireResult<Self> {
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "Int4Linear weight must be 2D [out_features, in_features], got {}",
                weight.shape()
            )));
        }
        if !weight.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Int4Linear weight must be floating-point, got {}",
                weight.dtype()
            )));
        }
        let out_features = weight.dims()[0];
        let in_features = weight.dims()[1];
        if group_size == 0
            || in_features == 0
            || out_features == 0
            || !in_features.is_multiple_of(group_size)
        {
            return Err(FireError::InvalidArgument(format!(
                "int4 group_size ({group_size}) must be > 0 and divide in_features ({in_features}) with out_features ({out_features}) > 0"
            )));
        }

        let device = weight.device();
        validate_optional_bias("Int4Linear", bias, out_features, device)?;

        let num_groups = in_features / group_size;
        let packed_cols = in_features.div_ceil(2);

        if device == Device::Meta {
            let w_packed = Tensor::zeros(&[out_features, packed_cols], DType::U8, Device::Meta)?;
            let scales = Tensor::ones(&[out_features, num_groups], DType::F32, Device::Meta)?;
            let zeros = if symmetric {
                None
            } else {
                Some(Tensor::zeros(
                    &[out_features, num_groups],
                    DType::U8,
                    Device::Meta,
                )?)
            };
            let bias_t = bias.map(Tensor::detach);
            return Ok(Self {
                w_packed,
                scales,
                zeros,
                bias: bias_t,
                in_features,
                out_features,
                group_size,
                symmetric,
            });
        }

        let w_vals = weight.to_f32_vec()?;
        let mut packed = vec![0u8; out_features * packed_cols];
        let mut scales_vals = Vec::with_capacity(out_features * num_groups);
        let mut zeros_vals = if symmetric {
            Vec::new()
        } else {
            Vec::with_capacity(out_features * num_groups)
        };

        for o in 0..out_features {
            let row_base = o * in_features;
            let pack_row_base = o * packed_cols;
            for g in 0..num_groups {
                let col_start = g * group_size;
                let grp = &w_vals[row_base + col_start..row_base + col_start + group_size];

                if symmetric {
                    let max_abs = grp.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                    let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
                    scales_vals.push(scale);

                    for (k, &v) in grp.iter().enumerate() {
                        let q = (v / scale).round_ties_even().clamp(-7.0, 7.0) as i32;
                        let u = (q + 8) as u8;
                        let col = col_start + k;
                        let byte_slot = &mut packed[pack_row_base + (col / 2)];
                        if col.is_multiple_of(2) {
                            *byte_slot |= u & 0x0F;
                        } else {
                            *byte_slot |= (u & 0x0F) << 4;
                        }
                    }
                } else {
                    let mut min_v = f32::INFINITY;
                    let mut max_v = f32::NEG_INFINITY;
                    for &v in grp {
                        min_v = min_v.min(v);
                        max_v = max_v.max(v);
                    }
                    let span = max_v - min_v;
                    let scale = if span > 0.0 { span / 15.0 } else { 1.0 };
                    let zp = (-min_v / scale).round_ties_even().clamp(0.0, 15.0) as u8;
                    scales_vals.push(scale);
                    zeros_vals.push(zp);

                    let zp_f = f32::from(zp);
                    for (k, &v) in grp.iter().enumerate() {
                        let q = (v / scale + zp_f).round_ties_even().clamp(0.0, 15.0) as u8;
                        let col = col_start + k;
                        let byte_slot = &mut packed[pack_row_base + (col / 2)];
                        if col.is_multiple_of(2) {
                            *byte_slot |= q & 0x0F;
                        } else {
                            *byte_slot |= (q & 0x0F) << 4;
                        }
                    }
                }
            }
        }

        let w_packed =
            Tensor::from_bytes(&packed, &[out_features, packed_cols], DType::U8, device)?;
        let scales = Tensor::from_f32(&scales_vals, &[out_features, num_groups], device)?;
        let zeros = if symmetric {
            None
        } else {
            Some(Tensor::from_bytes(
                &zeros_vals,
                &[out_features, num_groups],
                DType::U8,
                device,
            )?)
        };
        let bias_t = bias.map(Tensor::detach);

        Ok(Self {
            w_packed,
            scales,
            zeros,
            bias: bias_t,
            in_features,
            out_features,
            group_size,
            symmetric,
        })
    }

    /// Total weight storage in bytes (`w_packed + scales (F32) + optional zeros (U8)`).
    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.w_packed.numel()
            + self.scales.numel() * 4
            + self.zeros.as_ref().map_or(0, Tensor::numel)
    }

    /// Returns the packed `U8` weight tensor `[out_features, in_features.div_ceil(2)]`.
    #[inline]
    pub fn weight_packed(&self) -> &Tensor {
        &self.w_packed
    }

    /// Returns the per-group `F32` scale tensor `[out_features, num_groups]`.
    #[inline]
    pub fn scales(&self) -> &Tensor {
        &self.scales
    }

    /// Returns the optional per-group `U8` zero-point tensor `[out_features, num_groups]`.
    #[inline]
    pub fn zeros(&self) -> Option<&Tensor> {
        self.zeros.as_ref()
    }

    /// Returns the optional bias tensor `[out_features]`.
    #[inline]
    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    #[inline]
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    #[inline]
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    #[inline]
    pub fn group_size(&self) -> usize {
        self.group_size
    }

    #[inline]
    pub fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    /// Dequantizes packed INT4 weights into a dense `[out_features, in_features]` tensor of `dtype`.
    pub fn dequantize_weight(&self, dtype: DType) -> FireResult<Tensor> {
        self.w_packed.int4_dequant(
            &self.scales,
            self.zeros.as_ref(),
            self.out_features,
            self.in_features,
            self.group_size,
            dtype,
        )
    }

    /// Executes group-wise INT4 quantized linear projection on `Cpu`, `Igpu`, or `Meta`
    /// with differentiable `grad_x` through `Tensor::int4_linear`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.int4_linear(
            &self.w_packed,
            &self.scales,
            self.zeros.as_ref(),
            self.bias.as_ref(),
            self.out_features,
            self.in_features,
            self.group_size,
        )
    }

    /// Moves packed weights, scales, optional zero-points, and optional bias to `dev`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        let w_packed = convert_tensor(&self.w_packed, Some(dev), None, false)?;
        let scales = convert_tensor(&self.scales, Some(dev), None, false)?;
        let zeros = match &self.zeros {
            Some(z) => Some(convert_tensor(z, Some(dev), None, false)?),
            None => None,
        };
        let bias = match &self.bias {
            Some(b) => Some(convert_tensor(b, Some(dev), None, true)?),
            None => None,
        };
        Ok(Self {
            w_packed,
            scales,
            zeros,
            bias,
            in_features: self.in_features,
            out_features: self.out_features,
            group_size: self.group_size,
            symmetric: self.symmetric,
        })
    }

    /// Returns persistent quantized buffers (`w_packed`, `scales`, and optional `zeros`).
    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::with_capacity(3);
        out.push(("w_packed".to_string(), self.w_packed.clone()));
        out.push(("scales".to_string(), self.scales.clone()));
        if let Some(ref z) = self.zeros {
            out.push(("zeros".to_string(), z.clone()));
        }
        out
    }
}

impl Module for Int4Linear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Int4Linear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        match &self.bias {
            Some(b) => vec![b.clone()],
            None => Vec::new(),
        }
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        match &self.bias {
            Some(b) => vec![("bias".to_string(), b.clone())],
            None => Vec::new(),
        }
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        Int4Linear::named_buffers(self)
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(dt) = dtype {
            if !dt.is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "Int4Linear::to_device_dtype requires floating-point dtype, got {dt}"
                )));
            }
        }
        let mut next = if let Some(dev) = device {
            self.to_device(dev)?
        } else {
            self.clone()
        };
        if let Some(dt) = dtype {
            if let Some(ref b) = next.bias {
                next.bias = Some(convert_tensor(b, None, Some(dt), true)?);
            }
        }
        *self = next;
        Ok(())
    }
}

/// QLoRA 4-bit NormalFloat (`NF4`) quantized linear layer with block-wise absmax scaling and
/// optional nested `U8` double quantization of block scales.
///
/// Packs 2 codebook indices (4 bits each) per `U8` byte in flat row-major order: even index
/// `2*j` in the low nibble `(idx & 0x0F)` and odd index `2*j + 1` in the high nibble
/// `((idx & 0x0F) << 4)`.
#[derive(Debug, Clone)]
pub struct Nf4Linear {
    w_packed: Tensor,
    absmax: Tensor,
    dq_scales: Option<Tensor>,
    bias: Option<Tensor>,
    in_features: usize,
    out_features: usize,
    block_size: usize,
    double_quant: bool,
    dq_block_size: usize,
}

impl Nf4Linear {
    /// Quantizes an FP [`Linear`] layer into QLoRA NF4 representation.
    pub fn quantize_from_linear(
        linear: &Linear,
        block_size: usize,
        double_quant: bool,
        dq_block_size: usize,
    ) -> FireResult<Self> {
        Self::quantize_from_tensors(
            linear.weight(),
            linear.bias(),
            block_size,
            double_quant,
            dq_block_size,
        )
    }

    /// Quantizes `weight [out_features, in_features]` and optional `bias [out_features]` into
    /// QLoRA NF4 blocks with optional double quantization (`(out_features * in_features) % block_size == 0`).
    pub fn quantize_from_tensors(
        weight: &Tensor,
        bias: Option<&Tensor>,
        block_size: usize,
        double_quant: bool,
        dq_block_size: usize,
    ) -> FireResult<Self> {
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "Nf4Linear weight must be 2D [out_features, in_features], got {}",
                weight.shape()
            )));
        }
        if !weight.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Nf4Linear weight must be floating-point, got {}",
                weight.dtype()
            )));
        }
        let out_features = weight.dims()[0];
        let in_features = weight.dims()[1];
        let total = out_features.checked_mul(in_features).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "Nf4Linear weight size overflow: {out_features} * {in_features}"
            ))
        })?;
        if block_size == 0 || total == 0 || !total.is_multiple_of(block_size) {
            return Err(FireError::InvalidArgument(format!(
                "nf4 block_size ({block_size}) must be > 0 and divide numel ({total})"
            )));
        }
        if double_quant && dq_block_size == 0 {
            return Err(FireError::InvalidArgument(
                "nf4 dq_block_size must be > 0 when double_quant is true".into(),
            ));
        }

        let device = weight.device();
        validate_optional_bias("Nf4Linear", bias, out_features, device)?;

        let num_blocks = total / block_size;
        let packed_len = total.div_ceil(2);
        let eff_dq_block = if double_quant {
            dq_block_size
        } else {
            dq_block_size.max(1)
        };

        if device == Device::Meta {
            let w_packed = Tensor::zeros(&[packed_len], DType::U8, Device::Meta)?;
            let (absmax, dq_scales) = if double_quant {
                let num_sb = num_blocks.div_ceil(eff_dq_block);
                (
                    Tensor::zeros(&[num_blocks], DType::U8, Device::Meta)?,
                    Some(Tensor::ones(&[num_sb], DType::F32, Device::Meta)?),
                )
            } else {
                (Tensor::ones(&[num_blocks], DType::F32, Device::Meta)?, None)
            };
            let bias_t = bias.map(Tensor::detach);
            return Ok(Self {
                w_packed,
                absmax,
                dq_scales,
                bias: bias_t,
                in_features,
                out_features,
                block_size,
                double_quant,
                dq_block_size: eff_dq_block,
            });
        }

        let codebook = fire_backend::NF4_CODEBOOK;
        let w_vals = weight.to_f32_vec()?;
        let mut packed = vec![0u8; packed_len];
        let mut absmax_f32 = Vec::with_capacity(num_blocks);

        for b in 0..num_blocks {
            let base = b * block_size;
            let block = &w_vals[base..base + block_size];
            let amax = block.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            absmax_f32.push(amax);

            for (k, &v) in block.iter().enumerate() {
                let idx: u8 = if amax == 0.0 {
                    7
                } else {
                    let normed = v / amax;
                    let mut best_i = 0usize;
                    let mut best_d = (normed - codebook[0]).abs();
                    for (ci, &cb_v) in codebook.iter().enumerate().skip(1) {
                        let d = (normed - cb_v).abs();
                        // Strict `<` tie-breaks to lower codebook index, matching `torch.argmin`.
                        if d < best_d {
                            best_d = d;
                            best_i = ci;
                        }
                    }
                    best_i as u8
                };

                let flat = base + k;
                let byte_slot = &mut packed[flat / 2];
                if flat.is_multiple_of(2) {
                    *byte_slot |= idx & 0x0F;
                } else {
                    *byte_slot |= (idx & 0x0F) << 4;
                }
            }
        }

        let (absmax, dq_scales) = if double_quant {
            let num_sb = num_blocks.div_ceil(eff_dq_block);
            let mut absmax_u8 = Vec::with_capacity(num_blocks);
            let mut s2_vals = Vec::with_capacity(num_sb);
            for sb in 0..num_sb {
                let start = sb * eff_dq_block;
                let end = (start + eff_dq_block).min(num_blocks);
                let chunk = &absmax_f32[start..end];
                let sb_max = chunk.iter().copied().fold(0.0f32, f32::max);
                let s2 = if sb_max > 0.0 { sb_max / 255.0 } else { 1.0 };
                s2_vals.push(s2);
                for &am in chunk {
                    let q_s = (am / s2).round_ties_even().clamp(0.0, 255.0) as u8;
                    absmax_u8.push(q_s);
                }
            }
            (
                Tensor::from_bytes(&absmax_u8, &[num_blocks], DType::U8, device)?,
                Some(Tensor::from_f32(&s2_vals, &[num_sb], device)?),
            )
        } else {
            (Tensor::from_f32(&absmax_f32, &[num_blocks], device)?, None)
        };

        let w_packed = Tensor::from_bytes(&packed, &[packed_len], DType::U8, device)?;
        let bias_t = bias.map(Tensor::detach);

        Ok(Self {
            w_packed,
            absmax,
            dq_scales,
            bias: bias_t,
            in_features,
            out_features,
            block_size,
            double_quant,
            dq_block_size: eff_dq_block,
        })
    }

    /// Total weight storage in bytes (`w_packed + absmax + optional dq_scales (F32)`).
    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.w_packed.numel()
            + self.absmax.numel() * self.absmax.dtype().byte_size()
            + self.dq_scales.as_ref().map_or(0, |s| s.numel() * 4)
    }

    /// Returns the packed `U8` codebook index buffer `[total.div_ceil(2)]`.
    #[inline]
    pub fn weight_packed(&self) -> &Tensor {
        &self.w_packed
    }

    /// Returns the per-block absmax tensor (`F32` for single quant, `U8` for double quant).
    #[inline]
    pub fn absmax(&self) -> &Tensor {
        &self.absmax
    }

    /// Returns the optional superblock `F32` double-quantization scales.
    #[inline]
    pub fn dq_scales(&self) -> Option<&Tensor> {
        self.dq_scales.as_ref()
    }

    /// Returns the optional bias tensor `[out_features]`.
    #[inline]
    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    #[inline]
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    #[inline]
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    #[inline]
    pub fn is_double_quant(&self) -> bool {
        self.double_quant
    }

    #[inline]
    pub fn dq_block_size(&self) -> usize {
        self.dq_block_size
    }

    /// Dequantizes NF4 weights into a dense `[out_features, in_features]` tensor of `dtype`.
    pub fn dequantize_weight(&self, dtype: DType) -> FireResult<Tensor> {
        self.w_packed.nf4_dequant(
            &self.absmax,
            self.dq_scales.as_ref(),
            self.out_features,
            self.in_features,
            self.block_size,
            self.dq_block_size,
            dtype,
        )
    }

    /// Executes QLoRA NF4 quantized linear projection on `Cpu`, `Igpu`, or `Meta`
    /// with differentiable `grad_x` through `Tensor::nf4_linear`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.nf4_linear(
            &self.w_packed,
            &self.absmax,
            self.dq_scales.as_ref(),
            self.bias.as_ref(),
            self.out_features,
            self.in_features,
            self.block_size,
            self.dq_block_size,
        )
    }

    /// Moves packed weights, absmax scales, optional double-quant scales, and bias to `dev`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        let w_packed = convert_tensor(&self.w_packed, Some(dev), None, false)?;
        let absmax = convert_tensor(&self.absmax, Some(dev), None, false)?;
        let dq_scales = match &self.dq_scales {
            Some(s) => Some(convert_tensor(s, Some(dev), None, false)?),
            None => None,
        };
        let bias = match &self.bias {
            Some(b) => Some(convert_tensor(b, Some(dev), None, true)?),
            None => None,
        };
        Ok(Self {
            w_packed,
            absmax,
            dq_scales,
            bias,
            in_features: self.in_features,
            out_features: self.out_features,
            block_size: self.block_size,
            double_quant: self.double_quant,
            dq_block_size: self.dq_block_size,
        })
    }

    /// Returns persistent quantized buffers (`w_packed`, `absmax`, and optional `dq_scales`).
    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::with_capacity(3);
        out.push(("w_packed".to_string(), self.w_packed.clone()));
        out.push(("absmax".to_string(), self.absmax.clone()));
        if let Some(ref dq) = self.dq_scales {
            out.push(("dq_scales".to_string(), dq.clone()));
        }
        out
    }
}

impl Module for Nf4Linear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Nf4Linear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        match &self.bias {
            Some(b) => vec![b.clone()],
            None => Vec::new(),
        }
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        match &self.bias {
            Some(b) => vec![("bias".to_string(), b.clone())],
            None => Vec::new(),
        }
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        Nf4Linear::named_buffers(self)
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(dt) = dtype {
            if !dt.is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "Nf4Linear::to_device_dtype requires floating-point dtype, got {dt}"
                )));
            }
        }
        let mut next = if let Some(dev) = device {
            self.to_device(dev)?
        } else {
            self.clone()
        };
        if let Some(dt) = dtype {
            if let Some(ref b) = next.bias {
                next.bias = Some(convert_tensor(b, None, Some(dt), true)?);
            }
        }
        *self = next;
        Ok(())
    }
}
