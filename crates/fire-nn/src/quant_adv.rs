//! Low-bit quantization layers (`Int4Linear`, `Nf4Linear`), PTQ observers (`MinMaxObserver`,
//! `MovingAverageMinMaxObserver`, `PerChannelMinMaxObserver`, `HistogramObserver`),
//! `FakeQuantize`, and `DynamicQuantizedLinear`.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::RwLock;

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use crate::linear::Linear;
use crate::module::{convert_tensor, LoadStateDictReport, Module};
use crate::quant::Int8Linear;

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

// ============================================================================
// 1. Group-wise Weight-Only INT4 Linear
// ============================================================================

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

// ============================================================================
// 2. QLoRA NormalFloat-4 (NF4) Linear with Optional Double Quantization
// ============================================================================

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

// ============================================================================
// 3. PTQ / QAT Quantization Schemes & Calibration Observers
// ============================================================================

/// Quantization granularity and symmetry scheme matching PyTorch `torch.qscheme`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QScheme {
    PerTensorAffine,
    PerTensorSymmetric,
    PerChannelAffine,
    PerChannelSymmetric,
}

impl QScheme {
    #[inline]
    pub const fn is_symmetric(self) -> bool {
        matches!(self, Self::PerTensorSymmetric | Self::PerChannelSymmetric)
    }

    #[inline]
    pub const fn is_per_channel(self) -> bool {
        matches!(self, Self::PerChannelAffine | Self::PerChannelSymmetric)
    }
}

fn validate_observer_config(op: &str, quant_min: i32, quant_max: i32, eps: f64) -> FireResult<()> {
    if quant_min >= quant_max {
        return Err(FireError::InvalidArgument(format!(
            "{op}: quant_min ({quant_min}) must be < quant_max ({quant_max})"
        )));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: eps ({eps}) must be finite and > 0"
        )));
    }
    Ok(())
}

/// Computes `(scale, zero_point)` from observed `[min_val, max_val]` matching PyTorch
/// `MinMaxObserver` and the Wave 9 golden oracle (`minmax_observer_ptq`).
fn compute_qparams(
    min_val: f64,
    max_val: f64,
    quant_min: i32,
    quant_max: i32,
    symmetric: bool,
    eps: f64,
) -> FireResult<(f64, i32)> {
    validate_observer_config("calculate_qparams", quant_min, quant_max, eps)?;
    if !min_val.is_finite() || !max_val.is_finite() || min_val > max_val {
        return Ok((1.0, 0_i32.clamp(quant_min, quant_max)));
    }

    let min_v = min_val.min(0.0);
    let max_v = max_val.max(0.0);

    if symmetric {
        let max_abs = (-min_v).max(max_v);
        if quant_min < 0 && quant_max > 0 {
            let denom = f64::from(quant_min.unsigned_abs().min(quant_max.unsigned_abs()));
            let scale = if max_abs > 0.0 {
                (max_abs / denom).max(eps)
            } else {
                1.0
            };
            Ok((scale, 0))
        } else {
            let denom = (i64::from(quant_max) - i64::from(quant_min)) as f64 / 2.0;
            let scale = if max_abs > 0.0 {
                (max_abs / denom).max(eps)
            } else {
                1.0
            };
            let zp = ((i64::from(quant_min) + i64::from(quant_max) + 1) / 2) as i32;
            Ok((scale, zp.clamp(quant_min, quant_max)))
        }
    } else {
        let span = max_v - min_v;
        let q_range = (i64::from(quant_max) - i64::from(quant_min)) as f64;
        let scale = if span > 0.0 {
            (span / q_range).max(eps)
        } else {
            1.0
        };
        let zp = (f64::from(quant_min) - min_v / scale)
            .round_ties_even()
            .clamp(f64::from(quant_min), f64::from(quant_max)) as i32;
        Ok((scale, zp))
    }
}

fn tensor_min_max_f64(op: &str, x: &Tensor) -> FireResult<Option<(f64, f64)>> {
    if !x.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op} requires floating-point tensor, got {}",
            x.dtype()
        )));
    }
    if x.numel() == 0 || x.device() == Device::Meta {
        return Ok(None);
    }
    let vals = x.to_f64_vec()?;
    let mut bmin = f64::INFINITY;
    let mut bmax = f64::NEG_INFINITY;
    for &v in &vals {
        if v.is_nan() {
            return Ok(Some((f64::NAN, f64::NAN)));
        }
        bmin = bmin.min(v);
        bmax = bmax.max(v);
    }
    if bmin > bmax {
        Ok(None)
    } else {
        Ok(Some((bmin, bmax)))
    }
}

/// Running global min/max calibration observer matching PyTorch `MinMaxObserver`.
#[derive(Debug, Clone)]
pub struct MinMaxObserver {
    quant_min: i32,
    quant_max: i32,
    symmetric: bool,
    eps: f64,
    min_val: f64,
    max_val: f64,
}

impl MinMaxObserver {
    /// Creates a new `MinMaxObserver` for integer range `[quant_min, quant_max]`.
    pub fn new(quant_min: i32, quant_max: i32, symmetric: bool, eps: f64) -> FireResult<Self> {
        validate_observer_config("MinMaxObserver", quant_min, quant_max, eps)?;
        Ok(Self {
            quant_min,
            quant_max,
            symmetric,
            eps,
            min_val: f64::INFINITY,
            max_val: f64::NEG_INFINITY,
        })
    }

    /// Updates running min/max statistics from `x`.
    pub fn observe(&mut self, x: &Tensor) -> FireResult<()> {
        if let Some((bmin, bmax)) = tensor_min_max_f64("MinMaxObserver::observe", x)? {
            if bmin.is_nan() || bmax.is_nan() || self.min_val.is_nan() || self.max_val.is_nan() {
                self.min_val = f64::NAN;
                self.max_val = f64::NAN;
            } else {
                self.min_val = self.min_val.min(bmin);
                self.max_val = self.max_val.max(bmax);
            }
        }
        Ok(())
    }

    /// Computes `(scale, zero_point)` from observed min/max range.
    pub fn calculate_qparams(&self) -> FireResult<(f64, i32)> {
        compute_qparams(
            self.min_val,
            self.max_val,
            self.quant_min,
            self.quant_max,
            self.symmetric,
            self.eps,
        )
    }

    /// Resets observed min/max statistics to the initial unobserved state.
    pub fn reset(&mut self) {
        self.min_val = f64::INFINITY;
        self.max_val = f64::NEG_INFINITY;
    }

    #[inline]
    pub fn has_observed(&self) -> bool {
        self.min_val <= self.max_val
    }

    #[inline]
    pub fn min_val(&self) -> f64 {
        self.min_val
    }

    #[inline]
    pub fn max_val(&self) -> f64 {
        self.max_val
    }

    #[inline]
    pub fn quant_min(&self) -> i32 {
        self.quant_min
    }

    #[inline]
    pub fn quant_max(&self) -> i32 {
        self.quant_max
    }

    #[inline]
    pub fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    #[inline]
    pub fn eps(&self) -> f64 {
        self.eps
    }

    #[inline]
    pub fn qscheme(&self) -> QScheme {
        if self.symmetric {
            QScheme::PerTensorSymmetric
        } else {
            QScheme::PerTensorAffine
        }
    }
}

/// Exponential moving average min/max observer matching PyTorch `MovingAverageMinMaxObserver`.
#[derive(Debug, Clone)]
pub struct MovingAverageMinMaxObserver {
    quant_min: i32,
    quant_max: i32,
    symmetric: bool,
    eps: f64,
    averaging_constant: f64,
    min_val: f64,
    max_val: f64,
}

impl MovingAverageMinMaxObserver {
    /// Creates a new `MovingAverageMinMaxObserver` with EMA weight `averaging_constant` in `(0, 1]`.
    pub fn new(
        quant_min: i32,
        quant_max: i32,
        symmetric: bool,
        eps: f64,
        averaging_constant: f64,
    ) -> FireResult<Self> {
        validate_observer_config("MovingAverageMinMaxObserver", quant_min, quant_max, eps)?;
        if !averaging_constant.is_finite() || averaging_constant <= 0.0 || averaging_constant > 1.0
        {
            return Err(FireError::InvalidArgument(format!(
                "MovingAverageMinMaxObserver averaging_constant ({averaging_constant}) must be in (0.0, 1.0]"
            )));
        }
        Ok(Self {
            quant_min,
            quant_max,
            symmetric,
            eps,
            averaging_constant,
            min_val: f64::INFINITY,
            max_val: f64::NEG_INFINITY,
        })
    }

    /// Creates a `MovingAverageMinMaxObserver` with PyTorch's default `averaging_constant = 0.01`.
    pub fn with_default_averaging(
        quant_min: i32,
        quant_max: i32,
        symmetric: bool,
        eps: f64,
    ) -> FireResult<Self> {
        Self::new(quant_min, quant_max, symmetric, eps, 0.01)
    }

    /// Updates EMA min/max statistics from `x` (`val = val + c * (cur - val)` after first batch).
    pub fn observe(&mut self, x: &Tensor) -> FireResult<()> {
        if let Some((bmin, bmax)) = tensor_min_max_f64("MovingAverageMinMaxObserver::observe", x)? {
            if bmin.is_nan() || bmax.is_nan() || self.min_val.is_nan() || self.max_val.is_nan() {
                self.min_val = f64::NAN;
                self.max_val = f64::NAN;
            } else if !self.has_observed() {
                self.min_val = bmin;
                self.max_val = bmax;
            } else {
                let c = self.averaging_constant;
                self.min_val += c * (bmin - self.min_val);
                self.max_val += c * (bmax - self.max_val);
            }
        }
        Ok(())
    }

    /// Computes `(scale, zero_point)` from EMA min/max statistics.
    pub fn calculate_qparams(&self) -> FireResult<(f64, i32)> {
        compute_qparams(
            self.min_val,
            self.max_val,
            self.quant_min,
            self.quant_max,
            self.symmetric,
            self.eps,
        )
    }

    /// Resets observed statistics to the initial unobserved state.
    pub fn reset(&mut self) {
        self.min_val = f64::INFINITY;
        self.max_val = f64::NEG_INFINITY;
    }

    #[inline]
    pub fn has_observed(&self) -> bool {
        self.min_val <= self.max_val
    }

    #[inline]
    pub fn averaging_constant(&self) -> f64 {
        self.averaging_constant
    }

    #[inline]
    pub fn min_val(&self) -> f64 {
        self.min_val
    }

    #[inline]
    pub fn max_val(&self) -> f64 {
        self.max_val
    }

    #[inline]
    pub fn quant_min(&self) -> i32 {
        self.quant_min
    }

    #[inline]
    pub fn quant_max(&self) -> i32 {
        self.quant_max
    }

    #[inline]
    pub fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    #[inline]
    pub fn eps(&self) -> f64 {
        self.eps
    }

    #[inline]
    pub fn qscheme(&self) -> QScheme {
        if self.symmetric {
            QScheme::PerTensorSymmetric
        } else {
            QScheme::PerTensorAffine
        }
    }
}

/// Per-channel running min/max observer along `ch_axis`, matching PyTorch `PerChannelMinMaxObserver`.
#[derive(Debug, Clone)]
pub struct PerChannelMinMaxObserver {
    ch_axis: usize,
    quant_min: i32,
    quant_max: i32,
    symmetric: bool,
    eps: f64,
    min_vals: Vec<f64>,
    max_vals: Vec<f64>,
    device: Device,
}

impl PerChannelMinMaxObserver {
    /// Creates a new `PerChannelMinMaxObserver` tracking min/max along `ch_axis`.
    pub fn new(
        ch_axis: usize,
        quant_min: i32,
        quant_max: i32,
        symmetric: bool,
        eps: f64,
    ) -> FireResult<Self> {
        validate_observer_config("PerChannelMinMaxObserver", quant_min, quant_max, eps)?;
        Ok(Self {
            ch_axis,
            quant_min,
            quant_max,
            symmetric,
            eps,
            min_vals: Vec::new(),
            max_vals: Vec::new(),
            device: Device::Cpu,
        })
    }

    /// Updates per-channel running min/max statistics along `ch_axis`.
    pub fn observe(&mut self, x: &Tensor) -> FireResult<()> {
        if !x.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "PerChannelMinMaxObserver::observe requires floating-point tensor, got {}",
                x.dtype()
            )));
        }
        if self.ch_axis >= x.rank() {
            return Err(FireError::InvalidArgument(format!(
                "PerChannelMinMaxObserver ch_axis ({}) out of bounds for rank {}",
                self.ch_axis,
                x.rank()
            )));
        }
        let num_ch = x.dims()[self.ch_axis];
        if !self.min_vals.is_empty() && self.min_vals.len() != num_ch {
            return Err(FireError::ShapeMismatch(format!(
                "PerChannelMinMaxObserver expected {num_ch} channels along axis {}, already tracking {}",
                self.ch_axis,
                self.min_vals.len()
            )));
        }
        self.device = x.device();
        if self.min_vals.is_empty() {
            self.min_vals = vec![f64::INFINITY; num_ch];
            self.max_vals = vec![f64::NEG_INFINITY; num_ch];
        }
        if num_ch == 0 || x.numel() == 0 || x.device() == Device::Meta {
            return Ok(());
        }

        let outer: usize = x.dims()[..self.ch_axis].iter().copied().product();
        let inner: usize = x.dims()[self.ch_axis + 1..].iter().copied().product();
        let vals = x.to_f64_vec()?;
        for o in 0..outer {
            let o_base = o * num_ch * inner;
            for c in 0..num_ch {
                let c_base = o_base + c * inner;
                let mut cmin = self.min_vals[c];
                let mut cmax = self.max_vals[c];
                for &v in &vals[c_base..c_base + inner] {
                    if v.is_nan() || cmin.is_nan() || cmax.is_nan() {
                        cmin = f64::NAN;
                        cmax = f64::NAN;
                        break;
                    }
                    cmin = cmin.min(v);
                    cmax = cmax.max(v);
                }
                self.min_vals[c] = cmin;
                self.max_vals[c] = cmax;
            }
        }
        Ok(())
    }

    /// Computes per-channel `(scales [C] F32, zero_points [C] I32)` tensors on the observed device.
    pub fn calculate_qparams(&self) -> FireResult<(Tensor, Tensor)> {
        if self.min_vals.is_empty() {
            return Err(FireError::InvalidArgument(
                "PerChannelMinMaxObserver has not observed any tensor yet".into(),
            ));
        }
        let num_ch = self.min_vals.len();
        if self.device == Device::Meta {
            let scales = Tensor::ones(&[num_ch], DType::F32, Device::Meta)?;
            let zp_val = i64::from(0_i32.clamp(self.quant_min, self.quant_max));
            let zps = Tensor::full_i64(&[num_ch], zp_val, DType::I32, Device::Meta)?;
            return Ok((scales, zps));
        }
        let mut scales_f32 = Vec::with_capacity(num_ch);
        let mut zps_i32 = Vec::with_capacity(num_ch);
        for (&mn, &mx) in self.min_vals.iter().zip(&self.max_vals) {
            let (s, z) = compute_qparams(
                mn,
                mx,
                self.quant_min,
                self.quant_max,
                self.symmetric,
                self.eps,
            )?;
            scales_f32.push(s as f32);
            zps_i32.push(z);
        }
        let scales = Tensor::from_f32(&scales_f32, &[num_ch], self.device)?;
        let zps = Tensor::from_i32(&zps_i32, &[num_ch], self.device)?;
        Ok((scales, zps))
    }

    /// Resets per-channel observed min/max statistics.
    pub fn reset(&mut self) {
        self.min_vals.clear();
        self.max_vals.clear();
    }

    #[inline]
    pub fn ch_axis(&self) -> usize {
        self.ch_axis
    }

    #[inline]
    pub fn min_vals(&self) -> &[f64] {
        &self.min_vals
    }

    #[inline]
    pub fn max_vals(&self) -> &[f64] {
        &self.max_vals
    }

    #[inline]
    pub fn quant_min(&self) -> i32 {
        self.quant_min
    }

    #[inline]
    pub fn quant_max(&self) -> i32 {
        self.quant_max
    }

    #[inline]
    pub fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    #[inline]
    pub fn eps(&self) -> f64 {
        self.eps
    }

    #[inline]
    pub fn qscheme(&self) -> QScheme {
        if self.symmetric {
            QScheme::PerChannelSymmetric
        } else {
            QScheme::PerChannelAffine
        }
    }
}

/// Histogram-based calibration observer minimizing L2 quantization error (MSE) over candidate
/// clipping intervals, matching PyTorch `HistogramObserver`.
#[derive(Debug, Clone)]
pub struct HistogramObserver {
    bins: usize,
    quant_min: i32,
    quant_max: i32,
    symmetric: bool,
    eps: f64,
    min_val: f64,
    max_val: f64,
    histogram: Vec<f64>,
    observed: bool,
}

impl HistogramObserver {
    /// Creates a new `HistogramObserver` with `bins` histogram buckets (`bins >= 2`).
    pub fn new(
        bins: usize,
        quant_min: i32,
        quant_max: i32,
        symmetric: bool,
        eps: f64,
    ) -> FireResult<Self> {
        validate_observer_config("HistogramObserver", quant_min, quant_max, eps)?;
        if bins < 2 {
            return Err(FireError::InvalidArgument(format!(
                "HistogramObserver bins ({bins}) must be >= 2"
            )));
        }
        Ok(Self {
            bins,
            quant_min,
            quant_max,
            symmetric,
            eps,
            min_val: f64::INFINITY,
            max_val: f64::NEG_INFINITY,
            histogram: vec![0.0; bins],
            observed: false,
        })
    }

    /// Creates a `HistogramObserver` with PyTorch's default `bins = 2048`.
    pub fn with_default_bins(
        quant_min: i32,
        quant_max: i32,
        symmetric: bool,
        eps: f64,
    ) -> FireResult<Self> {
        Self::new(2048, quant_min, quant_max, symmetric, eps)
    }

    /// Accumulates `x` into the running histogram, re-binning via linear overlap interpolation
    /// whenever the observed `[min, max]` range expands.
    pub fn observe(&mut self, x: &Tensor) -> FireResult<()> {
        if !x.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "HistogramObserver::observe requires floating-point tensor, got {}",
                x.dtype()
            )));
        }
        if x.numel() == 0 || x.device() == Device::Meta {
            return Ok(());
        }
        let vals = x.to_f64_vec()?;
        let mut bmin = f64::INFINITY;
        let mut bmax = f64::NEG_INFINITY;
        for &v in &vals {
            if v.is_finite() {
                bmin = bmin.min(v);
                bmax = bmax.max(v);
            }
        }
        if bmin > bmax {
            return Ok(());
        }

        if !self.observed {
            self.min_val = bmin;
            self.max_val = bmax;
            self.observed = true;
            accumulate_into_histogram(&mut self.histogram, self.min_val, self.max_val, &vals);
            return Ok(());
        }

        if bmin >= self.min_val && bmax <= self.max_val {
            accumulate_into_histogram(&mut self.histogram, self.min_val, self.max_val, &vals);
            return Ok(());
        }

        let new_min = self.min_val.min(bmin);
        let new_max = self.max_val.max(bmax);
        let mut combined = rebin_histogram(
            &self.histogram,
            self.min_val,
            self.max_val,
            new_min,
            new_max,
            self.bins,
        );
        accumulate_into_histogram(&mut combined, new_min, new_max, &vals);
        self.histogram = combined;
        self.min_val = new_min;
        self.max_val = new_max;
        Ok(())
    }

    /// Selects `(scale, zero_point)` minimizing L2 quantization error across candidate clipping
    /// intervals `[cand_min, cand_max]` derived from the observed histogram.
    pub fn calculate_qparams(&self) -> FireResult<(f64, i32)> {
        if !self.observed {
            return compute_qparams(
                f64::INFINITY,
                f64::NEG_INFINITY,
                self.quant_min,
                self.quant_max,
                self.symmetric,
                self.eps,
            );
        }
        if self.min_val == self.max_val {
            return compute_qparams(
                self.min_val,
                self.max_val,
                self.quant_min,
                self.quant_max,
                self.symmetric,
                self.eps,
            );
        }

        let bin_width = (self.max_val - self.min_val) / (self.bins as f64);
        let mut active = Vec::new();
        let mut total = 0.0f64;
        for (b, &h) in self.histogram.iter().enumerate() {
            if h > 0.0 {
                let center = self.min_val + (b as f64 + 0.5) * bin_width;
                active.push((center, h));
                total += h;
            }
        }
        if active.is_empty() || total <= 0.0 {
            return compute_qparams(
                self.min_val,
                self.max_val,
                self.quant_min,
                self.quant_max,
                self.symmetric,
                self.eps,
            );
        }

        let eval = |lo: f64, hi: f64| -> FireResult<(f64, f64, i32)> {
            let (scale, zp) = compute_qparams(
                lo,
                hi,
                self.quant_min,
                self.quant_max,
                self.symmetric,
                self.eps,
            )?;
            let qmin_f = f64::from(self.quant_min);
            let qmax_f = f64::from(self.quant_max);
            let zp_f = f64::from(zp);
            let mut err = 0.0f64;
            for &(x, count) in &active {
                let q = ((x / scale).round_ties_even() + zp_f).clamp(qmin_f, qmax_f);
                let x_hat = (q - zp_f) * scale;
                let diff = x - x_hat;
                err += count * diff * diff;
            }
            Ok((err, scale, zp))
        };

        // Always baseline against the full observed range so HistogramObserver is never worse than MinMax.
        let (mut best_err, mut best_scale, mut best_zp) = eval(self.min_val, self.max_val)?;

        if self.symmetric {
            let max_r = self.min_val.abs().max(self.max_val.abs());
            if max_r <= 0.0 {
                return Ok((best_scale, best_zp));
            }
            let mut radii = Vec::with_capacity(160);
            for k in 1..=128usize {
                radii.push(max_r * (k as f64) / 128.0);
            }
            // Add absolute-value quantile radii to catch sharp outliers.
            let mut by_abs: Vec<(f64, f64)> = active.iter().map(|&(x, c)| (x.abs(), c)).collect();
            by_abs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let quantiles = [0.5, 0.75, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0];
            let mut cdf = 0.0f64;
            let mut q_idx = 0usize;
            for &(ax, c) in &by_abs {
                cdf += c / total;
                while q_idx < quantiles.len() && cdf >= quantiles[q_idx] {
                    if ax > 0.0 {
                        radii.push(ax);
                    }
                    q_idx += 1;
                }
            }
            // Also test dropping the largest 1..=5 extreme active magnitudes.
            for drop_k in 1..=5usize {
                if by_abs.len() > drop_k {
                    let r = by_abs[by_abs.len() - 1 - drop_k].0;
                    if r > 0.0 {
                        radii.push(r);
                    }
                }
            }

            let mut best_r = max_r;
            for r in radii {
                let (err, s, z) = eval(-r, r)?;
                if err < best_err {
                    best_err = err;
                    best_scale = s;
                    best_zp = z;
                    best_r = r;
                }
            }

            // Local refinement around best_r.
            let mut step = max_r / 128.0;
            for _ in 0..10 {
                let mut improved = false;
                for cand_r in [(best_r - step).max(self.eps), (best_r + step).min(max_r)] {
                    let (err, s, z) = eval(-cand_r, cand_r)?;
                    if err < best_err {
                        best_err = err;
                        best_scale = s;
                        best_zp = z;
                        best_r = cand_r;
                        improved = true;
                    }
                }
                if !improved {
                    step *= 0.5;
                }
            }
            return Ok((best_scale, best_zp));
        }

        // Asymmetric search: combine uniform grid, tail quantiles, and extreme-bin dropoffs.
        let mut lo_cands = vec![self.min_val];
        let mut hi_cands = vec![self.max_val];

        let grid_n = 16usize;
        for k in 1..grid_n {
            let frac = (k as f64) / (grid_n as f64);
            let v = self.min_val + frac * (self.max_val - self.min_val);
            lo_cands.push(v);
            hi_cands.push(v);
        }

        let lo_qs = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2];
        let hi_qs = [0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995];
        let mut cdf = 0.0f64;
        let mut li = 0usize;
        let mut hi = 0usize;
        for (b, &h) in self.histogram.iter().enumerate() {
            if h <= 0.0 {
                continue;
            }
            let left_edge = self.min_val + (b as f64) * bin_width;
            let right_edge = left_edge + bin_width;
            cdf += h / total;
            while li < lo_qs.len() && cdf >= lo_qs[li] {
                lo_cands.push(left_edge);
                li += 1;
            }
            while hi < hi_qs.len() && cdf >= hi_qs[hi] {
                hi_cands.push(right_edge);
                hi += 1;
            }
        }

        for drop_k in 1..=4usize {
            if active.len() > drop_k {
                lo_cands.push(active[drop_k].0 - 0.5 * bin_width);
                hi_cands.push(active[active.len() - 1 - drop_k].0 + 0.5 * bin_width);
            }
        }

        lo_cands.sort_by(f64::total_cmp);
        lo_cands.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
        hi_cands.sort_by(f64::total_cmp);
        hi_cands.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);

        let mut best_lo = self.min_val;
        let mut best_hi = self.max_val;
        for &lo in &lo_cands {
            for &hi_v in &hi_cands {
                if hi_v <= lo {
                    continue;
                }
                let (err, s, z) = eval(lo, hi_v)?;
                if err < best_err {
                    best_err = err;
                    best_scale = s;
                    best_zp = z;
                    best_lo = lo;
                    best_hi = hi_v;
                }
            }
        }

        // Coordinate-descent refinement down to 1 histogram bin width.
        let mut step = (self.max_val - self.min_val) / 32.0;
        let min_step = bin_width.max(self.eps);
        let mut iters = 0usize;
        while step >= min_step && iters < 64 {
            iters += 1;
            let mut improved = false;
            for cand_lo in [
                (best_lo - step).max(self.min_val),
                (best_lo + step).min(best_hi - min_step),
            ] {
                if cand_lo < best_hi {
                    let (err, s, z) = eval(cand_lo, best_hi)?;
                    if err < best_err {
                        best_err = err;
                        best_scale = s;
                        best_zp = z;
                        best_lo = cand_lo;
                        improved = true;
                    }
                }
            }
            for cand_hi in [
                (best_hi - step).max(best_lo + min_step),
                (best_hi + step).min(self.max_val),
            ] {
                if cand_hi > best_lo {
                    let (err, s, z) = eval(best_lo, cand_hi)?;
                    if err < best_err {
                        best_err = err;
                        best_scale = s;
                        best_zp = z;
                        best_hi = cand_hi;
                        improved = true;
                    }
                }
            }
            if !improved {
                step *= 0.5;
            }
        }

        Ok((best_scale, best_zp))
    }

    /// Resets histogram counts and observed range.
    pub fn reset(&mut self) {
        self.histogram.fill(0.0);
        self.min_val = f64::INFINITY;
        self.max_val = f64::NEG_INFINITY;
        self.observed = false;
    }

    #[inline]
    pub fn bins(&self) -> usize {
        self.bins
    }

    #[inline]
    pub fn histogram(&self) -> &[f64] {
        &self.histogram
    }

    #[inline]
    pub fn has_observed(&self) -> bool {
        self.observed
    }

    #[inline]
    pub fn min_val(&self) -> f64 {
        self.min_val
    }

    #[inline]
    pub fn max_val(&self) -> f64 {
        self.max_val
    }

    #[inline]
    pub fn quant_min(&self) -> i32 {
        self.quant_min
    }

    #[inline]
    pub fn quant_max(&self) -> i32 {
        self.quant_max
    }

    #[inline]
    pub fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    #[inline]
    pub fn eps(&self) -> f64 {
        self.eps
    }

    #[inline]
    pub fn qscheme(&self) -> QScheme {
        if self.symmetric {
            QScheme::PerTensorSymmetric
        } else {
            QScheme::PerTensorAffine
        }
    }
}

fn accumulate_into_histogram(hist: &mut [f64], min_val: f64, max_val: f64, vals: &[f64]) {
    let bins = hist.len();
    if bins == 0 {
        return;
    }
    if max_val <= min_val {
        let count = vals.iter().filter(|v| v.is_finite()).count() as f64;
        hist[0] += count;
        return;
    }
    let scale = (bins as f64) / (max_val - min_val);
    let max_idx = bins - 1;
    for &v in vals {
        if !v.is_finite() {
            continue;
        }
        let pos = ((v - min_val) * scale).floor();
        let idx = if pos <= 0.0 {
            0
        } else if pos >= max_idx as f64 {
            max_idx
        } else {
            pos as usize
        };
        hist[idx] += 1.0;
    }
}

fn rebin_histogram(
    old_hist: &[f64],
    old_min: f64,
    old_max: f64,
    new_min: f64,
    new_max: f64,
    bins: usize,
) -> Vec<f64> {
    let mut next = vec![0.0f64; bins];
    if bins == 0 || new_max <= new_min {
        return next;
    }
    let new_w = (new_max - new_min) / (bins as f64);
    if old_max <= old_min {
        let total: f64 = old_hist.iter().sum();
        let pos = ((old_min - new_min) / new_w).floor();
        let idx = if pos <= 0.0 {
            0
        } else if pos >= (bins - 1) as f64 {
            bins - 1
        } else {
            pos as usize
        };
        next[idx] += total;
        return next;
    }

    let old_w = (old_max - old_min) / (old_hist.len() as f64);
    for (i, &count) in old_hist.iter().enumerate() {
        if count <= 0.0 {
            continue;
        }
        let a = old_min + (i as f64) * old_w;
        let b = a + old_w;
        let j_lo = (((a - new_min) / new_w).floor().max(0.0) as usize).min(bins - 1);
        let j_hi = (((b - new_min) / new_w).floor().max(0.0) as usize).min(bins - 1);
        for (j, slot) in next.iter_mut().enumerate().take(j_hi + 1).skip(j_lo) {
            let nb_a = new_min + (j as f64) * new_w;
            let nb_b = nb_a + new_w;
            let overlap = (b.min(nb_b) - a.max(nb_a)).max(0.0);
            *slot += count * (overlap / old_w);
        }
    }
    next
}

// ============================================================================
// 4. FakeQuantize QAT/PTQ Module
// ============================================================================

/// Polymorphic observer backend held inside [`FakeQuantize`].
#[derive(Debug, Clone)]
pub enum Observer {
    MinMax(MinMaxObserver),
    MovingAverageMinMax(MovingAverageMinMaxObserver),
    PerChannelMinMax(PerChannelMinMaxObserver),
    Histogram(HistogramObserver),
}

impl Observer {
    pub fn qscheme(&self) -> QScheme {
        match self {
            Self::MinMax(o) => o.qscheme(),
            Self::MovingAverageMinMax(o) => o.qscheme(),
            Self::PerChannelMinMax(o) => o.qscheme(),
            Self::Histogram(o) => o.qscheme(),
        }
    }

    pub fn quant_min(&self) -> i32 {
        match self {
            Self::MinMax(o) => o.quant_min(),
            Self::MovingAverageMinMax(o) => o.quant_min(),
            Self::PerChannelMinMax(o) => o.quant_min(),
            Self::Histogram(o) => o.quant_min(),
        }
    }

    pub fn quant_max(&self) -> i32 {
        match self {
            Self::MinMax(o) => o.quant_max(),
            Self::MovingAverageMinMax(o) => o.quant_max(),
            Self::PerChannelMinMax(o) => o.quant_max(),
            Self::Histogram(o) => o.quant_max(),
        }
    }

    pub fn ch_axis(&self) -> usize {
        match self {
            Self::PerChannelMinMax(o) => o.ch_axis(),
            Self::MinMax(_) | Self::MovingAverageMinMax(_) | Self::Histogram(_) => 0,
        }
    }

    pub fn observe(&mut self, x: &Tensor) -> FireResult<()> {
        match self {
            Self::MinMax(o) => o.observe(x),
            Self::MovingAverageMinMax(o) => o.observe(x),
            Self::PerChannelMinMax(o) => o.observe(x),
            Self::Histogram(o) => o.observe(x),
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::MinMax(o) => o.reset(),
            Self::MovingAverageMinMax(o) => o.reset(),
            Self::PerChannelMinMax(o) => o.reset(),
            Self::Histogram(o) => o.reset(),
        }
    }
}

#[derive(Debug, Clone)]
struct FakeQuantState {
    observer: Observer,
    scale: f64,
    zero_point: i32,
    scale_buf: Tensor,
    zero_point_buf: Tensor,
    per_channel_initialized: bool,
    scale_buf_version: usize,
    zp_buf_version: usize,
}

impl FakeQuantState {
    fn sync_scalar_to_buffers(&mut self) -> FireResult<()> {
        no_grad(|| -> FireResult<()> {
            let s_src = Tensor::full_with_dtype(
                &[1],
                self.scale,
                self.scale_buf.dtype(),
                self.scale_buf.device(),
            )?;
            self.scale_buf.copy_(&s_src)?;
            let z_src = Tensor::full_i64(
                &[1],
                i64::from(self.zero_point),
                self.zero_point_buf.dtype(),
                self.zero_point_buf.device(),
            )?;
            self.zero_point_buf.copy_(&z_src)?;
            self.scale_buf_version = self.scale_buf.storage_version();
            self.zp_buf_version = self.zero_point_buf.storage_version();
            Ok(())
        })
    }

    fn sync_scalar_from_buffers_if_mutated(&mut self) -> FireResult<()> {
        let cur_s_ver = self.scale_buf.storage_version();
        let cur_z_ver = self.zero_point_buf.storage_version();
        if cur_s_ver != self.scale_buf_version {
            if self.scale_buf.device() != Device::Meta && self.scale_buf.numel() > 0 {
                let vals = self.scale_buf.to_f64_vec()?;
                if let Some(&v) = vals.first() {
                    self.scale = v;
                }
            }
            self.scale_buf_version = cur_s_ver;
        }
        if cur_z_ver != self.zp_buf_version {
            if self.zero_point_buf.device() != Device::Meta && self.zero_point_buf.numel() > 0 {
                let z_i32 = if self.zero_point_buf.dtype() == DType::I32 {
                    self.zero_point_buf.clone()
                } else {
                    self.zero_point_buf.to_dtype(DType::I32)?
                };
                let vals = z_i32.to_i32_vec()?;
                if let Some(&v) = vals.first() {
                    self.zero_point = v;
                }
            }
            self.zp_buf_version = cur_z_ver;
        }
        Ok(())
    }

    fn update_per_channel_buffers(&mut self, scale: Tensor, zero_point: Tensor) -> FireResult<()> {
        let s_det = scale.detach();
        let z_det = zero_point.detach();
        no_grad(|| -> FireResult<()> {
            if self.per_channel_initialized
                && self.scale_buf.shape() == s_det.shape()
                && self.scale_buf.device() == s_det.device()
                && self.zero_point_buf.shape() == z_det.shape()
                && self.zero_point_buf.device() == z_det.device()
            {
                let s_aligned = if s_det.dtype() == self.scale_buf.dtype() {
                    s_det
                } else {
                    s_det.to_dtype(self.scale_buf.dtype())?
                };
                let z_aligned = if z_det.dtype() == self.zero_point_buf.dtype() {
                    z_det
                } else {
                    z_det.to_dtype(self.zero_point_buf.dtype())?
                };
                self.scale_buf.copy_(&s_aligned)?;
                self.zero_point_buf.copy_(&z_aligned)?;
            } else {
                self.scale_buf = s_det.clone_tensor()?;
                self.zero_point_buf = z_det.clone_tensor()?;
            }
            Ok(())
        })?;
        self.per_channel_initialized = true;
        self.scale_buf_version = self.scale_buf.storage_version();
        self.zp_buf_version = self.zero_point_buf.storage_version();
        Ok(())
    }

    #[inline]
    fn is_per_channel_ready(&self) -> bool {
        self.per_channel_initialized
            || self.scale_buf.storage_version() != self.scale_buf_version
            || self.zero_point_buf.storage_version() != self.zp_buf_version
    }
}

/// Differentiable fake-quantization module supporting PTQ calibration and QAT Straight-Through
/// Estimator (STE) gradients across per-tensor and per-channel quantization schemes.
pub struct FakeQuantize {
    pub observer_enabled: bool,
    pub fake_quant_enabled: bool,
    pub per_channel: bool,
    pub ch_axis: usize,
    pub quant_min: i32,
    pub quant_max: i32,
    pub qscheme: QScheme,
    training: bool,
    state: RwLock<FakeQuantState>,
}

impl FakeQuantize {
    /// Creates a per-tensor `FakeQuantize` module backed by a [`MinMaxObserver`].
    pub fn new_per_tensor(
        qscheme: QScheme,
        quant_min: i32,
        quant_max: i32,
        eps: f64,
    ) -> FireResult<Self> {
        if qscheme.is_per_channel() {
            return Err(FireError::InvalidArgument(format!(
                "FakeQuantize::new_per_tensor expects per-tensor QScheme, got {qscheme:?}"
            )));
        }
        let obs = MinMaxObserver::new(quant_min, quant_max, qscheme.is_symmetric(), eps)?;
        Self::from_observer(Observer::MinMax(obs))
    }

    /// Creates a per-tensor `FakeQuantize` module backed by a [`MovingAverageMinMaxObserver`].
    pub fn new_moving_average(
        qscheme: QScheme,
        quant_min: i32,
        quant_max: i32,
        eps: f64,
        averaging_constant: f64,
    ) -> FireResult<Self> {
        if qscheme.is_per_channel() {
            return Err(FireError::InvalidArgument(format!(
                "FakeQuantize::new_moving_average expects per-tensor QScheme, got {qscheme:?}"
            )));
        }
        let obs = MovingAverageMinMaxObserver::new(
            quant_min,
            quant_max,
            qscheme.is_symmetric(),
            eps,
            averaging_constant,
        )?;
        Self::from_observer(Observer::MovingAverageMinMax(obs))
    }

    /// Creates a per-tensor `FakeQuantize` module backed by a [`HistogramObserver`].
    pub fn new_histogram(
        qscheme: QScheme,
        quant_min: i32,
        quant_max: i32,
        bins: usize,
        eps: f64,
    ) -> FireResult<Self> {
        if qscheme.is_per_channel() {
            return Err(FireError::InvalidArgument(format!(
                "FakeQuantize::new_histogram expects per-tensor QScheme, got {qscheme:?}"
            )));
        }
        let obs = HistogramObserver::new(bins, quant_min, quant_max, qscheme.is_symmetric(), eps)?;
        Self::from_observer(Observer::Histogram(obs))
    }

    /// Creates a per-channel `FakeQuantize` module backed by a [`PerChannelMinMaxObserver`].
    pub fn new_per_channel(
        qscheme: QScheme,
        ch_axis: usize,
        quant_min: i32,
        quant_max: i32,
        eps: f64,
    ) -> FireResult<Self> {
        if !qscheme.is_per_channel() {
            return Err(FireError::InvalidArgument(format!(
                "FakeQuantize::new_per_channel expects per-channel QScheme, got {qscheme:?}"
            )));
        }
        let obs = PerChannelMinMaxObserver::new(
            ch_axis,
            quant_min,
            quant_max,
            qscheme.is_symmetric(),
            eps,
        )?;
        Self::from_observer(Observer::PerChannelMinMax(obs))
    }

    /// Wraps any configured [`Observer`] in a `FakeQuantize` module with observer and fake-quant
    /// both initially enabled.
    pub fn from_observer(observer: Observer) -> FireResult<Self> {
        let qscheme = observer.qscheme();
        let quant_min = observer.quant_min();
        let quant_max = observer.quant_max();
        let per_channel = qscheme.is_per_channel();
        let ch_axis = observer.ch_axis();
        let init_zp = 0_i32.clamp(quant_min, quant_max);
        let scale_buf = Tensor::from_f32(&[1.0], &[1], Device::Cpu)?;
        let zero_point_buf = Tensor::from_i32(&[init_zp], &[1], Device::Cpu)?;
        let scale_buf_version = scale_buf.storage_version();
        let zp_buf_version = zero_point_buf.storage_version();
        Ok(Self {
            observer_enabled: true,
            fake_quant_enabled: true,
            per_channel,
            ch_axis,
            quant_min,
            quant_max,
            qscheme,
            training: true,
            state: RwLock::new(FakeQuantState {
                observer,
                scale: 1.0,
                zero_point: init_zp,
                scale_buf,
                zero_point_buf,
                per_channel_initialized: false,
                scale_buf_version,
                zp_buf_version,
            }),
        })
    }

    pub fn enable_observer(&mut self) {
        self.observer_enabled = true;
    }

    pub fn disable_observer(&mut self) {
        self.observer_enabled = false;
    }

    pub fn enable_fake_quant(&mut self) {
        self.fake_quant_enabled = true;
    }

    pub fn disable_fake_quant(&mut self) {
        self.fake_quant_enabled = false;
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

    /// Overrides the cached per-tensor `(scale, zero_point)`.
    pub fn set_qparams_per_tensor(&self, scale: f64, zero_point: i32) -> FireResult<()> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "FakeQuantize scale ({scale}) must be finite and > 0"
            )));
        }
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.scale = scale;
        st.zero_point = zero_point;
        st.sync_scalar_to_buffers()?;
        Ok(())
    }

    /// Overrides the cached per-channel `(scale [C], zero_point [C])` tensors.
    pub fn set_qparams_per_channel(&self, scale: Tensor, zero_point: Tensor) -> FireResult<()> {
        if scale.rank() != 1 || zero_point.rank() != 1 || scale.dims() != zero_point.dims() {
            return Err(FireError::ShapeMismatch(format!(
                "FakeQuantize per-channel scale {} and zero_point {} must be matching 1D tensors",
                scale.shape(),
                zero_point.shape()
            )));
        }
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.update_per_channel_buffers(scale, zero_point)?;
        Ok(())
    }

    /// Returns cached scalar `(scale, zero_point)` for per-tensor mode.
    pub fn qparams_per_tensor(&self) -> (f64, i32) {
        {
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            if st.scale_buf.storage_version() == st.scale_buf_version
                && st.zero_point_buf.storage_version() == st.zp_buf_version
            {
                return (st.scale, st.zero_point);
            }
        }
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let _ = st.sync_scalar_from_buffers_if_mutated();
        (st.scale, st.zero_point)
    }

    /// Returns cached `(scale, zero_point)` tensors for per-channel mode, if initialized.
    pub fn qparams_per_channel(&self) -> Option<(Tensor, Tensor)> {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        if st.is_per_channel_ready() {
            Some((st.scale_buf.clone(), st.zero_point_buf.clone()))
        } else {
            None
        }
    }

    /// Resets the internal observer and restores cached qparams to defaults.
    pub fn reset_observer(&self) {
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.observer.reset();
        st.scale = 1.0;
        st.zero_point = 0_i32.clamp(self.quant_min, self.quant_max);
        if self.per_channel {
            st.per_channel_initialized = false;
            let dev = st.scale_buf.device();
            let dt = st.scale_buf.dtype();
            if let Ok((s, z)) = no_grad(|| -> FireResult<(Tensor, Tensor)> {
                let s = Tensor::full_with_dtype(&[1], 1.0, dt, dev)?;
                let z = Tensor::full_i64(&[1], i64::from(st.zero_point), DType::I32, dev)?;
                Ok((s, z))
            }) {
                st.scale_buf = s;
                st.zero_point_buf = z;
                st.scale_buf_version = st.scale_buf.storage_version();
                st.zp_buf_version = st.zero_point_buf.storage_version();
            }
        } else {
            let _ = st.sync_scalar_to_buffers();
        }
    }

    /// Observes `x` (when `observer_enabled`) and applies differentiable fake quantization
    /// (when `fake_quant_enabled`). Safe to call via `&self` or `&mut self` and via `Module`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if self.observer_enabled {
            let x_det = x.detach();
            no_grad(|| -> FireResult<()> {
                let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
                st.observer.observe(&x_det)?;
                match &st.observer {
                    Observer::MinMax(o) => {
                        let (s, z) = o.calculate_qparams()?;
                        st.scale = s;
                        st.zero_point = z;
                        st.sync_scalar_to_buffers()?;
                    }
                    Observer::MovingAverageMinMax(o) => {
                        let (s, z) = o.calculate_qparams()?;
                        st.scale = s;
                        st.zero_point = z;
                        st.sync_scalar_to_buffers()?;
                    }
                    Observer::Histogram(o) => {
                        let (s, z) = o.calculate_qparams()?;
                        st.scale = s;
                        st.zero_point = z;
                        st.sync_scalar_to_buffers()?;
                    }
                    Observer::PerChannelMinMax(o) => {
                        let (s, z) = o.calculate_qparams()?;
                        st.update_per_channel_buffers(s, z)?;
                    }
                }
                Ok(())
            })?;
        }

        if !self.fake_quant_enabled {
            return Ok(x.clone());
        }

        if self.per_channel {
            let (scale_t, zp_t) = {
                let st = self.state.read().unwrap_or_else(|e| e.into_inner());
                if st.is_per_channel_ready() {
                    (st.scale_buf.clone(), st.zero_point_buf.clone())
                } else {
                    return Err(FireError::InvalidArgument(
                        "Per-channel FakeQuantize has no calibrated scale/zero_point; observe a tensor or call set_qparams_per_channel first".into(),
                    ));
                }
            };
            let scale_dev = if scale_t.device() == x.device() {
                scale_t
            } else {
                convert_tensor(&scale_t, Some(x.device()), None, false)?
            };
            let zp_dev = if zp_t.device() == x.device() {
                zp_t
            } else {
                convert_tensor(&zp_t, Some(x.device()), None, false)?
            };
            x.fake_quantize_per_channel_affine(
                &scale_dev,
                &zp_dev,
                self.ch_axis as isize,
                self.quant_min,
                self.quant_max,
            )
        } else {
            let (scale, zp) = {
                let need_sync = {
                    let st = self.state.read().unwrap_or_else(|e| e.into_inner());
                    st.scale_buf.storage_version() != st.scale_buf_version
                        || st.zero_point_buf.storage_version() != st.zp_buf_version
                };
                if need_sync {
                    let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
                    st.sync_scalar_from_buffers_if_mutated()?;
                    (st.scale, st.zero_point)
                } else {
                    let st = self.state.read().unwrap_or_else(|e| e.into_inner());
                    (st.scale, st.zero_point)
                }
            };
            x.fake_quantize_per_tensor_affine(scale, zp, self.quant_min, self.quant_max)
        }
    }
}

impl Clone for FakeQuantize {
    fn clone(&self) -> Self {
        let st = {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            let scale_buf = no_grad(|| guard.scale_buf.clone_tensor())
                .unwrap_or_else(|_| guard.scale_buf.clone());
            let zero_point_buf = no_grad(|| guard.zero_point_buf.clone_tensor())
                .unwrap_or_else(|_| guard.zero_point_buf.clone());
            let scale_buf_version = if guard.scale_buf.storage_version() == guard.scale_buf_version
            {
                scale_buf.storage_version()
            } else {
                scale_buf.storage_version().wrapping_sub(1)
            };
            let zp_buf_version = if guard.zero_point_buf.storage_version() == guard.zp_buf_version {
                zero_point_buf.storage_version()
            } else {
                zero_point_buf.storage_version().wrapping_sub(1)
            };
            FakeQuantState {
                observer: guard.observer.clone(),
                scale: guard.scale,
                zero_point: guard.zero_point,
                scale_buf,
                zero_point_buf,
                per_channel_initialized: guard.per_channel_initialized,
                scale_buf_version,
                zp_buf_version,
            }
        };
        Self {
            observer_enabled: self.observer_enabled,
            fake_quant_enabled: self.fake_quant_enabled,
            per_channel: self.per_channel,
            ch_axis: self.ch_axis,
            quant_min: self.quant_min,
            quant_max: self.quant_max,
            qscheme: self.qscheme,
            training: self.training,
            state: RwLock::new(st),
        }
    }
}

impl fmt::Debug for FakeQuantize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        f.debug_struct("FakeQuantize")
            .field("qscheme", &self.qscheme)
            .field("quant_min", &self.quant_min)
            .field("quant_max", &self.quant_max)
            .field("observer_enabled", &self.observer_enabled)
            .field("fake_quant_enabled", &self.fake_quant_enabled)
            .field("per_channel", &self.per_channel)
            .field("ch_axis", &self.ch_axis)
            .field("scale", &st.scale)
            .field("zero_point", &st.zero_point)
            .finish()
    }
}

impl Module for FakeQuantize {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        FakeQuantize::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        vec![
            ("scale".to_string(), st.scale_buf.clone()),
            ("zero_point".to_string(), st.zero_point_buf.clone()),
        ]
    }

    fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        let mut missing_keys = Vec::new();
        for key in ["scale", "zero_point"] {
            if !state.contains_key(key) {
                missing_keys.push(key.to_string());
            }
        }
        let mut unexpected_keys = Vec::new();
        for key in state.keys() {
            if key != "scale" && key != "zero_point" {
                unexpected_keys.push(key.clone());
            }
        }
        if strict && (!missing_keys.is_empty() || !unexpected_keys.is_empty()) {
            return Err(FireError::InvalidArgument(format!(
                "load_state_dict(strict=true) failed: missing_keys={missing_keys:?}, unexpected_keys={unexpected_keys:?}"
            )));
        }

        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let src_scale = state.get("scale");
        let src_zp = state.get("zero_point");

        if let Some(s) = src_scale {
            if !s.dtype().is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "load_state_dict: key 'scale' must be floating-point, got {}",
                    s.dtype()
                )));
            }
            if s.device() == Device::Meta && st.scale_buf.device() != Device::Meta {
                return Err(FireError::InvalidArgument(format!(
                    "load_state_dict: cannot copy Meta tensor for key 'scale' into materialized {} tensor",
                    st.scale_buf.device()
                )));
            }
        }
        if let Some(z) = src_zp {
            if z.device() == Device::Meta && st.zero_point_buf.device() != Device::Meta {
                return Err(FireError::InvalidArgument(format!(
                    "load_state_dict: cannot copy Meta tensor for key 'zero_point' into materialized {} tensor",
                    st.zero_point_buf.device()
                )));
            }
        }

        if self.per_channel {
            if let Some(s) = src_scale {
                if s.rank() != 1 || s.dims()[0] == 0 {
                    return Err(FireError::ShapeMismatch(format!(
                        "load_state_dict: per-channel 'scale' must be non-empty 1D tensor, got {}",
                        s.shape()
                    )));
                }
                if s.device() != Device::Meta {
                    let vals = s.to_f64_vec()?;
                    if vals.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                        return Err(FireError::InvalidArgument(
                            "load_state_dict: FakeQuantize per-channel scale values must be finite and > 0".into(),
                        ));
                    }
                }
            }
            if let Some(z) = src_zp {
                if z.rank() != 1 || z.dims()[0] == 0 {
                    return Err(FireError::ShapeMismatch(format!(
                        "load_state_dict: per-channel 'zero_point' must be non-empty 1D tensor, got {}",
                        z.shape()
                    )));
                }
            }
            if let (Some(s), Some(z)) = (src_scale, src_zp) {
                if s.dims() != z.dims() {
                    return Err(FireError::ShapeMismatch(format!(
                        "load_state_dict: per-channel 'scale' {} and 'zero_point' {} shapes must match",
                        s.shape(),
                        z.shape()
                    )));
                }
            } else if st.per_channel_initialized {
                if let Some(s) = src_scale {
                    if s.shape() != st.scale_buf.shape() {
                        return Err(FireError::ShapeMismatch(format!(
                            "load_state_dict: shape mismatch for key 'scale': expected {}, got {}",
                            st.scale_buf.shape(),
                            s.shape()
                        )));
                    }
                }
                if let Some(z) = src_zp {
                    if z.shape() != st.zero_point_buf.shape() {
                        return Err(FireError::ShapeMismatch(format!(
                            "load_state_dict: shape mismatch for key 'zero_point': expected {}, got {}",
                            st.zero_point_buf.shape(),
                            z.shape()
                        )));
                    }
                }
            }

            let target_dev = st.scale_buf.device();
            let target_scale_dtype = st.scale_buf.dtype();
            let (prepared_scale, prepared_zp) = no_grad(|| -> FireResult<_> {
                let ps = match src_scale {
                    Some(s) if s.device() == target_dev && s.dtype() == target_scale_dtype => {
                        Some(s.detach().clone_tensor()?)
                    }
                    Some(s) => Some(convert_tensor(
                        s,
                        Some(target_dev),
                        Some(target_scale_dtype),
                        false,
                    )?),
                    None => None,
                };
                let pz = match src_zp {
                    Some(z) if z.device() == target_dev && z.dtype() == DType::I32 => {
                        Some(z.detach().clone_tensor()?)
                    }
                    Some(z) => Some(convert_tensor(
                        z,
                        Some(target_dev),
                        Some(DType::I32),
                        false,
                    )?),
                    None => None,
                };
                Ok((ps, pz))
            })?;
            // Keep per-channel scale_buf and zero_point_buf shapes synchronized even on partial
            // non-strict loads onto an uncalibrated module, and commit atomically.
            let companion_zp = if let (Some(ref ps), None) = (&prepared_scale, &prepared_zp) {
                if ps.shape() != st.zero_point_buf.shape() {
                    Some(Tensor::zeros(ps.dims(), DType::I32, target_dev)?)
                } else {
                    None
                }
            } else {
                None
            };
            let companion_scale = if let (None, Some(ref pz)) = (&prepared_scale, &prepared_zp) {
                if pz.shape() != st.scale_buf.shape() {
                    Some(Tensor::ones(pz.dims(), target_scale_dtype, target_dev)?)
                } else {
                    None
                }
            } else {
                None
            };
            no_grad(|| -> FireResult<()> {
                if let Some(ps) = prepared_scale {
                    if st.scale_buf.shape() == ps.shape() {
                        st.scale_buf.copy_(&ps)?;
                    } else {
                        st.scale_buf = ps;
                    }
                    st.scale_buf_version = st.scale_buf.storage_version();
                } else if let Some(cs) = companion_scale {
                    st.scale_buf = cs;
                    st.scale_buf_version = st.scale_buf.storage_version();
                }
                if let Some(pz) = prepared_zp {
                    if st.zero_point_buf.shape() == pz.shape() {
                        st.zero_point_buf.copy_(&pz)?;
                    } else {
                        st.zero_point_buf = pz;
                    }
                    st.zp_buf_version = st.zero_point_buf.storage_version();
                } else if let Some(cz) = companion_zp {
                    st.zero_point_buf = cz;
                    st.zp_buf_version = st.zero_point_buf.storage_version();
                }
                Ok(())
            })?;
            if src_scale.is_some() && src_zp.is_some() {
                st.per_channel_initialized = true;
            }
        } else {
            if let Some(s) = src_scale {
                if s.shape() != st.scale_buf.shape() {
                    return Err(FireError::ShapeMismatch(format!(
                        "load_state_dict: shape mismatch for key 'scale': expected {}, got {}",
                        st.scale_buf.shape(),
                        s.shape()
                    )));
                }
            }
            if let Some(z) = src_zp {
                if z.shape() != st.zero_point_buf.shape() {
                    return Err(FireError::ShapeMismatch(format!(
                        "load_state_dict: shape mismatch for key 'zero_point': expected {}, got {}",
                        st.zero_point_buf.shape(),
                        z.shape()
                    )));
                }
            }

            let parsed_scale = if let Some(s) = src_scale {
                if s.device() != Device::Meta {
                    let vals = s.to_f64_vec()?;
                    let v = vals.first().copied().ok_or_else(|| {
                        FireError::ShapeMismatch("load_state_dict: empty 'scale' tensor".into())
                    })?;
                    if !v.is_finite() || v <= 0.0 {
                        return Err(FireError::InvalidArgument(format!(
                            "load_state_dict: FakeQuantize scale ({v}) must be finite and > 0"
                        )));
                    }
                    Some(v)
                } else {
                    None
                }
            } else {
                None
            };

            let parsed_zp = if let Some(z) = src_zp {
                if z.device() != Device::Meta {
                    let z_i32 = if z.dtype() == DType::I32 {
                        z.clone()
                    } else {
                        z.to_dtype(DType::I32)?
                    };
                    let vals = z_i32.to_i32_vec()?;
                    let v = vals.first().copied().ok_or_else(|| {
                        FireError::ShapeMismatch(
                            "load_state_dict: empty 'zero_point' tensor".into(),
                        )
                    })?;
                    Some(v)
                } else {
                    None
                }
            } else {
                None
            };

            no_grad(|| -> FireResult<()> {
                if let Some(s) = src_scale {
                    st.scale_buf.copy_(s)?;
                    st.scale_buf_version = st.scale_buf.storage_version();
                }
                if let Some(z) = src_zp {
                    st.zero_point_buf.copy_(z)?;
                    st.zp_buf_version = st.zero_point_buf.storage_version();
                }
                Ok(())
            })?;
            if let Some(v) = parsed_scale {
                st.scale = v;
            }
            if let Some(v) = parsed_zp {
                st.zero_point = v;
            }
        }

        Ok(LoadStateDictReport {
            missing_keys,
            unexpected_keys,
        })
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(dt) = dtype {
            if !dt.is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "FakeQuantize::to_device_dtype requires floating-point dtype, got {dt}"
                )));
            }
        }
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        if !self.per_channel {
            st.sync_scalar_from_buffers_if_mutated()?;
        }
        let new_scale = convert_tensor(&st.scale_buf, device, dtype, false)?;
        let new_zp = convert_tensor(&st.zero_point_buf, device, None, false)?;
        st.scale_buf = new_scale;
        st.zero_point_buf = new_zp;
        st.scale_buf_version = st.scale_buf.storage_version();
        st.zp_buf_version = st.zero_point_buf.storage_version();
        if let Some(dev) = device {
            if let Observer::PerChannelMinMax(ref mut obs) = st.observer {
                obs.device = dev;
            }
        }
        Ok(())
    }
}

// ============================================================================
// 5. DynamicQuantizedLinear
// ============================================================================

/// Dynamic post-training quantized linear layer matching `torch.ao.nn.quantized.dynamic.Linear`.
///
/// Weights are pre-quantized once into per-channel Int8 ([`Int8Linear`]); on every forward pass,
/// input activations are dynamically observed (`min`/`max`), fake-quantized to 8-bit integer grid,
/// and projected through the quantized weights.
#[derive(Debug, Clone)]
pub struct DynamicQuantizedLinear {
    weight_q: Int8Linear,
    symmetric_activations: bool,
    quant_min: i32,
    quant_max: i32,
    eps: f64,
}

impl DynamicQuantizedLinear {
    /// Quantizes `linear` into a `DynamicQuantizedLinear` using asymmetric `quint8` (`[0, 255]`)
    /// dynamic activation quantization and per-channel symmetric `Int8` weights.
    pub fn from_linear(linear: &Linear) -> FireResult<Self> {
        Self::from_linear_with_config(linear, false, 0, 255, 1e-7)
    }

    /// Quantizes `linear` with explicit dynamic activation quantization range and symmetry.
    pub fn from_linear_with_config(
        linear: &Linear,
        symmetric_activations: bool,
        quant_min: i32,
        quant_max: i32,
        eps: f64,
    ) -> FireResult<Self> {
        validate_observer_config("DynamicQuantizedLinear", quant_min, quant_max, eps)?;
        let weight_q = Int8Linear::quantize_from_linear(linear)?;
        Ok(Self {
            weight_q,
            symmetric_activations,
            quant_min,
            quant_max,
            eps,
        })
    }

    /// Wraps a pre-quantized [`Int8Linear`] layer with dynamic activation quantization settings.
    pub fn from_int8_linear(
        weight_q: Int8Linear,
        symmetric_activations: bool,
        quant_min: i32,
        quant_max: i32,
        eps: f64,
    ) -> FireResult<Self> {
        validate_observer_config("DynamicQuantizedLinear", quant_min, quant_max, eps)?;
        Ok(Self {
            weight_q,
            symmetric_activations,
            quant_min,
            quant_max,
            eps,
        })
    }

    #[inline]
    pub fn inner(&self) -> &Int8Linear {
        &self.weight_q
    }

    #[inline]
    pub fn in_features(&self) -> usize {
        self.weight_q.weight_q().dims()[1]
    }

    #[inline]
    pub fn out_features(&self) -> usize {
        self.weight_q.weight_q().dims()[0]
    }

    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.weight_q.weight_bytes()
    }

    /// Dynamically observes activation range, fake-quantizes `x` to 8-bit grid, and runs Int8 linear.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.device() == Device::Meta {
            return self.weight_q.forward(x);
        }
        let mut obs = MinMaxObserver::new(
            self.quant_min,
            self.quant_max,
            self.symmetric_activations,
            self.eps,
        )?;
        obs.observe(&x.detach())?;
        let (scale, zp) = obs.calculate_qparams()?;
        let x_fq = x.fake_quantize_per_tensor_affine(scale, zp, self.quant_min, self.quant_max)?;
        self.weight_q.forward(&x_fq)
    }

    /// Moves quantized weights, scales, and optional bias to `dev`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        Ok(Self {
            weight_q: self.weight_q.to_device(dev)?,
            symmetric_activations: self.symmetric_activations,
            quant_min: self.quant_min,
            quant_max: self.quant_max,
            eps: self.eps,
        })
    }
}

impl Module for DynamicQuantizedLinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        DynamicQuantizedLinear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.weight_q.parameters()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.weight_q.named_parameters()
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![
            ("w_q".to_string(), self.weight_q.weight_q().clone()),
            ("scales".to_string(), self.weight_q.scales().clone()),
        ]
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight_q.to_device_dtype(device, dtype)
    }
}

#[cfg(test)]
mod tests {
    use fire_tensor::Tensor;
    use fire_types::{DType, Device, FireError, FireResult};

    use super::*;
    use crate::linear::Linear;
    use crate::module::Module;

    fn deterministic_weight(shape: &[usize], device: Device) -> FireResult<Tensor> {
        let numel: usize = shape.iter().product();
        let vals: Vec<f32> = (0..numel)
            .map(|i| (((i + 1) as f64) * 0.37 + 77.0 * 1.13).sin() as f32)
            .collect();
        Tensor::from_f32(&vals, shape, device)
    }

    fn assert_close(label: &str, actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "{label}[{i}]: actual {a} != expected {e} (diff={}, tol={tol})",
                (a - e).abs()
            );
        }
    }

    #[test]
    fn int4_linear_symmetric_and_asymmetric_matches_pytorch_baseline() -> FireResult<()> {
        // Case `adv_quant_int4_sym_cpu` from `.migration/advanced_research/baseline.jsonl`
        let x =
            Tensor::deterministic_sin(&[2, 8], 30.0, 0.8, Device::Cpu)?.with_requires_grad(true);
        let w = Tensor::deterministic_sin(&[6, 8], 31.0, 0.9, Device::Cpu)?;
        let b = Tensor::deterministic_sin(&[6], 32.0, 0.2, Device::Cpu)?;
        let lin = Linear::from_tensors(w, Some(b))?;
        let q4 = Int4Linear::quantize_from_linear(&lin, 4, true)?;

        assert_eq!(q4.weight_bytes(), 72);
        assert_eq!(q4.named_buffers().len(), 2);
        assert_eq!(q4.named_parameters().len(), 1);

        let out = q4.forward(&x)?;
        assert_eq!(out.dims(), &[2, 6]);
        let lw = deterministic_weight(out.dims(), Device::Cpu)?;
        out.mul(&lw)?.sum_dims(&[], false)?.backward()?;

        assert_close(
            "int4_sym.out",
            &out.to_f32_vec()?,
            &[
                1.188, -2.003, 2.147, -2.56, 2.804, -2.809, -1.065, 1.263, -1.91, 2.202, -2.411,
                2.887,
            ],
            2e-3,
        );
        assert_close(
            "int4_sym.grad_x",
            &x.grad().expect("grad_x").to_f32_vec()?,
            &[
                0.114, 0.418, 0.514, 0.624, 0.66, 0.625, 0.428, 0.159, -0.317, -0.543, -0.63,
                -0.531, -0.53, -0.325, -0.224, 0.016,
            ],
            2e-3,
        );

        // Case `adv_quant_int4_asym_cpu`
        let xa =
            Tensor::deterministic_sin(&[2, 8], 33.0, 0.8, Device::Cpu)?.with_requires_grad(true);
        let wa = Tensor::deterministic_sin(&[4, 8], 34.0, 1.1, Device::Cpu)?;
        let q4a = Int4Linear::quantize_from_tensors(&wa, None, 4, false)?;
        assert_eq!(q4a.weight_bytes(), 56);
        assert_eq!(q4a.named_buffers().len(), 3);
        let out_a = q4a.forward(&xa)?;
        let lw_a = deterministic_weight(out_a.dims(), Device::Cpu)?;
        out_a.mul(&lw_a)?.sum_dims(&[], false)?.backward()?;
        assert_close(
            "int4_asym.out",
            &out_a.to_f32_vec()?,
            &[0.624, -1.058, 1.7, -2.355, -0.438, 0.888, -1.5, 2.113],
            2e-3,
        );
        assert_close(
            "int4_asym.grad_x",
            &xa.grad().expect("grad_x").to_f32_vec()?,
            &[
                -0.271, -0.271, -0.271, -0.271, -0.539, -0.319, -0.078, 0.184, -0.173, -0.173,
                -0.173, -0.173, -0.271, -0.26, -0.262, -0.276,
            ],
            2e-3,
        );

        // Dequantized weight projection matches fused forward.
        let w_deq = q4a.dequantize_weight(DType::F32)?;
        let ref_out = xa.detach().matmul(&w_deq.t()?)?;
        assert_close(
            "int4_asym.deq_vs_fwd",
            &out_a.to_f32_vec()?,
            &ref_out.to_f32_vec()?,
            1e-5,
        );

        // Validation & Meta dry-run.
        let bad_w = Tensor::zeros(&[4, 6], DType::F32, Device::Cpu)?;
        assert!(matches!(
            Int4Linear::quantize_from_tensors(&bad_w, None, 4, true),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Int4Linear::quantize_from_tensors(&bad_w, None, 0, true),
            Err(FireError::InvalidArgument(_))
        ));

        let meta_w = Tensor::zeros(&[6, 8], DType::F32, Device::Meta)?;
        let meta_q4 = Int4Linear::quantize_from_tensors(&meta_w, None, 4, false)?;
        let meta_x = Tensor::zeros(&[2, 3, 8], DType::F32, Device::Meta)?;
        let meta_y = meta_q4.forward(&meta_x)?;
        assert_eq!(meta_y.dims(), &[2, 3, 6]);
        assert_eq!(meta_y.device(), Device::Meta);
        Ok(())
    }

    #[test]
    fn nf4_linear_single_and_double_quant_matches_pytorch_baseline() -> FireResult<()> {
        // Case `adv_quant_nf4_single_cpu`
        let x =
            Tensor::deterministic_sin(&[2, 8], 38.0, 0.8, Device::Cpu)?.with_requires_grad(true);
        let w = Tensor::deterministic_sin(&[6, 8], 39.0, 0.9, Device::Cpu)?;
        let b = Tensor::deterministic_sin(&[6], 40.0, 0.2, Device::Cpu)?;
        let nf4_s = Nf4Linear::quantize_from_tensors(&w, Some(&b), 4, false, 4)?;
        assert_eq!(nf4_s.weight_bytes(), 72);
        assert_eq!(nf4_s.named_buffers().len(), 2);

        let out_s = nf4_s.forward(&x)?;
        let lw_s = deterministic_weight(out_s.dims(), Device::Cpu)?;
        out_s.mul(&lw_s)?.sum_dims(&[], false)?.backward()?;
        assert_close(
            "nf4_single.out",
            &out_s.to_f32_vec()?,
            &[
                1.482, -1.738, 2.346, -2.407, 2.764, -3.026, -0.564, 1.593, -1.64, 2.219, -2.451,
                2.706,
            ],
            2e-3,
        );
        assert_close(
            "nf4_single.grad_x",
            &x.grad().expect("grad_x").to_f32_vec()?,
            &[
                0.049, -0.111, -0.464, -0.566, -0.724, -0.595, -0.56, -0.493, 0.096, 0.236, 0.418,
                0.585, 0.641, 0.408, 0.243, 0.25,
            ],
            2e-3,
        );

        // Case `adv_quant_nf4_double_cpu`
        let xd =
            Tensor::deterministic_sin(&[2, 8], 41.0, 0.8, Device::Cpu)?.with_requires_grad(true);
        let wd = Tensor::deterministic_sin(&[6, 8], 42.0, 0.9, Device::Cpu)?;
        let nf4_d = Nf4Linear::quantize_from_tensors(&wd, None, 4, true, 4)?;
        assert_eq!(nf4_d.weight_bytes(), 48);
        assert_eq!(nf4_d.named_buffers().len(), 3);

        let out_d = nf4_d.forward(&xd)?;
        let lw_d = deterministic_weight(out_d.dims(), Device::Cpu)?;
        out_d.mul(&lw_d)?.sum_dims(&[], false)?.backward()?;
        assert_close(
            "nf4_double.out",
            &out_d.to_f32_vec()?,
            &[
                1.436, -1.802, 2.119, -2.566, 2.656, -3.012, -0.912, 1.329, -1.691, 2.218, -2.377,
                2.812,
            ],
            2e-3,
        );
        assert_close(
            "nf4_double.grad_x",
            &xd.grad().expect("grad_x").to_f32_vec()?,
            &[
                0.073, 0.422, 0.532, 0.649, 0.706, 0.671, 0.664, 0.314, -0.218, -0.616, -0.646,
                -0.627, -0.578, -0.376, -0.268, -0.108,
            ],
            2e-3,
        );

        // Zero block maps cleanly to codebook index 7 (0.0).
        let zw = Tensor::zeros(&[2, 4], DType::F32, Device::Cpu)?;
        let nf4_z = Nf4Linear::quantize_from_tensors(&zw, None, 4, true, 2)?;
        assert_close(
            "nf4_zero.deq",
            &nf4_z.dequantize_weight(DType::F32)?.to_f32_vec()?,
            &[0.0; 8],
            1e-6,
        );

        // Invalid block size & Meta dry-run.
        let bad_w = Tensor::zeros(&[3, 5], DType::F32, Device::Cpu)?;
        assert!(matches!(
            Nf4Linear::quantize_from_tensors(&bad_w, None, 4, false, 4),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Nf4Linear::quantize_from_tensors(&zw, None, 4, true, 0),
            Err(FireError::InvalidArgument(_))
        ));
        let meta_w = Tensor::zeros(&[6, 8], DType::F32, Device::Meta)?;
        let meta_nf4 = Nf4Linear::quantize_from_tensors(&meta_w, None, 4, true, 4)?;
        let meta_x = Tensor::zeros(&[2, 8], DType::F32, Device::Meta)?;
        assert_eq!(meta_nf4.forward(&meta_x)?.dims(), &[2, 6]);
        Ok(())
    }

    #[test]
    fn observers_minmax_ema_per_channel_and_histogram() -> FireResult<()> {
        // Case `adv_ptq_minmax_observer` from `.migration/advanced_research/baseline.jsonl`
        let x = Tensor::deterministic_sin(&[3, 4], 67.0, 1.8, Device::Cpu)?;
        let mut obs = MinMaxObserver::new(0, 255, false, 1e-7)?;
        obs.observe(&x)?;
        let (scale, zp) = obs.calculate_qparams()?;
        assert!((scale - 0.014).abs() < 1e-3, "scale={scale}");
        assert_eq!(zp, 128);
        let fq = x.fake_quantize_per_tensor_affine(scale, zp, 0, 255)?;
        assert_close(
            "minmax_ptq.values",
            &fq.to_f32_vec()?,
            &[
                1.137, 1.558, 1.782, 1.754, 1.502, 1.024, 0.421, -0.239, -0.87, -1.375, -1.698,
                -1.796,
            ],
            2e-3,
        );
        obs.reset();
        assert!(!obs.has_observed());

        // MovingAverageMinMaxObserver exact EMA
        let mut ema = MovingAverageMinMaxObserver::new(-128, 127, true, 1e-7, 0.1)?;
        let b1 = Tensor::from_f32(&[-2.0, 4.0], &[2], Device::Cpu)?;
        let b2 = Tensor::from_f32(&[-12.0, 14.0], &[2], Device::Cpu)?;
        ema.observe(&b1)?;
        assert!((ema.min_val() - (-2.0)).abs() < 1e-12);
        assert!((ema.max_val() - 4.0).abs() < 1e-12);
        ema.observe(&b2)?;
        assert!((ema.min_val() - (-3.0)).abs() < 1e-12);
        assert!((ema.max_val() - 5.0).abs() < 1e-12);
        let (s_ema, z_ema) = ema.calculate_qparams()?;
        assert_eq!(z_ema, 0);
        assert!((s_ema - 5.0 / 127.0).abs() < 1e-12);

        // PerChannelMinMaxObserver
        let mut pc = PerChannelMinMaxObserver::new(1, -8, 7, true, 1e-7)?;
        let x3 = Tensor::deterministic_sin(&[2, 3, 4], 65.0, 2.2, Device::Cpu)?;
        pc.observe(&x3)?;
        let (pc_s, pc_z) = pc.calculate_qparams()?;
        assert_eq!(pc_s.dims(), &[3]);
        assert_eq!(pc_z.dims(), &[3]);
        assert_eq!(pc_z.to_i32_vec()?, vec![0, 0, 0]);
        let y3 = x3.fake_quantize_per_channel_affine(&pc_s, &pc_z, 1, -8, 7)?;
        assert_eq!(y3.dims(), &[2, 3, 4]);

        // HistogramObserver beats MinMaxObserver L2 MSE on an outlier-skewed distribution.
        let mut vals = Vec::with_capacity(500);
        for i in 0..499 {
            vals.push(-1.0 + 2.0 * (i as f32) / 498.0);
        }
        vals.push(8.0); // single extreme outlier
        let x_out = Tensor::from_f32(&vals, &[500], Device::Cpu)?;
        let mut mm = MinMaxObserver::new(-8, 7, false, 1e-7)?;
        mm.observe(&x_out)?;
        let (mm_s, mm_z) = mm.calculate_qparams()?;
        let mm_fq = x_out.fake_quantize_per_tensor_affine(mm_s, mm_z, -8, 7)?;
        let mm_mse = x_out
            .sub(&mm_fq)?
            .square()?
            .mean_dims(&[], false)?
            .item_f32()?;

        let mut hist = HistogramObserver::new(256, -8, 7, false, 1e-7)?;
        // Feed in two batches to exercise range-expanding re-binning too.
        hist.observe(&Tensor::from_f32(&vals[..250], &[250], Device::Cpu)?)?;
        hist.observe(&Tensor::from_f32(&vals[250..], &[250], Device::Cpu)?)?;
        let total_mass: f64 = hist.histogram().iter().sum();
        assert!((total_mass - 500.0).abs() < 1e-6);
        let (h_s, h_z) = hist.calculate_qparams()?;
        let h_fq = x_out.fake_quantize_per_tensor_affine(h_s, h_z, -8, 7)?;
        let h_mse = x_out
            .sub(&h_fq)?
            .square()?
            .mean_dims(&[], false)?
            .item_f32()?;
        assert!(
            h_mse < mm_mse,
            "HistogramObserver MSE ({h_mse}) should beat MinMaxObserver MSE ({mm_mse})"
        );
        Ok(())
    }

    #[test]
    fn fake_quantize_module_and_dynamic_quantized_linear() -> FireResult<()> {
        // FakeQuantize per-tensor with explicit qparams matches `adv_fq_per_tensor_cpu`
        let x = Tensor::from_f32(
            &[-3.2, -0.73, -0.11, 0.0, 0.24, 0.89, 2.5, 4.1],
            &[2, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let mut fq = FakeQuantize::new_per_tensor(QScheme::PerTensorAffine, -8, 7, 1e-7)?;
        fq.disable_observer();
        fq.set_qparams_per_tensor(0.25, 0)?;

        let out = Module::forward(&fq, &x)?;
        let lw = deterministic_weight(out.dims(), Device::Cpu)?;
        out.mul(&lw)?.sum_dims(&[], false)?.backward()?;
        assert_close(
            "fq.out",
            &out.to_f32_vec()?,
            &[-2.0, -0.75, 0.0, 0.0, 0.25, 1.0, 1.75, 1.75],
            1e-5,
        );
        assert_close(
            "fq.grad_x",
            &x.grad().expect("grad_x").to_f32_vec()?,
            &[0.0, -0.213, 0.155, 0.502, 0.78, 0.954, 0.0, 0.0],
            2e-3,
        );

        // Disabling fake_quant returns input unchanged.
        fq.disable_fake_quant();
        let passthrough = fq.forward(&x.detach())?;
        assert_close(
            "fq.disabled",
            &passthrough.to_f32_vec()?,
            &x.to_f32_vec()?,
            1e-6,
        );

        // DynamicQuantizedLinear approximates FP Linear closely on 2D and 3D inputs.
        let w = Tensor::deterministic_sin(&[6, 8], 101.0, 0.7, Device::Cpu)?;
        let b = Tensor::deterministic_sin(&[6], 102.0, 0.2, Device::Cpu)?;
        let lin = Linear::from_tensors(w, Some(b))?;
        let dql = DynamicQuantizedLinear::from_linear(&lin)?;
        let x3d = Tensor::deterministic_sin(&[2, 3, 8], 103.0, 0.9, Device::Cpu)?;
        let y_fp = lin.forward(&x3d)?;
        let y_dq = Module::forward(&dql, &x3d)?;
        assert_eq!(y_dq.dims(), &[2, 3, 6]);
        assert_close("dql_vs_fp", &y_dq.to_f32_vec()?, &y_fp.to_f32_vec()?, 0.08);
        assert_eq!(dql.weight_bytes(), 6 * 8 + 6 * 4);

        // Meta dry-run for DynamicQuantizedLinear
        let meta_lin = Linear::new(8, 6, true, 1, Device::Meta)?;
        let meta_dql = DynamicQuantizedLinear::from_linear(&meta_lin)?;
        let meta_x = Tensor::zeros(&[2, 8], DType::F32, Device::Meta)?;
        assert_eq!(meta_dql.forward(&meta_x)?.dims(), &[2, 6]);
        Ok(())
    }

    #[test]
    fn fake_quantize_state_dict_roundtrip_and_observer_nan_propagation() -> FireResult<()> {
        // 1. Per-tensor `state_dict()` -> `load_state_dict(..., true)` roundtrip changes `forward()` output.
        let x = Tensor::from_f32(&[-1.6, -0.4, 0.35, 1.45], &[2, 2], Device::Cpu)?;
        let mut fq_src = FakeQuantize::new_per_tensor(QScheme::PerTensorAffine, 0, 255, 1e-7)?;
        fq_src.disable_observer();
        fq_src.set_qparams_per_tensor(0.25, 10)?;
        let expected_pt = fq_src.forward(&x)?;
        let sd_pt = fq_src.state_dict();

        let mut fq_dst = FakeQuantize::new_per_tensor(QScheme::PerTensorAffine, 0, 255, 1e-7)?;
        fq_dst.disable_observer();
        let before_pt = fq_dst.forward(&x)?;
        let report_pt = fq_dst.load_state_dict(&sd_pt, true)?;
        assert!(report_pt.missing_keys.is_empty() && report_pt.unexpected_keys.is_empty());
        let after_pt = fq_dst.forward(&x)?;
        assert_close(
            "fq_pt.roundtrip",
            &after_pt.to_f32_vec()?,
            &expected_pt.to_f32_vec()?,
            1e-6,
        );
        assert!(
            before_pt
                .to_f32_vec()?
                .iter()
                .zip(after_pt.to_f32_vec()?.iter())
                .any(|(a, b)| (a - b).abs() > 1e-3),
            "load_state_dict must update per-tensor FakeQuantize forward output"
        );

        // Also verify direct in-place mutation of `named_buffers()` updates `forward()` (as Sequential does).
        let bufs = fq_dst.named_buffers();
        let new_s = Tensor::from_f32(&[0.5], &[1], Device::Cpu)?;
        let new_z = Tensor::from_i32(&[4], &[1], Device::Cpu)?;
        no_grad(|| -> FireResult<()> {
            bufs[0].1.copy_(&new_s)?;
            bufs[1].1.copy_(&new_z)?;
            Ok(())
        })?;
        let (s_mut, z_mut) = fq_dst.qparams_per_tensor();
        assert!((s_mut - 0.5).abs() < 1e-6);
        assert_eq!(z_mut, 4);
        let direct_mut_out = fq_dst.forward(&x)?;
        let direct_ref_out = x.fake_quantize_per_tensor_affine(0.5, 4, 0, 255)?;
        assert_close(
            "fq_pt.direct_buf_mut",
            &direct_mut_out.to_f32_vec()?,
            &direct_ref_out.to_f32_vec()?,
            1e-6,
        );

        // 2. Per-channel `state_dict()` -> `load_state_dict(..., true)` roundtrip on fresh uncalibrated module.
        let x_pc = Tensor::from_f32(
            &[
                -1.2, 0.3, 0.8, 1.5, -0.4, 0.2, 0.5, 0.9, -2.5, -0.7, 1.1, 2.3,
            ],
            &[1, 3, 4],
            Device::Cpu,
        )?;
        let mut pc_src = FakeQuantize::new_per_channel(QScheme::PerChannelAffine, 1, -8, 7, 1e-7)?;
        let expected_pc = pc_src.forward(&x_pc)?;
        pc_src.disable_observer();
        let sd_pc = pc_src.state_dict();

        let mut pc_dst = FakeQuantize::new_per_channel(QScheme::PerChannelAffine, 1, -8, 7, 1e-7)?;
        pc_dst.disable_observer();
        assert!(pc_dst.forward(&x_pc).is_err());
        let report_pc = pc_dst.load_state_dict(&sd_pc, true)?;
        assert!(report_pc.missing_keys.is_empty() && report_pc.unexpected_keys.is_empty());
        // Mutating source module after load_state_dict must NOT alias or corrupt destination buffers.
        pc_src.set_qparams_per_channel(
            Tensor::from_f32(&[2.0, 2.0, 2.0], &[3], Device::Cpu)?,
            Tensor::from_i32(&[0, 0, 0], &[3], Device::Cpu)?,
        )?;
        let after_pc = pc_dst.forward(&x_pc)?;
        assert_close(
            "fq_pc.roundtrip",
            &after_pc.to_f32_vec()?,
            &expected_pc.to_f32_vec()?,
            1e-6,
        );

        // Reloading modified per-channel state_dict changes `forward()` output.
        let mut pc_alt = FakeQuantize::new_per_channel(QScheme::PerChannelAffine, 1, -8, 7, 1e-7)?;
        pc_alt.disable_observer();
        pc_alt.set_qparams_per_channel(
            Tensor::from_f32(&[0.5, 0.25, 1.0], &[3], Device::Cpu)?,
            Tensor::from_i32(&[1, -2, 0], &[3], Device::Cpu)?,
        )?;
        let alt_expected = pc_alt.forward(&x_pc)?;
        pc_dst.load_state_dict(&pc_alt.state_dict(), true)?;
        let alt_loaded = pc_dst.forward(&x_pc)?;
        assert_close(
            "fq_pc.reload_alt",
            &alt_loaded.to_f32_vec()?,
            &alt_expected.to_f32_vec()?,
            1e-6,
        );
        assert!(
            after_pc
                .to_f32_vec()?
                .iter()
                .zip(alt_loaded.to_f32_vec()?.iter())
                .any(|(a, b)| (a - b).abs() > 1e-3),
            "reloading different per-channel qparams must change forward output"
        );

        // 3. `to_device_dtype` casts scale_buf float dtype while preserving I32 zero_point_buf.
        pc_dst.to_device_dtype(None, Some(DType::F64))?;
        let bufs_after_cast = pc_dst.named_buffers();
        assert_eq!(bufs_after_cast[0].1.dtype(), DType::F64);
        assert_eq!(bufs_after_cast[1].1.dtype(), DType::I32);

        // 4. NaN propagation in `tensor_min_max_f64` and MinMax / MovingAverage / PerChannel observers.
        let x_nan = Tensor::from_f32(&[-1.0, f32::NAN, 2.0], &[3], Device::Cpu)?;
        let mm_pair = tensor_min_max_f64("test", &x_nan)?.expect("non-empty");
        assert!(mm_pair.0.is_nan() && mm_pair.1.is_nan());

        let mut mm_obs = MinMaxObserver::new(0, 255, false, 1e-7)?;
        mm_obs.observe(&Tensor::from_f32(&[-1.0, 2.0], &[2], Device::Cpu)?)?;
        mm_obs.observe(&x_nan)?;
        assert!(mm_obs.min_val().is_nan() && mm_obs.max_val().is_nan());

        let mut ema_obs = MovingAverageMinMaxObserver::new(0, 255, false, 1e-7, 0.1)?;
        ema_obs.observe(&x_nan)?;
        assert!(ema_obs.min_val().is_nan() && ema_obs.max_val().is_nan());
        ema_obs.observe(&Tensor::from_f32(&[-1.0, 2.0], &[2], Device::Cpu)?)?;
        assert!(ema_obs.min_val().is_nan() && ema_obs.max_val().is_nan());

        let mut pc_obs = PerChannelMinMaxObserver::new(0, -128, 127, true, 1e-7)?;
        let pc_nan = Tensor::from_f32(&[1.0, 2.0, 3.0, f32::NAN], &[2, 2], Device::Cpu)?;
        pc_obs.observe(&pc_nan)?;
        assert!(pc_obs.min_vals()[0].is_finite() && pc_obs.max_vals()[0].is_finite());
        assert!(pc_obs.min_vals()[1].is_nan() && pc_obs.max_vals()[1].is_nan());
        Ok(())
    }
}
