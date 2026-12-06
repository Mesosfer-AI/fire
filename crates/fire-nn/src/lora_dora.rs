//! Parameter-efficient fine-tuning adapters (`LoRALinear` over FP/Int8/Int4/NF4 and `DoRALinear`).

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

use crate::linear::Linear;
use crate::mlp_drop::Dropout;
use crate::module::{convert_tensor, Module};
use crate::quant::Int8Linear;
use crate::quant_adv::{Int4Linear, Nf4Linear};

/// Allocates a `[rank, in_features]` tensor initialized with Kaiming uniform (`a = sqrt(5)`,
/// matching PyTorch/PEFT LoRA `kaiming_uniform_(lora_A, a=math.sqrt(5))` where
/// `bound = 1 / sqrt(in_features)`), avoiding host-fallback counters on iGPU.
fn init_lora_a(
    rank: usize,
    in_features: usize,
    dtype: DType,
    device: Device,
    rng: &mut Generator,
) -> FireResult<Tensor> {
    if device == Device::Meta {
        return Ok(
            Tensor::zeros(&[rank, in_features], dtype, Device::Meta)?.with_requires_grad(true)
        );
    }
    let numel = rank.checked_mul(in_features).ok_or_else(|| {
        FireError::InvalidArgument(format!("LoRA A size overflow: {rank} * {in_features}"))
    })?;
    // For a = sqrt(5): gain = sqrt(2 / (1 + 5)) = 1/sqrt(3), bound = sqrt(3) * gain / sqrt(fan_in) = 1 / sqrt(fan_in).
    let bound = 1.0f32 / (in_features as f32).sqrt();
    let mut vals = Vec::with_capacity(numel);
    for _ in 0..numel {
        vals.push(rng.next_uniform_f32(-bound, bound));
    }
    let t = Tensor::from_f32(&vals, &[rank, in_features], device)?;
    let t = if dtype == DType::F32 {
        t
    } else {
        t.to_dtype(dtype)?
    };
    Ok(t.with_requires_grad(true))
}

/// Detaches an FP `Linear` base so gradients flow through its frozen weights to `x` without
/// ever accumulating gradients on base weights or bias.
fn freeze_linear(linear: Linear) -> FireResult<Linear> {
    let weight = linear.weight().detach();
    let bias = linear.bias().map(Tensor::detach);
    Linear::from_tensors(weight, bias)
}

fn freeze_base(base: LoRABase) -> FireResult<LoRABase> {
    match base {
        LoRABase::Fp(lin) => Ok(LoRABase::Fp(freeze_linear(lin)?)),
        other => Ok(other),
    }
}

fn add_optional_bias(y: Tensor, bias: Option<&Tensor>) -> FireResult<Tensor> {
    let Some(b) = bias else {
        return Ok(y);
    };
    if b.dtype() != y.dtype() {
        let b_cast = b.to_dtype(y.dtype())?;
        y.add(&b_cast)
    } else {
        y.add(b)
    }
}

// ============================================================================
// 1. LoRABase & LoRALinear (FP / Int8 / Int4 / QLoRA NF4)
// ============================================================================

/// Frozen base projection wrapped by [`LoRALinear`], supporting full-precision (`Linear`),
/// weight-only `Int8Linear`, packed `Int4Linear`, and QLoRA `Nf4Linear`.
#[derive(Debug, Clone)]
pub enum LoRABase {
    Fp(Linear),
    Int8(Int8Linear),
    Int4(Int4Linear),
    Nf4(Nf4Linear),
}

impl LoRABase {
    /// Input feature dimension of the base layer.
    #[inline]
    pub fn in_features(&self) -> usize {
        match self {
            Self::Fp(l) => l.in_features(),
            Self::Int8(l) => l.weight_q().dims()[1],
            Self::Int4(l) => l.in_features(),
            Self::Nf4(l) => l.in_features(),
        }
    }

    /// Output feature dimension of the base layer.
    #[inline]
    pub fn out_features(&self) -> usize {
        match self {
            Self::Fp(l) => l.out_features(),
            Self::Int8(l) => l.weight_q().dims()[0],
            Self::Int4(l) => l.out_features(),
            Self::Nf4(l) => l.out_features(),
        }
    }

    /// Device holding the base layer weights.
    #[inline]
    pub fn device(&self) -> Device {
        match self {
            Self::Fp(l) => l.weight().device(),
            Self::Int8(l) => l.weight_q().device(),
            Self::Int4(l) => l.weight_packed().device(),
            Self::Nf4(l) => l.weight_packed().device(),
        }
    }

    /// Floating-point compute dtype associated with the base layer (`F32` for quantized bases
    /// without a non-F32 bias).
    #[inline]
    pub fn dtype(&self) -> DType {
        match self {
            Self::Fp(l) => l.weight().dtype(),
            Self::Int8(l) => l.scales().dtype(),
            Self::Int4(l) => l.bias().map_or(DType::F32, Tensor::dtype),
            Self::Nf4(l) => l.bias().map_or(DType::F32, Tensor::dtype),
        }
    }

    /// Runs the frozen base projection on `x [..., in_features]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        match self {
            Self::Fp(l) => l.forward(x),
            Self::Int8(l) => l.forward(x),
            Self::Int4(l) => l.forward(x),
            Self::Nf4(l) => l.forward(x),
        }
    }

    /// Moves the base layer onto `dev`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        match self {
            Self::Fp(l) => Ok(Self::Fp(freeze_linear(l.to_device(dev)?)?)),
            Self::Int8(l) => Ok(Self::Int8(l.to_device(dev)?)),
            Self::Int4(l) => Ok(Self::Int4(l.to_device(dev)?)),
            Self::Nf4(l) => Ok(Self::Nf4(l.to_device(dev)?)),
        }
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        match self {
            Self::Fp(l) => {
                l.to_device_dtype(device, dtype)?;
                *l = freeze_linear(l.clone())?;
                Ok(())
            }
            Self::Int8(l) => l.to_device_dtype(device, dtype),
            Self::Int4(l) => l.to_device_dtype(device, dtype),
            Self::Nf4(l) => l.to_device_dtype(device, dtype),
        }
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        match self {
            Self::Fp(l) => {
                out.push(("base.weight".to_string(), l.weight().clone()));
                if let Some(b) = l.bias() {
                    out.push(("base.bias".to_string(), b.clone()));
                }
            }
            Self::Int8(l) => {
                out.push(("base.w_q".to_string(), l.weight_q().clone()));
                out.push(("base.scales".to_string(), l.scales().clone()));
                if let Some(b) = l.bias() {
                    out.push(("base.bias".to_string(), b.clone()));
                }
            }
            Self::Int4(l) => {
                for (name, t) in l.named_buffers() {
                    out.push((format!("base.{name}"), t));
                }
                if let Some(b) = l.bias() {
                    out.push(("base.bias".to_string(), b.clone()));
                }
            }
            Self::Nf4(l) => {
                for (name, t) in l.named_buffers() {
                    out.push((format!("base.{name}"), t));
                }
                if let Some(b) = l.bias() {
                    out.push(("base.bias".to_string(), b.clone()));
                }
            }
        }
        out
    }
}

/// Low-Rank Adaptation (`LoRA` / `QLoRA`) linear layer wrapping a frozen [`LoRABase`]:
///
/// `y = base(x) + ((dropout(x) @ lora_a^T) @ lora_b^T) * (alpha / rank)`.
///
/// Supports full-precision (`Fp`) weight merging/unmerging and frozen low-bit (`Int8`, `Int4`,
/// `Nf4`) bases. Only `lora_a` and `lora_b` are exposed as trainable module parameters.
#[derive(Debug, Clone)]
pub struct LoRALinear {
    base: LoRABase,
    lora_a: Tensor,
    lora_b: Tensor,
    rank: usize,
    alpha: f32,
    dropout: f32,
    dropout_layer: Dropout,
    merged: bool,
}

impl LoRALinear {
    /// Creates a new `LoRALinear` adapter over frozen `base` with Kaiming-uniform `lora_a`
    /// (`[rank, in_features]`) and zero-initialized `lora_b` (`[out_features, rank]`) so the
    /// initial adapter delta is identically zero.
    pub fn new(
        base: LoRABase,
        rank: usize,
        alpha: f32,
        dropout: f32,
        rng: &mut Generator,
    ) -> FireResult<Self> {
        if rank == 0 {
            return Err(FireError::InvalidArgument(
                "LoRALinear rank must be > 0".into(),
            ));
        }
        if !alpha.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "LoRALinear alpha must be finite, got {alpha}"
            )));
        }
        if !dropout.is_finite() || !(0.0..=1.0).contains(&dropout) {
            return Err(FireError::InvalidArgument(format!(
                "LoRALinear dropout must be in [0.0, 1.0], got {dropout}"
            )));
        }

        let base = freeze_base(base)?;
        let in_f = base.in_features();
        let out_f = base.out_features();
        let device = base.device();
        let dtype = base.dtype();

        let lora_a = init_lora_a(rank, in_f, dtype, device, rng)?;
        let lora_b = Tensor::zeros(&[out_f, rank], dtype, device)?.with_requires_grad(true);
        let dropout_layer = Dropout::new(dropout, rng.next_u64())?;

        Ok(Self {
            base,
            lora_a,
            lora_b,
            rank,
            alpha,
            dropout,
            dropout_layer,
            merged: false,
        })
    }

    /// Constructs a `LoRALinear` layer from explicit adapter tensors `lora_a [rank, in_features]`
    /// and `lora_b [out_features, rank]` over frozen `base`.
    pub fn from_tensors(
        base: LoRABase,
        lora_a: Tensor,
        lora_b: Tensor,
        alpha: f32,
        dropout: f32,
    ) -> FireResult<Self> {
        if !alpha.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "LoRALinear alpha must be finite, got {alpha}"
            )));
        }
        if !dropout.is_finite() || !(0.0..=1.0).contains(&dropout) {
            return Err(FireError::InvalidArgument(format!(
                "LoRALinear dropout must be in [0.0, 1.0], got {dropout}"
            )));
        }
        if lora_a.rank() != 2 || lora_b.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "LoRALinear expects 2D lora_a [r, in_f] and lora_b [out_f, r], got {} and {}",
                lora_a.shape(),
                lora_b.shape()
            )));
        }
        if !lora_a.dtype().is_floating_point() || !lora_b.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "LoRALinear adapter tensors must be floating-point, got {} and {}",
                lora_a.dtype(),
                lora_b.dtype()
            )));
        }
        if lora_a.dtype() != lora_b.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "LoRALinear lora_a dtype {} differs from lora_b dtype {}",
                lora_a.dtype(),
                lora_b.dtype()
            )));
        }

        let rank = lora_a.dims()[0];
        if rank == 0 {
            return Err(FireError::InvalidArgument("LoRA rank must be > 0".into()));
        }
        let in_f = base.in_features();
        let out_f = base.out_features();
        if lora_a.dims()[1] != in_f {
            return Err(FireError::ShapeMismatch(format!(
                "LoRALinear lora_a expected shape [{rank}, {in_f}], got {}",
                lora_a.shape()
            )));
        }
        if lora_b.dims()[0] != out_f || lora_b.dims()[1] != rank {
            return Err(FireError::ShapeMismatch(format!(
                "LoRALinear lora_b expected shape [{out_f}, {rank}], got {}",
                lora_b.shape()
            )));
        }
        let dev = base.device();
        if lora_a.device() != dev || lora_b.device() != dev {
            return Err(FireError::DeviceMismatch(format!(
                "LoRALinear adapters on ({}, {}) do not match base device {dev}",
                lora_a.device(),
                lora_b.device()
            )));
        }

        let base = freeze_base(base)?;
        let dropout_layer = Dropout::new(dropout, 0)?;

        Ok(Self {
            base,
            lora_a,
            lora_b,
            rank,
            alpha,
            dropout,
            dropout_layer,
            merged: false,
        })
    }

    /// Adapter scaling factor `alpha / rank`.
    #[inline]
    pub fn scaling(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    #[inline]
    pub fn alpha(&self) -> f32 {
        self.alpha
    }

    #[inline]
    pub fn dropout(&self) -> f32 {
        self.dropout
    }

    #[inline]
    pub fn is_merged(&self) -> bool {
        self.merged
    }

    #[inline]
    pub fn base(&self) -> &LoRABase {
        &self.base
    }

    #[inline]
    pub fn lora_a(&self) -> &Tensor {
        &self.lora_a
    }

    #[inline]
    pub fn lora_b(&self) -> &Tensor {
        &self.lora_b
    }

    #[inline]
    pub fn in_features(&self) -> usize {
        self.base.in_features()
    }

    #[inline]
    pub fn out_features(&self) -> usize {
        self.base.out_features()
    }

    pub fn train(&mut self, mode: bool) {
        self.dropout_layer.train(mode);
    }

    pub fn eval(&mut self) {
        self.dropout_layer.eval();
    }

    #[inline]
    pub fn is_training(&self) -> bool {
        self.dropout_layer.is_training()
    }

    /// Executes LoRA forward pass: `base(x)` when merged, otherwise
    /// `base(x) + ((dropout(x) @ lora_a^T) @ lora_b^T) * scaling`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if self.merged {
            return self.base.forward(x);
        }

        let base_out = self.base.forward(x)?;
        let x_drop = if self.dropout > 0.0 && self.dropout_layer.is_training() {
            self.dropout_layer.forward(x)?
        } else {
            x.clone()
        };
        let x_adapter = if x_drop.dtype() == self.lora_a.dtype() {
            x_drop
        } else {
            x_drop.to_dtype(self.lora_a.dtype())?
        };

        let a_t = self.lora_a.t()?;
        let b_t = self.lora_b.t()?;
        let scale_t = Tensor::full_with_dtype(
            &[1],
            f64::from(self.scaling()),
            x_adapter.dtype(),
            x_adapter.device(),
        )?;

        let lora_out = if x_adapter.rank() == 2 {
            x_adapter.matmul(&a_t)?.matmul(&b_t)?.mul(&scale_t)?
        } else {
            let leading = &x_adapter.dims()[..x_adapter.rank() - 1];
            let rows: usize = leading.iter().copied().product();
            let x2d = x_adapter.reshape(&[rows, self.in_features()])?;
            let y2d = x2d.matmul(&a_t)?.matmul(&b_t)?.mul(&scale_t)?;
            let mut out_dims = Vec::with_capacity(x_adapter.rank());
            out_dims.extend_from_slice(leading);
            out_dims.push(self.out_features());
            y2d.reshape(&out_dims)?
        };

        let lora_out = if lora_out.dtype() == base_out.dtype() {
            lora_out
        } else {
            lora_out.to_dtype(base_out.dtype())?
        };
        base_out.add(&lora_out)
    }

    /// Fuses `(alpha / rank) * (lora_b @ lora_a)` into an FP base weight in place under `no_grad`.
    ///
    /// Idempotent when already merged. Returns `FireError::InvalidArgument` for quantized bases.
    pub fn merge(&mut self) -> FireResult<()> {
        let lin = match &self.base {
            LoRABase::Fp(lin) => lin,
            LoRABase::Int8(_) | LoRABase::Int4(_) | LoRABase::Nf4(_) => {
                return Err(FireError::InvalidArgument(
                    "LoRALinear::merge is only supported for floating-point (LoRABase::Fp) layers"
                        .into(),
                ));
            }
        };
        if self.merged {
            return Ok(());
        }
        let scale = self.scaling();
        no_grad(|| -> FireResult<()> {
            let delta = self.lora_b.detach().matmul(&self.lora_a.detach())?;
            let delta = if delta.dtype() == lin.weight().dtype() {
                delta
            } else {
                delta.to_dtype(lin.weight().dtype())?
            };
            lin.weight().add_scaled_(&delta, scale)
        })?;
        self.merged = true;
        Ok(())
    }

    /// Subtracts previously merged `(alpha / rank) * (lora_b @ lora_a)` from an FP base weight
    /// in place under `no_grad`.
    ///
    /// Idempotent when already unmerged. Returns `FireError::InvalidArgument` for quantized bases.
    pub fn unmerge(&mut self) -> FireResult<()> {
        let lin = match &self.base {
            LoRABase::Fp(lin) => lin,
            LoRABase::Int8(_) | LoRABase::Int4(_) | LoRABase::Nf4(_) => {
                return Err(FireError::InvalidArgument(
                    "LoRALinear::unmerge is only supported for floating-point (LoRABase::Fp) layers"
                        .into(),
                ));
            }
        };
        if !self.merged {
            return Ok(());
        }
        let scale = -self.scaling();
        no_grad(|| -> FireResult<()> {
            let delta = self.lora_b.detach().matmul(&self.lora_a.detach())?;
            let delta = if delta.dtype() == lin.weight().dtype() {
                delta
            } else {
                delta.to_dtype(lin.weight().dtype())?
            };
            lin.weight().add_scaled_(&delta, scale)
        })?;
        self.merged = false;
        Ok(())
    }

    /// Moves base weights and trainable adapter parameters to `dev`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        let base = self.base.to_device(dev)?;
        let lora_a = convert_tensor(&self.lora_a, Some(dev), None, true)?;
        let lora_b = convert_tensor(&self.lora_b, Some(dev), None, true)?;
        Ok(Self {
            base,
            lora_a,
            lora_b,
            rank: self.rank,
            alpha: self.alpha,
            dropout: self.dropout,
            dropout_layer: self.dropout_layer.clone(),
            merged: self.merged,
        })
    }

    /// Returns only the trainable adapter parameters (`[lora_a, lora_b]`).
    pub fn parameters(&self) -> Vec<Tensor> {
        vec![self.lora_a.clone(), self.lora_b.clone()]
    }

    /// Returns only the named trainable adapter parameters (`"lora_a"`, `"lora_b"`).
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![
            ("lora_a".to_string(), self.lora_a.clone()),
            ("lora_b".to_string(), self.lora_b.clone()),
        ]
    }
}

impl Module for LoRALinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LoRALinear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LoRALinear::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LoRALinear::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.base.named_buffers()
    }

    fn train(&mut self, mode: bool) {
        self.dropout_layer.train(mode);
    }

    fn is_training(&self) -> bool {
        self.dropout_layer.is_training()
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.base.to_device_dtype(device, dtype)?;
        self.lora_a = convert_tensor(&self.lora_a, device, dtype, true)?;
        self.lora_b = convert_tensor(&self.lora_b, device, dtype, true)?;
        Ok(())
    }
}

// ============================================================================
// 2. DoRALinear (Weight-Decomposed Low-Rank Adaptation, Liu et al. 2024)
// ============================================================================

/// Weight-Decomposed Low-Rank Adaptation (`DoRA`, Liu et al. 2024):
///
/// - `W_dir = weight + (alpha / rank) * (lora_b @ lora_a)`
/// - `row_norm = ||W_dir||_{row, 2}.clamp(min = 1e-12)`
/// - `W_eff = (magnitude[:, None] / row_norm) * W_dir`
/// - `out = x @ W_eff^T + bias`
///
/// Base `weight` and `bias` stay frozen while `lora_a`, `lora_b`, and `magnitude` receive exact
/// end-to-end gradients (including differentiation through `row_norm`).
#[derive(Debug, Clone)]
pub struct DoRALinear {
    weight: Tensor,
    bias: Option<Tensor>,
    lora_a: Tensor,
    lora_b: Tensor,
    magnitude: Tensor,
    in_features: usize,
    out_features: usize,
    rank: usize,
    alpha: f32,
}

impl DoRALinear {
    /// Creates a `DoRALinear` layer wrapping a frozen [`Linear`] base with Kaiming-uniform
    /// `lora_a`, zero-initialized `lora_b`, and trainable `magnitude [out_features]` initialized
    /// to row-wise L2 norms `||weight||_{row, 2}`.
    pub fn new(base: Linear, rank: usize, alpha: f32, rng: &mut Generator) -> FireResult<Self> {
        if rank == 0 {
            return Err(FireError::InvalidArgument(
                "DoRALinear rank must be > 0".into(),
            ));
        }
        if !alpha.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "DoRALinear alpha must be finite, got {alpha}"
            )));
        }

        let weight = base.weight().detach();
        let bias = base.bias().map(Tensor::detach);
        let out_features = base.out_features();
        let in_features = base.in_features();
        let device = weight.device();
        let dtype = weight.dtype();

        let lora_a = init_lora_a(rank, in_features, dtype, device, rng)?;
        let lora_b = Tensor::zeros(&[out_features, rank], dtype, device)?.with_requires_grad(true);
        let magnitude = no_grad(|| -> FireResult<Tensor> {
            if matches!(dtype, DType::F16 | DType::BF16) {
                let min_sq = if dtype == DType::F16 { 1e-8 } else { 1e-24 };
                let w_f32 = weight.to_dtype(DType::F32)?;
                w_f32
                    .square()?
                    .sum_dim(1, false)?
                    .clamp(Some(min_sq), None)?
                    .sqrt()?
                    .to_dtype(dtype)
            } else {
                weight
                    .mul(&weight)?
                    .sum_dim(1, false)?
                    .clamp(Some(1e-24), None)?
                    .sqrt()
            }
        })?
        .with_requires_grad(true);

        Ok(Self {
            weight,
            bias,
            lora_a,
            lora_b,
            magnitude,
            in_features,
            out_features,
            rank,
            alpha,
        })
    }

    /// Constructs a `DoRALinear` layer from explicit frozen base tensors (`weight`, optional
    /// `bias`) and trainable adapter tensors (`lora_a`, `lora_b`, `magnitude`).
    pub fn from_tensors(
        weight: Tensor,
        bias: Option<Tensor>,
        lora_a: Tensor,
        lora_b: Tensor,
        magnitude: Tensor,
        alpha: f32,
    ) -> FireResult<Self> {
        if !alpha.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "DoRALinear alpha must be finite, got {alpha}"
            )));
        }
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "DoRALinear weight must be 2D [out_features, in_features], got {}",
                weight.shape()
            )));
        }
        if !weight.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "DoRALinear weight must be floating-point, got {}",
                weight.dtype()
            )));
        }
        let out_features = weight.dims()[0];
        let in_features = weight.dims()[1];
        if out_features == 0 || in_features == 0 {
            return Err(FireError::InvalidArgument(format!(
                "DoRALinear weight dimensions must be > 0, got {}",
                weight.shape()
            )));
        }
        let device = weight.device();
        let dtype = weight.dtype();

        if let Some(ref b) = bias {
            if b.rank() != 1 || b.dims()[0] != out_features {
                return Err(FireError::ShapeMismatch(format!(
                    "DoRALinear bias expected shape [{out_features}], got {}",
                    b.shape()
                )));
            }
            if b.device() != device {
                return Err(FireError::DeviceMismatch(format!(
                    "DoRALinear bias device {} differs from weight device {device}",
                    b.device()
                )));
            }
            if !b.dtype().is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "DoRALinear bias must be floating-point, got {}",
                    b.dtype()
                )));
            }
        }

        if lora_a.rank() != 2 || lora_b.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "DoRALinear expects 2D lora_a [r, in_f] and lora_b [out_f, r], got {} and {}",
                lora_a.shape(),
                lora_b.shape()
            )));
        }
        let rank = lora_a.dims()[0];
        if rank == 0 {
            return Err(FireError::InvalidArgument("DoRA rank must be > 0".into()));
        }
        if lora_a.dims()[1] != in_features {
            return Err(FireError::ShapeMismatch(format!(
                "DoRALinear lora_a expected shape [{rank}, {in_features}], got {}",
                lora_a.shape()
            )));
        }
        if lora_b.dims()[0] != out_features || lora_b.dims()[1] != rank {
            return Err(FireError::ShapeMismatch(format!(
                "DoRALinear lora_b expected shape [{out_features}, {rank}], got {}",
                lora_b.shape()
            )));
        }
        if magnitude.rank() != 1 || magnitude.dims()[0] != out_features {
            return Err(FireError::ShapeMismatch(format!(
                "DoRALinear magnitude expected shape [{out_features}], got {}",
                magnitude.shape()
            )));
        }
        if lora_a.device() != device || lora_b.device() != device || magnitude.device() != device {
            return Err(FireError::DeviceMismatch(format!(
                "DoRALinear tensors must all reside on {device}"
            )));
        }
        if lora_a.dtype() != dtype || lora_b.dtype() != dtype || magnitude.dtype() != dtype {
            return Err(FireError::DTypeMismatch(format!(
                "DoRALinear adapter dtypes ({}, {}, {}) must match weight dtype {dtype}",
                lora_a.dtype(),
                lora_b.dtype(),
                magnitude.dtype()
            )));
        }

        Ok(Self {
            weight: weight.detach(),
            bias: bias.map(|b| b.detach()),
            lora_a,
            lora_b,
            magnitude,
            in_features,
            out_features,
            rank,
            alpha,
        })
    }

    /// Adapter scaling factor `alpha / rank`.
    #[inline]
    pub fn scaling(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }

    #[inline]
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    #[inline]
    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    #[inline]
    pub fn lora_a(&self) -> &Tensor {
        &self.lora_a
    }

    #[inline]
    pub fn lora_b(&self) -> &Tensor {
        &self.lora_b
    }

    #[inline]
    pub fn magnitude(&self) -> &Tensor {
        &self.magnitude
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
    pub fn rank(&self) -> usize {
        self.rank
    }

    #[inline]
    pub fn alpha(&self) -> f32 {
        self.alpha
    }

    /// Computes the differentiable effective weight matrix
    /// `W_eff = (magnitude[:, None] / ||W + (alpha/r) * B @ A||_{row, 2}.clamp(min=1e-12)) * W_dir`.
    pub fn effective_weight(&self) -> FireResult<Tensor> {
        let scale_t = Tensor::full_with_dtype(
            &[1],
            f64::from(self.scaling()),
            self.weight.dtype(),
            self.weight.device(),
        )?;
        let delta = self.lora_b.matmul(&self.lora_a)?.mul(&scale_t)?;
        let w_dir = self.weight.add(&delta)?;
        // `clamp(sum(w^2), min=...).sqrt()` keeps `SqrtBackward` finite (zero gradient, no NaN)
        // even on all-zero rows and stays 100% native on iGPU with zero CPU fallback.
        // For F16/BF16, compute row-norm and normalization in F32 (with an F16-representable floor
        // of `1e-8` => `row_norm >= 1e-4` so neither `row_norm` underflows to 0 nor `1/row_norm`
        // overflows F16 during backward).
        let dtype = w_dir.dtype();
        let mag_col = self.magnitude.unsqueeze(1)?;
        if matches!(dtype, DType::F16 | DType::BF16) {
            let min_sq = if dtype == DType::F16 { 1e-8 } else { 1e-24 };
            let w_dir_f32 = w_dir.to_dtype(DType::F32)?;
            let sq_sum = w_dir_f32
                .square()?
                .sum_dim(1, true)?
                .clamp(Some(min_sq), None)?;
            let row_norm = sq_sum.sqrt()?;
            let mag_col_f32 = mag_col.to_dtype(DType::F32)?;
            mag_col_f32.div(&row_norm)?.mul(&w_dir_f32)?.to_dtype(dtype)
        } else {
            let row_norm = w_dir
                .mul(&w_dir)?
                .sum_dim(1, true)?
                .clamp(Some(1e-24), None)?
                .sqrt()?;
            mag_col.div(&row_norm)?.mul(&w_dir)
        }
    }

    /// Projects `x [..., in_features]` to `[..., out_features]` using the DoRA effective weight.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "DoRALinear expects rank >= 2 input [..., {}], got {}",
                self.in_features,
                x.shape()
            )));
        }
        let last_dim = x.dims()[x.rank() - 1];
        if last_dim != self.in_features {
            return Err(FireError::ShapeMismatch(format!(
                "DoRALinear input trailing dim {last_dim} does not match in_features {}",
                self.in_features
            )));
        }
        if x.device() != self.weight.device() {
            return Err(FireError::DeviceMismatch(format!(
                "DoRALinear input on {} does not match weight on {}",
                x.device(),
                self.weight.device()
            )));
        }
        if !x.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "DoRALinear requires floating-point input, got {}",
                x.dtype()
            )));
        }

        let w_eff = self.effective_weight()?;
        let wt = w_eff.t()?;
        if x.rank() == 2 {
            let y = x.matmul(&wt)?;
            return add_optional_bias(y, self.bias.as_ref());
        }

        let leading = &x.dims()[..x.rank() - 1];
        let rows: usize = leading.iter().copied().product();
        let x2d = x.reshape(&[rows, self.in_features])?;
        let y2d = add_optional_bias(x2d.matmul(&wt)?, self.bias.as_ref())?;
        let mut out_dims = Vec::with_capacity(x.rank());
        out_dims.extend_from_slice(leading);
        out_dims.push(self.out_features);
        y2d.reshape(&out_dims)
    }

    /// Moves frozen base tensors and trainable DoRA parameters to `dev`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        let weight = convert_tensor(&self.weight, Some(dev), None, false)?;
        let bias = match &self.bias {
            Some(b) => Some(convert_tensor(b, Some(dev), None, false)?),
            None => None,
        };
        let lora_a = convert_tensor(&self.lora_a, Some(dev), None, true)?;
        let lora_b = convert_tensor(&self.lora_b, Some(dev), None, true)?;
        let magnitude = convert_tensor(&self.magnitude, Some(dev), None, true)?;
        Ok(Self {
            weight,
            bias,
            lora_a,
            lora_b,
            magnitude,
            in_features: self.in_features,
            out_features: self.out_features,
            rank: self.rank,
            alpha: self.alpha,
        })
    }

    /// Returns only the trainable DoRA parameters (`[lora_a, lora_b, magnitude]`).
    pub fn parameters(&self) -> Vec<Tensor> {
        vec![
            self.lora_a.clone(),
            self.lora_b.clone(),
            self.magnitude.clone(),
        ]
    }

    /// Returns only the named trainable DoRA parameters (`"lora_a"`, `"lora_b"`, `"magnitude"`).
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![
            ("lora_a".to_string(), self.lora_a.clone()),
            ("lora_b".to_string(), self.lora_b.clone()),
            ("magnitude".to_string(), self.magnitude.clone()),
        ]
    }
}

impl Module for DoRALinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        DoRALinear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        DoRALinear::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        DoRALinear::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::with_capacity(2);
        out.push(("weight".to_string(), self.weight.clone()));
        if let Some(ref b) = self.bias {
            out.push(("bias".to_string(), b.clone()));
        }
        out
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight = convert_tensor(&self.weight, device, dtype, false)?;
        if let Some(ref b) = self.bias {
            self.bias = Some(convert_tensor(b, device, dtype, false)?);
        }
        self.lora_a = convert_tensor(&self.lora_a, device, dtype, true)?;
        self.lora_b = convert_tensor(&self.lora_b, device, dtype, true)?;
        self.magnitude = convert_tensor(&self.magnitude, device, dtype, true)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use fire_tensor::Tensor;
    use fire_types::{DType, Device, FireError, FireResult, Generator};

    use super::*;
    use crate::linear::Linear;
    use crate::quant::Int8Linear;
    use crate::quant_adv::{Int4Linear, Nf4Linear};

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
    fn lora_fp32_matches_pytorch_baseline_and_merge_unmerge() -> FireResult<()> {
        // Case `adv_lora_fp32_merge` from `.migration/advanced_research/baseline.jsonl`
        let x =
            Tensor::deterministic_sin(&[2, 8], 45.0, 0.7, Device::Cpu)?.with_requires_grad(true);
        let w =
            Tensor::deterministic_sin(&[6, 8], 46.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let b = Tensor::deterministic_sin(&[6], 47.0, 0.1, Device::Cpu)?.with_requires_grad(true);
        let lora_a =
            Tensor::deterministic_sin(&[2, 8], 48.0, 0.4, Device::Cpu)?.with_requires_grad(true);
        let lora_b =
            Tensor::deterministic_sin(&[6, 2], 49.0, 0.4, Device::Cpu)?.with_requires_grad(true);

        let base = Linear::from_tensors(w.clone(), Some(b.clone()))?;
        let mut lora =
            LoRALinear::from_tensors(LoRABase::Fp(base), lora_a.clone(), lora_b.clone(), 4.0, 0.0)?;
        assert_eq!(lora.scaling(), 2.0);
        assert_eq!(lora.parameters().len(), 2);
        assert_eq!(
            lora.named_parameters()
                .into_iter()
                .map(|(n, _)| n)
                .collect::<Vec<_>>(),
            vec!["lora_a", "lora_b"]
        );

        let out = lora.forward(&x)?;
        let lw = deterministic_weight(out.dims(), Device::Cpu)?;
        out.mul(&lw)?.sum_dims(&[], false)?.backward()?;

        // Frozen base weight & bias must NOT receive gradients.
        assert!(w.grad().is_none(), "frozen base weight must not get grad");
        assert!(b.grad().is_none(), "frozen base bias must not get grad");

        assert_close(
            "lora_fp32.out",
            &out.to_f32_vec()?,
            &[
                0.764, -0.473, 1.129, -1.201, 0.971, -1.781, -0.526, 0.189, -1.11, 0.844, -1.094,
                1.518,
            ],
            2e-3,
        );
        assert_close(
            "lora_fp32.grad_x",
            &x.grad().expect("grad_x").to_f32_vec()?,
            &[
                -0.628, -0.603, -0.496, -0.322, -0.104, 0.127, 0.342, 0.51, 0.573, 0.557, 0.466,
                0.311, 0.114, -0.098, -0.297, -0.456,
            ],
            2e-3,
        );
        assert_close(
            "lora_fp32.grad_a",
            &lora_a.grad().expect("grad_a").to_f32_vec()?,
            &[
                0.879, 1.046, 1.071, 0.952, 0.704, 0.36, -0.032, -0.42, 0.176, 0.17, 0.141, 0.092,
                0.032, -0.033, -0.094, -0.141,
            ],
            2e-3,
        );
        assert_close(
            "lora_fp32.grad_b",
            &lora_b.grad().expect("grad_b").to_f32_vec()?,
            &[
                3.248, -3.456, 2.327, -2.491, 1.091, -1.188, -0.293, 0.276, -1.637, 1.702, -2.759,
                2.898,
            ],
            2e-3,
        );

        // Merge & unmerge idempotency and forward equivalence.
        let unmerged_vals = out.to_f32_vec()?;
        lora.merge()?;
        lora.merge()?; // idempotent
        assert!(lora.is_merged());
        let merged_out = lora.forward(&x.detach())?;
        assert_close(
            "lora_fp32.merged",
            &merged_out.to_f32_vec()?,
            &unmerged_vals,
            1e-5,
        );

        lora.unmerge()?;
        lora.unmerge()?; // idempotent
        assert!(!lora.is_merged());
        let restored_out = lora.forward(&x.detach())?;
        assert_close(
            "lora_fp32.unmerged",
            &restored_out.to_f32_vec()?,
            &unmerged_vals,
            1e-5,
        );
        Ok(())
    }

    #[test]
    fn lora_new_zero_init_dropout_and_quantized_bases() -> FireResult<()> {
        let mut rng = Generator::new(7);
        let lin = Linear::new(8, 6, true, 12, Device::Cpu)?;
        let x3d = Tensor::deterministic_sin(&[2, 3, 8], 21.0, 0.6, Device::Cpu)?;
        let base_out = lin.forward(&x3d)?;

        let mut lora_zero = LoRALinear::new(LoRABase::Fp(lin.clone()), 4, 8.0, 0.2, &mut rng)?;
        // With zero-initialized lora_b, initial forward matches base identically even with dropout.
        assert_close(
            "lora_zero_init",
            &lora_zero.forward(&x3d)?.to_f32_vec()?,
            &base_out.to_f32_vec()?,
            1e-6,
        );
        lora_zero.eval();
        assert!(!lora_zero.is_training());

        // Case `adv_qlora_nf4`: QLoRA over NF4 double-quantized base
        let x =
            Tensor::deterministic_sin(&[2, 8], 50.0, 0.7, Device::Cpu)?.with_requires_grad(true);
        let w = Tensor::deterministic_sin(&[6, 8], 51.0, 0.8, Device::Cpu)?;
        let la =
            Tensor::deterministic_sin(&[2, 8], 52.0, 0.4, Device::Cpu)?.with_requires_grad(true);
        let lb =
            Tensor::deterministic_sin(&[6, 2], 53.0, 0.4, Device::Cpu)?.with_requires_grad(true);
        let nf4 = Nf4Linear::quantize_from_tensors(&w, None, 4, true, 4)?;
        let mut qlora =
            LoRALinear::from_tensors(LoRABase::Nf4(nf4), la.clone(), lb.clone(), 3.0, 0.0)?;

        let out = qlora.forward(&x)?;
        let lw = deterministic_weight(out.dims(), Device::Cpu)?;
        out.mul(&lw)?.sum_dims(&[], false)?.backward()?;
        assert_close(
            "qlora_nf4.out",
            &out.to_f32_vec()?,
            &[
                0.921, -1.3, 1.851, -1.845, 2.337, -2.335, -0.531, 0.972, -1.558, 1.574, -2.178,
                2.196,
            ],
            2e-3,
        );
        assert_close(
            "qlora_nf4.grad_x",
            &x.grad().expect("grad_x").to_f32_vec()?,
            &[
                -0.536, -0.573, -0.624, -0.572, -0.343, -0.042, 0.179, 0.411, 0.65, 0.625, 0.489,
                0.417, 0.322, 0.091, -0.157, -0.376,
            ],
            2e-3,
        );
        assert_close(
            "qlora_nf4.grad_a",
            &la.grad().expect("grad_a").to_f32_vec()?,
            &[
                0.323, 0.865, 1.291, 1.541, 1.583, 1.411, 1.048, 0.543, 0.417, 1.057, 1.554, 1.841,
                1.878, 1.661, 1.22, 0.613,
            ],
            2e-3,
        );
        assert_close(
            "qlora_nf4.grad_b",
            &lb.grad().expect("grad_b").to_f32_vec()?,
            &[
                1.972, -1.592, 1.462, -1.194, 0.755, -0.635, -0.054, 0.011, -0.856, 0.654, -1.542,
                1.21,
            ],
            2e-3,
        );
        assert!(matches!(qlora.merge(), Err(FireError::InvalidArgument(_))));
        assert!(matches!(
            qlora.unmerge(),
            Err(FireError::InvalidArgument(_))
        ));

        // Int4 and Int8 bases
        let q4 = Int4Linear::quantize_from_tensors(&w, None, 4, true)?;
        let lora_i4 = LoRALinear::new(LoRABase::Int4(q4), 2, 2.0, 0.0, &mut rng)?;
        assert_eq!(lora_i4.forward(&x.detach())?.dims(), &[2, 6]);

        let q8 = Int8Linear::quantize_from_linear(&lin)?;
        let lora_i8 = LoRALinear::new(LoRABase::Int8(q8), 2, 2.0, 0.0, &mut rng)?;
        assert_eq!(lora_i8.forward(&x.detach())?.dims(), &[2, 6]);

        // Meta dry-run
        let meta_lin = Linear::new(8, 6, false, 1, Device::Meta)?;
        let meta_lora = LoRALinear::new(LoRABase::Fp(meta_lin), 2, 4.0, 0.0, &mut rng)?;
        let meta_x = Tensor::zeros(&[2, 8], DType::F32, Device::Meta)?;
        assert_eq!(meta_lora.forward(&meta_x)?.dims(), &[2, 6]);
        Ok(())
    }

    #[test]
    fn dora_linear_matches_pytorch_baseline_and_init() -> FireResult<()> {
        // Case `adv_dora_fp32` from `.migration/advanced_research/baseline.jsonl`
        let x =
            Tensor::deterministic_sin(&[2, 6], 54.0, 0.7, Device::Cpu)?.with_requires_grad(true);
        let w =
            Tensor::deterministic_sin(&[4, 6], 55.0, 0.8, Device::Cpu)?.with_requires_grad(true);
        let b = Tensor::deterministic_sin(&[4], 56.0, 0.15, Device::Cpu)?.with_requires_grad(true);
        let lora_a =
            Tensor::deterministic_sin(&[2, 6], 57.0, 0.35, Device::Cpu)?.with_requires_grad(true);
        let lora_b =
            Tensor::deterministic_sin(&[4, 2], 58.0, 0.35, Device::Cpu)?.with_requires_grad(true);
        let mag =
            Tensor::from_f32(&[1.1, 0.9, 1.3, 0.8], &[4], Device::Cpu)?.with_requires_grad(true);

        let dora = DoRALinear::from_tensors(
            w.clone(),
            Some(b.clone()),
            lora_a.clone(),
            lora_b.clone(),
            mag.clone(),
            2.0,
        )?;
        assert_eq!(dora.parameters().len(), 3);
        assert_eq!(
            dora.named_parameters()
                .into_iter()
                .map(|(n, _)| n)
                .collect::<Vec<_>>(),
            vec!["lora_a", "lora_b", "magnitude"]
        );

        let out = dora.forward(&x)?;
        let lw = deterministic_weight(out.dims(), Device::Cpu)?;
        out.mul(&lw)?.sum_dims(&[], false)?.backward()?;

        assert!(w.grad().is_none(), "frozen base weight must not get grad");
        assert!(b.grad().is_none(), "frozen base bias must not get grad");

        assert_close(
            "dora.out",
            &out.to_f32_vec()?,
            &[0.132, -0.837, 1.365, -0.066, 1.186, 0.923, -1.632, 1.104],
            2e-3,
        );
        assert_close(
            "dora.grad_x",
            &x.grad().expect("grad_x").to_f32_vec()?,
            &[
                -0.12, -0.167, -0.192, -0.19, -0.163, -0.114, -0.177, 0.004, 0.184, 0.34, 0.449,
                0.498,
            ],
            2e-3,
        );
        assert_close(
            "dora.grad_a",
            &lora_a.grad().expect("grad_a").to_f32_vec()?,
            &[
                0.075, 0.008, -0.06, -0.12, -0.163, -0.184, -0.011, -0.082, -0.143, -0.183, -0.2,
                -0.189,
            ],
            2e-3,
        );
        assert_close(
            "dora.grad_b",
            &lora_b.grad().expect("grad_b").to_f32_vec()?,
            &[0.547, -0.654, -0.078, -0.372, -0.144, -0.017, 0.033, -0.03],
            2e-3,
        );
        assert_close(
            "dora.grad_m",
            &mag.grad().expect("grad_m").to_f32_vec()?,
            &[0.752, 1.062, -1.223, 0.963],
            2e-3,
        );

        // `DoRALinear::new` initializes magnitude to ||W||_{row, 2} and matches base Linear at init.
        let mut rng = Generator::new(99);
        let lin = Linear::new(6, 4, true, 17, Device::Cpu)?;
        let x3d = Tensor::deterministic_sin(&[2, 3, 6], 18.0, 0.5, Device::Cpu)?;
        let base_out = lin.forward(&x3d)?;
        let dora_init = DoRALinear::new(lin, 2, 4.0, &mut rng)?;
        assert_close(
            "dora_init_matches_base",
            &dora_init.forward(&x3d)?.to_f32_vec()?,
            &base_out.to_f32_vec()?,
            1e-5,
        );

        // Zero-row base weight remains NaN-free in backward.
        let z_lin = Linear::from_tensors(Tensor::zeros(&[2, 4], DType::F32, Device::Cpu)?, None)?;
        let dora_z = DoRALinear::new(z_lin, 2, 2.0, &mut rng)?;
        let zx = Tensor::ones(&[1, 4], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let zy = dora_z.forward(&zx)?;
        zy.sum_dims(&[], false)?.backward()?;
        assert!(dora_z
            .lora_a()
            .grad()
            .expect("grad_a")
            .to_f32_vec()?
            .iter()
            .all(|v| v.is_finite()));

        // Meta dry-run
        let meta_lin = Linear::new(6, 4, true, 1, Device::Meta)?;
        let meta_dora = DoRALinear::new(meta_lin, 2, 4.0, &mut rng)?;
        let meta_x = Tensor::zeros(&[2, 6], DType::F32, Device::Meta)?;
        assert_eq!(meta_dora.forward(&meta_x)?.dims(), &[2, 4]);
        Ok(())
    }

    #[test]
    fn dora_linear_f16_zero_row_produces_finite_forward_and_gradients() -> FireResult<()> {
        let mut rng = Generator::new(123);
        // Row 0 is all zeros; row 1 is normal finite F16 weights.
        let w_f16 = Tensor::from_f32(
            &[0.0, 0.0, 0.0, 0.0, 0.5, -0.5, 0.25, 0.75],
            &[2, 4],
            Device::Cpu,
        )?
        .to_dtype(DType::F16)?;
        let lin_f16 = Linear::from_tensors(w_f16.clone(), None)?;
        let dora_f16 = DoRALinear::new(lin_f16, 2, 2.0, &mut rng)?;
        assert_eq!(dora_f16.magnitude().dtype(), DType::F16);
        assert!(dora_f16
            .magnitude()
            .to_f32_vec()?
            .iter()
            .all(|v| v.is_finite() && *v > 0.0));

        let x_f16 = Tensor::from_f32(&[1.0, -0.5, 0.25, 0.75], &[1, 4], Device::Cpu)?
            .to_dtype(DType::F16)?
            .with_requires_grad(true);
        let y_f16 = dora_f16.forward(&x_f16)?;
        assert_eq!(y_f16.dtype(), DType::F16);
        let y_vals = y_f16.to_f32_vec()?;
        assert!(
            y_vals.iter().all(|v| v.is_finite()),
            "F16 DoRA forward output must be finite, got {y_vals:?}"
        );

        y_f16.sum_dims(&[], false)?.backward()?;
        for (name, grad) in [
            ("grad_x", x_f16.grad().expect("grad_x")),
            ("grad_a", dora_f16.lora_a().grad().expect("grad_a")),
            ("grad_b", dora_f16.lora_b().grad().expect("grad_b")),
            ("grad_m", dora_f16.magnitude().grad().expect("grad_m")),
        ] {
            let vals = grad.to_f32_vec()?;
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "F16 DoRA {name} must be finite, got {vals:?}"
            );
        }

        // Also test explicit `from_tensors` with non-zero unit magnitude on an all-zero row in F16.
        let la = Tensor::from_f32(
            &[0.2, -0.1, 0.3, 0.1, -0.2, 0.25, -0.15, 0.05],
            &[2, 4],
            Device::Cpu,
        )?
        .to_dtype(DType::F16)?
        .with_requires_grad(true);
        let lb = Tensor::zeros(&[2, 2], DType::F16, Device::Cpu)?.with_requires_grad(true);
        let mag = Tensor::ones(&[2], DType::F16, Device::Cpu)?.with_requires_grad(true);
        let dora_explicit =
            DoRALinear::from_tensors(w_f16, None, la.clone(), lb.clone(), mag.clone(), 2.0)?;
        let x2 = Tensor::from_f32(&[0.5, 0.25, -0.5, 0.75], &[1, 4], Device::Cpu)?
            .to_dtype(DType::F16)?
            .with_requires_grad(true);
        let y2 = dora_explicit.forward(&x2)?;
        assert!(y2.to_f32_vec()?.iter().all(|v| v.is_finite()));
        y2.sum_dims(&[], false)?.backward()?;
        for (name, grad) in [
            ("explicit grad_x", x2.grad().expect("grad_x")),
            ("explicit grad_a", la.grad().expect("grad_a")),
            ("explicit grad_b", lb.grad().expect("grad_b")),
            ("explicit grad_m", mag.grad().expect("grad_m")),
        ] {
            let vals = grad.to_f32_vec()?;
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "F16 DoRA {name} must be finite, got {vals:?}"
            );
        }
        Ok(())
    }
}
