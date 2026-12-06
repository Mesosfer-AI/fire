//! Differentiable loss and activation `Module` layers matching PyTorch 2.14.1 semantics.
//!
//! Includes [`Reduction`], 10 loss modules (`MSELoss`, `L1Loss`, `SmoothL1Loss`, `HuberLoss`,
//! `BCEWithLogitsLoss`, `BCELoss`, `NLLLoss`, `KLDivLoss`, `CosineEmbeddingLoss`, `CTCLoss`),
//! and 13 activation modules (`LeakyReLU`, `ELU`, `SELU`, `CELU`, `Mish`, `Hardswish`,
//! `Hardsigmoid`, `Hardtanh`, `Softplus`, `Softsign`, `LogSigmoid`, `PReLU`, `GLU`).

use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::{no_grad, CompareOp, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use crate::module::{convert_tensor, Module};

/// Reduction mode shared by all Wave 8 loss modules, matching PyTorch `reduction`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Reduction {
    /// Return unreduced per-element (or per-sample) losses.
    None,
    /// Mean over all elements (or valid weighted elements for `NLLLoss` / length-normalized mean for `CTCLoss`).
    #[default]
    Mean,
    /// Sum over all elements.
    Sum,
    /// Sum over all elements divided by the batch dimension (`dim 0`, or `1` for 0-D scalars).
    BatchMean,
}

/// Creates a 1-element (or 0-D scalar for 0-D `like`) constant tensor matching `like`'s dtype and device.
fn scalar_like(val: f64, like: &Tensor) -> FireResult<Tensor> {
    let shape: &[usize] = if like.rank() == 0 { &[] } else { &[1] };
    Tensor::full_with_dtype(shape, val, like.dtype(), like.device())
}

fn validate_float_pair(op: &str, a: &Tensor, b: &Tensor) -> FireResult<()> {
    if a.device() != b.device() {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: device mismatch ({} vs {})",
            a.device(),
            b.device()
        )));
    }
    if a.dtype() != b.dtype() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: dtype mismatch ({} vs {})",
            a.dtype(),
            b.dtype()
        )));
    }
    if !a.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: expected floating-point dtype, got {}",
            a.dtype()
        )));
    }
    Ok(())
}

fn validate_float_single(op: &str, x: &Tensor) -> FireResult<()> {
    if !x.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: expected floating-point dtype, got {}",
            x.dtype()
        )));
    }
    Ok(())
}

fn apply_reduction(
    elem: &Tensor,
    reduction: Reduction,
    batch_size: Option<usize>,
) -> FireResult<Tensor> {
    match reduction {
        Reduction::None => Ok(elem.clone()),
        Reduction::Sum => elem.sum_dims(&[], false),
        Reduction::Mean => elem.mean_dims(&[], false),
        Reduction::BatchMean => {
            let b = batch_size.unwrap_or_else(|| elem.dims().first().copied().unwrap_or(1));
            let total = elem.sum_dims(&[], false)?;
            let denom = Tensor::full_with_dtype(&[], b as f64, elem.dtype(), elem.device())?;
            total.div(&denom)
        }
    }
}

fn f64_vec_to_tensor(
    vals: &[f64],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let t = Tensor::from_f64(vals, shape, device)?;
    if dtype == DType::F64 {
        Ok(t)
    } else {
        t.to_dtype(dtype)
    }
}

/// Numerically stable softplus `softplus(x, beta, threshold)` with exact derivative `sigmoid(beta * x)`
/// everywhere (including `x == 0`) and overflow protection above `beta * x > threshold`.
fn softplus_fn(x: &Tensor, beta: f32, threshold: f32) -> FireResult<Tensor> {
    let beta_t = scalar_like(f64::from(beta), x)?;
    let bx = x.mul(&beta_t)?;
    let above = bx.gt_scalar(f64::from(threshold))?;
    let bx_safe = bx.clamp(None, Some(f64::from(threshold)))?;
    let sp = bx_safe.exp()?.log1p()?.div(&beta_t)?;
    Tensor::where_cond(&above, x, &sp)
}

// ============================================================================
// Loss Modules
// ============================================================================

/// Mean Squared Error loss matching `torch.nn.MSELoss`.
#[derive(Debug, Clone)]
pub struct MSELoss {
    pub reduction: Reduction,
    training: bool,
}

impl MSELoss {
    /// Creates an `MSELoss` module with the specified `reduction`.
    pub fn new(reduction: Reduction) -> Self {
        Self {
            reduction,
            training: true,
        }
    }

    /// Computes MSE loss between `input` and `target`.
    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        validate_float_pair("MSELoss", input, target)?;
        let diff = input.sub(target)?;
        let sq = diff.mul(&diff)?;
        apply_reduction(&sq, self.reduction, None)
    }
}

impl Default for MSELoss {
    fn default() -> Self {
        Self::new(Reduction::Mean)
    }
}

impl Module for MSELoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "MSELoss requires (input, target); call MSELoss::forward(&input, &target)".into(),
        ))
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

/// Mean Absolute Error loss matching `torch.nn.L1Loss`.
#[derive(Debug, Clone)]
pub struct L1Loss {
    pub reduction: Reduction,
    training: bool,
}

impl L1Loss {
    /// Creates an `L1Loss` module with the specified `reduction`.
    pub fn new(reduction: Reduction) -> Self {
        Self {
            reduction,
            training: true,
        }
    }

    /// Computes L1 loss `|input - target|`.
    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        validate_float_pair("L1Loss", input, target)?;
        let abs_diff = input.sub(target)?.abs()?;
        apply_reduction(&abs_diff, self.reduction, None)
    }
}

impl Default for L1Loss {
    fn default() -> Self {
        Self::new(Reduction::Mean)
    }
}

impl Module for L1Loss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "L1Loss requires (input, target); call L1Loss::forward(&input, &target)".into(),
        ))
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

/// Smooth L1 loss matching `torch.nn.SmoothL1Loss(reduction, beta)`.
#[derive(Debug, Clone)]
pub struct SmoothL1Loss {
    pub beta: f32,
    pub reduction: Reduction,
    training: bool,
}

impl SmoothL1Loss {
    /// Creates a `SmoothL1Loss` module (`beta >= 0.0`).
    pub fn new(beta: f32, reduction: Reduction) -> FireResult<Self> {
        if !beta.is_finite() || beta < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "SmoothL1Loss beta must be finite and >= 0, got {beta}"
            )));
        }
        Ok(Self {
            beta,
            reduction,
            training: true,
        })
    }

    /// Computes Smooth L1 loss: `0.5 * diff^2 / beta` for `|diff| < beta`, else `|diff| - 0.5 * beta`.
    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        validate_float_pair("SmoothL1Loss", input, target)?;
        let diff = input.sub(target)?;
        let abs_diff = diff.abs()?;
        let elem = if self.beta == 0.0 {
            abs_diff
        } else {
            let beta = f64::from(self.beta);
            let half_inv_beta = scalar_like(0.5 / beta, &diff)?;
            let half_beta = scalar_like(0.5 * beta, &diff)?;
            let quad = diff.mul(&diff)?.mul(&half_inv_beta)?;
            let lin = abs_diff.sub(&half_beta)?;
            Tensor::where_cond(&abs_diff.lt_scalar(beta)?, &quad, &lin)?
        };
        apply_reduction(&elem, self.reduction, None)
    }
}

impl Default for SmoothL1Loss {
    fn default() -> Self {
        Self {
            beta: 1.0,
            reduction: Reduction::Mean,
            training: true,
        }
    }
}

impl Module for SmoothL1Loss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "SmoothL1Loss requires (input, target); call SmoothL1Loss::forward(&input, &target)"
                .into(),
        ))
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

/// Huber loss matching `torch.nn.HuberLoss(reduction, delta)`.
#[derive(Debug, Clone)]
pub struct HuberLoss {
    pub delta: f32,
    pub reduction: Reduction,
    training: bool,
}

impl HuberLoss {
    /// Creates a `HuberLoss` module (`delta > 0.0`).
    pub fn new(delta: f32, reduction: Reduction) -> FireResult<Self> {
        if !delta.is_finite() || delta <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "HuberLoss delta must be finite and > 0, got {delta}"
            )));
        }
        Ok(Self {
            delta,
            reduction,
            training: true,
        })
    }

    /// Computes Huber loss: `0.5 * diff^2` for `|diff| < delta`, else `delta * (|diff| - 0.5 * delta)`.
    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        validate_float_pair("HuberLoss", input, target)?;
        let diff = input.sub(target)?;
        let abs_diff = diff.abs()?;
        let delta = f64::from(self.delta);
        let half = scalar_like(0.5, &diff)?;
        let delta_t = scalar_like(delta, &diff)?;
        let half_delta = scalar_like(0.5 * delta, &diff)?;
        let quad = diff.mul(&diff)?.mul(&half)?;
        let lin = delta_t.mul(&abs_diff.sub(&half_delta)?)?;
        let elem = Tensor::where_cond(&abs_diff.lt_scalar(delta)?, &quad, &lin)?;
        apply_reduction(&elem, self.reduction, None)
    }
}

impl Default for HuberLoss {
    fn default() -> Self {
        Self {
            delta: 1.0,
            reduction: Reduction::Mean,
            training: true,
        }
    }
}

impl Module for HuberLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "HuberLoss requires (input, target); call HuberLoss::forward(&input, &target)".into(),
        ))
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

/// Binary cross-entropy with logits matching `torch.nn.BCEWithLogitsLoss`.
#[derive(Debug, Clone)]
pub struct BCEWithLogitsLoss {
    pub weight: Option<Tensor>,
    pub pos_weight: Option<Tensor>,
    pub reduction: Reduction,
    training: bool,
}

impl BCEWithLogitsLoss {
    /// Creates a `BCEWithLogitsLoss` module with optional `weight` and `pos_weight` buffers.
    pub fn new(
        weight: Option<Tensor>,
        pos_weight: Option<Tensor>,
        reduction: Reduction,
    ) -> FireResult<Self> {
        if let Some(ref w) = weight {
            validate_float_single("BCEWithLogitsLoss weight", w)?;
        }
        if let Some(ref pw) = pos_weight {
            validate_float_single("BCEWithLogitsLoss pos_weight", pw)?;
        }
        Ok(Self {
            weight: weight.map(|t| t.detach()),
            pos_weight: pos_weight.map(|t| t.detach()),
            reduction,
            training: true,
        })
    }

    /// Computes numerically stable BCE-with-logits loss between `input` logits and `target`.
    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        validate_float_pair("BCEWithLogitsLoss", input, target)?;
        let one = scalar_like(1.0, input)?;
        let neg_x = input.neg()?;
        let max_val = neg_x.clamp(Some(0.0), None)?;
        let log_term = max_val
            .neg()?
            .exp()?
            .add(&neg_x.sub(&max_val)?.exp()?)?
            .log()?;
        let one_minus_y = one.sub(target)?;

        let mut loss = if let Some(ref pw) = self.pos_weight {
            let log_weight = pw.sub(&one)?.mul(target)?.add(&one)?;
            one_minus_y
                .mul(input)?
                .add(&log_weight.mul(&log_term.add(&max_val)?)?)?
        } else {
            one_minus_y.mul(input)?.add(&max_val)?.add(&log_term)?
        };

        if let Some(ref w) = self.weight {
            loss = loss.mul(w)?;
        }
        apply_reduction(&loss, self.reduction, None)
    }
}

impl Default for BCEWithLogitsLoss {
    fn default() -> Self {
        Self {
            weight: None,
            pos_weight: None,
            reduction: Reduction::Mean,
            training: true,
        }
    }
}

impl Module for BCEWithLogitsLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "BCEWithLogitsLoss requires (input, target); call BCEWithLogitsLoss::forward(&input, &target)".into(),
        ))
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        if let Some(ref w) = self.weight {
            out.push(("weight".to_string(), w.clone()));
        }
        if let Some(ref pw) = self.pos_weight {
            out.push(("pos_weight".to_string(), pw.clone()));
        }
        out
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(ref w) = self.weight {
            self.weight = Some(convert_tensor(w, device, dtype, false)?);
        }
        if let Some(ref pw) = self.pos_weight {
            self.pos_weight = Some(convert_tensor(pw, device, dtype, false)?);
        }
        Ok(())
    }
}

/// Binary Cross-Entropy loss over probabilities in `[0, 1]` matching `torch.nn.BCELoss`
/// (with PyTorch's `-100.0` log clamp and `1e-12` backward denominator clamp).
#[derive(Debug, Clone)]
pub struct BCELoss {
    pub weight: Option<Tensor>,
    pub reduction: Reduction,
    training: bool,
}

impl BCELoss {
    /// Creates a `BCELoss` module with optional `weight` buffer.
    pub fn new(weight: Option<Tensor>, reduction: Reduction) -> FireResult<Self> {
        if let Some(ref w) = weight {
            validate_float_single("BCELoss weight", w)?;
        }
        Ok(Self {
            weight: weight.map(|t| t.detach()),
            reduction,
            training: true,
        })
    }

    /// Computes BCE loss `-(y * max(log(x), -100) + (1 - y) * max(log(1 - x), -100))`.
    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        validate_float_pair("BCELoss", input, target)?;
        if input.shape() != target.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "BCELoss expects matching input and target shapes, got {} vs {}",
                input.shape(),
                target.shape()
            )));
        }

        let elem_raw = no_grad(|| -> FireResult<Tensor> {
            let one = scalar_like(1.0, input)?;
            let log_x = input.log()?.clamp(Some(-100.0), None)?;
            let log_1mx = one.sub(input)?.log()?.clamp(Some(-100.0), None)?;
            target
                .mul(&log_x)?
                .add(&one.sub(target)?.mul(&log_1mx)?)?
                .neg()
        })?;

        let need_x = input.requires_grad();
        let need_y = target.requires_grad();
        let mut elem = apply_custom_function(
            &[input.clone(), target.clone()],
            elem_raw,
            &[input.clone(), target.clone()],
            move |saved, grad_out| {
                let x = &saved[0];
                let y = &saved[1];
                let one = scalar_like(1.0, x)?;
                let gx = if need_x {
                    let denom = x.mul(&one.sub(x)?)?.clamp(Some(1e-12), None)?;
                    Some(grad_out.mul(&x.sub(y)?)?.div(&denom)?)
                } else {
                    None
                };
                let gy = if need_y {
                    let log_x = x.log()?.clamp(Some(-100.0), None)?;
                    let log_1mx = one.sub(x)?.log()?.clamp(Some(-100.0), None)?;
                    Some(grad_out.mul(&log_1mx.sub(&log_x)?)?)
                } else {
                    None
                };
                Ok(vec![gx, gy])
            },
        )?;

        if let Some(ref w) = self.weight {
            elem = elem.mul(w)?;
        }
        apply_reduction(&elem, self.reduction, None)
    }
}

impl Default for BCELoss {
    fn default() -> Self {
        Self {
            weight: None,
            reduction: Reduction::Mean,
            training: true,
        }
    }
}

impl Module for BCELoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "BCELoss requires (input, target); call BCELoss::forward(&input, &target)".into(),
        ))
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        match &self.weight {
            Some(w) => vec![("weight".to_string(), w.clone())],
            None => Vec::new(),
        }
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(ref w) = self.weight {
            self.weight = Some(convert_tensor(w, device, dtype, false)?);
        }
        Ok(())
    }
}

/// Negative Log-Likelihood loss matching `torch.nn.NLLLoss(weight, ignore_index, reduction)`.
#[derive(Debug, Clone)]
pub struct NLLLoss {
    pub weight: Option<Tensor>,
    pub ignore_index: i64,
    pub reduction: Reduction,
    training: bool,
}

impl NLLLoss {
    /// Creates an `NLLLoss` module with optional per-class `weight [C]` buffer and `ignore_index`.
    pub fn new(
        weight: Option<Tensor>,
        ignore_index: i64,
        reduction: Reduction,
    ) -> FireResult<Self> {
        if let Some(ref w) = weight {
            validate_float_single("NLLLoss weight", w)?;
            if w.rank() != 1 || w.dims()[0] == 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "NLLLoss weight must be non-empty 1D [C], got {}",
                    w.shape()
                )));
            }
        }
        Ok(Self {
            weight: weight.map(|t| t.detach()),
            ignore_index,
            reduction,
            training: true,
        })
    }

    /// Computes NLL loss over log-probabilities `input` (`[C]`, `[N, C]`, or `[N, C, d1, ...]`)
    /// and integer class `target` (`[]`, `[N]`, or `[N, d1, ...]`).
    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        validate_float_single("NLLLoss", input)?;
        if input.device() != target.device() {
            return Err(FireError::DeviceMismatch(format!(
                "NLLLoss: input on {} differs from target on {}",
                input.device(),
                target.device()
            )));
        }
        if !matches!(target.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "NLLLoss target must be I32 or I64, got {}",
                target.dtype()
            )));
        }

        let (inp_2d, tgt_1d, out_unreduced_shape, batch_size) = if input.rank() == 1 {
            if target.rank() != 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "NLLLoss: 1D input {} requires 0D scalar target, got {}",
                    input.shape(),
                    target.shape()
                )));
            }
            (
                input.unsqueeze(0)?,
                target.reshape(&[1])?,
                Vec::new(),
                1usize,
            )
        } else if input.rank() == 2 {
            if target.rank() != 1 || target.dims()[0] != input.dims()[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "NLLLoss: input {} incompatible with target {}",
                    input.shape(),
                    target.shape()
                )));
            }
            let n = input.dims()[0];
            (input.clone(), target.clone(), vec![n], n)
        } else if input.rank() > 2 {
            let n = input.dims()[0];
            let c = input.dims()[1];
            let mut expected_tgt = vec![n];
            expected_tgt.extend_from_slice(&input.dims()[2..]);
            if target.dims() != expected_tgt.as_slice() {
                return Err(FireError::ShapeMismatch(format!(
                    "NLLLoss: input {} expects target shape {:?}, got {}",
                    input.shape(),
                    expected_tgt,
                    target.shape()
                )));
            }
            let mut perm = vec![0usize];
            for d in 2..input.rank() {
                perm.push(d);
            }
            perm.push(1);
            let m: usize = expected_tgt.iter().product();
            let flat_inp = input.permute(&perm)?.contiguous()?.reshape(&[m, c])?;
            let flat_tgt = target.contiguous()?.reshape(&[m])?;
            (flat_inp, flat_tgt, expected_tgt, n)
        } else {
            return Err(FireError::ShapeMismatch(format!(
                "NLLLoss expects input rank >= 1, got {}",
                input.shape()
            )));
        };

        let m = inp_2d.dims()[0];
        let c = inp_2d.dims()[1];
        if c == 0 {
            return Err(FireError::InvalidArgument(
                "NLLLoss requires number of classes C > 0".into(),
            ));
        }
        if let Some(ref w) = self.weight {
            if w.dims()[0] != c {
                return Err(FireError::ShapeMismatch(format!(
                    "NLLLoss weight length {} does not match C={c}",
                    w.dims()[0]
                )));
            }
            if w.device() != input.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "NLLLoss weight on {} differs from input on {}",
                    w.device(),
                    input.device()
                )));
            }
            if w.dtype() != input.dtype() {
                return Err(FireError::DTypeMismatch(format!(
                    "NLLLoss weight dtype {} differs from input dtype {}",
                    w.dtype(),
                    input.dtype()
                )));
            }
        }

        if m == 0 {
            let empty = Tensor::zeros(&out_unreduced_shape, input.dtype(), input.device())?;
            return apply_reduction(&empty, self.reduction, Some(batch_size));
        }

        let valid_mask = tgt_1d.compare_scalar_i64(CompareOp::Ne, self.ignore_index)?;
        let ignore_mask = valid_mask.logical_not()?;
        let safe_tgt = tgt_1d.masked_fill_i64(&ignore_mask, 0)?;

        // Validate that non-ignored targets fall within [0, C) on materialized devices.
        if input.device() != Device::Meta {
            let _ = safe_tgt.to_index_usize_vec(c, "NLLLoss")?;
        }

        let gathered = inp_2d.gather(1, &safe_tgt.unsqueeze(1)?)?.squeeze_dim(1)?;
        let neg_lp = gathered.neg()?;

        let sample_w = if let Some(ref w) = self.weight {
            w.index_select(0, &safe_tgt)?
                .masked_fill(&ignore_mask, 0.0)?
        } else {
            Tensor::ones(&[m], input.dtype(), input.device())?.masked_fill(&ignore_mask, 0.0)?
        };

        let weighted = neg_lp.mul(&sample_w)?;
        match self.reduction {
            Reduction::None => weighted.reshape(&out_unreduced_shape),
            Reduction::Sum => weighted.sum_dims(&[], false),
            Reduction::Mean => {
                let total_loss = weighted.sum_dims(&[], false)?;
                let total_weight = sample_w.sum_dims(&[], false)?;
                total_loss.div(&total_weight)
            }
            Reduction::BatchMean => {
                let total_loss = weighted.sum_dims(&[], false)?;
                let denom =
                    Tensor::full_with_dtype(&[], batch_size as f64, input.dtype(), input.device())?;
                total_loss.div(&denom)
            }
        }
    }
}

impl Default for NLLLoss {
    fn default() -> Self {
        Self {
            weight: None,
            ignore_index: -100,
            reduction: Reduction::Mean,
            training: true,
        }
    }
}

impl Module for NLLLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "NLLLoss requires (input, target); call NLLLoss::forward(&input, &target)".into(),
        ))
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        match &self.weight {
            Some(w) => vec![("weight".to_string(), w.clone())],
            None => Vec::new(),
        }
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(ref w) = self.weight {
            self.weight = Some(convert_tensor(w, device, dtype, false)?);
        }
        Ok(())
    }
}

/// Kullback-Leibler divergence loss matching `torch.nn.KLDivLoss(reduction, log_target)`.
#[derive(Debug, Clone)]
pub struct KLDivLoss {
    pub reduction: Reduction,
    pub log_target: bool,
    training: bool,
}

impl KLDivLoss {
    /// Creates a `KLDivLoss` module (`BatchMean` divides the sum by `input.dims()[0]`).
    pub fn new(reduction: Reduction, log_target: bool) -> Self {
        Self {
            reduction,
            log_target,
            training: true,
        }
    }

    /// Computes KL divergence between log-probabilities `input` and probabilities (or log-probabilities
    /// when `log_target == true`) `target`.
    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        validate_float_pair("KLDivLoss", input, target)?;
        let elem = if self.log_target {
            target.exp()?.mul(&target.sub(input)?)?
        } else {
            let pos = target.gt_scalar(0.0)?;
            let ones = Tensor::ones_like(target)?;
            let zeros = Tensor::zeros_like(input)?;
            let safe_y = Tensor::where_cond(&pos, target, &ones)?;
            let raw = target.mul(&safe_y.log()?.sub(input)?)?;
            Tensor::where_cond(&pos, &raw, &zeros)?
        };
        let batch_size = input.dims().first().copied().unwrap_or(1);
        apply_reduction(&elem, self.reduction, Some(batch_size))
    }
}

impl Default for KLDivLoss {
    fn default() -> Self {
        Self::new(Reduction::Mean, false)
    }
}

impl Module for KLDivLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "KLDivLoss requires (input, target); call KLDivLoss::forward(&input, &target)".into(),
        ))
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

/// Cosine embedding loss matching `torch.nn.CosineEmbeddingLoss(margin, reduction)`.
#[derive(Debug, Clone)]
pub struct CosineEmbeddingLoss {
    pub margin: f32,
    pub reduction: Reduction,
    training: bool,
}

impl CosineEmbeddingLoss {
    /// Creates a `CosineEmbeddingLoss` module with `margin` (typically in `[-1.0, 1.0]`).
    pub fn new(margin: f32, reduction: Reduction) -> FireResult<Self> {
        if !margin.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "CosineEmbeddingLoss margin must be finite, got {margin}"
            )));
        }
        Ok(Self {
            margin,
            reduction,
            training: true,
        })
    }

    /// Computes cosine embedding loss for `(input1, input2)` of shape `[N, D]` or `[D]` and
    /// `target` (`+1` or `-1`) of shape `[N]` or `[]`.
    pub fn forward(&self, input1: &Tensor, input2: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        validate_float_pair("CosineEmbeddingLoss", input1, input2)?;
        if input1.shape() != input2.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "CosineEmbeddingLoss input1 {} != input2 {}",
                input1.shape(),
                input2.shape()
            )));
        }
        if input1.device() != target.device() {
            return Err(FireError::DeviceMismatch(format!(
                "CosineEmbeddingLoss target on {} differs from inputs on {}",
                target.device(),
                input1.device()
            )));
        }

        let reduce_dim = match input1.rank() {
            1 => {
                if target.rank() != 0 {
                    return Err(FireError::ShapeMismatch(format!(
                        "CosineEmbeddingLoss 1D inputs require 0D target, got {}",
                        target.shape()
                    )));
                }
                0isize
            }
            2 => {
                if target.rank() != 1 || target.dims()[0] != input1.dims()[0] {
                    return Err(FireError::ShapeMismatch(format!(
                        "CosineEmbeddingLoss 2D inputs {} require target [{}], got {}",
                        input1.shape(),
                        input1.dims()[0],
                        target.shape()
                    )));
                }
                1isize
            }
            r => {
                return Err(FireError::ShapeMismatch(format!(
                    "CosineEmbeddingLoss expects 1D or 2D inputs, got rank {r}"
                )));
            }
        };

        let prod = input1.mul(input2)?.sum_dim(reduce_dim, false)?;
        let eps = scalar_like(1e-12, &prod)?;
        let mag1 = input1.mul(input1)?.sum_dim(reduce_dim, false)?.add(&eps)?;
        let mag2 = input2.mul(input2)?.sum_dim(reduce_dim, false)?.add(&eps)?;
        let cos = prod.div(&mag1.mul(&mag2)?.sqrt()?)?;

        let is_pos = if target.dtype().is_floating_point() {
            target.gt_scalar(0.0)?
        } else if matches!(target.dtype(), DType::I32 | DType::I64) {
            target.compare_scalar_i64(CompareOp::Gt, 0)?
        } else {
            return Err(FireError::DTypeMismatch(format!(
                "CosineEmbeddingLoss target must be integer or float, got {}",
                target.dtype()
            )));
        };

        let one = scalar_like(1.0, &cos)?;
        let margin_t = scalar_like(f64::from(self.margin), &cos)?;
        let pos_loss = one.sub(&cos)?;
        let neg_loss = cos.sub(&margin_t)?.clamp(Some(0.0), None)?;
        let elem = Tensor::where_cond(&is_pos, &pos_loss, &neg_loss)?;
        apply_reduction(&elem, self.reduction, None)
    }
}

impl Default for CosineEmbeddingLoss {
    fn default() -> Self {
        Self {
            margin: 0.0,
            reduction: Reduction::Mean,
            training: true,
        }
    }
}

impl Module for CosineEmbeddingLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "CosineEmbeddingLoss requires (input1, input2, target); call CosineEmbeddingLoss::forward(&x1, &x2, &y)".into(),
        ))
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

#[inline]
fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        b
    } else if b == f64::NEG_INFINITY {
        a
    } else {
        let m = a.max(b);
        m + ((a - m).exp() + (b - m).exp()).ln()
    }
}

/// Exact log-space CTC forward-backward for a single sample `(T_b, C)` and target label sequence.
///
/// Returns `(nll, alpha)` where `alpha` has layout `[T_b][S_ext]`.
fn ctc_alpha_single(
    lp: &[f64],
    t_stride: usize,
    b_offset: usize,
    t_len: usize,
    target: &[usize],
    blank: usize,
) -> (f64, Vec<f64>, Vec<usize>) {
    let s_ext = 2 * target.len() + 1;
    let mut ext = Vec::with_capacity(s_ext);
    for s in 0..s_ext {
        ext.push(if s % 2 == 0 { blank } else { target[s / 2] });
    }
    if t_len == 0 {
        let nll = if target.is_empty() {
            0.0
        } else {
            f64::INFINITY
        };
        return (nll, Vec::new(), ext);
    }

    let mut alpha = vec![f64::NEG_INFINITY; t_len * s_ext];
    let lp_at = |t: usize, c: usize| lp[t * t_stride + b_offset + c];

    alpha[0] = lp_at(0, ext[0]);
    if s_ext > 1 {
        alpha[1] = lp_at(0, ext[1]);
    }

    for t in 1..t_len {
        let prev_row = (t - 1) * s_ext;
        let cur_row = t * s_ext;
        for s in 0..s_ext {
            let mut la = alpha[prev_row + s];
            if s >= 1 {
                la = log_add_exp(la, alpha[prev_row + s - 1]);
            }
            if s >= 2 && ext[s] != blank && ext[s] != ext[s - 2] {
                la = log_add_exp(la, alpha[prev_row + s - 2]);
            }
            alpha[cur_row + s] = la + lp_at(t, ext[s]);
        }
    }

    let last_row = (t_len - 1) * s_ext;
    let log_p = if s_ext == 1 {
        alpha[last_row]
    } else {
        log_add_exp(alpha[last_row + s_ext - 1], alpha[last_row + s_ext - 2])
    };
    (-log_p, alpha, ext)
}

/// Exact log-space CTC backward accumulating `dL/d(log_probs)` into `grad` matching PyTorch `LossCTC.cpp`.
#[allow(clippy::too_many_arguments)]
fn ctc_beta_grad_single(
    lp: &[f64],
    t_stride: usize,
    b_offset: usize,
    c_size: usize,
    t_len: usize,
    alpha: &[f64],
    ext: &[usize],
    nll: f64,
    blank: usize,
    grad_scale: f64,
    zero_infinity: bool,
    grad_out: &mut [f64],
) {
    if t_len == 0 || grad_scale == 0.0 {
        return;
    }
    if zero_infinity && !nll.is_finite() {
        return;
    }
    let s_ext = ext.len();
    let lp_at = |t: usize, c: usize| lp[t * t_stride + b_offset + c];

    let mut beta_next = vec![f64::NEG_INFINITY; s_ext];
    let mut beta_cur = vec![f64::NEG_INFINITY; s_ext];
    let mut lcab = vec![f64::NEG_INFINITY; c_size];

    // Initialize t = t_len - 1
    beta_next[s_ext - 1] = lp_at(t_len - 1, ext[s_ext - 1]);
    if s_ext >= 2 {
        beta_next[s_ext - 2] = lp_at(t_len - 1, ext[s_ext - 2]);
    }

    for t in (0..t_len).rev() {
        let beta_t: &[f64] = if t == t_len - 1 {
            &beta_next
        } else {
            for s in 0..s_ext {
                let mut lb = beta_next[s];
                if s + 1 < s_ext {
                    lb = log_add_exp(lb, beta_next[s + 1]);
                }
                if s + 2 < s_ext && ext[s] != blank && ext[s] != ext[s + 2] {
                    lb = log_add_exp(lb, beta_next[s + 2]);
                }
                beta_cur[s] = lb + lp_at(t, ext[s]);
            }
            &beta_cur
        };

        lcab.fill(f64::NEG_INFINITY);
        let alpha_row = t * s_ext;
        for s in 0..s_ext {
            let c = ext[s];
            lcab[c] = log_add_exp(lcab[c], alpha[alpha_row + s] + beta_t[s]);
        }

        let base = t * t_stride + b_offset;
        for c in 0..c_size {
            let lp_tc = lp[base + c];
            let p_state = if lcab[c] == f64::NEG_INFINITY {
                0.0
            } else {
                (lcab[c] + nll - lp_tc).exp()
            };
            let res = lp_tc.exp() - p_state;
            let val = res * grad_scale;
            grad_out[base + c] = if zero_infinity && !val.is_finite() {
                0.0
            } else {
                val
            };
        }

        if t < t_len - 1 {
            std::mem::swap(&mut beta_next, &mut beta_cur);
        }
    }
}

/// Connectionist Temporal Classification (CTC) loss with exact log-space alpha/beta forward
/// and backward matching `torch.nn.CTCLoss(blank, reduction, zero_infinity)`.
#[derive(Debug, Clone)]
pub struct CTCLoss {
    pub blank: usize,
    pub reduction: Reduction,
    pub zero_infinity: bool,
    training: bool,
}

impl CTCLoss {
    /// Creates a `CTCLoss` module with blank label index `blank`.
    pub fn new(blank: usize, reduction: Reduction, zero_infinity: bool) -> Self {
        Self {
            blank,
            reduction,
            zero_infinity,
            training: true,
        }
    }

    /// Computes CTC loss given `log_probs` (`[T, N, C]` or unbatched `[T, C]`), integer `targets`
    /// (`[N, S]` padded or 1D `[sum(target_lengths)]`), `input_lengths`, and `target_lengths`.
    pub fn forward(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
        input_lengths: &[usize],
        target_lengths: &[usize],
    ) -> FireResult<Tensor> {
        validate_float_single("CTCLoss", log_probs)?;
        if !matches!(targets.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "CTCLoss targets must be I32 or I64, got {}",
                targets.dtype()
            )));
        }

        let (unbatched, t_max, n_batch, c_size) = match log_probs.rank() {
            2 => (true, log_probs.dims()[0], 1usize, log_probs.dims()[1]),
            3 => (
                false,
                log_probs.dims()[0],
                log_probs.dims()[1],
                log_probs.dims()[2],
            ),
            r => {
                return Err(FireError::ShapeMismatch(format!(
                    "CTCLoss expects 2D [T, C] or 3D [T, N, C] log_probs, got rank {r}"
                )));
            }
        };

        if c_size == 0 || self.blank >= c_size {
            return Err(FireError::InvalidArgument(format!(
                "CTCLoss blank ({}) must be < num_classes ({c_size})",
                self.blank
            )));
        }
        if input_lengths.len() != n_batch || target_lengths.len() != n_batch {
            return Err(FireError::InvalidArgument(format!(
                "CTCLoss input_lengths ({}) and target_lengths ({}) must match batch size {n_batch}",
                input_lengths.len(),
                target_lengths.len()
            )));
        }
        for (b, &tl) in input_lengths.iter().enumerate() {
            if tl > t_max {
                return Err(FireError::InvalidArgument(format!(
                    "CTCLoss input_lengths[{b}]={tl} exceeds T={t_max}"
                )));
            }
        }

        let out_shape: Vec<usize> = match self.reduction {
            Reduction::None => {
                if unbatched {
                    Vec::new()
                } else {
                    vec![n_batch]
                }
            }
            Reduction::Mean | Reduction::Sum | Reduction::BatchMean => Vec::new(),
        };

        if log_probs.device() == Device::Meta {
            return Tensor::zeros(&out_shape, log_probs.dtype(), Device::Meta);
        }

        let raw_targets_i64: Vec<i64> = match targets.dtype() {
            DType::I32 => targets.to_i32_vec()?.into_iter().map(i64::from).collect(),
            DType::I64 => targets.to_i64_vec()?,
            dt => {
                return Err(FireError::DTypeMismatch(format!(
                    "CTCLoss targets must be I32 or I64, got {dt}"
                )));
            }
        };
        let checked_slice = |slice: &[i64]| -> FireResult<Vec<usize>> {
            let mut out = Vec::with_capacity(slice.len());
            for &v in slice {
                let u = usize::try_from(v).map_err(|_| {
                    FireError::OutOfBounds(format!(
                        "CTCLoss target label {v} out of bounds [0, {c_size})"
                    ))
                })?;
                if u >= c_size {
                    return Err(FireError::OutOfBounds(format!(
                        "CTCLoss target label {u} out of bounds [0, {c_size})"
                    )));
                }
                out.push(u);
            }
            Ok(out)
        };
        let mut per_sample_targets: Vec<Vec<usize>> = Vec::with_capacity(n_batch);
        match targets.rank() {
            1 => {
                let total_len: usize = target_lengths.iter().sum();
                if raw_targets_i64.len() != total_len {
                    return Err(FireError::ShapeMismatch(format!(
                        "CTCLoss 1D targets length {} != sum(target_lengths)={total_len}",
                        raw_targets_i64.len()
                    )));
                }
                let mut cursor = 0usize;
                for &len in target_lengths {
                    per_sample_targets.push(checked_slice(&raw_targets_i64[cursor..cursor + len])?);
                    cursor += len;
                }
            }
            2 => {
                let (tn, ts) = (targets.dims()[0], targets.dims()[1]);
                if tn != n_batch {
                    return Err(FireError::ShapeMismatch(format!(
                        "CTCLoss 2D targets batch {tn} != log_probs batch {n_batch}"
                    )));
                }
                for (b, &len) in target_lengths.iter().enumerate() {
                    if len > ts {
                        return Err(FireError::InvalidArgument(format!(
                            "CTCLoss target_lengths[{b}]={len} exceeds targets dim 1 ({ts})"
                        )));
                    }
                    let start = b * ts;
                    per_sample_targets.push(checked_slice(&raw_targets_i64[start..start + len])?);
                }
            }
            r => {
                return Err(FireError::ShapeMismatch(format!(
                    "CTCLoss targets must be 1D or 2D, got rank {r}"
                )));
            }
        }

        let lp_vec = log_probs.to_f64_vec()?;
        let t_stride = n_batch * c_size;

        let mut raw_nlls = Vec::with_capacity(n_batch);
        let mut alphas = Vec::with_capacity(n_batch);
        let mut exts = Vec::with_capacity(n_batch);

        for b in 0..n_batch {
            let (nll, alpha, ext) = ctc_alpha_single(
                &lp_vec,
                t_stride,
                b * c_size,
                input_lengths[b],
                &per_sample_targets[b],
                self.blank,
            );
            raw_nlls.push(nll);
            alphas.push(alpha);
            exts.push(ext);
        }

        let clean_nlls: Vec<f64> = raw_nlls
            .iter()
            .map(|&v| {
                if self.zero_infinity && v.is_infinite() {
                    0.0
                } else {
                    v
                }
            })
            .collect();

        let out_vals: Vec<f64> = match self.reduction {
            Reduction::None => clean_nlls.clone(),
            Reduction::Sum => vec![clean_nlls.iter().sum()],
            Reduction::Mean => {
                let sum_norm: f64 = clean_nlls
                    .iter()
                    .zip(target_lengths.iter())
                    .map(|(&l, &tl)| l / (tl.max(1) as f64))
                    .sum();
                vec![sum_norm / (n_batch.max(1) as f64)]
            }
            Reduction::BatchMean => {
                let s: f64 = clean_nlls.iter().sum();
                vec![s / (n_batch.max(1) as f64)]
            }
        };

        let out_raw =
            f64_vec_to_tensor(&out_vals, &out_shape, log_probs.dtype(), log_probs.device())?;

        let blank = self.blank;
        let reduction = self.reduction;
        let zero_infinity = self.zero_infinity;
        let input_lengths_owned = input_lengths.to_vec();
        let target_lengths_owned = target_lengths.to_vec();
        let lp_shape = log_probs.dims().to_vec();
        let lp_dtype = log_probs.dtype();
        let lp_device = log_probs.device();

        apply_custom_function(
            std::slice::from_ref(log_probs),
            out_raw,
            &[],
            move |_saved, grad_output| {
                let go_vals = grad_output.to_f64_vec()?;
                let mut grad = vec![0.0_f64; lp_vec.len()];
                for b in 0..n_batch {
                    let scale = match reduction {
                        Reduction::None => go_vals[b],
                        Reduction::Sum => go_vals[0],
                        Reduction::Mean => {
                            go_vals[0]
                                / ((n_batch.max(1) as f64)
                                    * (target_lengths_owned[b].max(1) as f64))
                        }
                        Reduction::BatchMean => go_vals[0] / (n_batch.max(1) as f64),
                    };
                    ctc_beta_grad_single(
                        &lp_vec,
                        t_stride,
                        b * c_size,
                        c_size,
                        input_lengths_owned[b],
                        &alphas[b],
                        &exts[b],
                        raw_nlls[b],
                        blank,
                        scale,
                        zero_infinity,
                        &mut grad,
                    );
                }
                let grad_t = f64_vec_to_tensor(&grad, &lp_shape, lp_dtype, lp_device)?;
                Ok(vec![Some(grad_t)])
            },
        )
    }

    /// Convenience variant accepting `input_lengths` and `target_lengths` as integer tensors.
    pub fn forward_tensors(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
        input_lengths: &Tensor,
        target_lengths: &Tensor,
    ) -> FireResult<Tensor> {
        let extract_lengths = |t: &Tensor, name: &str| -> FireResult<Vec<usize>> {
            if t.rank() > 1 {
                return Err(FireError::ShapeMismatch(format!(
                    "CTCLoss {name} must be 0D or 1D, got {}",
                    t.shape()
                )));
            }
            match t.dtype() {
                DType::I32 => t
                    .to_i32_vec()?
                    .into_iter()
                    .map(|v| {
                        usize::try_from(v).map_err(|_| {
                            FireError::InvalidArgument(format!("CTCLoss {name} negative value {v}"))
                        })
                    })
                    .collect(),
                DType::I64 => t
                    .to_i64_vec()?
                    .into_iter()
                    .map(|v| {
                        usize::try_from(v).map_err(|_| {
                            FireError::InvalidArgument(format!("CTCLoss {name} negative value {v}"))
                        })
                    })
                    .collect(),
                dt => Err(FireError::DTypeMismatch(format!(
                    "CTCLoss {name} must be I32 or I64, got {dt}"
                ))),
            }
        };
        let in_lens = extract_lengths(input_lengths, "input_lengths")?;
        let tgt_lens = extract_lengths(target_lengths, "target_lengths")?;
        self.forward(log_probs, targets, &in_lens, &tgt_lens)
    }
}

impl Default for CTCLoss {
    fn default() -> Self {
        Self::new(0, Reduction::Mean, false)
    }
}

impl Module for CTCLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "CTCLoss requires (log_probs, targets, input_lengths, target_lengths); call CTCLoss::forward(...)".into(),
        ))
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
// Activation Modules
// ============================================================================

/// Leaky ReLU activation matching `torch.nn.LeakyReLU(negative_slope)`.
#[derive(Debug, Clone)]
pub struct LeakyReLU {
    pub negative_slope: f32,
    training: bool,
}

impl LeakyReLU {
    /// Creates a `LeakyReLU` module (`negative_slope` must be finite; PyTorch default `0.01`).
    pub fn new(negative_slope: f32) -> FireResult<Self> {
        if !negative_slope.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "LeakyReLU negative_slope must be finite, got {negative_slope}"
            )));
        }
        Ok(Self {
            negative_slope,
            training: true,
        })
    }

    /// Applies `where(x > 0, x, negative_slope * x)`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("LeakyReLU", x)?;
        let slope = scalar_like(f64::from(self.negative_slope), x)?;
        Tensor::where_cond(&x.gt_scalar(0.0)?, x, &x.mul(&slope)?)
    }
}

impl Default for LeakyReLU {
    fn default() -> Self {
        Self {
            negative_slope: 0.01,
            training: true,
        }
    }
}

impl Module for LeakyReLU {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LeakyReLU::forward(self, x)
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

/// Exponential Linear Unit matching `torch.nn.ELU(alpha)`.
#[derive(Debug, Clone)]
pub struct ELU {
    pub alpha: f32,
    training: bool,
}

impl ELU {
    /// Creates an `ELU` module (PyTorch default `alpha = 1.0`).
    pub fn new(alpha: f32) -> FireResult<Self> {
        if !alpha.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "ELU alpha must be finite, got {alpha}"
            )));
        }
        Ok(Self {
            alpha,
            training: true,
        })
    }

    /// Applies `where(x > 0, x, alpha * (exp(x) - 1))` without overflow for large positive `x`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("ELU", x)?;
        let alpha_t = scalar_like(f64::from(self.alpha), x)?;
        let neg_x = x.clamp(None, Some(0.0))?;
        let neg_branch = neg_x.expm1()?.mul(&alpha_t)?;
        Tensor::where_cond(&x.gt_scalar(0.0)?, x, &neg_branch)
    }
}

impl Default for ELU {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            training: true,
        }
    }
}

impl Module for ELU {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ELU::forward(self, x)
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

const SELU_ALPHA: f64 = 1.673_263_242_354_377_2;
const SELU_SCALE: f64 = 1.050_700_987_355_480_5;

/// Scaled Exponential Linear Unit matching `torch.nn.SELU`.
#[derive(Debug, Clone)]
pub struct SELU {
    training: bool,
}

impl SELU {
    /// Creates a `SELU` module.
    pub fn new() -> Self {
        Self { training: true }
    }

    /// Applies `SCALE * where(x > 0, x, ALPHA * expm1(x))`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("SELU", x)?;
        let alpha_t = scalar_like(SELU_ALPHA, x)?;
        let scale_t = scalar_like(SELU_SCALE, x)?;
        let neg_x = x.clamp(None, Some(0.0))?;
        let neg_branch = neg_x.expm1()?.mul(&alpha_t)?;
        Tensor::where_cond(&x.gt_scalar(0.0)?, x, &neg_branch)?.mul(&scale_t)
    }
}

impl Default for SELU {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for SELU {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        SELU::forward(self, x)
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

/// Continuously Differentiable Exponential Linear Unit matching `torch.nn.CELU(alpha)`.
#[derive(Debug, Clone)]
pub struct CELU {
    pub alpha: f32,
    training: bool,
}

impl CELU {
    /// Creates a `CELU` module (`alpha` must be finite and non-zero; PyTorch default `1.0`).
    pub fn new(alpha: f32) -> FireResult<Self> {
        if !alpha.is_finite() || alpha == 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "CELU alpha must be finite and non-zero, got {alpha}"
            )));
        }
        Ok(Self {
            alpha,
            training: true,
        })
    }

    /// Applies `max(0, x) + min(0, alpha * (exp(x / alpha) - 1))`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("CELU", x)?;
        let alpha_t = scalar_like(f64::from(self.alpha), x)?;
        let neg_x = x.clamp(None, Some(0.0))?;
        let neg_branch = neg_x.div(&alpha_t)?.expm1()?.mul(&alpha_t)?;
        Tensor::where_cond(&x.gt_scalar(0.0)?, x, &neg_branch)
    }
}

impl Default for CELU {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            training: true,
        }
    }
}

impl Module for CELU {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        CELU::forward(self, x)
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

/// Mish activation (`x * tanh(softplus(x))`) matching `torch.nn.Mish`.
#[derive(Debug, Clone)]
pub struct Mish {
    training: bool,
}

impl Mish {
    /// Creates a `Mish` module.
    pub fn new() -> Self {
        Self { training: true }
    }

    /// Applies `x * tanh(softplus(x))`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("Mish", x)?;
        let sp = softplus_fn(x, 1.0, 20.0)?;
        x.mul(&sp.tanh()?)
    }
}

impl Default for Mish {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Mish {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Mish::forward(self, x)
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

/// Hardswish activation matching `torch.nn.Hardswish`.
#[derive(Debug, Clone)]
pub struct Hardswish {
    training: bool,
}

impl Hardswish {
    /// Creates a `Hardswish` module.
    pub fn new() -> Self {
        Self { training: true }
    }

    /// Applies `x * clamp(x + 3, 0, 6) / 6`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("Hardswish", x)?;
        let three = scalar_like(3.0, x)?;
        let six = scalar_like(6.0, x)?;
        let gate = x.add(&three)?.clamp(Some(0.0), Some(6.0))?.div(&six)?;
        x.mul(&gate)
    }
}

impl Default for Hardswish {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Hardswish {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Hardswish::forward(self, x)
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

/// Hardsigmoid activation matching `torch.nn.Hardsigmoid`.
#[derive(Debug, Clone)]
pub struct Hardsigmoid {
    training: bool,
}

impl Hardsigmoid {
    /// Creates a `Hardsigmoid` module.
    pub fn new() -> Self {
        Self { training: true }
    }

    /// Applies `clamp(x + 3, 0, 6) / 6`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("Hardsigmoid", x)?;
        let three = scalar_like(3.0, x)?;
        let six = scalar_like(6.0, x)?;
        x.add(&three)?.clamp(Some(0.0), Some(6.0))?.div(&six)
    }
}

impl Default for Hardsigmoid {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Hardsigmoid {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Hardsigmoid::forward(self, x)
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

/// Hardtanh activation matching `torch.nn.Hardtanh(min_val, max_val)`.
#[derive(Debug, Clone)]
pub struct Hardtanh {
    pub min_val: f32,
    pub max_val: f32,
    training: bool,
}

impl Hardtanh {
    /// Creates a `Hardtanh` module (`min_val <= max_val`; PyTorch defaults `-1.0, 1.0`).
    pub fn new(min_val: f32, max_val: f32) -> FireResult<Self> {
        if !min_val.is_finite() || !max_val.is_finite() || min_val > max_val {
            return Err(FireError::InvalidArgument(format!(
                "Hardtanh requires finite min_val <= max_val, got ({min_val}, {max_val})"
            )));
        }
        Ok(Self {
            min_val,
            max_val,
            training: true,
        })
    }

    /// Applies `clamp(x, min_val, max_val)`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("Hardtanh", x)?;
        x.clamp(Some(f64::from(self.min_val)), Some(f64::from(self.max_val)))
    }
}

impl Default for Hardtanh {
    fn default() -> Self {
        Self {
            min_val: -1.0,
            max_val: 1.0,
            training: true,
        }
    }
}

impl Module for Hardtanh {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Hardtanh::forward(self, x)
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

/// Softplus activation matching `torch.nn.Softplus(beta, threshold)`.
#[derive(Debug, Clone)]
pub struct Softplus {
    pub beta: f32,
    pub threshold: f32,
    training: bool,
}

impl Softplus {
    /// Creates a `Softplus` module (PyTorch defaults `beta = 1.0, threshold = 20.0`).
    pub fn new(beta: f32, threshold: f32) -> FireResult<Self> {
        if !beta.is_finite() || beta == 0.0 || !threshold.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "Softplus requires finite non-zero beta and finite threshold, got ({beta}, {threshold})"
            )));
        }
        Ok(Self {
            beta,
            threshold,
            training: true,
        })
    }

    /// Applies `where(beta * x > threshold, x, log1p(exp(beta * x)) / beta)`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("Softplus", x)?;
        softplus_fn(x, self.beta, self.threshold)
    }
}

impl Default for Softplus {
    fn default() -> Self {
        Self {
            beta: 1.0,
            threshold: 20.0,
            training: true,
        }
    }
}

impl Module for Softplus {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Softplus::forward(self, x)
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

/// Softsign activation (`x / (1 + |x|)`) matching `torch.nn.Softsign`.
#[derive(Debug, Clone)]
pub struct Softsign {
    training: bool,
}

impl Softsign {
    /// Creates a `Softsign` module.
    pub fn new() -> Self {
        Self { training: true }
    }

    /// Applies `x / (1 + |x|)`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("Softsign", x)?;
        let one = scalar_like(1.0, x)?;
        x.div(&one.add(&x.abs()?)?)
    }
}

impl Default for Softsign {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Softsign {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Softsign::forward(self, x)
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

/// LogSigmoid activation (`log(sigmoid(x)) = -softplus(-x)`) matching `torch.nn.LogSigmoid`.
#[derive(Debug, Clone)]
pub struct LogSigmoid {
    training: bool,
}

impl LogSigmoid {
    /// Creates a `LogSigmoid` module.
    pub fn new() -> Self {
        Self { training: true }
    }

    /// Applies `-softplus(-x)` stably across all real inputs.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("LogSigmoid", x)?;
        softplus_fn(&x.neg()?, 1.0, 20.0)?.neg()
    }
}

impl Default for LogSigmoid {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for LogSigmoid {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LogSigmoid::forward(self, x)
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

/// Parametric ReLU with learnable `weight` parameter `[num_parameters]` matching `torch.nn.PReLU`.
#[derive(Debug, Clone)]
pub struct PReLU {
    pub weight: Tensor,
    pub num_parameters: usize,
    training: bool,
}

impl PReLU {
    /// Creates a `PReLU` layer with `num_parameters` learnable slopes initialized to `init`
    /// (PyTorch defaults: `num_parameters = 1, init = 0.25`).
    pub fn new(num_parameters: usize, init: f32, device: Device) -> FireResult<Self> {
        if num_parameters == 0 {
            return Err(FireError::InvalidArgument(
                "PReLU num_parameters must be > 0".into(),
            ));
        }
        if !init.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "PReLU init must be finite, got {init}"
            )));
        }
        let weight =
            Tensor::full_with_dtype(&[num_parameters], f64::from(init), DType::F32, device)?
                .with_requires_grad(true);
        Ok(Self {
            weight,
            num_parameters,
            training: true,
        })
    }

    /// Constructs a `PReLU` layer from an existing 1D `weight` tensor.
    pub fn from_weight(weight: Tensor) -> FireResult<Self> {
        validate_float_single("PReLU weight", &weight)?;
        if weight.rank() != 1 || weight.dims()[0] == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "PReLU weight must be non-empty 1D [num_parameters], got {}",
                weight.shape()
            )));
        }
        let num_parameters = weight.dims()[0];
        Ok(Self {
            weight,
            num_parameters,
            training: true,
        })
    }

    /// Applies `where(x > 0, x, weight * x)` broadcasting `weight` over channel dim 1 (or dim 0 for 1D `x`).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_pair("PReLU", x, &self.weight)?;
        let w_broadcast = if self.num_parameters == 1 {
            if x.rank() == 0 {
                self.weight.reshape(&[])?
            } else {
                self.weight.clone()
            }
        } else if x.rank() == 1 {
            if x.dims()[0] != self.num_parameters {
                return Err(FireError::ShapeMismatch(format!(
                    "PReLU expected 1D input of length {}, got {}",
                    self.num_parameters,
                    x.shape()
                )));
            }
            self.weight.clone()
        } else if x.rank() >= 2 {
            if x.dims()[1] != self.num_parameters {
                return Err(FireError::ShapeMismatch(format!(
                    "PReLU expected dim 1 == {}, got input shape {}",
                    self.num_parameters,
                    x.shape()
                )));
            }
            let mut shape = vec![1usize; x.rank()];
            shape[1] = self.num_parameters;
            self.weight.reshape(&shape)?
        } else {
            return Err(FireError::ShapeMismatch(format!(
                "PReLU with num_parameters={} cannot broadcast onto 0D scalar",
                self.num_parameters
            )));
        };

        Tensor::where_cond(&x.gt_scalar(0.0)?, x, &x.mul(&w_broadcast)?)
    }

    /// Returns `[self.weight]`.
    pub fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }

    /// Returns `[("weight", self.weight)]`.
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("weight".to_string(), self.weight.clone())]
    }
}

impl Module for PReLU {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        PReLU::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        PReLU::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        PReLU::named_parameters(self)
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

/// Gated Linear Unit (`a * sigmoid(b)` splitting along `dim`) matching `torch.nn.GLU(dim)`.
#[derive(Debug, Clone)]
pub struct GLU {
    pub dim: isize,
    training: bool,
}

impl GLU {
    /// Creates a `GLU` module splitting along `dim` (PyTorch default `-1`).
    pub fn new(dim: isize) -> Self {
        Self {
            dim,
            training: true,
        }
    }

    /// Splits `x` into two equal halves along `dim` and returns `a * sigmoid(b)`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_single("GLU", x)?;
        let d = x.shape().resolve_dim(self.dim)?;
        let size = x.dims()[d];
        if !size.is_multiple_of(2) {
            return Err(FireError::ShapeMismatch(format!(
                "GLU requires even size along dim {} (got {size} in shape {})",
                self.dim,
                x.shape()
            )));
        }
        let half = size / 2;
        let a = x.narrow(d as isize, 0, half)?;
        let b = x.narrow(d as isize, half, half)?;
        a.mul(&b.sigmoid()?)
    }
}

impl Default for GLU {
    fn default() -> Self {
        Self::new(-1)
    }
}

impl Module for GLU {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        GLU::forward(self, x)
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

#[cfg(test)]
mod tests {
    use fire_tensor::Tensor;
    use fire_types::{DType, Device, FireResult};

    use super::*;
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

    /// Central finite-difference gradient check for scalar loss `f(&x)`.
    fn finite_diff_grad<F>(x_vals: &[f32], shape: &[usize], eps: f32, f: F) -> FireResult<Vec<f32>>
    where
        F: Fn(&Tensor) -> FireResult<Tensor>,
    {
        let mut grad = vec![0.0f32; x_vals.len()];
        let mut buf = x_vals.to_vec();
        for i in 0..x_vals.len() {
            let orig = buf[i];
            buf[i] = orig + eps;
            let tp = Tensor::from_f32(&buf, shape, Device::Cpu)?;
            let lp = f(&tp)?.item_f32()?;
            buf[i] = orig - eps;
            let tm = Tensor::from_f32(&buf, shape, Device::Cpu)?;
            let lm = f(&tm)?.item_f32()?;
            buf[i] = orig;
            grad[i] = (lp - lm) / (2.0 * eps);
        }
        Ok(grad)
    }

    #[test]
    fn mse_l1_smooth_l1_huber_losses_forward_and_backward() -> FireResult<()> {
        let x_data = [1.5f32, -0.25, 0.0, 2.5];
        let y_data = [0.0f32, 0.25, 0.0, 0.5];
        let y = Tensor::from_f32(&y_data, &[2, 2], Device::Cpu)?;

        // MSELoss
        let mse = MSELoss::new(Reduction::Mean);
        let x = Tensor::from_f32(&x_data, &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let l = mse.forward(&x, &y)?;
        // diffs: [1.5, -0.5, 0, 2.0], sq: [2.25, 0.25, 0, 4.0], mean = 1.625
        assert!((l.item_f32()? - 1.625).abs() < 1e-6);
        l.backward()?;
        let fd = finite_diff_grad(&x_data, &[2, 2], 1e-3, |t| mse.forward(t, &y))?;
        assert_close("mse.grad", &x.grad().expect("gx").to_f32_vec()?, &fd, 1e-3);

        // L1Loss
        let l1 = L1Loss::new(Reduction::Sum);
        let x1 =
            Tensor::from_f32(&[1.5, -0.5, 0.3, 2.0], &[4], Device::Cpu)?.with_requires_grad(true);
        let y1 = Tensor::from_f32(&[0.0, 0.2, 0.8, 0.5], &[4], Device::Cpu)?;
        let l = l1.forward(&x1, &y1)?;
        assert!((l.item_f32()? - (1.5 + 0.7 + 0.5 + 1.5)).abs() < 1e-5);
        l.backward()?;
        assert_close(
            "l1.grad",
            &x1.grad().expect("gx").to_f32_vec()?,
            &[1.0, -1.0, -1.0, 1.0],
            1e-6,
        );

        // SmoothL1Loss (beta = 0.5)
        let sl1 = SmoothL1Loss::new(0.5, Reduction::Mean)?;
        let xs = Tensor::from_f32(&x_data, &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let ls = sl1.forward(&xs, &y)?;
        // |diff| = [1.5, 0.5, 0.0, 2.0]; beta=0.5 -> [1.25, 0.25, 0.0, 1.75] => mean = 0.8125
        assert!((ls.item_f32()? - 0.8125).abs() < 1e-6);
        ls.backward()?;
        assert_close(
            "smooth_l1.grad",
            &xs.grad().expect("gx").to_f32_vec()?,
            &[0.25, -0.25, 0.0, 0.25],
            1e-5,
        );

        // HuberLoss (delta = 1.0)
        let huber = HuberLoss::new(1.0, Reduction::Mean)?;
        let xh = Tensor::from_f32(&x_data, &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let lh = huber.forward(&xh, &y)?;
        // |diff| = [1.5, 0.5, 0.0, 2.0] -> [1.0, 0.125, 0.0, 1.5] => mean = 0.65625
        assert!((lh.item_f32()? - 0.65625).abs() < 1e-6);
        lh.backward()?;
        let fd_h = finite_diff_grad(&x_data, &[2, 2], 1e-3, |t| huber.forward(t, &y))?;
        assert_close(
            "huber.grad",
            &xh.grad().expect("gx").to_f32_vec()?,
            &fd_h,
            1e-3,
        );
        Ok(())
    }

    #[test]
    fn bce_and_bce_with_logits_stability_and_buffers() -> FireResult<()> {
        // BCEWithLogitsLoss with weight + pos_weight
        let logits_vals = [-20.0f32, -0.5, 0.8, 25.0];
        let target_vals = [0.0f32, 1.0, 0.0, 1.0];
        let w = Tensor::from_f32(&[1.0, 2.0, 1.5, 0.5], &[4], Device::Cpu)?;
        let pw = Tensor::from_f32(&[3.0], &[1], Device::Cpu)?;
        let mut bce_l = BCEWithLogitsLoss::new(Some(w), Some(pw), Reduction::Mean)?;
        assert_eq!(bce_l.named_buffers().len(), 2);

        let x = Tensor::from_f32(&logits_vals, &[4], Device::Cpu)?.with_requires_grad(true);
        let y = Tensor::from_f32(&target_vals, &[4], Device::Cpu)?;
        let loss = bce_l.forward(&x, &y)?;
        assert!(loss.item_f32()?.is_finite());
        loss.backward()?;
        let fd = finite_diff_grad(&logits_vals, &[4], 1e-3, |t| bce_l.forward(t, &y))?;
        assert_close(
            "bce_logits.grad",
            &x.grad().expect("gx").to_f32_vec()?,
            &fd,
            2e-3,
        );

        // to_device_dtype converts buffers cleanly
        bce_l.to_device_dtype(None, Some(DType::F64))?;
        assert_eq!(bce_l.buffers()[0].dtype(), DType::F64);
        assert_eq!(bce_l.buffers()[1].dtype(), DType::F64);

        // BCELoss boundary x=0.0 and x=1.0 (-100 clamp, zero NaN forward and backward)
        let bce = BCELoss::new(None, Reduction::None)?;
        let p =
            Tensor::from_f32(&[0.0, 1.0, 0.25, 0.8], &[4], Device::Cpu)?.with_requires_grad(true);
        let t = Tensor::from_f32(&[1.0, 0.0, 1.0, 0.0], &[4], Device::Cpu)?;
        let out = bce.forward(&p, &t)?;
        let out_v = out.to_f32_vec()?;
        assert!(
            (out_v[0] - 100.0).abs() < 1e-4,
            "expected -(-100)=100 clamp, got {}",
            out_v[0]
        );
        assert!(
            (out_v[1] - 100.0).abs() < 1e-4,
            "expected 100 clamp, got {}",
            out_v[1]
        );
        assert!((out_v[2] - -(0.25f32.ln())).abs() < 1e-5);
        assert!((out_v[3] - -(0.2f32.ln())).abs() < 1e-5);
        out.sum_dims(&[], false)?.backward()?;
        let gp = p.grad().expect("gp").to_f32_vec()?;
        for &g in &gp {
            assert!(
                g.is_finite(),
                "BCELoss boundary produced non-finite grad: {gp:?}"
            );
        }
        assert!((gp[2] - (-4.0)).abs() < 1e-4);
        assert!((gp[3] - 5.0).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn nll_kldiv_and_cosine_embedding_losses() -> FireResult<()> {
        // NLLLoss with class weights + ignore_index
        let lp = Tensor::from_f32(
            &[-0.5, -1.2, -2.0, -1.5, -0.3, -1.8, -0.9, -0.9, -0.9],
            &[3, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let tgt = Tensor::from_i32(&[0, -100, 2], &[3], Device::Cpu)?;
        let cw = Tensor::from_f32(&[2.0, 1.0, 3.0], &[3], Device::Cpu)?;
        let nll = NLLLoss::new(Some(cw), -100, Reduction::Mean)?;
        let l = nll.forward(&lp, &tgt)?;
        // sample 0: -(-0.5)*2.0 = 1.0; sample 1: ignored; sample 2: -(-0.9)*3.0 = 2.7
        // denominator = 2.0 + 3.0 = 5.0 => 3.7 / 5.0 = 0.74
        assert!((l.item_f32()? - 0.74).abs() < 1e-5);
        l.backward()?;
        let glp = lp.grad().expect("glp").to_f32_vec()?;
        assert_close(
            "nll.grad",
            &glp,
            &[-0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.6],
            1e-5,
        );

        // KLDivLoss: BatchMean & zero target entries & log_target=true
        let log_p = Tensor::from_f32(&[-1.0, -2.0, -0.5, -1.5], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let q = Tensor::from_f32(&[0.0, 1.0, 0.4, 0.6], &[2, 2], Device::Cpu)?;
        let kl = KLDivLoss::new(Reduction::BatchMean, false);
        let kl_val = kl.forward(&log_p, &q)?;
        let exp_kl = (0.0
            + 1.0 * (0.0 - (-2.0))
            + 0.4 * (0.4f32.ln() - (-0.5))
            + 0.6 * (0.6f32.ln() - (-1.5)))
            / 2.0;
        assert!((kl_val.item_f32()? - exp_kl).abs() < 1e-5);
        kl_val.backward()?;
        assert_close(
            "kl.grad",
            &log_p.grad().expect("g").to_f32_vec()?,
            &[0.0, -0.5, -0.2, -0.3],
            1e-5,
        );

        let kl_log = KLDivLoss::new(Reduction::Sum, true);
        let lp2 = Tensor::from_f32(&[-1.0, -0.5], &[1, 2], Device::Cpu)?.with_requires_grad(true);
        let lq = Tensor::from_f32(&[-0.6, -0.8], &[1, 2], Device::Cpu)?;
        let v_log = kl_log.forward(&lp2, &lq)?;
        let exp_log = (-0.6f32).exp() * (-0.6 - (-1.0)) + (-0.8f32).exp() * (-0.8 - (-0.5));
        assert!((v_log.item_f32()? - exp_log).abs() < 1e-5);

        // CosineEmbeddingLoss
        let x1_vals = [1.0f32, 0.0, 0.6, 0.8];
        let x2_vals = [0.0f32, 1.0, 0.8, 0.6];
        let x1 = Tensor::from_f32(&x1_vals, &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let x2 = Tensor::from_f32(&x2_vals, &[2, 2], Device::Cpu)?;
        let yt = Tensor::from_i32(&[1, -1], &[2], Device::Cpu)?;
        let cel = CosineEmbeddingLoss::new(0.2, Reduction::Mean)?;
        let cl = cel.forward(&x1, &x2, &yt)?;
        // sample 0: cos=0, y=1 -> 1-0 = 1.0
        // sample 1: cos=0.96, y=-1, margin=0.2 -> max(0, 0.96-0.2) = 0.76
        // mean = 0.88
        assert!((cl.item_f32()? - 0.88).abs() < 1e-5);
        cl.backward()?;
        let fd = finite_diff_grad(&x1_vals, &[2, 2], 1e-3, |t| cel.forward(t, &x2, &yt))?;
        assert_close(
            "cos_emb.grad",
            &x1.grad().expect("gx1").to_f32_vec()?,
            &fd,
            2e-3,
        );

        // 1D unbatched CosineEmbeddingLoss returns 0D scalar
        let u1 = Tensor::from_f32(&[3.0, 4.0], &[2], Device::Cpu)?;
        let u2 = Tensor::from_f32(&[3.0, 4.0], &[2], Device::Cpu)?;
        let uy = Tensor::from_i32(&[1], &[], Device::Cpu)?;
        let ul = CosineEmbeddingLoss::new(0.0, Reduction::None)?.forward(&u1, &u2, &uy)?;
        assert_eq!(ul.rank(), 0);
        assert!(ul.item_f32()?.abs() < 1e-5);

        // Spatial 3D NLLLoss [N=1, C=2, L=2] with target [1, 2]
        let lp3 = Tensor::from_f32(&[-0.2, -0.5, -1.7, -0.9], &[1, 2, 2], Device::Cpu)?;
        let t3 = Tensor::from_i32(&[0, 1], &[1, 2], Device::Cpu)?;
        let nll3 = NLLLoss::new(None, -100, Reduction::None)?.forward(&lp3, &t3)?;
        assert_eq!(nll3.dims(), &[1, 2]);
        assert_close("nll3", &nll3.to_f32_vec()?, &[0.2, 0.9], 1e-6);
        Ok(())
    }

    #[test]
    fn ctc_loss_exact_alpha_beta_forward_backward_and_zero_infinity() -> FireResult<()> {
        // Test T=4, N=2, C=4 (blank=0), targets with repeated label [1, 1] and [2, 3].
        let logits_vals: Vec<f32> = (0..4 * 2 * 4)
            .map(|i| (((i + 1) as f32) * 0.43).sin() * 0.8)
            .collect();
        let logits =
            Tensor::from_f32(&logits_vals, &[4, 2, 4], Device::Cpu)?.with_requires_grad(true);
        let log_probs = logits.log_softmax(-1)?;
        let targets = Tensor::from_i32(&[1, 1, 2, 3], &[4], Device::Cpu)?;
        let ctc = CTCLoss::new(0, Reduction::Mean, false);
        let loss = ctc.forward(&log_probs, &targets, &[4, 3], &[2, 2])?;
        assert!(loss.item_f32()?.is_finite());

        // Verify forward against brute-force enumeration of all C^T alignments for sample 0 (T=4, target=[1,1])
        let lp_all = log_probs.to_f64_vec()?;
        let collapse = |seq: &[usize]| -> Vec<usize> {
            let mut out = Vec::new();
            let mut prev: Option<usize> = None;
            for &c in seq {
                if Some(c) != prev {
                    if c != 0 {
                        out.push(c);
                    }
                    prev = Some(c);
                }
            }
            out
        };
        let mut prob_sum_0 = 0.0f64;
        for c0 in 0..4 {
            for c1 in 0..4 {
                for c2 in 0..4 {
                    for c3 in 0..4 {
                        if collapse(&[c0, c1, c2, c3]) == [1, 1] {
                            let lp =
                                lp_all[c0] + lp_all[8 + c1] + lp_all[16 + c2] + lp_all[24 + c3];
                            prob_sum_0 += lp.exp();
                        }
                    }
                }
            }
        }
        let mut prob_sum_1 = 0.0f64;
        for c0 in 0..4 {
            for c1 in 0..4 {
                for c2 in 0..4 {
                    if collapse(&[c0, c1, c2]) == [2, 3] {
                        let lp = lp_all[4 + c0] + lp_all[12 + c1] + lp_all[20 + c2];
                        prob_sum_1 += lp.exp();
                    }
                }
            }
        }
        let exp_loss = ((-prob_sum_0.ln()) / 2.0 + (-prob_sum_1.ln()) / 2.0) / 2.0;
        assert!(
            (f64::from(loss.item_f32()?) - exp_loss).abs() < 1e-5,
            "CTC forward mismatch: got {}, expected {exp_loss}",
            loss.item_f32()?
        );

        // Verify backward wrt logits against central finite differences!
        loss.backward()?;
        let got_grad = logits.grad().expect("grad_logits").to_f32_vec()?;
        let fd_grad = finite_diff_grad(&logits_vals, &[4, 2, 4], 1e-3, |t| {
            let lp = t.log_softmax(-1)?;
            ctc.forward(&lp, &targets, &[4, 3], &[2, 2])
        })?;
        assert_close("ctc.grad_logits", &got_grad, &fd_grad, 2e-3);

        // Verify zero_infinity=true handles impossible alignment (T=2 < target=[1,1] needing >=3 steps)
        let logits_short =
            Tensor::from_f32(&logits_vals[..8], &[2, 1, 4], Device::Cpu)?.with_requires_grad(true);
        let lp_short = logits_short.log_softmax(-1)?;
        let tgt_imp = Tensor::from_i32(&[1, 1], &[1, 2], Device::Cpu)?;
        let ctc_zi = CTCLoss::new(0, Reduction::Mean, true);
        let l_zi = ctc_zi.forward(&lp_short, &tgt_imp, &[2], &[2])?;
        assert_eq!(l_zi.item_f32()?, 0.0);
        l_zi.backward()?;
        for &g in &logits_short.grad().expect("g").to_f32_vec()? {
            assert_eq!(g, 0.0);
        }
        Ok(())
    }

    #[test]
    fn all_activation_modules_forward_backward_and_lifecycle() -> FireResult<()> {
        let x_vals = [-3.5f32, -1.0, 0.0, 0.75, 4.0];
        let shape = [5usize];

        let check_act = |name: &str, m: &dyn Module| -> FireResult<()> {
            let x = Tensor::from_f32(&x_vals, &shape, Device::Cpu)?.with_requires_grad(true);
            let y = m.forward(&x)?;
            let loss = y.sum_dims(&[], false)?;
            loss.backward()?;
            let gx = x.grad().expect("gx").to_f32_vec()?;
            for &g in &gx {
                assert!(g.is_finite(), "{name}: non-finite grad {gx:?}");
            }
            // Check finite differences at smooth non-kink points (-1.0 and 0.75)
            let fd = finite_diff_grad(&x_vals, &shape, 1e-3, |t| {
                m.forward(t)?.sum_dims(&[], false)
            })?;
            assert!(
                (gx[1] - fd[1]).abs() < 5e-3 && (gx[3] - fd[3]).abs() < 5e-3,
                "{name}: grad mismatch got={gx:?}, fd={fd:?}"
            );
            Ok(())
        };

        check_act("LeakyReLU", &LeakyReLU::new(0.2)?)?;
        check_act("ELU", &ELU::new(1.5)?)?;
        check_act("SELU", &SELU::new())?;
        check_act("CELU", &CELU::new(0.8)?)?;
        check_act("Mish", &Mish::new())?;
        check_act("Hardswish", &Hardswish::new())?;
        check_act("Hardsigmoid", &Hardsigmoid::new())?;
        check_act("Hardtanh", &Hardtanh::new(-2.0, 2.0)?)?;
        check_act("Softplus", &Softplus::new(1.0, 20.0)?)?;
        check_act("Softsign", &Softsign::new())?;
        check_act("LogSigmoid", &LogSigmoid::new())?;

        // Check exact derivative at x=0 for Softplus (0.5), Mish (tanh(ln 2)=0.6), Softsign (1.0), LogSigmoid (0.5)
        for (name, m, exp_g0) in [
            (
                "Softplus@0",
                Box::new(Softplus::default()) as Box<dyn Module>,
                0.5f32,
            ),
            ("Mish@0", Box::new(Mish::new()), 0.6f32),
            ("Softsign@0", Box::new(Softsign::new()), 1.0f32),
            ("LogSigmoid@0", Box::new(LogSigmoid::new()), 0.5f32),
        ] {
            let z = Tensor::from_f32(&[0.0], &[1], Device::Cpu)?.with_requires_grad(true);
            m.forward(&z)?.sum_dims(&[], false)?.backward()?;
            let g0 = z.grad().expect("g0").item_f32()?;
            assert!(
                (g0 - exp_g0).abs() < 1e-5,
                "{name}: expected grad {exp_g0} at 0, got {g0}"
            );
        }

        // Check extreme magnitude stability (+/-100) for ELU, SELU, Mish, Softplus, LogSigmoid
        let extreme =
            Tensor::from_f32(&[-100.0, 100.0], &[2], Device::Cpu)?.with_requires_grad(true);
        for m in [
            Box::new(ELU::default()) as Box<dyn Module>,
            Box::new(SELU::new()),
            Box::new(Mish::new()),
            Box::new(Softplus::default()),
            Box::new(LogSigmoid::new()),
        ] {
            let x_e = extreme.detach().with_requires_grad(true);
            let y_e = m.forward(&x_e)?;
            for &v in &y_e.to_f32_vec()? {
                assert!(v.is_finite());
            }
            y_e.sum_dims(&[], false)?.backward()?;
            for &g in &x_e.grad().expect("ge").to_f32_vec()? {
                assert!(g.is_finite());
            }
        }

        // PReLU learnable parameter, state_dict round-trip, train/eval, to_device_dtype
        let prelu = PReLU::new(3, 0.25, Device::Cpu)?;
        assert_eq!(prelu.parameters().len(), 1);
        assert_eq!(prelu.named_parameters()[0].0, "weight");
        let x_p = Tensor::from_f32(&[-2.0, 1.0, -4.0, 3.0, -1.0, 2.0], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let y_p = prelu.forward(&x_p)?;
        assert_close(
            "prelu.fwd",
            &y_p.to_f32_vec()?,
            &[-0.5, 1.0, -1.0, 3.0, -0.25, 2.0],
            1e-6,
        );
        y_p.sum_dims(&[], false)?.backward()?;
        assert_close(
            "prelu.grad_w",
            &prelu.weight.grad().expect("gw").to_f32_vec()?,
            &[-2.0, -1.0, -4.0],
            1e-6,
        );
        let sd = prelu.state_dict();
        let mut prelu2 = PReLU::new(3, 0.5, Device::Cpu)?;
        let report = prelu2.load_state_dict(&sd, true)?;
        assert!(report.missing_keys.is_empty() && report.unexpected_keys.is_empty());
        assert_close(
            "prelu.sd",
            &prelu2.weight.to_f32_vec()?,
            &[0.25, 0.25, 0.25],
            1e-6,
        );
        prelu2.eval();
        assert!(!prelu2.is_training());
        prelu2.to_device_dtype(None, Some(DType::F64))?;
        assert_eq!(prelu2.weight.dtype(), DType::F64);

        // GLU
        let glu = GLU::new(-1);
        let xg =
            Tensor::from_f32(&[2.0, 3.0, 0.0, 1.0], &[1, 4], Device::Cpu)?.with_requires_grad(true);
        let yg = glu.forward(&xg)?;
        assert_eq!(yg.dims(), &[1, 2]);
        let s1 = 1.0f32 / (1.0 + (-1.0f32).exp());
        assert_close("glu.fwd", &yg.to_f32_vec()?, &[1.0, 3.0 * s1], 1e-5);
        yg.sum_dims(&[], false)?.backward()?;
        assert!(xg.grad().is_some());
        Ok(())
    }
}
