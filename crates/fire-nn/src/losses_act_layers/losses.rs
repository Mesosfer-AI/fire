use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::{no_grad, CompareOp, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use super::{
    apply_reduction, f64_vec_to_tensor, scalar_like, validate_float_pair, validate_float_single,
    Reduction,
};
use crate::module::{convert_tensor, Module};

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
