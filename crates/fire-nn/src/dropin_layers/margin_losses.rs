use std::fmt;
use std::sync::Arc;

use fire_backend::{CrossEntropyOpts, ReductionMode};
use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::{CompareOp, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use super::{f64_vec_to_tensor, scalar_like, validate_float_single};
use crate::losses_act_layers::{NLLLoss, Reduction};
use crate::module::{convert_tensor, Module};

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

fn apply_reduction_mode(elem: &Tensor, reduction: ReductionMode) -> FireResult<Tensor> {
    match reduction {
        ReductionMode::None => Ok(elem.clone()),
        ReductionMode::Sum => elem.sum_dims(&[], false),
        ReductionMode::Mean => elem.mean_dims(&[], false),
    }
}

/// Soft margin logistic loss `log(1 + exp(-target * input))` (`softplus(-target * input)`),
/// matching `torch.nn.functional.soft_margin_loss`.
pub fn soft_margin_loss(
    input: &Tensor,
    target: &Tensor,
    reduction: ReductionMode,
) -> FireResult<Tensor> {
    validate_float_pair("soft_margin_loss", input, target)?;
    if input.shape() != target.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "soft_margin_loss expects matching shapes, got {} vs {}",
            input.shape(),
            target.shape()
        )));
    }
    let neg_prod = input.mul(target)?.neg()?;
    let elem = neg_prod.softplus(1.0, 20.0)?;
    apply_reduction_mode(&elem, reduction)
}

/// Multi-class hinge margin loss matching `torch.nn.functional.multi_margin_loss`.
///
/// Per sample `i` with target class `y_i`:
/// `loss[i] = (1 / C) * sum_{j != y_i} max(0, margin - x[i, y_i] + x[i, j])^p * w[y_i]`.
pub fn multi_margin_loss(
    input: &Tensor,
    target: &Tensor,
    p: usize,
    margin: f64,
    weight: Option<&Tensor>,
    reduction: ReductionMode,
) -> FireResult<Tensor> {
    validate_float_single("multi_margin_loss", input)?;
    if input.device() != target.device() {
        return Err(FireError::DeviceMismatch(format!(
            "multi_margin_loss: input on {} differs from target on {}",
            input.device(),
            target.device()
        )));
    }
    if !matches!(target.dtype(), DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "multi_margin_loss target must be I32 or I64, got {}",
            target.dtype()
        )));
    }
    if p != 1 && p != 2 {
        return Err(FireError::InvalidArgument(format!(
            "multi_margin_loss only supports p=1 or p=2, got p={p}"
        )));
    }
    if !margin.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "multi_margin_loss margin must be finite, got {margin}"
        )));
    }

    let (unbatched, inp_2d, tgt_1d) = match input.rank() {
        1 => {
            if target.rank() != 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "multi_margin_loss 1D input {} requires 0D target, got {}",
                    input.shape(),
                    target.shape()
                )));
            }
            (true, input.unsqueeze(0)?, target.reshape(&[1])?)
        }
        2 => {
            if target.rank() != 1 || target.dims()[0] != input.dims()[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "multi_margin_loss input {} incompatible with target {}",
                    input.shape(),
                    target.shape()
                )));
            }
            (false, input.clone(), target.clone())
        }
        r => {
            return Err(FireError::ShapeMismatch(format!(
                "multi_margin_loss expects 1D or 2D input, got rank {r}"
            )));
        }
    };

    let (n, c) = (inp_2d.dims()[0], inp_2d.dims()[1]);
    if c == 0 {
        return Err(FireError::InvalidArgument(
            "multi_margin_loss requires number of classes C > 0".into(),
        ));
    }
    if let Some(w) = weight {
        validate_float_single("multi_margin_loss weight", w)?;
        if w.rank() != 1 || w.dims()[0] != c {
            return Err(FireError::ShapeMismatch(format!(
                "multi_margin_loss weight expected shape [{c}], got {}",
                w.shape()
            )));
        }
        if w.device() != input.device() {
            return Err(FireError::DeviceMismatch(format!(
                "multi_margin_loss weight on {} differs from input on {}",
                w.device(),
                input.device()
            )));
        }
        if w.dtype() != input.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "multi_margin_loss weight dtype {} differs from input dtype {}",
                w.dtype(),
                input.dtype()
            )));
        }
    }

    if n == 0 {
        let empty = Tensor::zeros(&[0], input.dtype(), input.device())?;
        return apply_reduction_mode(&empty, reduction);
    }

    if input.device() != Device::Meta {
        let _ = tgt_1d.to_index_usize_vec(c, "multi_margin_loss")?;
    }

    let tgt_col = tgt_1d.unsqueeze(1)?;
    let x_y = inp_2d.gather(1, &tgt_col)?;
    let margin_t = scalar_like(margin, &inp_2d)?;
    let hinge = margin_t.sub(&x_y)?.add(&inp_2d)?.relu()?;
    let powered = if p == 2 { hinge.mul(&hinge)? } else { hinge };
    let masked = powered.scatter_scalar(1, &tgt_col, 0.0)?;
    let inv_c = scalar_like(1.0 / (c as f64), &inp_2d)?;
    let mut per_sample = masked.sum_dim(1, false)?.mul(&inv_c)?;
    if let Some(w) = weight {
        let w_y = w.index_select(0, &tgt_1d)?;
        per_sample = per_sample.mul(&w_y)?;
    }

    let out = apply_reduction_mode(&per_sample, reduction)?;
    if unbatched && reduction == ReductionMode::None {
        out.squeeze_dim(0)
    } else {
        Ok(out)
    }
}

/// Multi-label multi-class hinge margin loss matching `torch.nn.functional.multilabel_margin_loss`.
///
/// Each row of integer `target` lists positive class indices terminated by `-1`.
pub fn multilabel_margin_loss(
    input: &Tensor,
    target: &Tensor,
    reduction: ReductionMode,
) -> FireResult<Tensor> {
    validate_float_single("multilabel_margin_loss", input)?;
    if input.device() != target.device() {
        return Err(FireError::DeviceMismatch(format!(
            "multilabel_margin_loss: input on {} differs from target on {}",
            input.device(),
            target.device()
        )));
    }
    if !matches!(target.dtype(), DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "multilabel_margin_loss target must be I32 or I64, got {}",
            target.dtype()
        )));
    }
    if input.shape() != target.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "multilabel_margin_loss expects matching input and target shapes, got {} vs {}",
            input.shape(),
            target.shape()
        )));
    }

    let (unbatched, n, c) = match input.rank() {
        1 => (true, 1usize, input.dims()[0]),
        2 => (false, input.dims()[0], input.dims()[1]),
        r => {
            return Err(FireError::ShapeMismatch(format!(
                "multilabel_margin_loss expects 1D [C] or 2D [N, C] input, got rank {r}"
            )));
        }
    };
    if c == 0 {
        return Err(FireError::InvalidArgument(
            "multilabel_margin_loss requires number of classes C > 0".into(),
        ));
    }

    let out_shape: Vec<usize> = match reduction {
        ReductionMode::None => {
            if unbatched {
                Vec::new()
            } else {
                vec![n]
            }
        }
        ReductionMode::Mean | ReductionMode::Sum => Vec::new(),
    };
    if input.device() == Device::Meta {
        return Tensor::zeros(&out_shape, input.dtype(), Device::Meta);
    }
    if n == 0 {
        let empty = Tensor::zeros(&[0], input.dtype(), input.device())?;
        return apply_reduction_mode(&empty, reduction);
    }

    let x_vals = input.to_f64_vec()?;
    let tgt_vals: Vec<i64> = match target.dtype() {
        DType::I32 => target.to_i32_vec()?.into_iter().map(i64::from).collect(),
        DType::I64 => target.to_i64_vec()?,
        dt => {
            return Err(FireError::DTypeMismatch(format!(
                "multilabel_margin_loss target must be I32 or I64, got {dt}"
            )));
        }
    };

    let mut row_pos_classes: Vec<Vec<usize>> = Vec::with_capacity(n);
    let mut row_is_target: Vec<Vec<bool>> = Vec::with_capacity(n);
    let mut per_sample_losses = vec![0.0f64; n];
    let inv_c = 1.0 / (c as f64);

    for (i, loss_slot) in per_sample_losses.iter_mut().enumerate() {
        let base = i * c;
        let mut is_tgt = vec![false; c];
        let mut pos_list = Vec::new();
        for k in 0..c {
            let t = tgt_vals[base + k];
            if t == -1 {
                break;
            }
            if t < 0 || (t as usize) >= c {
                return Err(FireError::OutOfBounds(format!(
                    "multilabel_margin_loss target value {t} out of bounds [0, {c}) (or -1 terminator)"
                )));
            }
            let tu = t as usize;
            is_tgt[tu] = true;
            pos_list.push(tu);
        }

        let mut sum = 0.0f64;
        for &t in &pos_list {
            let x_t = x_vals[base + t];
            for (j, &flag) in is_tgt.iter().enumerate() {
                if !flag {
                    let z = 1.0 - (x_t - x_vals[base + j]);
                    if z > 0.0 {
                        sum += z;
                    }
                }
            }
        }
        *loss_slot = sum * inv_c;
        row_pos_classes.push(pos_list);
        row_is_target.push(is_tgt);
    }

    let out_vals: Vec<f64> = match reduction {
        ReductionMode::None => per_sample_losses,
        ReductionMode::Sum => vec![per_sample_losses.iter().sum()],
        ReductionMode::Mean => vec![per_sample_losses.iter().sum::<f64>() / (n as f64)],
    };
    let out_raw = f64_vec_to_tensor(&out_vals, &out_shape, input.dtype(), input.device())?;

    let in_shape = input.dims().to_vec();
    let in_dtype = input.dtype();
    let in_device = input.device();

    apply_custom_function(
        std::slice::from_ref(input),
        out_raw,
        &[],
        move |_saved, grad_output| {
            let go = grad_output.to_f64_vec()?;
            let mut gx = vec![0.0f64; n * c];
            for i in 0..n {
                let scale = match reduction {
                    ReductionMode::None => go[i],
                    ReductionMode::Sum => go[0],
                    ReductionMode::Mean => go[0] / (n as f64),
                } * inv_c;
                if scale == 0.0 {
                    continue;
                }
                let base = i * c;
                let is_tgt = &row_is_target[i];
                for &t in &row_pos_classes[i] {
                    let x_t = x_vals[base + t];
                    for (j, &flag) in is_tgt.iter().enumerate() {
                        if !flag {
                            let z = 1.0 - (x_t - x_vals[base + j]);
                            if z > 0.0 {
                                gx[base + t] -= scale;
                                gx[base + j] += scale;
                            }
                        }
                    }
                }
            }
            let grad_t = f64_vec_to_tensor(&gx, &in_shape, in_dtype, in_device)?;
            Ok(vec![Some(grad_t)])
        },
    )
}

/// Multi-label soft margin loss matching `torch.nn.functional.multilabel_soft_margin_loss`:
/// `-(1 / C) * sum_j (y_j * log_sigmoid(x_j) + (1 - y_j) * log_sigmoid(-x_j)) * w_j`.
pub fn multilabel_soft_margin_loss(
    input: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: ReductionMode,
) -> FireResult<Tensor> {
    validate_float_pair("multilabel_soft_margin_loss", input, target)?;
    if input.rank() == 0 {
        return Err(FireError::ShapeMismatch(
            "multilabel_soft_margin_loss expects rank >= 1 input, got 0D".into(),
        ));
    }
    if input.shape() != target.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "multilabel_soft_margin_loss expects matching shapes, got {} vs {}",
            input.shape(),
            target.shape()
        )));
    }
    let c = input.dims()[input.rank() - 1];
    if c == 0 {
        return Err(FireError::InvalidArgument(
            "multilabel_soft_margin_loss requires class dim > 0".into(),
        ));
    }
    if let Some(w) = weight {
        validate_float_pair("multilabel_soft_margin_loss weight", input, w)?;
    }

    let one = scalar_like(1.0, input)?;
    let term1 = target.mul(&input.logsigmoid()?)?;
    let term2 = one.sub(target)?.mul(&input.neg()?.logsigmoid()?)?;
    let mut loss = term1.add(&term2)?.neg()?;
    if let Some(w) = weight {
        loss = loss.mul(w)?;
    }
    let inv_c = scalar_like(1.0 / (c as f64), &loss)?;
    let per_sample = loss.sum_dim(-1, false)?.mul(&inv_c)?;
    apply_reduction_mode(&per_sample, reduction)
}

/// Triplet margin loss with a custom differentiable distance function (defaulting to pairwise L2),
/// matching `torch.nn.functional.triplet_margin_with_distance_loss`.
#[allow(clippy::type_complexity)]
pub fn triplet_margin_with_distance_loss(
    anchor: &Tensor,
    positive: &Tensor,
    negative: &Tensor,
    distance_fn: Option<&dyn Fn(&Tensor, &Tensor) -> FireResult<Tensor>>,
    margin: f64,
    swap: bool,
    reduction: ReductionMode,
) -> FireResult<Tensor> {
    validate_float_pair("triplet_margin_with_distance_loss", anchor, positive)?;
    validate_float_pair("triplet_margin_with_distance_loss", anchor, negative)?;
    if !margin.is_finite() || margin < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "triplet_margin_with_distance_loss margin must be finite and >= 0, got {margin}"
        )));
    }
    if anchor.shape() != positive.shape() || anchor.shape() != negative.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "triplet_margin_with_distance_loss expects matching shapes, got {}, {}, {}",
            anchor.shape(),
            positive.shape(),
            negative.shape()
        )));
    }

    let (d_pos, mut d_neg) = match distance_fn {
        Some(f) => (f(anchor, positive)?, f(anchor, negative)?),
        None => (
            anchor.pairwise_distance(positive, 2.0, 1e-6, false)?,
            anchor.pairwise_distance(negative, 2.0, 1e-6, false)?,
        ),
    };
    if swap {
        let d_pn = match distance_fn {
            Some(f) => f(positive, negative)?,
            None => positive.pairwise_distance(negative, 2.0, 1e-6, false)?,
        };
        d_neg = d_neg.minimum(&d_pn)?;
    }
    let margin_t = scalar_like(margin, &d_pos)?;
    let elem = d_pos.sub(&d_neg)?.add(&margin_t)?.clamp(Some(0.0), None)?;
    apply_reduction_mode(&elem, reduction)
}

/// Cross-entropy classification loss module matching `torch.nn.CrossEntropyLoss`.
#[derive(Debug, Clone)]
pub struct CrossEntropyLoss {
    pub weight: Option<Tensor>,
    pub ignore_index: i64,
    pub reduction: ReductionMode,
    pub label_smoothing: f32,
    training: bool,
}

impl CrossEntropyLoss {
    pub fn new(
        weight: Option<Tensor>,
        ignore_index: i64,
        reduction: ReductionMode,
        label_smoothing: f32,
    ) -> FireResult<Self> {
        if let Some(ref w) = weight {
            validate_float_single("CrossEntropyLoss weight", w)?;
            if w.rank() != 1 || w.dims()[0] == 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "CrossEntropyLoss weight must be non-empty 1D [C], got {}",
                    w.shape()
                )));
            }
        }
        if !label_smoothing.is_finite() || !(0.0..=1.0).contains(&label_smoothing) {
            return Err(FireError::InvalidArgument(format!(
                "CrossEntropyLoss label_smoothing must be in [0.0, 1.0], got {label_smoothing}"
            )));
        }
        Ok(Self {
            weight: weight.map(|t| t.detach()),
            ignore_index,
            reduction,
            label_smoothing,
            training: true,
        })
    }

    /// Computes cross-entropy loss over logits (`[C]`, `[N, C]`, or `[N, C, d1, ...]`)
    /// and integer class targets (`[]`, `[N]`, or `[N, d1, ...]`).
    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        if self.weight.is_none() && input.rank() == 2 && target.rank() == 1 {
            return input.cross_entropy_ext(
                target,
                CrossEntropyOpts {
                    ignore_index: self.ignore_index,
                    reduction: self.reduction,
                    label_smoothing: self.label_smoothing,
                },
            );
        }

        if self.label_smoothing == 0.0 {
            let class_dim: isize = if input.rank() == 1 { 0 } else { 1 };
            let log_probs = input.log_softmax(class_dim)?;
            let red = match self.reduction {
                ReductionMode::None => Reduction::None,
                ReductionMode::Mean => Reduction::Mean,
                ReductionMode::Sum => Reduction::Sum,
            };
            let nll = NLLLoss::new(self.weight.clone(), self.ignore_index, red)?;
            return nll.forward(&log_probs, target);
        }

        // General rank or weighted label-smoothed cross entropy
        validate_float_single("CrossEntropyLoss", input)?;
        if input.device() != target.device() {
            return Err(FireError::DeviceMismatch(format!(
                "CrossEntropyLoss: input on {} differs from target on {}",
                input.device(),
                target.device()
            )));
        }
        if !matches!(target.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "CrossEntropyLoss target must be I32 or I64, got {}",
                target.dtype()
            )));
        }

        let (inp_2d, tgt_1d, out_unreduced_shape) = if input.rank() == 1 {
            if target.rank() != 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "CrossEntropyLoss 1D input {} requires 0D target, got {}",
                    input.shape(),
                    target.shape()
                )));
            }
            (input.unsqueeze(0)?, target.reshape(&[1])?, Vec::new())
        } else if input.rank() == 2 {
            if target.rank() != 1 || target.dims()[0] != input.dims()[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "CrossEntropyLoss input {} incompatible with target {}",
                    input.shape(),
                    target.shape()
                )));
            }
            (input.clone(), target.clone(), vec![input.dims()[0]])
        } else if input.rank() > 2 {
            let n = input.dims()[0];
            let c = input.dims()[1];
            let mut expected_tgt = vec![n];
            expected_tgt.extend_from_slice(&input.dims()[2..]);
            if target.dims() != expected_tgt.as_slice() {
                return Err(FireError::ShapeMismatch(format!(
                    "CrossEntropyLoss input {} expects target {:?}, got {}",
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
            (flat_inp, flat_tgt, expected_tgt)
        } else {
            return Err(FireError::ShapeMismatch(format!(
                "CrossEntropyLoss expects input rank >= 1, got {}",
                input.shape()
            )));
        };

        if self.weight.is_none() {
            let out = inp_2d.cross_entropy_ext(
                &tgt_1d,
                CrossEntropyOpts {
                    ignore_index: self.ignore_index,
                    reduction: self.reduction,
                    label_smoothing: self.label_smoothing,
                },
            )?;
            return if self.reduction == ReductionMode::None {
                out.reshape(&out_unreduced_shape)
            } else {
                Ok(out)
            };
        }

        let c = inp_2d.dims()[1];
        let m = inp_2d.dims()[0];
        if c == 0 {
            return Err(FireError::InvalidArgument(
                "CrossEntropyLoss requires C > 0".into(),
            ));
        }
        let w = self.weight.as_ref().ok_or_else(|| {
            FireError::InvalidArgument("CrossEntropyLoss missing weight buffer".into())
        })?;
        if w.dims()[0] != c {
            return Err(FireError::ShapeMismatch(format!(
                "CrossEntropyLoss weight length {} != C={c}",
                w.dims()[0]
            )));
        }
        if w.device() != input.device() {
            return Err(FireError::DeviceMismatch(format!(
                "CrossEntropyLoss weight on {} differs from input on {}",
                w.device(),
                input.device()
            )));
        }
        if w.dtype() != input.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "CrossEntropyLoss weight dtype {} differs from input dtype {}",
                w.dtype(),
                input.dtype()
            )));
        }
        if m == 0 {
            let empty = Tensor::zeros(&out_unreduced_shape, input.dtype(), input.device())?;
            return apply_reduction_mode(&empty, self.reduction);
        }

        let valid_mask = tgt_1d.compare_scalar_i64(CompareOp::Ne, self.ignore_index)?;
        let ignore_mask = valid_mask.logical_not()?;
        let safe_tgt = tgt_1d.masked_fill_i64(&ignore_mask, 0)?;
        if input.device() != Device::Meta {
            let _ = safe_tgt.to_index_usize_vec(c, "CrossEntropyLoss")?;
        }

        let log_probs = inp_2d.log_softmax(1)?;
        let nll = log_probs
            .gather(1, &safe_tgt.unsqueeze(1)?)?
            .squeeze_dim(1)?
            .neg()?;
        let w_y = w
            .index_select(0, &safe_tgt)?
            .masked_fill(&ignore_mask, 0.0)?;
        let eps = f64::from(self.label_smoothing);
        let nll_term = nll.mul(&w_y)?.mul(&scalar_like(1.0 - eps, &nll)?)?;
        let smooth_term = log_probs
            .mul(&w.unsqueeze(0)?)?
            .sum_dim(1, false)?
            .neg()?
            .mul(&scalar_like(eps / (c as f64), &nll)?)?
            .masked_fill(&ignore_mask, 0.0)?;
        let per_sample = nll_term.add(&smooth_term)?;

        match self.reduction {
            ReductionMode::None => per_sample.reshape(&out_unreduced_shape),
            ReductionMode::Sum => per_sample.sum_dims(&[], false),
            ReductionMode::Mean => {
                let total_loss = per_sample.sum_dims(&[], false)?;
                let total_weight = w_y.sum_dims(&[], false)?;
                total_loss.div(&total_weight)
            }
        }
    }
}

impl Default for CrossEntropyLoss {
    fn default() -> Self {
        Self {
            weight: None,
            ignore_index: -100,
            reduction: ReductionMode::Mean,
            label_smoothing: 0.0,
            training: true,
        }
    }
}

impl Module for CrossEntropyLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "CrossEntropyLoss requires (input, target); call CrossEntropyLoss::forward(&input, &target)".into(),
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

/// Multi-class margin loss module matching `torch.nn.MultiMarginLoss`.
#[derive(Debug, Clone)]
pub struct MultiMarginLoss {
    pub p: usize,
    pub margin: f64,
    pub weight: Option<Tensor>,
    pub reduction: ReductionMode,
    training: bool,
}

impl MultiMarginLoss {
    pub fn new(
        p: usize,
        margin: f64,
        weight: Option<Tensor>,
        reduction: ReductionMode,
    ) -> FireResult<Self> {
        if p != 1 && p != 2 {
            return Err(FireError::InvalidArgument(format!(
                "MultiMarginLoss only supports p=1 or p=2, got {p}"
            )));
        }
        if !margin.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "MultiMarginLoss margin must be finite, got {margin}"
            )));
        }
        if let Some(ref w) = weight {
            validate_float_single("MultiMarginLoss weight", w)?;
            if w.rank() != 1 || w.dims()[0] == 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "MultiMarginLoss weight must be non-empty 1D [C], got {}",
                    w.shape()
                )));
            }
        }
        Ok(Self {
            p,
            margin,
            weight: weight.map(|t| t.detach()),
            reduction,
            training: true,
        })
    }

    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        multi_margin_loss(
            input,
            target,
            self.p,
            self.margin,
            self.weight.as_ref(),
            self.reduction,
        )
    }
}

impl Default for MultiMarginLoss {
    fn default() -> Self {
        Self {
            p: 1,
            margin: 1.0,
            weight: None,
            reduction: ReductionMode::Mean,
            training: true,
        }
    }
}

impl Module for MultiMarginLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "MultiMarginLoss requires (input, target); call MultiMarginLoss::forward(&input, &target)".into(),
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

/// Multi-label hinge margin loss module matching `torch.nn.MultiLabelMarginLoss`.
#[derive(Debug, Clone)]
pub struct MultiLabelMarginLoss {
    pub reduction: ReductionMode,
    training: bool,
}

impl MultiLabelMarginLoss {
    pub fn new(reduction: ReductionMode) -> Self {
        Self {
            reduction,
            training: true,
        }
    }

    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        multilabel_margin_loss(input, target, self.reduction)
    }
}

impl Default for MultiLabelMarginLoss {
    fn default() -> Self {
        Self::new(ReductionMode::Mean)
    }
}

impl Module for MultiLabelMarginLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "MultiLabelMarginLoss requires (input, target); call MultiLabelMarginLoss::forward(&input, &target)".into(),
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

/// Multi-label soft margin loss module matching `torch.nn.MultiLabelSoftMarginLoss`.
#[derive(Debug, Clone)]
pub struct MultiLabelSoftMarginLoss {
    pub weight: Option<Tensor>,
    pub reduction: ReductionMode,
    training: bool,
}

impl MultiLabelSoftMarginLoss {
    pub fn new(weight: Option<Tensor>, reduction: ReductionMode) -> FireResult<Self> {
        if let Some(ref w) = weight {
            validate_float_single("MultiLabelSoftMarginLoss weight", w)?;
        }
        Ok(Self {
            weight: weight.map(|t| t.detach()),
            reduction,
            training: true,
        })
    }

    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        multilabel_soft_margin_loss(input, target, self.weight.as_ref(), self.reduction)
    }
}

impl Default for MultiLabelSoftMarginLoss {
    fn default() -> Self {
        Self {
            weight: None,
            reduction: ReductionMode::Mean,
            training: true,
        }
    }
}

impl Module for MultiLabelSoftMarginLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "MultiLabelSoftMarginLoss requires (input, target); call MultiLabelSoftMarginLoss::forward(&input, &target)".into(),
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

/// Soft margin logistic loss module matching `torch.nn.SoftMarginLoss`.
#[derive(Debug, Clone)]
pub struct SoftMarginLoss {
    pub reduction: ReductionMode,
    training: bool,
}

impl SoftMarginLoss {
    pub fn new(reduction: ReductionMode) -> Self {
        Self {
            reduction,
            training: true,
        }
    }

    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        soft_margin_loss(input, target, self.reduction)
    }
}

impl Default for SoftMarginLoss {
    fn default() -> Self {
        Self::new(ReductionMode::Mean)
    }
}

impl Module for SoftMarginLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "SoftMarginLoss requires (input, target); call SoftMarginLoss::forward(&input, &target)".into(),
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

/// Shared custom differentiable distance callback for [`TripletMarginWithDistanceLoss`].
pub type DistanceFn = Arc<dyn Fn(&Tensor, &Tensor) -> FireResult<Tensor> + Send + Sync>;

/// Triplet margin loss module accepting an arbitrary differentiable distance function,
/// matching `torch.nn.TripletMarginWithDistanceLoss`.
#[derive(Clone)]
pub struct TripletMarginWithDistanceLoss {
    pub distance_fn: Option<DistanceFn>,
    pub margin: f64,
    pub swap: bool,
    pub reduction: ReductionMode,
    training: bool,
}

impl TripletMarginWithDistanceLoss {
    /// Creates a `TripletMarginWithDistanceLoss` module (`distance_fn == None` uses pairwise L2).
    pub fn new(
        distance_fn: Option<DistanceFn>,
        margin: f64,
        swap: bool,
        reduction: ReductionMode,
    ) -> FireResult<Self> {
        if !margin.is_finite() || margin < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "TripletMarginWithDistanceLoss margin must be finite and >= 0, got {margin}"
            )));
        }
        Ok(Self {
            distance_fn,
            margin,
            swap,
            reduction,
            training: true,
        })
    }

    /// Creates a `TripletMarginWithDistanceLoss` module wrapping a custom distance closure.
    pub fn with_fn<F>(
        distance_fn: F,
        margin: f64,
        swap: bool,
        reduction: ReductionMode,
    ) -> FireResult<Self>
    where
        F: Fn(&Tensor, &Tensor) -> FireResult<Tensor> + Send + Sync + 'static,
    {
        Self::new(Some(Arc::new(distance_fn)), margin, swap, reduction)
    }

    pub fn forward(
        &self,
        anchor: &Tensor,
        positive: &Tensor,
        negative: &Tensor,
    ) -> FireResult<Tensor> {
        match &self.distance_fn {
            Some(f) => {
                let cb = |a: &Tensor, b: &Tensor| f(a, b);
                let cb_ref: &dyn Fn(&Tensor, &Tensor) -> FireResult<Tensor> = &cb;
                triplet_margin_with_distance_loss(
                    anchor,
                    positive,
                    negative,
                    Some(cb_ref),
                    self.margin,
                    self.swap,
                    self.reduction,
                )
            }
            None => triplet_margin_with_distance_loss(
                anchor,
                positive,
                negative,
                None,
                self.margin,
                self.swap,
                self.reduction,
            ),
        }
    }
}

impl Default for TripletMarginWithDistanceLoss {
    fn default() -> Self {
        Self {
            distance_fn: None,
            margin: 1.0,
            swap: false,
            reduction: ReductionMode::Mean,
            training: true,
        }
    }
}

impl fmt::Debug for TripletMarginWithDistanceLoss {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TripletMarginWithDistanceLoss")
            .field("has_custom_distance_fn", &self.distance_fn.is_some())
            .field("margin", &self.margin)
            .field("swap", &self.swap)
            .field("reduction", &self.reduction)
            .field("training", &self.training)
            .finish()
    }
}

impl Module for TripletMarginWithDistanceLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "TripletMarginWithDistanceLoss requires (anchor, positive, negative); call TripletMarginWithDistanceLoss::forward(&anchor, &positive, &negative)".into(),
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
