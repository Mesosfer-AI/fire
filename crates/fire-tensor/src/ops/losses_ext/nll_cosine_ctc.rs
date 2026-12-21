use std::sync::Arc;

use fire_backend::LossReduction;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::pointwise_bce_kl::{apply_reduction, reject_batch_mean, LOSS_EPSILON};
use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::compare::push_f64;
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

struct NllLossBackward {
    state: SavedSlot<(Tensor, SavedTensor, Option<SavedTensor>, SavedTensor)>,
    input_shape: Shape,
    input_dtype: DType,
    ignore_index: i64,
    reduction: LossReduction,
}

impl GradNode for NllLossBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _, _, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_target, saved_weight, saved_tw) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let target = saved_target.check_and_get()?;
        let weight = match &saved_weight {
            Some(sw) => Some(sw.check_and_get()?),
            None => None,
        };
        let total_weight = saved_tw.check_and_get()?;

        let grad_buf = match weight {
            Some(w) => Tensor::with_views(&[grad_output, target, w, total_weight], |views| {
                fire_backend::run_nll_loss_backward(
                    views[0],
                    &self.input_shape,
                    self.input_dtype,
                    views[1],
                    Some(views[2]),
                    views[3],
                    self.ignore_index,
                    self.reduction,
                )
            })?,
            None => Tensor::with_views(&[grad_output, target, total_weight], |views| {
                fire_backend::run_nll_loss_backward(
                    views[0],
                    &self.input_shape,
                    self.input_dtype,
                    views[1],
                    None,
                    views[2],
                    self.ignore_index,
                    self.reduction,
                )
            })?,
        };
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && grad_output.requires_grad()
        {
            Some(Arc::new(NllLossAdjointBackward {
                state: SavedSlot::new((
                    grad_output.clone(),
                    SavedTensor::save(target)?,
                    weight.map(SavedTensor::save).transpose()?,
                    SavedTensor::save(total_weight)?,
                )),
                ignore_index: self.ignore_index,
                reduction: self.reduction,
            }))
        } else {
            None
        };
        Ok(vec![Some(Tensor::from_buffer_with_grad(
            grad_buf,
            self.input_shape.clone(),
            self.input_dtype,
            grad_fn,
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Linear adjoint backward node for `NllLossBackward` so `create_graph = true` differentiates
/// through `grad_output` to arbitrary order.
struct NllLossAdjointBackward {
    state: SavedSlot<(Tensor, SavedTensor, Option<SavedTensor>, SavedTensor)>,
    ignore_index: i64,
    reduction: LossReduction,
}

impl GradNode for NllLossAdjointBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(g, _, _, _)| vec![g.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_of_grad_in: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (grad_out_in, saved_target, saved_weight, saved_tw) = self.state.get()?;
        if !grad_out_in.requires_grad() {
            return Ok(vec![None]);
        }
        let target = saved_target.check_and_get()?;
        let weight = match &saved_weight {
            Some(sw) => Some(sw.check_and_get()?),
            None => None,
        };
        let total_weight = saved_tw.check_and_get()?;
        let gg = if self.reduction == LossReduction::Mean
            && grad_of_grad_in.device() != Device::Meta
            && no_grad(|| total_weight.to_f64_vec())?
                .first()
                .copied()
                .unwrap_or(0.0)
                == 0.0
        {
            Tensor::zeros_like(&grad_out_in)?
        } else {
            nll_loss(
                grad_of_grad_in,
                target,
                weight,
                self.ignore_index,
                self.reduction,
            )?
        };
        Ok(vec![Some(gg)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct CtcLossBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor, SavedTensor, SavedTensor)>,
    input_lengths: Vec<usize>,
    target_lengths: Vec<usize>,
    blank: usize,
    zero_infinity: bool,
}

impl GradNode for CtcLossBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(lp, _, _, _, _)| vec![lp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (lp_orig, saved_lp, saved_targets, saved_nll, saved_alpha) = self.state.get()?;
        if !lp_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let lp = saved_lp.check_and_get()?;
        let targets = saved_targets.check_and_get()?;
        let raw_nll = saved_nll.check_and_get()?;
        let log_alpha = saved_alpha.check_and_get()?;

        let grad_buf = Tensor::with_views(&[grad_output, lp, targets, raw_nll, log_alpha], |v| {
            fire_backend::run_ctc_loss_backward(
                v[0],
                v[1],
                v[2],
                v[3],
                v[4],
                &self.input_lengths,
                &self.target_lengths,
                self.blank,
                self.zero_infinity,
            )
        })?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && grad_output.requires_grad()
        {
            Some(Arc::new(CtcLossAdjointBackward {
                state: SavedSlot::new((
                    grad_output.clone(),
                    SavedTensor::save(lp)?,
                    SavedTensor::save(targets)?,
                    SavedTensor::save(raw_nll)?,
                    SavedTensor::save(log_alpha)?,
                )),
                input_lengths: self.input_lengths.clone(),
                target_lengths: self.target_lengths.clone(),
                blank: self.blank,
                zero_infinity: self.zero_infinity,
            }))
        } else {
            None
        };
        Ok(vec![Some(Tensor::from_buffer_with_grad(
            grad_buf,
            lp.shape().clone(),
            lp.dtype(),
            grad_fn,
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Linear adjoint backward node for `CtcLossBackward` so `create_graph = true` differentiates
/// through `grad_output` cleanly.
struct CtcLossAdjointBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor, SavedTensor, SavedTensor)>,
    input_lengths: Vec<usize>,
    target_lengths: Vec<usize>,
    blank: usize,
    zero_infinity: bool,
}

impl GradNode for CtcLossAdjointBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(g, _, _, _, _)| vec![g.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_of_grad_in: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (grad_out_in, saved_lp, saved_targets, saved_nll, saved_alpha) = self.state.get()?;
        if !grad_out_in.requires_grad() {
            return Ok(vec![None]);
        }
        let lp = saved_lp.check_and_get()?;
        let targets = saved_targets.check_and_get()?;
        let raw_nll = saved_nll.check_and_get()?;
        let log_alpha = saved_alpha.check_and_get()?;

        let ones = Tensor::ones(
            grad_out_in.dims(),
            grad_out_in.dtype(),
            grad_out_in.device(),
        )?;
        let unit_grad_buf = Tensor::with_views(&[&ones, lp, targets, raw_nll, log_alpha], |v| {
            fire_backend::run_ctc_loss_backward(
                v[0],
                v[1],
                v[2],
                v[3],
                v[4],
                &self.input_lengths,
                &self.target_lengths,
                self.blank,
                self.zero_infinity,
            )
        })?;
        let unit_grad = Tensor::from_storage_buffer(unit_grad_buf, lp.shape().clone(), lp.dtype());
        let gg = grad_of_grad_in.mul(&unit_grad)?.sum_dims(&[0, 2], false)?;
        Ok(vec![Some(gg)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

fn ctc_loss_raw_batched(
    log_probs_3d: &Tensor,
    targets: &Tensor,
    input_lengths: &[usize],
    target_lengths: &[usize],
    blank: usize,
    zero_infinity: bool,
) -> FireResult<Tensor> {
    let batch = log_probs_3d.dims()[1];
    let (loss_buf, raw_nll_buf, alpha_buf, alpha_shape, aux_dtype) =
        Tensor::with_two_views(log_probs_3d, targets, |vlp, vt| {
            fire_backend::run_ctc_loss(vlp, vt, input_lengths, target_lengths, blank, zero_infinity)
        })?;
    let raw_nll_tensor = Tensor::from_storage_buffer(raw_nll_buf, Shape::new(&[batch]), aux_dtype);
    let alpha_tensor = Tensor::from_storage_buffer(alpha_buf, alpha_shape, aux_dtype);

    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && log_probs_3d.requires_grad() {
        Some(Arc::new(CtcLossBackward {
            state: SavedSlot::new((
                log_probs_3d.clone(),
                SavedTensor::save(log_probs_3d)?,
                SavedTensor::save(targets)?,
                SavedTensor::save(&raw_nll_tensor)?,
                SavedTensor::save(&alpha_tensor)?,
            )),
            input_lengths: input_lengths.to_vec(),
            target_lengths: target_lengths.to_vec(),
            blank,
            zero_infinity,
        }))
    } else {
        None
    };

    Ok(Tensor::from_buffer_with_grad(
        loss_buf,
        Shape::new(&[batch]),
        log_probs_3d.dtype(),
        grad_fn,
    ))
}

fn encode_f64_slice_tensor(
    vals: &[f64],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    if device == Device::Meta {
        return Tensor::zeros(shape, dtype, Device::Meta);
    }
    let byte_len = vals.len().checked_mul(dtype.byte_size()).ok_or_else(|| {
        FireError::InvalidArgument("encode_f64_slice_tensor: byte overflow".into())
    })?;
    let mut bytes = Vec::with_capacity(byte_len);
    for &v in vals {
        push_f64(&mut bytes, v, dtype);
    }
    Tensor::from_bytes(&bytes, shape, dtype, device)
}

/// Negative log-likelihood loss supporting 1D `[C]`, 2D `[N, C]`, and N-D `[N, C, d1, ...]`
/// log-probabilities with `I32`/`I64` class targets, optional class `weight [C]`, and `ignore_index`.
///
/// With `LossReduction::Mean`, divides the weighted loss sum by the exact sum of weights of
/// non-ignored elements (matching PyTorch `ATen/native/LossNLL.cpp`).
pub fn nll_loss(
    input: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    ignore_index: i64,
    reduction: LossReduction,
) -> FireResult<Tensor> {
    reject_batch_mean(reduction, "nll_loss")?;
    validate_same_device("nll_loss", input, target)?;
    validate_float_dtype("nll_loss", input)?;
    if !matches!(target.dtype(), DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "nll_loss: target must be I32 or I64, got {}",
            target.dtype()
        )));
    }
    if let Some(w) = weight {
        validate_same_device("nll_loss", input, w)?;
        validate_same_dtype("nll_loss", input, w)?;
    }

    let (out_shape, loss_buf, tw_buf, tw_dtype) = match weight {
        Some(w) => Tensor::with_three_views(input, target, w, |vx, vt, vw| {
            fire_backend::run_nll_loss(vx, vt, Some(vw), ignore_index, reduction)
        })?,
        None => Tensor::with_two_views(input, target, |vx, vt| {
            fire_backend::run_nll_loss(vx, vt, None, ignore_index, reduction)
        })?,
    };

    let tw_tensor = Tensor::from_storage_buffer(tw_buf, Shape::new(&[]), tw_dtype);
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && input.requires_grad() {
        let saved_weight = weight.map(SavedTensor::save).transpose()?;
        Some(Arc::new(NllLossBackward {
            state: SavedSlot::new((
                input.clone(),
                SavedTensor::save(target)?,
                saved_weight,
                SavedTensor::save(&tw_tensor)?,
            )),
            input_shape: input.shape().clone(),
            input_dtype: input.dtype(),
            ignore_index,
            reduction,
        }))
    } else {
        None
    };

    Ok(Tensor::from_buffer_with_grad(
        loss_buf,
        out_shape,
        input.dtype(),
        grad_fn,
    ))
}

/// Cosine embedding loss matching PyTorch `Loss.cpp` (`eps = 1e-12`).
///
/// Accepts `[N, D]` inputs with `[N]` targets `y` or `[D]` inputs with 0-D target `y`,
/// where `y == 1` yields `1 - cos(x1, x2)` and `y == -1` yields `max(0, cos(x1, x2) - margin)`.
pub fn cosine_embedding_loss(
    x1: &Tensor,
    x2: &Tensor,
    y: &Tensor,
    margin: f64,
    reduction: LossReduction,
) -> FireResult<Tensor> {
    reject_batch_mean(reduction, "cosine_embedding_loss")?;
    validate_same_device("cosine_embedding_loss", x1, x2)?;
    validate_same_device("cosine_embedding_loss", x1, y)?;
    validate_same_dtype("cosine_embedding_loss", x1, x2)?;
    validate_float_dtype("cosine_embedding_loss", x1)?;
    if !(y.dtype().is_integer() || y.dtype().is_floating_point()) {
        return Err(FireError::DTypeMismatch(format!(
            "cosine_embedding_loss: target y must be numeric, got {}",
            y.dtype()
        )));
    }
    if x1.shape() != x2.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "cosine_embedding_loss: x1 shape {} does not match x2 shape {}",
            x1.shape(),
            x2.shape()
        )));
    }
    let sum_dim: isize = match y.rank() {
        0 => {
            if x1.rank() != 1 {
                return Err(FireError::ShapeMismatch(format!(
                    "cosine_embedding_loss: 0D target expects 1D inputs, got {}",
                    x1.shape()
                )));
            }
            0
        }
        1 => {
            if x1.rank() != 2 || x1.dims()[0] != y.dims()[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "cosine_embedding_loss: 1D target {} expects 2D inputs [N, D], got {}",
                    y.shape(),
                    x1.shape()
                )));
            }
            1
        }
        r => {
            return Err(FireError::ShapeMismatch(format!(
                "cosine_embedding_loss: expected 0D or 1D target, got {r}D ({})",
                y.shape()
            )));
        }
    };

    let prod_sum = x1.mul(x2)?.sum_dim(sum_dim, false)?;
    let eps = scalar_const_f64_like(LOSS_EPSILON, &prod_sum)?;
    let mag_sq1 = x1.mul(x1)?.sum_dim(sum_dim, false)?.add(&eps)?;
    let mag_sq2 = x2.mul(x2)?.sum_dim(sum_dim, false)?.add(&eps)?;
    let denom = mag_sq1.mul(&mag_sq2)?.sqrt()?;
    let cos = prod_sum.div(&denom)?;

    let one = scalar_const_f64_like(1.0, &cos)?;
    let margin_t = scalar_const_f64_like(margin, &cos)?;
    let pos = one.sub(&cos)?;
    let neg = cos.sub(&margin_t)?.clamp(Some(0.0), None)?;
    let zeros = Tensor::zeros_like(&cos)?;

    let y_f = no_grad(|| y.to_dtype(cos.dtype()))?;
    let out_pos = Tensor::where_cond(&y_f.eq_scalar(1.0)?, &pos, &zeros)?;
    let out_neg = Tensor::where_cond(&y_f.eq_scalar(-1.0)?, &neg, &zeros)?;
    let unreduced = out_pos.add(&out_neg)?;
    apply_reduction(unreduced, reduction, "cosine_embedding_loss")
}

/// Connectionist Temporal Classification (CTC) loss matching PyTorch `ATen/native/LossCTC.cpp`.
///
/// - `log_probs`: `[T, N, C]` (batched) or `[T, C]` (unbatched).
/// - `targets`: `I32`/`I64` tensor of shape `[sum(target_lengths)]` (concatenated) or `[N, S]` (padded).
/// - `reduction`:
///   - `Mean`: `mean_b(loss[b] / max(target_lengths[b], 1))` (exact PyTorch CTC mean normalization).
///   - `Sum`: `sum_b(loss[b])`.
///   - `None`: `[N]` for 3D `log_probs`, or 0-D scalar `[]` for 2D `log_probs`.
/// - `zero_infinity`: replaces `+inf` losses and corresponding gradients with `0.0`.
pub fn ctc_loss(
    log_probs: &Tensor,
    targets: &Tensor,
    input_lengths: &[usize],
    target_lengths: &[usize],
    blank: usize,
    reduction: LossReduction,
    zero_infinity: bool,
) -> FireResult<Tensor> {
    reject_batch_mean(reduction, "ctc_loss")?;
    validate_same_device("ctc_loss", log_probs, targets)?;
    validate_float_dtype("ctc_loss", log_probs)?;
    if !matches!(targets.dtype(), DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "ctc_loss: targets must be I32 or I64, got {}",
            targets.dtype()
        )));
    }
    let (is_batched, lp_3d) = match log_probs.rank() {
        3 => (true, log_probs.clone()),
        2 => (false, log_probs.unsqueeze(1)?),
        r => {
            return Err(FireError::ShapeMismatch(format!(
                "ctc_loss: log_probs must be 2D [T, C] or 3D [T, N, C], got {r}D ({})",
                log_probs.shape()
            )));
        }
    };

    let per_batch = ctc_loss_raw_batched(
        &lp_3d,
        targets,
        input_lengths,
        target_lengths,
        blank,
        zero_infinity,
    )?;

    match reduction {
        LossReduction::Mean => {
            let clamped: Vec<f64> = target_lengths.iter().map(|&tl| tl.max(1) as f64).collect();
            let tl_t = encode_f64_slice_tensor(
                &clamped,
                &[clamped.len()],
                log_probs.dtype(),
                log_probs.device(),
            )?;
            per_batch.div(&tl_t)?.mean_dims(&[], false)
        }
        LossReduction::Sum => per_batch.sum_dims(&[], false),
        LossReduction::None => {
            if is_batched {
                Ok(per_batch)
            } else {
                per_batch.reshape(&[])
            }
        }
        LossReduction::BatchMean => Err(FireError::InvalidArgument(
            "ctc_loss: LossReduction::BatchMean is only supported by kl_div".into(),
        )),
    }
}
