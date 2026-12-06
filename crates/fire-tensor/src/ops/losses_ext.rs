//! Differentiable extended loss functions matching PyTorch 2.14.1 (`ATen/native/{Loss,LossNLL,LossCTC}.cpp`):
//! `mse_loss`, `l1_loss`, `smooth_l1_loss`, `huber_loss`, `binary_cross_entropy_with_logits`,
//! `binary_cross_entropy`, `nll_loss`, `kl_div`, `cosine_embedding_loss`, and `ctc_loss`.

use std::sync::Arc;

use fire_backend::PointwiseLossOp;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::activations::logsigmoid;
use crate::ops::compare::push_f64;
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

pub use fire_backend::LossReduction;

/// Exact PyTorch `Loss.cpp` `EPSILON` used in `cosine_embedding_loss` and `binary_cross_entropy_backward`.
const LOSS_EPSILON: f64 = 1e-12;

fn reject_batch_mean(reduction: LossReduction, op: &str) -> FireResult<()> {
    if reduction == LossReduction::BatchMean {
        return Err(FireError::InvalidArgument(format!(
            "{op}: LossReduction::BatchMean is only supported by kl_div"
        )));
    }
    Ok(())
}

fn apply_reduction(loss: Tensor, reduction: LossReduction, op: &str) -> FireResult<Tensor> {
    match reduction {
        LossReduction::None => Ok(loss),
        LossReduction::Sum => loss.sum_dims(&[], false),
        LossReduction::Mean => loss.mean_dims(&[], false),
        LossReduction::BatchMean => Err(FireError::InvalidArgument(format!(
            "{op}: LossReduction::BatchMean is only supported by kl_div"
        ))),
    }
}

// ============================================================================
// Backward Nodes (`SavedSlot` + `release_variables()`)
// ============================================================================

struct PointwiseLossBackward {
    op: PointwiseLossOp,
    param: f64,
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for PointwiseLossBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, t, _, _)| vec![x.clone(), t.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, t_orig, saved_x, saved_t) = self.state.get()?;
        let need_x = x_orig.requires_grad();
        let need_t = t_orig.requires_grad();
        if !need_x && !need_t {
            return Ok(vec![None, None]);
        }
        let x = saved_x.check_and_get()?;
        let t = saved_t.check_and_get()?;

        if is_grad_enabled() {
            let (raw_gx, raw_gt) = match self.op {
                PointwiseLossOp::SmoothL1 => {
                    let diff = x.sub(t)?;
                    let beta = scalar_const_f64_like(self.param, x)?;
                    let mid = grad_output.mul(&diff)?.div(&beta)?;
                    let ge = Tensor::where_cond(&diff.ge_scalar(self.param)?, grad_output, &mid)?;
                    let gx = Tensor::where_cond(
                        &diff.le_scalar(-self.param)?,
                        &grad_output.neg()?,
                        &ge,
                    )?;
                    let gt = need_t.then(|| gx.neg()).transpose()?;
                    (need_x.then_some(gx), gt)
                }
                PointwiseLossOp::Huber => {
                    let diff = x.sub(t)?;
                    let delta = scalar_const_f64_like(self.param, x)?;
                    let gd = grad_output.mul(&delta)?;
                    let mid = grad_output.mul(&diff)?;
                    let ge = Tensor::where_cond(&diff.ge_scalar(self.param)?, &gd, &mid)?;
                    let gx = Tensor::where_cond(&diff.le_scalar(-self.param)?, &gd.neg()?, &ge)?;
                    let gt = need_t.then(|| gx.neg()).transpose()?;
                    (need_x.then_some(gx), gt)
                }
                PointwiseLossOp::BinaryCrossEntropy => {
                    let one = scalar_const_f64_like(1.0, x)?;
                    let gx = if need_x {
                        let denom = one.sub(x)?.mul(x)?.clamp(Some(LOSS_EPSILON), None)?;
                        Some(grad_output.mul(&x.sub(t)?)?.div(&denom)?)
                    } else {
                        None
                    };
                    let gt = if need_t {
                        let log_p = x.log()?.clamp(Some(-100.0), None)?;
                        let log_1mp = x.neg()?.log1p()?.clamp(Some(-100.0), None)?;
                        Some(grad_output.mul(&log_1mp.sub(&log_p)?)?)
                    } else {
                        None
                    };
                    (gx, gt)
                }
                PointwiseLossOp::KlDiv => {
                    let is_zero = t.eq_scalar(0.0)?;
                    let zero = Tensor::zeros_like(grad_output)?;
                    let gx = if need_x {
                        Some(Tensor::where_cond(
                            &is_zero,
                            &zero,
                            &grad_output.neg()?.mul(t)?,
                        )?)
                    } else {
                        None
                    };
                    let gt = if need_t {
                        let safe_t = Tensor::where_cond(&is_zero, &Tensor::ones_like(t)?, t)?;
                        let one = scalar_const_f64_like(1.0, x)?;
                        let raw = grad_output.mul(&safe_t.log()?.add(&one)?.sub(x)?)?;
                        Some(Tensor::where_cond(&is_zero, &zero, &raw)?)
                    } else {
                        None
                    };
                    (gx, gt)
                }
                PointwiseLossOp::KlDivLogTarget => {
                    let et = t.exp()?;
                    let gx = if need_x {
                        Some(grad_output.neg()?.mul(&et)?)
                    } else {
                        None
                    };
                    let gt = if need_t {
                        let one = scalar_const_f64_like(1.0, x)?;
                        Some(grad_output.mul(&et)?.mul(&t.sub(x)?.add(&one)?)?)
                    } else {
                        None
                    };
                    (gx, gt)
                }
            };
            let gx = raw_gx
                .map(|g| reduce_grad_to_shape(&g, x_orig.shape()))
                .transpose()?;
            let gt = raw_gt
                .map(|g| reduce_grad_to_shape(&g, t_orig.shape()))
                .transpose()?;
            return Ok(vec![gx, gt]);
        }

        let (gx_buf, gt_buf) = Tensor::with_three_views(grad_output, x, t, |vg, vx, vt| {
            fire_backend::run_pointwise_loss_elem_backward(
                self.op, vg, vx, vt, self.param, need_x, need_t,
            )
        })?;
        let gx = match gx_buf {
            Some(buf) => {
                let full = Tensor::from_storage_buffer(buf, x.shape().clone(), x.dtype());
                Some(reduce_grad_to_shape(&full, x_orig.shape())?)
            }
            None => None,
        };
        let gt = match gt_buf {
            Some(buf) => {
                let full = Tensor::from_storage_buffer(buf, t.shape().clone(), t.dtype());
                Some(reduce_grad_to_shape(&full, t_orig.shape())?)
            }
            None => None,
        };
        Ok(vec![gx, gt])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

fn pointwise_loss_elem(
    op: PointwiseLossOp,
    input: &Tensor,
    target: &Tensor,
    param: f64,
    op_name: &str,
) -> FireResult<Tensor> {
    validate_same_device(op_name, input, target)?;
    validate_same_dtype(op_name, input, target)?;
    validate_float_dtype(op_name, input)?;
    let out_shape = Shape::broadcast(input.shape(), target.shape())?;
    let x_exp = if input.shape() == &out_shape {
        input.clone()
    } else {
        input.expand(out_shape.dims())?
    };
    let t_exp = if target.shape() == &out_shape {
        target.clone()
    } else {
        target.expand(out_shape.dims())?
    };
    let out_buf = Tensor::with_two_views(&x_exp, &t_exp, |vx, vt| {
        fire_backend::run_pointwise_loss_elem(op, vx, vt, param)
    })?;
    let need_grad = is_grad_enabled() && (input.requires_grad() || target.requires_grad());
    let grad_fn: Option<Arc<dyn GradNode>> = if need_grad {
        Some(Arc::new(PointwiseLossBackward {
            op,
            param,
            state: SavedSlot::new((
                input.clone(),
                target.clone(),
                SavedTensor::save(&x_exp)?,
                SavedTensor::save(&t_exp)?,
            )),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        out_shape,
        input.dtype(),
        grad_fn,
    ))
}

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

// ============================================================================
// Public Extended Loss Functions
// ============================================================================

/// Mean Squared Error loss: `(input - target)^2` reduced according to `reduction`.
pub fn mse_loss(input: &Tensor, target: &Tensor, reduction: LossReduction) -> FireResult<Tensor> {
    reject_batch_mean(reduction, "mse_loss")?;
    validate_same_device("mse_loss", input, target)?;
    validate_same_dtype("mse_loss", input, target)?;
    validate_float_dtype("mse_loss", input)?;
    let unreduced = input.sub(target)?.square()?;
    apply_reduction(unreduced, reduction, "mse_loss")
}

/// Mean Absolute Error (L1) loss: `|input - target|` reduced according to `reduction`.
pub fn l1_loss(input: &Tensor, target: &Tensor, reduction: LossReduction) -> FireResult<Tensor> {
    reject_batch_mean(reduction, "l1_loss")?;
    validate_same_device("l1_loss", input, target)?;
    validate_same_dtype("l1_loss", input, target)?;
    validate_float_dtype("l1_loss", input)?;
    let unreduced = input.sub(target)?.abs()?;
    apply_reduction(unreduced, reduction, "l1_loss")
}

/// Smooth L1 loss matching `torch.nn.functional.smooth_l1_loss`.
///
/// Rejects `beta < 0.0` (or `NaN`) with `FireError::InvalidArgument`. When `beta == 0.0`,
/// matches `l1_loss` exactly.
pub fn smooth_l1_loss(
    input: &Tensor,
    target: &Tensor,
    beta: f64,
    reduction: LossReduction,
) -> FireResult<Tensor> {
    reject_batch_mean(reduction, "smooth_l1_loss")?;
    if beta.is_nan() || beta < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "smooth_l1_loss: beta must be >= 0.0, got {beta}"
        )));
    }
    if beta == 0.0 {
        return l1_loss(input, target, reduction);
    }
    let unreduced = pointwise_loss_elem(
        PointwiseLossOp::SmoothL1,
        input,
        target,
        beta,
        "smooth_l1_loss",
    )?;
    apply_reduction(unreduced, reduction, "smooth_l1_loss")
}

/// Huber loss matching `torch.nn.functional.huber_loss`:
/// `0.5 * d^2` if `|d| < delta`, else `delta * (|d| - 0.5 * delta)`.
///
/// Rejects `delta <= 0.0` (or `NaN`) with `FireError::InvalidArgument`.
pub fn huber_loss(
    input: &Tensor,
    target: &Tensor,
    delta: f64,
    reduction: LossReduction,
) -> FireResult<Tensor> {
    reject_batch_mean(reduction, "huber_loss")?;
    if delta.is_nan() || delta <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "huber_loss: delta must be > 0.0, got {delta}"
        )));
    }
    let unreduced =
        pointwise_loss_elem(PointwiseLossOp::Huber, input, target, delta, "huber_loss")?;
    apply_reduction(unreduced, reduction, "huber_loss")
}

/// Binary cross-entropy with logits matching PyTorch's numerically stable formula:
/// `loss = (1 - target) * x + log_weight * (log(exp(-max_val) + exp(-x - max_val)) + max_val)`,
/// where `max_val = max(-x, 0)` and `log_weight = (pos_weight - 1) * target + 1` (or `1` if `None`).
pub fn binary_cross_entropy_with_logits(
    input: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    pos_weight: Option<&Tensor>,
    reduction: LossReduction,
) -> FireResult<Tensor> {
    reject_batch_mean(reduction, "binary_cross_entropy_with_logits")?;
    validate_same_device("binary_cross_entropy_with_logits", input, target)?;
    validate_same_dtype("binary_cross_entropy_with_logits", input, target)?;
    validate_float_dtype("binary_cross_entropy_with_logits", input)?;
    if let Some(w) = weight {
        validate_same_device("binary_cross_entropy_with_logits", input, w)?;
        validate_same_dtype("binary_cross_entropy_with_logits", input, w)?;
    }
    if let Some(pw) = pos_weight {
        validate_same_device("binary_cross_entropy_with_logits", input, pw)?;
        validate_same_dtype("binary_cross_entropy_with_logits", input, pw)?;
    }

    let one = scalar_const_f64_like(1.0, input)?;
    // -logsigmoid(x) == max(-x, 0) + log(exp(-max(-x, 0)) + exp(-x - max(-x, 0))) identically.
    let mut ls = logsigmoid(input)?;
    if let Some(pw) = pos_weight {
        let log_weight = pw.sub(&one)?.mul(target)?.add(&one)?;
        ls = ls.mul(&log_weight)?;
    }
    let mut loss = one.sub(target)?.mul(input)?.sub(&ls)?;
    if let Some(w) = weight {
        loss = loss.mul(w)?;
    }
    apply_reduction(loss, reduction, "binary_cross_entropy_with_logits")
}

/// Binary cross-entropy over probabilities in `[0, 1]` matching PyTorch `Loss.cpp`
/// with exact `-100.0` clamping on `log(p)` and `log(1 - p)`.
pub fn binary_cross_entropy(
    input: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: LossReduction,
) -> FireResult<Tensor> {
    reject_batch_mean(reduction, "binary_cross_entropy")?;
    if let Some(w) = weight {
        validate_same_device("binary_cross_entropy", input, w)?;
        validate_same_dtype("binary_cross_entropy", input, w)?;
    }
    let mut loss = pointwise_loss_elem(
        PointwiseLossOp::BinaryCrossEntropy,
        input,
        target,
        0.0,
        "binary_cross_entropy",
    )?;
    if let Some(w) = weight {
        loss = loss.mul(w)?;
    }
    apply_reduction(loss, reduction, "binary_cross_entropy")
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

/// Kullback-Leibler divergence loss matching PyTorch `F.kl_div`.
///
/// - `!log_target`: `target * (log(target) - input)` with `0.0` when `target == 0.0` (`NaN` for `target < 0.0`).
/// - `log_target`: `exp(target) * (target - input)`.
/// - `LossReduction::BatchMean`: divides the total sum by `input.dims()[0]`.
pub fn kl_div(
    input: &Tensor,
    target: &Tensor,
    reduction: LossReduction,
    log_target: bool,
) -> FireResult<Tensor> {
    if reduction == LossReduction::BatchMean && input.rank() == 0 {
        return Err(FireError::InvalidArgument(
            "kl_div: LossReduction::BatchMean requires input rank >= 1".into(),
        ));
    }
    let op = if log_target {
        PointwiseLossOp::KlDivLogTarget
    } else {
        PointwiseLossOp::KlDiv
    };
    let unreduced = pointwise_loss_elem(op, input, target, 0.0, "kl_div")?;
    match reduction {
        LossReduction::None => Ok(unreduced),
        LossReduction::Sum => unreduced.sum_dims(&[], false),
        LossReduction::Mean => unreduced.mean_dims(&[], false),
        LossReduction::BatchMean => {
            let sum = unreduced.sum_dims(&[], false)?;
            let batch_size = scalar_const_f64_like(input.dims()[0] as f64, &sum)?;
            sum.div(&batch_size)
        }
    }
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

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::grad_ext;
    use crate::ops::gradcheck::{gradcheck, GradcheckConfig};

    fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a:.12}, expected {b:.12} (diff={:.3e}, tol={tol:.3e})",
                (a - b).abs()
            );
        }
    }

    fn assert_close_f32(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn regression_losses_forward_and_gradcheck() -> FireResult<()> {
        let cfg = GradcheckConfig::default();
        let x = Tensor::from_f64(&[-2.3, -0.4, 0.25, 1.9], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let t = Tensor::from_f64(&[0.2, -0.1, -0.5, 0.3], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);

        // MSE forward parity + gradcheck
        let exp_mse = [
            (-2.5_f64).powi(2),
            (-0.3_f64).powi(2),
            0.75_f64.powi(2),
            1.6_f64.powi(2),
        ];
        assert_close_f64(
            "mse.none",
            &mse_loss(&x, &t, LossReduction::None)?.to_f64_vec()?,
            &exp_mse,
            1e-12,
        );
        assert_close_f64(
            "mse.mean",
            &mse_loss(&x, &t, LossReduction::Mean)?.to_f64_vec()?,
            &[exp_mse.iter().sum::<f64>() / 4.0],
            1e-12,
        );
        assert_close_f64(
            "mse.sum",
            &mse_loss(&x, &t, LossReduction::Sum)?.to_f64_vec()?,
            &[exp_mse.iter().sum::<f64>()],
            1e-12,
        );
        gradcheck(
            |xs| mse_loss(&xs[0], &xs[1], LossReduction::Mean),
            &[&x, &t],
            cfg,
        )?;
        gradcheck(
            |xs| mse_loss(&xs[0], &xs[1], LossReduction::None),
            &[&x, &t],
            cfg,
        )?;

        // L1 forward parity + gradcheck
        let exp_l1 = [2.5, 0.3, 0.75, 1.6];
        assert_close_f64(
            "l1.none",
            &l1_loss(&x, &t, LossReduction::None)?.to_f64_vec()?,
            &exp_l1,
            1e-12,
        );
        gradcheck(
            |xs| l1_loss(&xs[0], &xs[1], LossReduction::Mean),
            &[&x, &t],
            cfg,
        )?;

        // Smooth L1 (beta = 0.0 == exact L1, and beta = 1.0)
        assert_close_f64(
            "smooth_l1.beta0",
            &smooth_l1_loss(&x, &t, 0.0, LossReduction::None)?.to_f64_vec()?,
            &exp_l1,
            1e-12,
        );
        let beta = 1.0;
        let exp_sl1: Vec<f64> = exp_l1
            .iter()
            .map(|&d| {
                if d < beta {
                    0.5 * d * d / beta
                } else {
                    d - 0.5 * beta
                }
            })
            .collect();
        assert_close_f64(
            "smooth_l1.beta1",
            &smooth_l1_loss(&x, &t, beta, LossReduction::None)?.to_f64_vec()?,
            &exp_sl1,
            1e-12,
        );
        gradcheck(
            |xs| smooth_l1_loss(&xs[0], &xs[1], 0.0, LossReduction::Mean),
            &[&x, &t],
            cfg,
        )?;
        gradcheck(
            |xs| smooth_l1_loss(&xs[0], &xs[1], 1.0, LossReduction::Mean),
            &[&x, &t],
            cfg,
        )?;
        gradcheck(
            |xs| smooth_l1_loss(&xs[0], &xs[1], 0.5, LossReduction::None),
            &[&x, &t],
            cfg,
        )?;

        // Huber loss (delta = 1.0)
        let delta = 1.0;
        let exp_huber: Vec<f64> = exp_l1
            .iter()
            .map(|&d| {
                if d < delta {
                    0.5 * d * d
                } else {
                    delta * (d - 0.5 * delta)
                }
            })
            .collect();
        assert_close_f64(
            "huber.delta1",
            &huber_loss(&x, &t, delta, LossReduction::None)?.to_f64_vec()?,
            &exp_huber,
            1e-12,
        );
        gradcheck(
            |xs| huber_loss(&xs[0], &xs[1], 1.0, LossReduction::Mean),
            &[&x, &t],
            cfg,
        )?;
        gradcheck(
            |xs| huber_loss(&xs[0], &xs[1], 0.6, LossReduction::Sum),
            &[&x, &t],
            cfg,
        )?;
        Ok(())
    }

    #[test]
    fn bce_and_bce_with_logits_parity_and_gradcheck() -> FireResult<()> {
        let cfg = GradcheckConfig::default();

        // BCE with logits stability at extreme logits + pos_weight + weight
        let extreme_x = Tensor::from_f64(&[-100.0, 100.0, 0.0], &[3], Device::Cpu)?;
        let extreme_t = Tensor::from_f64(&[0.0, 1.0, 1.0], &[3], Device::Cpu)?;
        let ext_loss = binary_cross_entropy_with_logits(
            &extreme_x,
            &extreme_t,
            None,
            None,
            LossReduction::None,
        )?
        .to_f64_vec()?;
        assert_close_f64(
            "bce_logits.extreme",
            &ext_loss,
            &[0.0, 0.0, 2.0_f64.ln()],
            1e-12,
        );

        let logits = Tensor::from_f64(&[-1.2, 0.5, 2.1, -0.3], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let tgt =
            Tensor::from_f64(&[0.2, 0.8, 1.0, 0.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let weight = Tensor::from_f64(&[1.5, 0.5], &[2], Device::Cpu)?;
        let pos_weight = Tensor::from_f64(&[2.0, 3.0], &[2], Device::Cpu)?;

        // Check exact prompt formula:
        // max_val = max(-x, 0), log_weight = (pw - 1)*t + 1,
        // loss = ((1 - t)*x + log_weight*(ln(exp(-max_val) + exp(-x - max_val)) + max_val)) * w
        let lv = logits.to_f64_vec()?;
        let tv = tgt.to_f64_vec()?;
        let wv = [1.5, 0.5, 1.5, 0.5];
        let pwv = [2.0, 3.0, 2.0, 3.0];
        let exp_bcel: Vec<f64> = (0..4)
            .map(|i| {
                let x = lv[i];
                let y = tv[i];
                let mv = (-x).max(0.0);
                let lw = (pwv[i] - 1.0) * y + 1.0;
                ((1.0 - y) * x + lw * (((-mv).exp() + (-x - mv).exp()).ln() + mv)) * wv[i]
            })
            .collect();
        let got_bcel = binary_cross_entropy_with_logits(
            &logits,
            &tgt,
            Some(&weight),
            Some(&pos_weight),
            LossReduction::None,
        )?
        .to_f64_vec()?;
        assert_close_f64("bce_logits.weighted", &got_bcel, &exp_bcel, 1e-12);
        gradcheck(
            |xs| {
                binary_cross_entropy_with_logits(
                    &xs[0],
                    &xs[1],
                    Some(&weight),
                    Some(&pos_weight),
                    LossReduction::Mean,
                )
            },
            &[&logits, &tgt],
            cfg,
        )?;

        // BCE boundary clamping (-100.0) at p = 0 and p = 1
        let bp = Tensor::from_f64(&[0.0, 1.0, 0.0, 1.0], &[4], Device::Cpu)?;
        let bt = Tensor::from_f64(&[0.0, 1.0, 1.0, 0.0], &[4], Device::Cpu)?;
        assert_close_f64(
            "bce.clamp100",
            &binary_cross_entropy(&bp, &bt, None, LossReduction::None)?.to_f64_vec()?,
            &[0.0, 0.0, 100.0, 100.0],
            1e-12,
        );

        let p = Tensor::from_f64(&[0.15, 0.45, 0.72, 0.88], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let t_in =
            Tensor::from_f64(&[0.2, 0.6, 0.8, 0.1], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |xs| binary_cross_entropy(&xs[0], &xs[1], Some(&weight), LossReduction::Mean),
            &[&p, &t_in],
            cfg,
        )?;
        Ok(())
    }

    #[test]
    fn nll_loss_1d_2d_nd_weighted_and_gradcheck() -> FireResult<()> {
        let cfg = GradcheckConfig::default();

        // 1D [C]
        let x1 = Tensor::from_f64(&[-1.2, -0.5, -2.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let t1 = Tensor::from_i64(&[1], &[], Device::Cpu)?;
        let w = Tensor::from_f64(&[0.5, 2.0, 1.5], &[3], Device::Cpu)?;
        assert_close_f64(
            "nll1d.weighted_sum",
            &nll_loss(&x1, &t1, Some(&w), -100, LossReduction::Sum)?.to_f64_vec()?,
            &[1.0],
            1e-12,
        );
        // Mean divides by weight[1] = 2.0 -> (-(-0.5) * 2.0) / 2.0 = 0.5
        assert_close_f64(
            "nll1d.weighted_mean",
            &nll_loss(&x1, &t1, Some(&w), -100, LossReduction::Mean)?.to_f64_vec()?,
            &[0.5],
            1e-12,
        );
        gradcheck(
            |xs| nll_loss(&xs[0], &t1, Some(&w), -100, LossReduction::Mean),
            &[&x1],
            cfg,
        )?;

        // 2D [N, C] with ignore_index and class weights (exact weighted mean)
        let x2 = Tensor::from_f64(
            &[-0.5, -1.0, -2.0, -1.5, -0.3, -2.5, -0.8, -1.2, -0.4],
            &[3, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let t2 = Tensor::from_i64(&[0, -100, 2], &[3], Device::Cpu)?;
        // non-ignored: (0, cls=0, w=0.5, loss=0.25), (2, cls=2, w=1.5, loss=0.6)
        // total_weight = 2.0, weighted_mean = 0.85 / 2.0 = 0.425
        assert_close_f64(
            "nll2d.weighted_mean",
            &nll_loss(&x2, &t2, Some(&w), -100, LossReduction::Mean)?.to_f64_vec()?,
            &[0.425],
            1e-12,
        );
        assert_close_f64(
            "nll2d.none",
            &nll_loss(&x2, &t2, Some(&w), -100, LossReduction::None)?.to_f64_vec()?,
            &[0.25, 0.0, 0.6],
            1e-12,
        );
        gradcheck(
            |xs| nll_loss(&xs[0], &t2, Some(&w), -100, LossReduction::Mean),
            &[&x2],
            cfg,
        )?;
        gradcheck(
            |xs| nll_loss(&xs[0], &t2, Some(&w), -100, LossReduction::None),
            &[&x2],
            cfg,
        )?;

        // 4D [N, C, H, W] with I32 target
        let x4 = Tensor::from_f64(
            &[
                -0.2, -0.5, -0.7, -0.9, // c=0
                -1.1, -0.3, -0.4, -1.2, // c=1
                -0.8, -1.5, -0.1, -0.6, // c=2
            ],
            &[1, 3, 2, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let t4 = Tensor::from_i32(&[0, 1, 2, -100], &[1, 2, 2], Device::Cpu)?;
        let out4 = nll_loss(&x4, &t4, Some(&w), -100, LossReduction::None)?;
        assert_eq!(out4.dims(), &[1, 2, 2]);
        assert_close_f64(
            "nll4d.none",
            &out4.to_f64_vec()?,
            &[0.1, 0.6, 0.15, 0.0],
            1e-12,
        );
        gradcheck(
            |xs| nll_loss(&xs[0], &t4, Some(&w), -100, LossReduction::Mean),
            &[&x4],
            cfg,
        )?;
        Ok(())
    }

    #[test]
    fn kl_div_and_cosine_embedding_parity_and_gradcheck() -> FireResult<()> {
        let cfg = GradcheckConfig::default();

        // kl_div (!log_target, target == 0.0 -> 0.0)
        let inp = Tensor::from_f64(&[-1.0, -0.5, -2.0, -0.8], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let tgt_zero = Tensor::from_f64(&[0.0, 0.5, 0.0, 0.5], &[2, 2], Device::Cpu)?;
        let exp_kl = [
            0.0,
            0.5 * (0.5_f64.ln() - (-0.5)),
            0.0,
            0.5 * (0.5_f64.ln() - (-0.8)),
        ];
        assert_close_f64(
            "kl_div.none",
            &kl_div(&inp, &tgt_zero, LossReduction::None, false)?.to_f64_vec()?,
            &exp_kl,
            1e-12,
        );
        // BatchMean divides sum by input.dims()[0] == 2
        assert_close_f64(
            "kl_div.batchmean",
            &kl_div(&inp, &tgt_zero, LossReduction::BatchMean, false)?.to_f64_vec()?,
            &[exp_kl.iter().sum::<f64>() / 2.0],
            1e-12,
        );

        let tgt_pos =
            Tensor::from_f64(&[0.2, 0.8, 0.6, 0.4], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |xs| kl_div(&xs[0], &xs[1], LossReduction::BatchMean, false),
            &[&inp, &tgt_pos],
            cfg,
        )?;
        gradcheck(
            |xs| kl_div(&xs[0], &xs[1], LossReduction::Mean, true),
            &[&inp, &tgt_pos],
            cfg,
        )?;
        gradcheck(
            |xs| kl_div(&xs[0], &xs[1], LossReduction::None, false),
            &[&inp, &tgt_pos],
            cfg,
        )?;

        // cosine_embedding_loss (2D [N, D] and 1D [D])
        let x1 = Tensor::from_f64(&[1.0, 2.0, -1.0, 0.5, 0.3, 1.2], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let x2 = Tensor::from_f64(&[0.8, 1.5, -0.4, 1.0, 0.4, 0.9], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let y = Tensor::from_i64(&[1, -1], &[2], Device::Cpu)?;
        gradcheck(
            |xs| cosine_embedding_loss(&xs[0], &xs[1], &y, 0.2, LossReduction::Mean),
            &[&x1, &x2],
            cfg,
        )?;
        gradcheck(
            |xs| cosine_embedding_loss(&xs[0], &xs[1], &y, 0.2, LossReduction::None),
            &[&x1, &x2],
            cfg,
        )?;

        let v1 = Tensor::from_f64(&[1.0, 2.0, -0.5], &[3], Device::Cpu)?.with_requires_grad(true);
        let v2 = Tensor::from_f64(&[0.5, -1.0, 0.7], &[3], Device::Cpu)?.with_requires_grad(true);
        let y0 = Tensor::from_i64(&[1], &[], Device::Cpu)?;
        gradcheck(
            |xs| cosine_embedding_loss(&xs[0], &xs[1], &y0, 0.0, LossReduction::Sum),
            &[&v1, &v2],
            cfg,
        )?;
        Ok(())
    }

    #[test]
    fn ctc_loss_exact_dp_and_gradcheck() -> FireResult<()> {
        let cfg = GradcheckConfig::default();

        // Analytic check: T=2, N=1, C=3 (blank=0), target=[1], valid paths:
        // (0, 1), (1, 0), (1, 1) -> Z = p0(0)*p1(1) + p0(1)*p1(0) + p0(1)*p1(1)
        let raw_logits =
            Tensor::from_f64(&[0.2, 0.7, -0.4, 0.5, -0.1, 0.3], &[2, 1, 3], Device::Cpu)?
                .with_requires_grad(true);
        let targets_1d = Tensor::from_i64(&[1], &[1], Device::Cpu)?;
        let lp = raw_logits.log_softmax(-1)?;
        let lp_v = lp.to_f64_vec()?;
        let p00 = lp_v[0].exp();
        let p01 = lp_v[1].exp();
        let p10 = lp_v[3].exp();
        let p11 = lp_v[4].exp();
        let expected_nll = -(p00 * p11 + p01 * p10 + p01 * p11).ln();

        let got = ctc_loss(&lp, &targets_1d, &[2], &[1], 0, LossReduction::None, false)?;
        assert_close_f64("ctc.analytic", &got.to_f64_vec()?, &[expected_nll], 1e-12);

        // Gradcheck through log_softmax (simplex-normalized log_probs, matching PyTorch CTC gradcheck)
        gradcheck(
            |xs| {
                let lp = xs[0].log_softmax(-1)?;
                ctc_loss(&lp, &targets_1d, &[2], &[1], 0, LossReduction::Mean, false)
            },
            &[&raw_logits],
            cfg,
        )?;

        // Batched T=5, N=2, C=4 with repeated target labels [1, 1] (forces blank between repeats!)
        // and 2D padded targets [2, 2]
        let batched_logits = Tensor::from_f64(
            &(0..40)
                .map(|i| ((i as f64) * 0.37).sin() * 0.8)
                .collect::<Vec<_>>(),
            &[5, 2, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let targets_2d = Tensor::from_i32(&[1, 1, 2, 0], &[2, 2], Device::Cpu)?;
        gradcheck(
            |xs| {
                let lp = xs[0].log_softmax(-1)?;
                ctc_loss(
                    &lp,
                    &targets_2d,
                    &[5, 4],
                    &[2, 1],
                    0,
                    LossReduction::Mean,
                    false,
                )
            },
            &[&batched_logits],
            cfg,
        )?;
        gradcheck(
            |xs| {
                let lp = xs[0].log_softmax(-1)?;
                ctc_loss(
                    &lp,
                    &targets_2d,
                    &[5, 4],
                    &[2, 1],
                    0,
                    LossReduction::Sum,
                    false,
                )
            },
            &[&batched_logits],
            cfg,
        )?;

        // Unbatched 2D [T, C]
        let unbatched = Tensor::from_f64(
            &(0..12)
                .map(|i| ((i as f64) * 0.51).cos() * 0.6)
                .collect::<Vec<_>>(),
            &[4, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let t_u = Tensor::from_i64(&[1, 2], &[2], Device::Cpu)?;
        let out_u = ctc_loss(
            &unbatched.log_softmax(-1)?,
            &t_u,
            &[4],
            &[2],
            0,
            LossReduction::None,
            false,
        )?;
        assert_eq!(out_u.rank(), 0);
        gradcheck(
            |xs| {
                let lp = xs[0].log_softmax(-1)?;
                ctc_loss(&lp, &t_u, &[4], &[2], 0, LossReduction::None, false)
            },
            &[&unbatched],
            cfg,
        )?;

        // zero_infinity=true when target length > input length (impossible alignment -> +inf -> 0.0)
        let short_lp = Tensor::from_f64(&[-0.5, -1.0, -1.5], &[1, 1, 3], Device::Cpu)?
            .with_requires_grad(true);
        let long_tgt = Tensor::from_i64(&[1, 2], &[2], Device::Cpu)?;
        let z_loss = ctc_loss(
            &short_lp,
            &long_tgt,
            &[1],
            &[2],
            0,
            LossReduction::Sum,
            true,
        )?;
        assert_close_f64("ctc.zero_inf.loss", &z_loss.to_f64_vec()?, &[0.0], 1e-12);
        let zg = grad_ext(&[z_loss], &[short_lp], None, false, false, false)?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing ctc zero_inf grad".into()))?;
        assert_close_f64(
            "ctc.zero_inf.grad",
            &zg.to_f64_vec()?,
            &[0.0, 0.0, 0.0],
            1e-12,
        );
        Ok(())
    }

    #[test]
    fn losses_error_contracts_and_meta() -> FireResult<()> {
        let x = Tensor::from_f32(&[0.2, 0.7], &[2], Device::Cpu)?;
        let t = Tensor::from_f32(&[0.3, 0.8], &[2], Device::Cpu)?;
        let t_i = Tensor::from_i64(&[0, 1], &[2], Device::Cpu)?;
        let x2 = Tensor::from_f32(&[-0.5, -1.0, -0.3, -1.2], &[2, 2], Device::Cpu)?;
        let y = Tensor::from_i64(&[1, -1], &[2], Device::Cpu)?;
        let lp3 = Tensor::from_f32(&[-0.5; 12], &[3, 2, 2], Device::Cpu)?;

        // BatchMean rejected by every loss except kl_div
        assert!(mse_loss(&x, &t, LossReduction::BatchMean).is_err());
        assert!(l1_loss(&x, &t, LossReduction::BatchMean).is_err());
        assert!(smooth_l1_loss(&x, &t, 1.0, LossReduction::BatchMean).is_err());
        assert!(huber_loss(&x, &t, 1.0, LossReduction::BatchMean).is_err());
        assert!(
            binary_cross_entropy_with_logits(&x, &t, None, None, LossReduction::BatchMean).is_err()
        );
        assert!(binary_cross_entropy(&x, &t, None, LossReduction::BatchMean).is_err());
        assert!(nll_loss(&x2, &t_i, None, -100, LossReduction::BatchMean).is_err());
        assert!(cosine_embedding_loss(&x2, &x2, &y, 0.0, LossReduction::BatchMean).is_err());
        assert!(ctc_loss(
            &lp3,
            &t_i,
            &[3, 3],
            &[1, 1],
            0,
            LossReduction::BatchMean,
            false
        )
        .is_err());

        // Invalid scalar params
        assert!(smooth_l1_loss(&x, &t, -0.1, LossReduction::Mean).is_err());
        assert!(huber_loss(&x, &t, 0.0, LossReduction::Mean).is_err());
        assert!(huber_loss(&x, &t, -1.0, LossReduction::Mean).is_err());

        // BCE out of [0, 1]
        let bad_p = Tensor::from_f32(&[-0.1, 0.5], &[2], Device::Cpu)?;
        assert!(binary_cross_entropy(&bad_p, &t, None, LossReduction::Mean).is_err());
        let bad_p2 = Tensor::from_f32(&[0.5, 1.2], &[2], Device::Cpu)?;
        assert!(binary_cross_entropy(&bad_p2, &t, None, LossReduction::Mean).is_err());

        // NLL out of bounds target & invalid 0D input
        let bad_cls = Tensor::from_i64(&[0, 5], &[2], Device::Cpu)?;
        assert!(nll_loss(&x2, &bad_cls, None, -100, LossReduction::Mean).is_err());
        let x0 = Tensor::from_f32(&[0.5], &[], Device::Cpu)?;
        assert!(nll_loss(&x0, &t_i, None, -100, LossReduction::Mean).is_err());

        // CTC invalid blank & input_length > T
        assert!(ctc_loss(&lp3, &t_i, &[3, 3], &[1, 1], 2, LossReduction::Mean, false).is_err());
        assert!(ctc_loss(&lp3, &t_i, &[4, 3], &[1, 1], 0, LossReduction::Mean, false).is_err());

        // Meta dry-run checks
        let mx = Tensor::zeros(&[2, 4], DType::F32, Device::Meta)?;
        let mt = Tensor::zeros(&[2], DType::I64, Device::Meta)?;
        assert_eq!(
            mse_loss(&mx, &mx, LossReduction::Mean)?.dims(),
            &[] as &[usize]
        );
        assert_eq!(
            nll_loss(&mx, &mt, None, -100, LossReduction::None)?.dims(),
            &[2]
        );
        assert_eq!(
            kl_div(&mx, &mx, LossReduction::BatchMean, false)?.dims(),
            &[] as &[usize]
        );
        let mlp = Tensor::zeros(&[5, 2, 4], DType::F32, Device::Meta)?;
        assert_eq!(
            ctc_loss(&mlp, &mt, &[5, 4], &[1, 1], 0, LossReduction::None, false)?.dims(),
            &[2]
        );
        Ok(())
    }

    #[test]
    fn losses_igpu_zero_cpu_fallback() -> FireResult<()> {
        if !fire_backend::igpu_is_available() {
            return Ok(());
        }

        let x_cpu = Tensor::from_f32(&[-1.2, 0.3, 1.8, -0.4], &[2, 2], Device::Cpu)?;
        let t_cpu = Tensor::from_f32(&[0.2, 0.8, 0.6, 0.4], &[2, 2], Device::Cpu)?;
        let p_cpu = Tensor::from_f32(&[0.2, 0.7, 0.85, 0.15], &[2, 2], Device::Cpu)?;
        let w_cpu = Tensor::from_f32(&[1.2, 0.8], &[2], Device::Cpu)?;
        let pw_cpu = Tensor::from_f32(&[1.5, 2.0], &[2], Device::Cpu)?;
        let nll_t_cpu = Tensor::from_i64(&[0, 1], &[2], Device::Cpu)?;
        let cos_y_cpu = Tensor::from_i64(&[1, -1], &[2], Device::Cpu)?;
        let ctc_lp_cpu = Tensor::from_f32(
            &(0..24)
                .map(|i| -0.5 - ((i % 4) as f32) * 0.3)
                .collect::<Vec<_>>(),
            &[4, 2, 3],
            Device::Cpu,
        )?;
        let ctc_t_cpu = Tensor::from_i64(&[1, 2, 1], &[3], Device::Cpu)?;

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let tol = match dtype {
                DType::F32 => 1e-4_f32,
                DType::F16 => 3e-2_f32,
                DType::BF16 => 8e-2_f32,
                _ => 1e-4_f32,
            };

            let xg = x_cpu
                .to_dtype(dtype)?
                .to_device(Device::Igpu)?
                .with_requires_grad(true);
            let tg = t_cpu
                .to_dtype(dtype)?
                .to_device(Device::Igpu)?
                .with_requires_grad(true);
            let pg = p_cpu
                .to_dtype(dtype)?
                .to_device(Device::Igpu)?
                .with_requires_grad(true);
            let wg = w_cpu.to_dtype(dtype)?.to_device(Device::Igpu)?;
            let pwg = pw_cpu.to_dtype(dtype)?.to_device(Device::Igpu)?;
            let nll_tg = nll_t_cpu.to_device(Device::Igpu)?;
            let cos_yg = cos_y_cpu.to_device(Device::Igpu)?;
            let ctc_lpg = ctc_lp_cpu
                .to_dtype(dtype)?
                .to_device(Device::Igpu)?
                .with_requires_grad(true);
            let ctc_tg = ctc_t_cpu.to_device(Device::Igpu)?;

            let before = fire_backend::execution_stats();

            // 1. MSE
            let l_c = mse_loss(&x_cpu, &t_cpu, LossReduction::Mean)?;
            let l_g = mse_loss(&xg, &tg, LossReduction::Mean)?;
            assert_close_f32(
                &format!("igpu.{dtype}.mse"),
                &l_g.to_f32_vec()?,
                &l_c.to_f32_vec()?,
                tol,
            );
            let _ = grad_ext(&[l_g], &[xg.clone(), tg.clone()], None, false, false, false)?;

            // 2. L1
            let l_c = l1_loss(&x_cpu, &t_cpu, LossReduction::Mean)?;
            let l_g = l1_loss(&xg, &tg, LossReduction::Mean)?;
            assert_close_f32(
                &format!("igpu.{dtype}.l1"),
                &l_g.to_f32_vec()?,
                &l_c.to_f32_vec()?,
                tol,
            );
            let _ = grad_ext(&[l_g], &[xg.clone(), tg.clone()], None, false, false, false)?;

            // 3. Smooth L1
            let l_c = smooth_l1_loss(&x_cpu, &t_cpu, 1.0, LossReduction::Mean)?;
            let l_g = smooth_l1_loss(&xg, &tg, 1.0, LossReduction::Mean)?;
            assert_close_f32(
                &format!("igpu.{dtype}.smooth_l1"),
                &l_g.to_f32_vec()?,
                &l_c.to_f32_vec()?,
                tol,
            );
            let _ = grad_ext(&[l_g], &[xg.clone(), tg.clone()], None, false, false, false)?;

            // 4. Huber
            let l_c = huber_loss(&x_cpu, &t_cpu, 1.0, LossReduction::Mean)?;
            let l_g = huber_loss(&xg, &tg, 1.0, LossReduction::Mean)?;
            assert_close_f32(
                &format!("igpu.{dtype}.huber"),
                &l_g.to_f32_vec()?,
                &l_c.to_f32_vec()?,
                tol,
            );
            let _ = grad_ext(&[l_g], &[xg.clone(), tg.clone()], None, false, false, false)?;

            // 5. BCE with logits
            let l_c = binary_cross_entropy_with_logits(
                &x_cpu,
                &t_cpu,
                Some(&w_cpu),
                Some(&pw_cpu),
                LossReduction::Mean,
            )?;
            let l_g = binary_cross_entropy_with_logits(
                &xg,
                &tg,
                Some(&wg),
                Some(&pwg),
                LossReduction::Mean,
            )?;
            assert_close_f32(
                &format!("igpu.{dtype}.bce_logits"),
                &l_g.to_f32_vec()?,
                &l_c.to_f32_vec()?,
                tol,
            );
            let _ = grad_ext(&[l_g], &[xg.clone(), tg.clone()], None, false, false, false)?;

            // 6. BCE
            let l_c = binary_cross_entropy(&p_cpu, &t_cpu, Some(&w_cpu), LossReduction::Mean)?;
            let l_g = binary_cross_entropy(&pg, &tg, Some(&wg), LossReduction::Mean)?;
            assert_close_f32(
                &format!("igpu.{dtype}.bce"),
                &l_g.to_f32_vec()?,
                &l_c.to_f32_vec()?,
                tol,
            );
            let _ = grad_ext(&[l_g], &[pg.clone(), tg.clone()], None, false, false, false)?;

            // 7. NLL loss
            let l_c = nll_loss(&x_cpu, &nll_t_cpu, Some(&w_cpu), -100, LossReduction::Mean)?;
            let l_g = nll_loss(&xg, &nll_tg, Some(&wg), -100, LossReduction::Mean)?;
            assert_close_f32(
                &format!("igpu.{dtype}.nll"),
                &l_g.to_f32_vec()?,
                &l_c.to_f32_vec()?,
                tol,
            );
            let _ = grad_ext(&[l_g], std::slice::from_ref(&xg), None, false, false, false)?;

            // 8. KL Div (BatchMean & log_target=true)
            let l_c = kl_div(&x_cpu, &t_cpu, LossReduction::BatchMean, false)?;
            let l_g = kl_div(&xg, &tg, LossReduction::BatchMean, false)?;
            assert_close_f32(
                &format!("igpu.{dtype}.kl_div"),
                &l_g.to_f32_vec()?,
                &l_c.to_f32_vec()?,
                tol,
            );
            let _ = grad_ext(&[l_g], &[xg.clone(), tg.clone()], None, false, false, false)?;

            // 9. Cosine embedding loss
            let l_c = cosine_embedding_loss(&x_cpu, &t_cpu, &cos_y_cpu, 0.2, LossReduction::Mean)?;
            let l_g = cosine_embedding_loss(&xg, &tg, &cos_yg, 0.2, LossReduction::Mean)?;
            assert_close_f32(
                &format!("igpu.{dtype}.cosine"),
                &l_g.to_f32_vec()?,
                &l_c.to_f32_vec()?,
                tol,
            );
            let _ = grad_ext(&[l_g], &[xg.clone(), tg.clone()], None, false, false, false)?;

            // 10. CTC loss
            let l_c = ctc_loss(
                &ctc_lp_cpu,
                &ctc_t_cpu,
                &[4, 3],
                &[2, 1],
                0,
                LossReduction::Mean,
                false,
            )?;
            let l_g = ctc_loss(
                &ctc_lpg,
                &ctc_tg,
                &[4, 3],
                &[2, 1],
                0,
                LossReduction::Mean,
                false,
            )?;
            assert_close_f32(
                &format!("igpu.{dtype}.ctc"),
                &l_g.to_f32_vec()?,
                &l_c.to_f32_vec()?,
                tol * 2.0,
            );
            let _ = grad_ext(
                &[l_g],
                std::slice::from_ref(&ctc_lpg),
                None,
                false,
                false,
                false,
            )?;

            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "Expected zero CPU fallback ops on iGPU for {dtype}, got before={before:?} after={after:?}"
            );
            assert!(
                after.igpu_ops > before.igpu_ops,
                "Expected native iGPU ops > 0 for {dtype}, got before={before:?} after={after:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn nll_and_ctc_create_graph_adjoints_and_kl_div_negative_target_nan() -> FireResult<()> {
        // 1) NllLoss create_graph=true: for z = nll_loss(x)^2, d^2(z)/dx^2 = 2 * (dnll/dx)^2.
        let x = Tensor::from_f64(&[-0.3, -1.2, -0.8, -0.5, -0.9, -0.4], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let tgt = Tensor::from_i64(&[1, 2], &[2], Device::Cpu)?;
        let w = Tensor::from_f64(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
        for red in [LossReduction::Mean, LossReduction::Sum] {
            let loss = nll_loss(&x, &tgt, Some(&w), -100, red)?;
            let z = loss.square()?;
            let g1 = grad_ext(&[z], std::slice::from_ref(&x), None, false, true, false)?[0]
                .clone()
                .ok_or_else(|| FireError::InvalidArgument("missing nll g1".into()))?;
            assert!(g1.requires_grad(), "nll {red:?} g1 must require grad");
            let v = Tensor::from_f64(&[0.4, -0.7, 1.1, -0.2, 0.5, 0.9], &[2, 3], Device::Cpu)?;
            let g2 = grad_ext(
                &[g1.mul(&v)?.sum_dims(&[], false)?],
                std::slice::from_ref(&x),
                None,
                false,
                false,
                false,
            )?[0]
                .clone()
                .ok_or_else(|| FireError::InvalidArgument("missing nll g2".into()))?;

            // Compare against central finite difference of g1_dot_v wrt x.
            let eps = 1e-6_f64;
            let x_vals = x.to_f64_vec()?;
            let v_vals = v.to_f64_vec()?;
            let mut expected = vec![0.0_f64; x_vals.len()];
            for i in 0..x_vals.len() {
                let mut xp = x_vals.clone();
                let mut xm = x_vals.clone();
                xp[i] += eps;
                xm[i] -= eps;
                let tp = Tensor::from_f64(&xp, &[2, 3], Device::Cpu)?.with_requires_grad(true);
                let tm = Tensor::from_f64(&xm, &[2, 3], Device::Cpu)?.with_requires_grad(true);
                let gp = grad_ext(
                    &[nll_loss(&tp, &tgt, Some(&w), -100, red)?.square()?],
                    &[tp],
                    None,
                    false,
                    false,
                    false,
                )?[0]
                    .clone()
                    .ok_or_else(|| FireError::InvalidArgument("missing gp".into()))?
                    .to_f64_vec()?;
                let gm = grad_ext(
                    &[nll_loss(&tm, &tgt, Some(&w), -100, red)?.square()?],
                    &[tm],
                    None,
                    false,
                    false,
                    false,
                )?[0]
                    .clone()
                    .ok_or_else(|| FireError::InvalidArgument("missing gm".into()))?
                    .to_f64_vec()?;
                let fp: f64 = gp.iter().zip(&v_vals).map(|(a, b)| a * b).sum();
                let fm: f64 = gm.iter().zip(&v_vals).map(|(a, b)| a * b).sum();
                expected[i] = (fp - fm) / (2.0 * eps);
            }
            assert_close_f64(
                &format!("nll.{red:?}.g2"),
                &g2.to_f64_vec()?,
                &expected,
                1e-6,
            );
        }

        // 2) CtcLoss create_graph=true linear adjoint wrt grad_output.
        let lp = Tensor::from_f64(
            &[
                -0.8, -1.1, -1.4, -0.5, -1.3, -1.2, // t=0, N=2, C=3
                -1.2, -0.7, -1.1, -1.0, -0.9, -0.8, // t=1
                -0.6, -1.4, -1.0, -1.1, -0.7, -1.2, // t=2
            ],
            &[3, 2, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let ctc_t = Tensor::from_i64(&[1, 2], &[2], Device::Cpu)?;
        let go = Tensor::from_f64(&[1.3, -0.7], &[2], Device::Cpu)?.with_requires_grad(true);
        let loss_ctc = ctc_loss(&lp, &ctc_t, &[3, 3], &[1, 1], 0, LossReduction::None, false)?;
        let g_lp = grad_ext(
            &[loss_ctc],
            std::slice::from_ref(&lp),
            Some(std::slice::from_ref(&go)),
            false,
            true,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing ctc g_lp".into()))?;
        assert!(g_lp.requires_grad(), "ctc g_lp must require grad");
        let v_ctc = Tensor::from_f64(
            &(0..18)
                .map(|i| ((i as f64) * 0.41).sin())
                .collect::<Vec<_>>(),
            &[3, 2, 3],
            Device::Cpu,
        )?;
        let g_go = grad_ext(
            &[g_lp.mul(&v_ctc)?.sum_dims(&[], false)?],
            std::slice::from_ref(&go),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing ctc g_go".into()))?;
        // Expected d/d(go[b]) <v_ctc, J * go> == sum_{t, c} v_ctc[t, b, c] * J[t, b, c].
        let ones = Tensor::ones(&[2], DType::F64, Device::Cpu)?;
        let loss_unit = ctc_loss(&lp, &ctc_t, &[3, 3], &[1, 1], 0, LossReduction::None, false)?;
        let j_unit = grad_ext(&[loss_unit], &[lp], Some(&[ones]), false, false, false)?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing ctc unit J".into()))?;
        let exp_g_go = v_ctc.mul(&j_unit)?.sum_dims(&[0, 2], false)?.to_f64_vec()?;
        assert_close_f64("ctc.adjoint.g_go", &g_go.to_f64_vec()?, &exp_g_go, 1e-12);

        // 3) kl_div (!log_target) create_graph=true masks ONLY t == 0.0 (t < 0 yields NaN in grad_target).
        let kl_x =
            Tensor::from_f64(&[-1.0, -0.5, -0.8], &[3], Device::Cpu)?.with_requires_grad(true);
        let kl_t = Tensor::from_f64(&[0.0, -0.2, 0.5], &[3], Device::Cpu)?.with_requires_grad(true);
        let kl_out = kl_div(&kl_x, &kl_t, LossReduction::Sum, false)?;
        let kl_grads = grad_ext(&[kl_out], &[kl_x, kl_t], None, false, true, false)?;
        let gx = kl_grads[0]
            .as_ref()
            .ok_or_else(|| FireError::InvalidArgument("missing kl gx".into()))?
            .to_f64_vec()?;
        let gt = kl_grads[1]
            .as_ref()
            .ok_or_else(|| FireError::InvalidArgument("missing kl gt".into()))?
            .to_f64_vec()?;
        assert_eq!(gx[0], 0.0);
        assert_close_f64("kl.gx_neg_pos", &[gx[1], gx[2]], &[0.2, -0.5], 1e-12);
        assert_eq!(gt[0], 0.0);
        assert!(
            gt[1].is_nan(),
            "expected NaN grad_target for t < 0, got {}",
            gt[1]
        );
        assert!(gt[2].is_finite());
        Ok(())
    }
}
