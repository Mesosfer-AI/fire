use std::sync::Arc;

use fire_backend::{LossReduction, PointwiseLossOp};
use fire_types::{FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor};
use crate::ops::activations::logsigmoid;
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

/// Exact PyTorch `Loss.cpp` `EPSILON` used in `cosine_embedding_loss` and `binary_cross_entropy_backward`.
pub(super) const LOSS_EPSILON: f64 = 1e-12;

pub(super) fn reject_batch_mean(reduction: LossReduction, op: &str) -> FireResult<()> {
    if reduction == LossReduction::BatchMean {
        return Err(FireError::InvalidArgument(format!(
            "{op}: LossReduction::BatchMean is only supported by kl_div"
        )));
    }
    Ok(())
}

pub(super) fn apply_reduction(
    loss: Tensor,
    reduction: LossReduction,
    op: &str,
) -> FireResult<Tensor> {
    match reduction {
        LossReduction::None => Ok(loss),
        LossReduction::Sum => loss.sum_dims(&[], false),
        LossReduction::Mean => loss.mean_dims(&[], false),
        LossReduction::BatchMean => Err(FireError::InvalidArgument(format!(
            "{op}: LossReduction::BatchMean is only supported by kl_div"
        ))),
    }
}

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
