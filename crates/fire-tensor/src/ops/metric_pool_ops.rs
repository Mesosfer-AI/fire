//! Differentiable tensor ops for metric/ranking/NLL losses, 1D/3D pooling, `max_unpool2d`,
//! `batch_norm3d`, `instance_norm3d`, `local_response_norm`, `channel_shuffle`, and `bilinear`.

use std::sync::Arc;

pub use fire_backend::{LossReduction, MaxUnpool2dParams, Pool1dParams, Pool3dParams};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

// ============================================================================
// Shared Validation & Zero-Fallback Math Helpers
// ============================================================================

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

/// Differentiable elementwise power `base^exp` for non-negative `base` composed exclusively from
/// device-native ops (zero CPU fallback on OpenCL iGPU, exact `F64` autograd).
fn positive_pow(base: &Tensor, exp: f64) -> FireResult<Tensor> {
    if exp.is_nan() {
        return Tensor::full_like(base, f64::NAN);
    }
    if exp == 0.0 {
        return Tensor::ones_like(base);
    }
    if exp == 1.0 {
        return Ok(base.clone());
    }
    if exp == 2.0 {
        return base.square();
    }
    if exp == 3.0 {
        return base.square()?.mul(base);
    }
    if exp == 4.0 {
        let sq = base.square()?;
        return sq.square();
    }
    if exp == 0.5 {
        return base.sqrt();
    }
    if !exp.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "positive_pow: non-finite exponent {exp} is not supported"
        )));
    }

    let is_zero = base.eq_scalar(0.0)?;
    let is_inf = base.isinf()?;
    let one = scalar_const_f64_like(1.0, base)?;
    let zero = scalar_const_f64_like(0.0, base)?;
    let pos_inf = scalar_const_f64_like(f64::INFINITY, base)?;
    let exp_t = scalar_const_f64_like(exp, base)?;

    if exp > 0.0 {
        let is_special = is_zero.logical_or(&is_inf)?;
        let safe_base = Tensor::where_cond(&is_special, &one, base)?;
        let raw = safe_base.log()?.mul(&exp_t)?.exp()?;
        let w1 = Tensor::where_cond(&is_zero, &zero, &raw)?;
        Tensor::where_cond(&is_inf, &pos_inf, &w1)
    } else {
        let is_ovf = no_grad(|| -> FireResult<Tensor> {
            let init_special = is_zero.logical_or(&is_inf)?;
            let probe_base = Tensor::where_cond(&init_special, &one, base)?;
            probe_base.log()?.mul(&exp_t)?.exp()?.isinf()
        })?;
        let is_pole = is_zero.logical_or(&is_ovf)?;
        let is_special = is_pole.logical_or(&is_inf)?;
        let safe_base = Tensor::where_cond(&is_special, &one, base)?;
        let raw = safe_base.log()?.mul(&exp_t)?.exp()?;
        let w1 = Tensor::where_cond(&is_pole, &pos_inf, &raw)?;
        Tensor::where_cond(&is_inf, &zero, &w1)
    }
}

/// Forward `max(x, min_val)` computed under `no_grad` with identity backward pass-through,
/// matching PyTorch's `with torch.no_grad(): t.clamp_(min=eps)` semantics in `gaussian_nll_loss`
/// and `cosine_similarity` (including `retain_graph=true`, `create_graph=true`, and zero iGPU fallback).
struct ClampMinNoGradBackward {
    input: SavedSlot<Tensor>,
}

impl GradNode for ClampMinNoGradBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let inp = self.input.get()?;
        if !inp.requires_grad() {
            return Ok(vec![None]);
        }
        Ok(vec![Some(grad_output.clone())])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

fn clamp_min_no_grad(x: &Tensor, min_val: f64) -> FireResult<Tensor> {
    let clamped = no_grad(|| -> FireResult<Tensor> {
        let min_t = scalar_const_f64_like(min_val, x)?;
        x.maximum(&min_t)
    })?;
    if is_grad_enabled() && x.requires_grad() {
        Ok(clamped.attach_grad_fn(Arc::new(ClampMinNoGradBackward {
            input: SavedSlot::new(x.clone()),
        })))
    } else {
        Ok(clamped)
    }
}

/// Autograd backward node for zero-sized `bilinear` fast paths (`batch == 0`, `out_features == 0`,
/// or `in1 == 0 || in2 == 0`).
struct BilinearEmptyBackward {
    state: SavedSlot<(Tensor, Tensor, Tensor, Option<Tensor>)>,
    sum_bias_grad: bool,
}

impl GradNode for BilinearEmptyBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x1, x2, w, b)| {
                let mut ins = vec![x1.clone(), x2.clone(), w.clone()];
                if let Some(bias) = b {
                    ins.push(bias.clone());
                }
                ins
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x1, x2, w, bias) = self.state.get()?;
        let gx1 = if x1.requires_grad() {
            Some(Tensor::zeros(x1.dims(), x1.dtype(), x1.device())?)
        } else {
            None
        };
        let gx2 = if x2.requires_grad() {
            Some(Tensor::zeros(x2.dims(), x2.dtype(), x2.device())?)
        } else {
            None
        };
        let gw = if w.requires_grad() {
            Some(Tensor::zeros(w.dims(), w.dtype(), w.device())?)
        } else {
            None
        };
        let mut grads = vec![gx1, gx2, gw];
        if let Some(b) = bias {
            let gb = if b.requires_grad() {
                if self.sum_bias_grad {
                    let mut cur = grad_output.clone();
                    while cur.rank() > b.rank() {
                        cur = cur.sum_dim(0, false)?;
                    }
                    Some(cur)
                } else {
                    Some(Tensor::zeros(b.dims(), b.dtype(), b.device())?)
                }
            } else {
                None
            };
            grads.push(gb);
        }
        Ok(grads)
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

fn validate_pool1d_rank(op: &str, x: &Tensor) -> FireResult<()> {
    if x.rank() != 2 && x.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "{op} expects 2D [C, L] or 3D [N, C, L] input, got {}",
            x.shape()
        )));
    }
    Ok(())
}

fn validate_pool3d_rank(op: &str, x: &Tensor) -> FireResult<()> {
    if x.rank() != 4 && x.rank() != 5 {
        return Err(FireError::ShapeMismatch(format!(
            "{op} expects 4D [C, D, H, W] or 5D [N, C, D, H, W] input, got {}",
            x.shape()
        )));
    }
    Ok(())
}

// ============================================================================
// Autograd Backward Nodes for 1D/3D Pooling & MaxUnpool2d
// ============================================================================

struct MaxPool1dBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    input_shape: Shape,
}

impl GradNode for MaxPool1dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_indices) = self.state.get()?;
        let indices = saved_indices.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, indices, |vgo, vi| {
            fire_backend::run_max_pool1d_backward(vgo, vi, &self.input_shape)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            self.input_shape.clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct AvgPool1dBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    params: Pool1dParams,
}

impl GradNode for AvgPool1dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx_buf = grad_output.with_view(|vgo| {
            fire_backend::run_avg_pool1d_backward(vgo, &self.input_shape, self.params)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            self.input_shape.clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct AdaptiveAvgPool1dBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
}

impl GradNode for AdaptiveAvgPool1dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx_buf = grad_output.with_view(|vgo| {
            fire_backend::run_adaptive_avg_pool1d_backward(vgo, &self.input_shape)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            self.input_shape.clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct AdaptiveMaxPool1dBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    input_shape: Shape,
}

impl GradNode for AdaptiveMaxPool1dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_indices) = self.state.get()?;
        let indices = saved_indices.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, indices, |vgo, vi| {
            fire_backend::run_adaptive_max_pool1d_backward(vgo, vi, &self.input_shape)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            self.input_shape.clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct MaxPool3dBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    input_shape: Shape,
}

impl GradNode for MaxPool3dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_indices) = self.state.get()?;
        let indices = saved_indices.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, indices, |vgo, vi| {
            fire_backend::run_max_pool3d_backward(vgo, vi, &self.input_shape)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            self.input_shape.clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct AvgPool3dBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    params: Pool3dParams,
}

impl GradNode for AvgPool3dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx_buf = grad_output.with_view(|vgo| {
            fire_backend::run_avg_pool3d_backward(vgo, &self.input_shape, self.params)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            self.input_shape.clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct AdaptiveAvgPool3dBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
}

impl GradNode for AdaptiveAvgPool3dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx_buf = grad_output.with_view(|vgo| {
            fire_backend::run_adaptive_avg_pool3d_backward(vgo, &self.input_shape)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            self.input_shape.clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct AdaptiveMaxPool3dBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    input_shape: Shape,
}

impl GradNode for AdaptiveMaxPool3dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_indices) = self.state.get()?;
        let indices = saved_indices.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, indices, |vgo, vi| {
            fire_backend::run_adaptive_max_pool3d_backward(vgo, vi, &self.input_shape)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            self.input_shape.clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct MaxUnpool2dBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    input_shape: Shape,
    params: MaxUnpool2dParams,
}

impl GradNode for MaxUnpool2dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_indices) = self.state.get()?;
        let indices = saved_indices.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, indices, |vgo, vi| {
            fire_backend::run_max_unpool2d_backward(vgo, vi, &self.input_shape, self.params)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            self.input_shape.clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

// ============================================================================
// Metric, Ranking, NLL Loss, Pooling, Normalization & Bilinear `Tensor` Ops
// ============================================================================

impl Tensor {
    /// Cosine similarity along `dim` with broadcast support, matching
    /// `torch.nn.functional.cosine_similarity` (`ATen/native/Distance.cpp`).
    ///
    /// Computes `sum((x1 / max(||x1||_2, eps)) * (x2 / max(||x2||_2, eps)), dim)` so large-norm
    /// vectors do not overflow and zero vectors yield finite zero gradients.
    pub fn cosine_similarity(&self, other: &Tensor, dim: isize, eps: f64) -> FireResult<Self> {
        validate_same_device("cosine_similarity", self, other)?;
        validate_same_dtype("cosine_similarity", self, other)?;
        validate_float_dtype("cosine_similarity", self)?;
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "cosine_similarity: eps must be finite and >= 0, got {eps}"
            )));
        }

        let bcast_shape = Shape::broadcast(self.shape(), other.shape())?;
        let orig_dtype = self.dtype();
        let upcast = matches!(orig_dtype, DType::F16 | DType::BF16);
        let x1_base = if upcast {
            self.to_dtype(DType::F32)?
        } else {
            self.clone()
        };
        let x2_base = if upcast {
            other.to_dtype(DType::F32)?
        } else {
            other.clone()
        };

        let out = if bcast_shape.rank() == 0 {
            let _ = bcast_shape.resolve_dim_or_scalar(dim)?;
            let n1 = clamp_min_no_grad(&x1_base.abs()?, eps)?;
            let n2 = clamp_min_no_grad(&x2_base.abs()?, eps)?;
            x1_base.div(&n1)?.mul(&x2_base.div(&n2)?)?
        } else {
            let d = bcast_shape.resolve_dim(dim)? as isize;
            let x1 = if x1_base.shape() == &bcast_shape {
                x1_base
            } else {
                x1_base.expand(bcast_shape.dims())?
            };
            let x2 = if x2_base.shape() == &bcast_shape {
                x2_base
            } else {
                x2_base.expand(bcast_shape.dims())?
            };
            let n1 = clamp_min_no_grad(&x1.vector_norm(2.0, &[d], true)?, eps)?;
            let n2 = clamp_min_no_grad(&x2.vector_norm(2.0, &[d], true)?, eps)?;
            x1.div(&n1)?.mul(&x2.div(&n2)?)?.sum_dim(d, false)?
        };

        if upcast {
            out.to_dtype(orig_dtype)
        } else {
            Ok(out)
        }
    }

    /// Pairwise Lp distance `||self - other + eps||_p` reduced along the last dimension (`-1`),
    /// matching `torch.nn.functional.pairwise_distance` (`ATen/native/Distance.cpp`).
    pub fn pairwise_distance(
        &self,
        other: &Tensor,
        p: f64,
        eps: f64,
        keepdim: bool,
    ) -> FireResult<Self> {
        validate_same_device("pairwise_distance", self, other)?;
        validate_same_dtype("pairwise_distance", self, other)?;
        validate_float_dtype("pairwise_distance", self)?;
        if !eps.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "pairwise_distance: eps must be finite, got {eps}"
            )));
        }
        let bcast_shape = Shape::broadcast(self.shape(), other.shape())?;
        if bcast_shape.rank() == 0 {
            return Err(FireError::ShapeMismatch(
                "pairwise_distance expects inputs of rank >= 1, got 0D".into(),
            ));
        }

        let raw_diff = self.sub(other)?;
        let diff = if eps == 0.0 {
            raw_diff
        } else {
            let eps_t = scalar_const_f64_like(eps, &raw_diff)?;
            raw_diff.add(&eps_t)?
        };

        if p.is_nan() || p == 0.0 || p == 1.0 || p == 2.0 || p.is_infinite() {
            return diff.vector_norm(p, &[-1], keepdim);
        }
        if diff.dims()[diff.rank() - 1] == 0 && p < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "pairwise_distance: cannot compute norm with p={p} over an empty dimension"
            )));
        }

        let abs_d = diff.abs()?;
        let powered = positive_pow(&abs_d, p)?;
        let summed = powered.sum_dim(-1, keepdim)?;
        positive_pow(&summed, 1.0 / p)
    }

    /// Triplet margin loss matching `torch.nn.functional.triplet_margin_loss`.
    #[allow(clippy::too_many_arguments)]
    pub fn triplet_margin_loss(
        &self,
        positive: &Tensor,
        negative: &Tensor,
        margin: f64,
        p: f64,
        eps: f64,
        swap: bool,
        reduction: LossReduction,
    ) -> FireResult<Self> {
        reject_batch_mean(reduction, "triplet_margin_loss")?;
        if !margin.is_finite() || margin <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "triplet_margin_loss: margin must be finite and > 0, got {margin}"
            )));
        }
        validate_same_device("triplet_margin_loss", self, positive)?;
        validate_same_device("triplet_margin_loss", self, negative)?;
        validate_same_dtype("triplet_margin_loss", self, positive)?;
        validate_same_dtype("triplet_margin_loss", self, negative)?;
        validate_float_dtype("triplet_margin_loss", self)?;
        if self.rank() != positive.rank() || positive.rank() != negative.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "triplet_margin_loss: anchor ({}), positive ({}), and negative ({}) must have the same rank",
                self.shape(),
                positive.shape(),
                negative.shape()
            )));
        }
        if self.rank() == 0 {
            return Err(FireError::ShapeMismatch(
                "triplet_margin_loss expects inputs of rank >= 1, got 0D".into(),
            ));
        }

        let d_pos = self.pairwise_distance(positive, p, eps, false)?;
        let mut d_neg = self.pairwise_distance(negative, p, eps, false)?;
        if swap {
            let d_swap = positive.pairwise_distance(negative, p, eps, false)?;
            d_neg = d_neg.minimum(&d_swap)?;
        }
        let margin_t = scalar_const_f64_like(margin, &d_pos)?;
        let unreduced = d_pos.sub(&d_neg)?.add(&margin_t)?.relu()?;
        apply_reduction(unreduced, reduction, "triplet_margin_loss")
    }

    /// Margin ranking loss `max(0, -target * (self - x2) + margin)` matching
    /// `torch.nn.functional.margin_ranking_loss`.
    pub fn margin_ranking_loss(
        &self,
        x2: &Tensor,
        target: &Tensor,
        margin: f64,
        reduction: LossReduction,
    ) -> FireResult<Self> {
        reject_batch_mean(reduction, "margin_ranking_loss")?;
        if !margin.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "margin_ranking_loss: margin must be finite, got {margin}"
            )));
        }
        validate_same_device("margin_ranking_loss", self, x2)?;
        validate_same_device("margin_ranking_loss", self, target)?;
        validate_same_dtype("margin_ranking_loss", self, x2)?;
        validate_float_dtype("margin_ranking_loss", self)?;
        if !(target.dtype().is_floating_point() || target.dtype().is_integer()) {
            return Err(FireError::DTypeMismatch(format!(
                "margin_ranking_loss: target must be numeric, got {}",
                target.dtype()
            )));
        }
        if self.rank() != x2.rank() || self.rank() != target.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "margin_ranking_loss: all inputs must have the same rank, got {}, {}, {}",
                self.shape(),
                x2.shape(),
                target.shape()
            )));
        }
        let _ = Shape::broadcast(&Shape::broadcast(self.shape(), x2.shape())?, target.shape())?;

        let y = if target.dtype() == self.dtype() {
            target.clone()
        } else {
            no_grad(|| target.to_dtype(self.dtype()))?
        };
        let margin_t = scalar_const_f64_like(margin, self)?;
        let unreduced = y.neg()?.mul(&self.sub(x2)?)?.add(&margin_t)?.relu()?;
        apply_reduction(unreduced, reduction, "margin_ranking_loss")
    }

    /// Hinge embedding loss matching `torch.nn.functional.hinge_embedding_loss`
    /// (`ATen/native/Loss.cpp`): `self` where `target == 1`, `max(0, margin - self)` where
    /// `target == -1`.
    pub fn hinge_embedding_loss(
        &self,
        target: &Tensor,
        margin: f64,
        reduction: LossReduction,
    ) -> FireResult<Self> {
        reject_batch_mean(reduction, "hinge_embedding_loss")?;
        if !margin.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "hinge_embedding_loss: margin must be finite, got {margin}"
            )));
        }
        validate_same_device("hinge_embedding_loss", self, target)?;
        validate_float_dtype("hinge_embedding_loss", self)?;
        if !(target.dtype().is_floating_point() || target.dtype().is_integer()) {
            return Err(FireError::DTypeMismatch(format!(
                "hinge_embedding_loss: target must be numeric, got {}",
                target.dtype()
            )));
        }
        let _ = Shape::broadcast(self.shape(), target.shape())?;

        let target_f = if target.dtype() == self.dtype() {
            target.detach()
        } else {
            no_grad(|| target.to_dtype(self.dtype()))?
        };
        let margin_t = scalar_const_f64_like(margin, self)?;
        let margin_clamp = margin_t.sub(self)?.relu()?;
        let zeros = scalar_const_f64_like(0.0, self)?;
        let out_margin = Tensor::where_cond(&target_f.ne_scalar(1.0)?, &margin_clamp, &zeros)?;
        let out_self = Tensor::where_cond(&target_f.ne_scalar(-1.0)?, self, &zeros)?;
        let unreduced = out_margin.add(&out_self)?;
        apply_reduction(unreduced, reduction, "hinge_embedding_loss")
    }

    /// Poisson negative log-likelihood loss matching `torch.nn.functional.poisson_nll_loss`
    /// (`ATen/native/Loss.cpp`), including Stirling's approximation for `full = true` when
    /// `target > 1`.
    pub fn poisson_nll_loss(
        &self,
        target: &Tensor,
        log_input: bool,
        full: bool,
        eps: f64,
        reduction: LossReduction,
    ) -> FireResult<Self> {
        reject_batch_mean(reduction, "poisson_nll_loss")?;
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "poisson_nll_loss: eps must be finite and >= 0, got {eps}"
            )));
        }
        validate_same_device("poisson_nll_loss", self, target)?;
        validate_same_dtype("poisson_nll_loss", self, target)?;
        validate_float_dtype("poisson_nll_loss", self)?;
        let _ = Shape::broadcast(self.shape(), target.shape())?;

        let mut loss = if log_input {
            self.exp()?.sub(&target.mul(self)?)?
        } else {
            let eps_t = scalar_const_f64_like(eps, self)?;
            self.sub(&target.mul(&self.add(&eps_t)?.log()?)?)?
        };

        if full {
            let gt_one = target.gt_scalar(1.0)?;
            let one = scalar_const_f64_like(1.0, target)?;
            let safe_t = Tensor::where_cond(&gt_one, target, &one)?;
            let half = scalar_const_f64_like(0.5, target)?;
            let two_pi = scalar_const_f64_like(std::f64::consts::TAU, target)?;
            let stirling = safe_t
                .mul(&safe_t.log()?)?
                .sub(&safe_t)?
                .add(&half.mul(&two_pi.mul(&safe_t)?.log()?)?)?;
            let zero = scalar_const_f64_like(0.0, target)?;
            let masked_stirling = Tensor::where_cond(&gt_one, &stirling, &zero)?;
            loss = loss.add(&masked_stirling)?;
        }

        apply_reduction(loss, reduction, "poisson_nll_loss")
    }

    /// Gaussian negative log-likelihood loss matching `torch.nn.functional.gaussian_nll_loss`.
    ///
    /// Rejects non-positive/non-finite `eps`, negative entries in `var`, and incompatible `var`
    /// shapes; supports heteroscedastic (`var.shape == input.shape`) and homoscedastic
    /// (`var` missing trailing dim or single broadcast dim of size 1) variance shapes.
    pub fn gaussian_nll_loss(
        &self,
        target: &Tensor,
        var: &Tensor,
        full: bool,
        eps: f64,
        reduction: LossReduction,
    ) -> FireResult<Self> {
        reject_batch_mean(reduction, "gaussian_nll_loss")?;
        if !eps.is_finite() || eps <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "gaussian_nll_loss: eps must be finite and > 0, got {eps}"
            )));
        }
        validate_same_device("gaussian_nll_loss", self, target)?;
        validate_same_device("gaussian_nll_loss", self, var)?;
        validate_same_dtype("gaussian_nll_loss", self, target)?;
        validate_same_dtype("gaussian_nll_loss", self, var)?;
        validate_float_dtype("gaussian_nll_loss", self)?;

        let ref_shape = Shape::broadcast(self.shape(), target.shape())?;
        let var_aligned = if var.dims() == ref_shape.dims() {
            var.clone()
        } else if ref_shape.rank() >= 1 && var.dims() == &ref_shape.dims()[..ref_shape.rank() - 1] {
            var.unsqueeze(-1)?
        } else if var.rank() == ref_shape.rank() {
            let mut mismatched = ref_shape
                .dims()
                .iter()
                .zip(var.dims())
                .filter(|&(x, v)| x != v);
            if matches!(
                (mismatched.next(), mismatched.next()),
                (Some((_, &1)), None)
            ) {
                var.clone()
            } else {
                return Err(FireError::ShapeMismatch(format!(
                    "gaussian_nll_loss: var shape {} is incompatible with input shape {}",
                    var.shape(),
                    ref_shape
                )));
            }
        } else {
            return Err(FireError::ShapeMismatch(format!(
                "gaussian_nll_loss: var shape {} is incompatible with input shape {}",
                var.shape(),
                ref_shape
            )));
        };

        if var.device() != Device::Meta && var.numel() > 0 {
            let has_neg = no_grad(|| -> FireResult<bool> {
                let neg_mask = var.lt_scalar(0.0)?;
                let one = scalar_const_f64_like(1.0, var)?;
                let zero = scalar_const_f64_like(0.0, var)?;
                let neg_sum = Tensor::where_cond(&neg_mask, &one, &zero)?
                    .sum_dims(&[], false)?
                    .to_f64_vec()?;
                Ok(neg_sum.first().copied().unwrap_or(0.0) > 0.0)
            })?;
            if has_neg {
                return Err(FireError::InvalidArgument(
                    "gaussian_nll_loss: var has negative entry/entries".into(),
                ));
            }
        }

        let var_clamped = clamp_min_no_grad(&var_aligned, eps)?;
        let diff = self.sub(target)?;
        let half = scalar_const_f64_like(0.5, &diff)?;
        let mut loss = half.mul(&var_clamped.log()?.add(&diff.square()?.div(&var_clamped)?)?)?;
        if full {
            let c = scalar_const_f64_like(0.5 * std::f64::consts::TAU.ln(), &loss)?;
            loss = loss.add(&c)?;
        }
        apply_reduction(loss, reduction, "gaussian_nll_loss")
    }

    // ------------------------------------------------------------------------
    // 1D & 3D Pooling + MaxUnpool2d
    // ------------------------------------------------------------------------

    /// 1D max pooling over 2D `[C, L]` or 3D `[N, C, L]` inputs matching
    /// `torch.nn.functional.max_pool1d`.
    pub fn max_pool1d(
        &self,
        kernel_size: usize,
        stride: Option<usize>,
        padding: usize,
        dilation: usize,
        ceil_mode: bool,
    ) -> FireResult<Self> {
        let (values, _) =
            self.max_pool1d_with_indices(kernel_size, stride, padding, dilation, ceil_mode)?;
        Ok(values)
    }

    /// 1D max pooling returning `(values, i32_argmax_indices)` matching
    /// `torch.nn.functional.max_pool1d(..., return_indices=True)`.
    pub fn max_pool1d_with_indices(
        &self,
        kernel_size: usize,
        stride: Option<usize>,
        padding: usize,
        dilation: usize,
        ceil_mode: bool,
    ) -> FireResult<(Self, Self)> {
        validate_float_dtype("max_pool1d", self)?;
        validate_pool1d_rank("max_pool1d", self)?;
        let stride = stride.unwrap_or(kernel_size);
        if kernel_size == 0 || stride == 0 || dilation == 0 {
            return Err(FireError::InvalidArgument(format!(
                "max_pool1d requires positive kernel_size ({kernel_size}), stride ({stride}), and dilation ({dilation})"
            )));
        }
        let params = Pool1dParams {
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            count_include_pad: false,
        };
        let (out_shape, val_buf, idx_buf) =
            self.with_view(|vx| fire_backend::run_max_pool1d(vx, params))?;
        let indices = Self::from_storage_buffer(idx_buf, out_shape.clone(), DType::I32);
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(MaxPool1dBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(&indices)?)),
                input_shape: self.shape().clone(),
            }))
        } else {
            None
        };
        let values = Self::from_buffer_with_grad(val_buf, out_shape, self.dtype(), grad_fn);
        Ok((values, indices))
    }

    /// 1D average pooling over 2D `[C, L]` or 3D `[N, C, L]` inputs matching
    /// `torch.nn.functional.avg_pool1d`.
    pub fn avg_pool1d(
        &self,
        kernel_size: usize,
        stride: Option<usize>,
        padding: usize,
        ceil_mode: bool,
        count_include_pad: bool,
    ) -> FireResult<Self> {
        validate_float_dtype("avg_pool1d", self)?;
        validate_pool1d_rank("avg_pool1d", self)?;
        let stride = stride.unwrap_or(kernel_size);
        if kernel_size == 0 || stride == 0 {
            return Err(FireError::InvalidArgument(format!(
                "avg_pool1d requires positive kernel_size ({kernel_size}) and stride ({stride})"
            )));
        }
        let params = Pool1dParams {
            kernel_size,
            stride,
            padding,
            dilation: 1,
            ceil_mode,
            count_include_pad,
        };
        let (out_shape, out_buf) = self.with_view(|vx| fire_backend::run_avg_pool1d(vx, params))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(AvgPool1dBackward {
                input: SavedSlot::new(self.clone()),
                input_shape: self.shape().clone(),
                params,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// 1D adaptive average pooling over 2D `[C, L]` or 3D `[N, C, L]` inputs matching
    /// `torch.nn.functional.adaptive_avg_pool1d`.
    pub fn adaptive_avg_pool1d(&self, output_size: usize) -> FireResult<Self> {
        validate_float_dtype("adaptive_avg_pool1d", self)?;
        validate_pool1d_rank("adaptive_avg_pool1d", self)?;
        let (out_shape, out_buf) =
            self.with_view(|vx| fire_backend::run_adaptive_avg_pool1d(vx, output_size))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(AdaptiveAvgPool1dBackward {
                input: SavedSlot::new(self.clone()),
                input_shape: self.shape().clone(),
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// 1D adaptive max pooling over 2D `[C, L]` or 3D `[N, C, L]` inputs returning
    /// `(values, i32_argmax_indices)`, matching `torch.nn.functional.adaptive_max_pool1d`.
    pub fn adaptive_max_pool1d(&self, output_size: usize) -> FireResult<(Self, Self)> {
        validate_float_dtype("adaptive_max_pool1d", self)?;
        validate_pool1d_rank("adaptive_max_pool1d", self)?;
        let (out_shape, val_buf, idx_buf) =
            self.with_view(|vx| fire_backend::run_adaptive_max_pool1d(vx, output_size))?;
        let indices = Self::from_storage_buffer(idx_buf, out_shape.clone(), DType::I32);
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(AdaptiveMaxPool1dBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(&indices)?)),
                input_shape: self.shape().clone(),
            }))
        } else {
            None
        };
        let values = Self::from_buffer_with_grad(val_buf, out_shape, self.dtype(), grad_fn);
        Ok((values, indices))
    }

    /// 3D max pooling over 4D `[C, D, H, W]` or 5D `[N, C, D, H, W]` inputs matching
    /// `torch.nn.functional.max_pool3d`.
    pub fn max_pool3d(
        &self,
        kernel_size: [usize; 3],
        stride: Option<[usize; 3]>,
        padding: [usize; 3],
        dilation: [usize; 3],
        ceil_mode: bool,
    ) -> FireResult<Self> {
        let (values, _) =
            self.max_pool3d_with_indices(kernel_size, stride, padding, dilation, ceil_mode)?;
        Ok(values)
    }

    /// 3D max pooling returning `(values, i32_argmax_indices)` matching
    /// `torch.nn.functional.max_pool3d(..., return_indices=True)`.
    pub fn max_pool3d_with_indices(
        &self,
        kernel_size: [usize; 3],
        stride: Option<[usize; 3]>,
        padding: [usize; 3],
        dilation: [usize; 3],
        ceil_mode: bool,
    ) -> FireResult<(Self, Self)> {
        validate_float_dtype("max_pool3d", self)?;
        validate_pool3d_rank("max_pool3d", self)?;
        let stride = stride.unwrap_or(kernel_size);
        if kernel_size.contains(&0) || stride.contains(&0) || dilation.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "max_pool3d requires positive kernel_size ({kernel_size:?}), stride ({stride:?}), and dilation ({dilation:?})"
            )));
        }
        let params = Pool3dParams {
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            count_include_pad: false,
        };
        let (out_shape, val_buf, idx_buf) =
            self.with_view(|vx| fire_backend::run_max_pool3d(vx, params))?;
        let indices = Self::from_storage_buffer(idx_buf, out_shape.clone(), DType::I32);
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(MaxPool3dBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(&indices)?)),
                input_shape: self.shape().clone(),
            }))
        } else {
            None
        };
        let values = Self::from_buffer_with_grad(val_buf, out_shape, self.dtype(), grad_fn);
        Ok((values, indices))
    }

    /// 3D average pooling over 4D `[C, D, H, W]` or 5D `[N, C, D, H, W]` inputs matching
    /// `torch.nn.functional.avg_pool3d`.
    pub fn avg_pool3d(
        &self,
        kernel_size: [usize; 3],
        stride: Option<[usize; 3]>,
        padding: [usize; 3],
        ceil_mode: bool,
        count_include_pad: bool,
    ) -> FireResult<Self> {
        validate_float_dtype("avg_pool3d", self)?;
        validate_pool3d_rank("avg_pool3d", self)?;
        let stride = stride.unwrap_or(kernel_size);
        if kernel_size.contains(&0) || stride.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "avg_pool3d requires positive kernel_size ({kernel_size:?}) and stride ({stride:?})"
            )));
        }
        let params = Pool3dParams {
            kernel_size,
            stride,
            padding,
            dilation: [1, 1, 1],
            ceil_mode,
            count_include_pad,
        };
        let (out_shape, out_buf) = self.with_view(|vx| fire_backend::run_avg_pool3d(vx, params))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(AvgPool3dBackward {
                input: SavedSlot::new(self.clone()),
                input_shape: self.shape().clone(),
                params,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// 3D adaptive average pooling over 4D `[C, D, H, W]` or 5D `[N, C, D, H, W]` inputs matching
    /// `torch.nn.functional.adaptive_avg_pool3d`.
    pub fn adaptive_avg_pool3d(&self, output_size: [usize; 3]) -> FireResult<Self> {
        validate_float_dtype("adaptive_avg_pool3d", self)?;
        validate_pool3d_rank("adaptive_avg_pool3d", self)?;
        let (out_shape, out_buf) =
            self.with_view(|vx| fire_backend::run_adaptive_avg_pool3d(vx, output_size))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(AdaptiveAvgPool3dBackward {
                input: SavedSlot::new(self.clone()),
                input_shape: self.shape().clone(),
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// 3D adaptive max pooling over 4D `[C, D, H, W]` or 5D `[N, C, D, H, W]` inputs returning
    /// `(values, i32_argmax_indices)`, matching `torch.nn.functional.adaptive_max_pool3d`.
    pub fn adaptive_max_pool3d(&self, output_size: [usize; 3]) -> FireResult<(Self, Self)> {
        validate_float_dtype("adaptive_max_pool3d", self)?;
        validate_pool3d_rank("adaptive_max_pool3d", self)?;
        let (out_shape, val_buf, idx_buf) =
            self.with_view(|vx| fire_backend::run_adaptive_max_pool3d(vx, output_size))?;
        let indices = Self::from_storage_buffer(idx_buf, out_shape.clone(), DType::I32);
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(AdaptiveMaxPool3dBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(&indices)?)),
                input_shape: self.shape().clone(),
            }))
        } else {
            None
        };
        let values = Self::from_buffer_with_grad(val_buf, out_shape, self.dtype(), grad_fn);
        Ok((values, indices))
    }

    /// Partial inverse of 2D max pooling over 3D `[C, H, W]` or 4D `[N, C, H, W]` inputs matching
    /// `torch.nn.functional.max_unpool2d`.
    pub fn max_unpool2d(
        &self,
        indices: &Tensor,
        kernel_size: [usize; 2],
        stride: Option<[usize; 2]>,
        padding: [usize; 2],
        output_size: Option<[usize; 2]>,
    ) -> FireResult<Self> {
        validate_same_device("max_unpool2d", self, indices)?;
        validate_float_dtype("max_unpool2d", self)?;
        if !matches!(indices.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "max_unpool2d: indices must be I32 or I64, got {}",
                indices.dtype()
            )));
        }
        if self.rank() != 3 && self.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "max_unpool2d expects 3D [C, H, W] or 4D [N, C, H, W] input, got {}",
                self.shape()
            )));
        }
        if self.shape() != indices.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "max_unpool2d: input shape {} does not match indices shape {}",
                self.shape(),
                indices.shape()
            )));
        }
        let stride = stride.unwrap_or(kernel_size);
        if kernel_size.contains(&0) || stride.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "max_unpool2d requires positive kernel_size ({kernel_size:?}) and stride ({stride:?})"
            )));
        }
        let params = MaxUnpool2dParams {
            kernel_size,
            stride,
            padding,
            output_size,
        };
        let (out_shape, out_buf) = Tensor::with_two_views(self, indices, |vx, vi| {
            fire_backend::run_max_unpool2d(vx, vi, params)
        })?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(MaxUnpool2dBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(indices)?)),
                input_shape: self.shape().clone(),
                params,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    // ------------------------------------------------------------------------
    // 3D Normalization, Local Response Norm, Channel Shuffle & Bilinear
    // ------------------------------------------------------------------------

    /// Functional 3D Batch Normalization over 5D `[N, C, D, H, W]` inputs matching
    /// `torch.nn.functional.batch_norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_norm3d(
        &self,
        running_mean: Option<&Tensor>,
        running_var: Option<&Tensor>,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        training: bool,
        momentum: f64,
        eps: f64,
    ) -> FireResult<Self> {
        if self.rank() != 5 {
            return Err(FireError::ShapeMismatch(format!(
                "batch_norm3d expects 5D [N, C, D, H, W] input, got {}",
                self.shape()
            )));
        }
        let dims = self.dims();
        let (n, c, d, h, w) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
        let spatial = d
            .checked_mul(h)
            .and_then(|dh| dh.checked_mul(w))
            .ok_or_else(|| FireError::InvalidArgument("batch_norm3d: D * H * W overflow".into()))?;
        let flat = self.reshape(&[n, c, spatial])?;
        let out = crate::ops::spatial_ext::batch_norm1d(
            &flat,
            running_mean,
            running_var,
            weight,
            bias,
            training,
            momentum,
            eps,
        )?;
        out.reshape(dims)
    }

    /// Functional 3D Instance Normalization over 4D `[C, D, H, W]` or 5D `[N, C, D, H, W]` inputs
    /// matching `torch.nn.functional.instance_norm` / `torch.nn.InstanceNorm3d`.
    #[allow(clippy::too_many_arguments)]
    pub fn instance_norm3d(
        &self,
        running_mean: Option<&Tensor>,
        running_var: Option<&Tensor>,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        use_input_stats: bool,
        momentum: f64,
        eps: f64,
    ) -> FireResult<Self> {
        let dims = self.dims();
        let (n, c, d, h, w) = match self.rank() {
            4 => (1, dims[0], dims[1], dims[2], dims[3]),
            5 => (dims[0], dims[1], dims[2], dims[3], dims[4]),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "instance_norm3d expects 4D [C, D, H, W] or 5D [N, C, D, H, W] input, got {}",
                    self.shape()
                )));
            }
        };
        let spatial = d
            .checked_mul(h)
            .and_then(|dh| dh.checked_mul(w))
            .ok_or_else(|| {
                FireError::InvalidArgument("instance_norm3d: D * H * W overflow".into())
            })?;
        let flat = self.reshape(&[n, c, spatial])?;
        let out = crate::ops::spatial_ext::instance_norm(
            &flat,
            running_mean,
            running_var,
            weight,
            bias,
            use_input_stats,
            momentum,
            eps,
        )?;
        out.reshape(dims)
    }

    /// Local Response Normalization across channels (dim 1) for rank >= 3 `[N, C, ...]` inputs,
    /// matching `torch.nn.functional.local_response_norm`.
    pub fn local_response_norm(
        &self,
        size: usize,
        alpha: f64,
        beta: f64,
        k: f64,
    ) -> FireResult<Self> {
        validate_float_dtype("local_response_norm", self)?;
        if self.rank() < 3 {
            return Err(FireError::ShapeMismatch(format!(
                "local_response_norm expects input of rank >= 3, got {}",
                self.shape()
            )));
        }
        if size == 0 {
            return Err(FireError::InvalidArgument(
                "local_response_norm: size must be >= 1, got 0".into(),
            ));
        }
        if !alpha.is_finite() || !beta.is_finite() || !k.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "local_response_norm: alpha ({alpha}), beta ({beta}), and k ({k}) must be finite"
            )));
        }
        if self.numel() == 0 {
            return self.clone_tensor();
        }

        let dims = self.dims();
        let n = dims[0];
        let c = dims[1];
        let spatial: usize = dims[2..].iter().copied().product();
        let pad_left = (size / 2) as isize;
        let pad_right = ((size - 1) / 2) as isize;

        let sq = self.square()?.reshape(&[n, 1, c, spatial])?;
        let padded = if pad_left > 0 || pad_right > 0 {
            sq.pad(&[0, 0, pad_left, pad_right], 0.0)?
        } else {
            sq
        };
        let pooled = padded
            .avg_pool2d([size, 1], [1, 1], [0, 0], true)?
            .reshape(dims)?;
        let alpha_t = scalar_const_f64_like(alpha, &pooled)?;
        let k_t = scalar_const_f64_like(k, &pooled)?;
        let base = pooled.mul(&alpha_t)?.add(&k_t)?;
        let denom = positive_pow(&base, beta)?;
        self.div(&denom)
    }

    /// Channel shuffle across channel dim 1 for rank >= 3 `[N, C, ...]` inputs matching
    /// `torch.nn.functional.channel_shuffle`.
    pub fn channel_shuffle(&self, groups: usize) -> FireResult<Self> {
        if self.rank() < 3 {
            return Err(FireError::ShapeMismatch(format!(
                "channel_shuffle expects input with rank >= 3, got {}",
                self.shape()
            )));
        }
        if groups == 0 {
            return Err(FireError::InvalidArgument(
                "channel_shuffle: groups must be positive, got 0".into(),
            ));
        }
        let dims = self.dims();
        let n = dims[0];
        let c = dims[1];
        if !c.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "channel_shuffle: number of channels ({c}) must be divisible by groups ({groups})"
            )));
        }
        if self.numel() == 0 {
            return self.clone_tensor();
        }
        let channels_per_group = c / groups;
        let spatial: usize = dims[2..].iter().copied().product();
        self.reshape(&[n, groups, channels_per_group, spatial])?
            .transpose(1, 2)?
            .contiguous()?
            .reshape(dims)
    }

    /// Bilinear transformation `y[..., o] = sum_{i,j} x1[..., i] * W[o, i, j] * x2[..., j] + b[o]`
    /// matching `torch.nn.functional.bilinear` (`ATen/native/Linear.cpp`).
    pub fn bilinear(
        &self,
        input2: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
    ) -> FireResult<Self> {
        validate_same_device("bilinear", self, input2)?;
        validate_same_device("bilinear", self, weight)?;
        if let Some(b) = bias {
            validate_same_device("bilinear", self, b)?;
        }
        validate_same_dtype("bilinear", self, input2)?;
        validate_same_dtype("bilinear", self, weight)?;
        if let Some(b) = bias {
            validate_same_dtype("bilinear", self, b)?;
        }
        validate_float_dtype("bilinear", self)?;

        if self.rank() == 0 || input2.rank() == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "bilinear expects inputs of rank >= 1, got {} and {}",
                self.shape(),
                input2.shape()
            )));
        }
        if self.rank() != input2.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "bilinear: input1 rank {} does not match input2 rank {}",
                self.rank(),
                input2.rank()
            )));
        }
        let batch_dims = &self.dims()[..self.rank() - 1];
        if batch_dims != &input2.dims()[..input2.rank() - 1] {
            return Err(FireError::ShapeMismatch(format!(
                "bilinear: input1 batch dims {batch_dims:?} do not match input2 batch dims {:?}",
                &input2.dims()[..input2.rank() - 1]
            )));
        }
        if weight.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "bilinear: weight must be 3D [out_features, in1, in2], got {}",
                weight.shape()
            )));
        }
        let (out_features, w_in1, w_in2) = (weight.dims()[0], weight.dims()[1], weight.dims()[2]);
        let in1 = self.dims()[self.rank() - 1];
        let in2 = input2.dims()[input2.rank() - 1];
        if in1 != w_in1 || in2 != w_in2 {
            return Err(FireError::ShapeMismatch(format!(
                "bilinear: input feature dims ({in1}, {in2}) do not match weight {}",
                weight.shape()
            )));
        }
        if let Some(b) = bias {
            if b.rank() != 1 || b.dims()[0] != out_features {
                return Err(FireError::ShapeMismatch(format!(
                    "bilinear: bias shape {} must match [out_features={out_features}]",
                    b.shape()
                )));
            }
        }

        let batch_elems: usize = batch_dims.iter().copied().product();
        let mut out_dims = batch_dims.to_vec();
        out_dims.push(out_features);
        let any_req_grad = self.requires_grad()
            || input2.requires_grad()
            || weight.requires_grad()
            || bias.is_some_and(Tensor::requires_grad);
        if batch_elems == 0 || out_features == 0 {
            let out = Tensor::zeros(&out_dims, self.dtype(), self.device())?;
            if is_grad_enabled() && any_req_grad {
                return Ok(out.attach_grad_fn(Arc::new(BilinearEmptyBackward {
                    state: SavedSlot::new((
                        self.clone(),
                        input2.clone(),
                        weight.clone(),
                        bias.cloned(),
                    )),
                    sum_bias_grad: false,
                })));
            }
            return Ok(out);
        }
        if in1 == 0 || in2 == 0 {
            let out = no_grad(|| -> FireResult<Tensor> {
                let z = Tensor::zeros(&out_dims, self.dtype(), self.device())?;
                if let Some(b) = bias {
                    z.add(b)
                } else {
                    Ok(z)
                }
            })?;
            if is_grad_enabled() && any_req_grad {
                return Ok(out.attach_grad_fn(Arc::new(BilinearEmptyBackward {
                    state: SavedSlot::new((
                        self.clone(),
                        input2.clone(),
                        weight.clone(),
                        bias.cloned(),
                    )),
                    sum_bias_grad: true,
                })));
            }
            return Ok(out);
        }

        let out_in1 = out_features.checked_mul(in1).ok_or_else(|| {
            FireError::InvalidArgument("bilinear: out_features * in1 overflow".into())
        })?;
        let x1_2d = self.reshape(&[batch_elems, in1])?;
        let x2_2d = input2.reshape(&[batch_elems, in2])?;
        let w_2d = weight.reshape(&[out_in1, in2])?;
        let t1 =
            x2_2d
                .matmul(&w_2d.transpose(0, 1)?)?
                .reshape(&[batch_elems, out_features, in1])?;
        let mut out = t1
            .mul(&x1_2d.unsqueeze(1)?)?
            .sum_dim(-1, false)?
            .reshape(&out_dims)?;
        if let Some(b) = bias {
            out = out.add(b)?;
        }
        Ok(out)
    }
}

// ============================================================================
// Comprehensive Unit Tests (Forward Parity, F64 Gradcheck, Errors & Live iGPU)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
    use fire_types::Device;

    fn f64_t(data: &[f64], shape: &[usize], req_grad: bool) -> Tensor {
        Tensor::from_f64(data, shape, Device::Cpu)
            .unwrap()
            .with_requires_grad(req_grad)
    }

    fn f32_t(data: &[f32], shape: &[usize], dev: Device, req_grad: bool) -> Tensor {
        Tensor::from_f32(data, shape, dev)
            .unwrap()
            .with_requires_grad(req_grad)
    }

    fn seq_f64(len: usize, start: f64, step: f64) -> Vec<f64> {
        (0..len).map(|i| start + (i as f64) * step).collect()
    }

    fn assert_close_f64(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "{label}[{i}]: actual={a}, expected={e}, diff={}",
                (a - e).abs()
            );
        }
    }

    fn assert_close_f32(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "{label}[{i}]: actual={a}, expected={e}, diff={}",
                (a - e).abs()
            );
        }
    }

    fn weighted_backward(y: &Tensor) {
        let proj_vals: Vec<f32> = (0..y.numel())
            .map(|i| ((i as f32 + 1.0) * 0.713).sin() + 0.35)
            .collect();
        let proj = Tensor::from_f32(&proj_vals, y.dims(), y.device()).unwrap();
        y.mul(&proj)
            .unwrap()
            .sum_dims(&[], false)
            .unwrap()
            .backward()
            .unwrap();
    }

    // ---------------- Metric & Distance Ops ----------------

    #[test]
    fn test_cosine_similarity_parity_zero_broadcast_and_gradcheck() {
        let x1 = f64_t(&[1.0, 2.0, -1.0, 0.5, -1.5, 2.0], &[2, 3], true);
        let x2 = f64_t(&[3.0, -1.0, 2.0, -0.5, 1.0, 1.5], &[2, 3], true);
        let out = x1.cosine_similarity(&x2, 1, 1e-8).unwrap();
        assert_eq!(out.dims(), &[2]);
        let r0 = (3.0 - 2.0 - 2.0) / (6.0_f64.sqrt() * 14.0_f64.sqrt());
        let r1 = (-0.25 - 1.5 + 3.0) / (6.5_f64.sqrt() * 3.5_f64.sqrt());
        assert_close_f64(&out.to_f64_vec().unwrap(), &[r0, r1], 1e-12, "cos_sim");

        // Negative dim and broadcasting ([3] vs [2, 3])
        let b1 = f64_t(&[1.0, 2.0, -1.0], &[3], true);
        let out_b = b1.cosine_similarity(&x2, -1, 1e-8).unwrap();
        assert_eq!(out_b.dims(), &[2]);
        gradcheck(
            |ins| ins[0].cosine_similarity(&ins[1], -1, 1e-8),
            &[&b1, &x2],
            GradcheckConfig::default(),
        )
        .unwrap();

        // Zero vectors must produce finite zero output and zero gradients (no NaN)
        let z1 = f64_t(&[0.0, 0.0, 1.0, 2.0], &[2, 2], true);
        let z2 = f64_t(&[0.0, 0.0, 3.0, -1.0], &[2, 2], true);
        let zy = z1.cosine_similarity(&z2, 1, 1e-8).unwrap();
        zy.sum_dims(&[], false).unwrap().backward().unwrap();
        let gz1 = z1.grad().unwrap().to_f64_vec().unwrap();
        let gz2 = z2.grad().unwrap().to_f64_vec().unwrap();
        assert!(gz1.iter().all(|v| v.is_finite()));
        assert!(gz2.iter().all(|v| v.is_finite()));
        assert_close_f64(&gz1[..2], &[0.0, 0.0], 1e-12, "cos_sim zero gx1");
        assert_close_f64(&gz2[..2], &[0.0, 0.0], 1e-12, "cos_sim zero gx2");

        // Error contract: negative eps
        assert!(matches!(
            x1.cosine_similarity(&x2, 1, -1e-5),
            Err(FireError::InvalidArgument(_))
        ));
    }

    #[test]
    fn test_pairwise_distance_all_p_and_gradcheck() {
        let u = f64_t(&[1.2, -0.7, 2.3, -1.1, 0.5, 1.8], &[2, 3], true);
        let v = f64_t(&[-0.3, 1.4, 0.6, 0.4, -0.8, 0.2], &[2, 3], true);
        for p in [
            2.0,
            1.0,
            3.0,
            1.5,
            0.5,
            -2.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            for keepdim in [false, true] {
                let d = u.pairwise_distance(&v, p, 1e-6, keepdim).unwrap();
                assert_eq!(d.dims(), if keepdim { &[2, 1][..] } else { &[2][..] });
                gradcheck(
                    |ins| ins[0].pairwise_distance(&ins[1], p, 1e-6, keepdim),
                    &[&u, &v],
                    GradcheckConfig::default(),
                )
                .unwrap();
            }
        }

        // p == 0.0 counts non-zero elements in (u - v + eps)
        let d0 = u.pairwise_distance(&v, 0.0, 1e-6, false).unwrap();
        assert_close_f64(&d0.to_f64_vec().unwrap(), &[3.0, 3.0], 1e-12, "pdist p=0");

        // Identical inputs: ||0 + eps||_2 = sqrt(D) * eps (exact PyTorch +eps inside norm)
        let eq_a = f64_t(&[1.0, 2.0, 3.0], &[3], true);
        let eq_b = f64_t(&[1.0, 2.0, 3.0], &[3], true);
        let d_eq = eq_a.pairwise_distance(&eq_b, 2.0, 1e-6, false).unwrap();
        assert_eq!(d_eq.dims(), &[] as &[usize]);
        assert_close_f64(
            &d_eq.to_f64_vec().unwrap(),
            &[3.0_f64.sqrt() * 1e-6],
            1e-15,
            "pdist 1D equal +eps",
        );

        // 2D + 1D broadcast
        let v1 = f64_t(&[0.2, -0.4, 0.9], &[3], true);
        gradcheck(
            |ins| ins[0].pairwise_distance(&ins[1], 2.0, 1e-6, false),
            &[&u, &v1],
            GradcheckConfig::default(),
        )
        .unwrap();
    }

    // ---------------- Ranking & NLL Losses ----------------

    #[test]
    fn test_triplet_margin_loss_parity_and_gradcheck() {
        let a = f64_t(&[0.5, -0.3, 1.1, -0.8, 0.4, 0.2], &[2, 3], true);
        let p = f64_t(&[1.2, 0.4, -0.1, 0.1, -0.5, 0.9], &[2, 3], true);
        let n = f64_t(&[0.6, -0.1, 0.8, -0.5, 0.2, 0.3], &[2, 3], true);

        for swap in [false, true] {
            for red in [LossReduction::None, LossReduction::Mean, LossReduction::Sum] {
                gradcheck(
                    |ins| ins[0].triplet_margin_loss(&ins[1], &ins[2], 1.5, 2.0, 1e-6, swap, red),
                    &[&a, &p, &n],
                    GradcheckConfig::default(),
                )
                .unwrap();
            }
        }
        assert!(matches!(
            a.triplet_margin_loss(&p, &n, 0.0, 2.0, 1e-6, false, LossReduction::Mean),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            a.triplet_margin_loss(&p, &n, 1.0, 2.0, 1e-6, false, LossReduction::BatchMean),
            Err(FireError::InvalidArgument(_))
        ));
    }

    #[test]
    fn test_margin_ranking_and_hinge_embedding_loss_gradcheck() {
        let x1 = f64_t(&[0.2, 1.5, -0.4, 0.6], &[4], true);
        let x2 = f64_t(&[0.9, 0.1, -0.2, 1.3], &[4], true);
        let y = f64_t(&[1.0, -1.0, 1.0, -1.0], &[4], false);

        let mr = x1
            .margin_ranking_loss(&x2, &y, 0.5, LossReduction::None)
            .unwrap();
        // max(0, -y*(x1-x2)+0.5) = [1.2, 1.9, 0.7, 0.0] (element 3 raw = -0.2, off ReLU kink)
        assert_close_f64(
            &mr.to_f64_vec().unwrap(),
            &[1.2, 1.9, 0.7, 0.0],
            1e-12,
            "mr",
        );
        for red in [LossReduction::None, LossReduction::Mean, LossReduction::Sum] {
            gradcheck(
                |ins| ins[0].margin_ranking_loss(&ins[1], &y, 0.5, red),
                &[&x1, &x2],
                GradcheckConfig::default(),
            )
            .unwrap();
        }
        assert!(matches!(
            x1.margin_ranking_loss(&x2, &y, 0.5, LossReduction::BatchMean),
            Err(FireError::InvalidArgument(_))
        ));

        let hx = f64_t(&[0.4, 0.3, -0.5, 1.6], &[4], true);
        let hy = f64_t(&[1.0, -1.0, 1.0, -1.0], &[4], false);
        let hl = hx
            .hinge_embedding_loss(&hy, 1.2, LossReduction::None)
            .unwrap();
        assert_close_f64(
            &hl.to_f64_vec().unwrap(),
            &[0.4, 0.9, -0.5, 0.0],
            1e-12,
            "hinge",
        );
        for red in [LossReduction::None, LossReduction::Mean, LossReduction::Sum] {
            gradcheck(
                |ins| ins[0].hinge_embedding_loss(&hy, 1.2, red),
                &[&hx],
                GradcheckConfig::default(),
            )
            .unwrap();
        }
        assert!(matches!(
            hx.hinge_embedding_loss(&hy, 1.2, LossReduction::BatchMean),
            Err(FireError::InvalidArgument(_))
        ));
    }

    #[test]
    fn test_poisson_and_gaussian_nll_loss_parity_and_gradcheck() {
        let inp = f64_t(&[0.5, 1.0, 1.5, 2.0], &[4], true);
        let tgt = f64_t(&[0.0, 0.5, 1.0, 2.5], &[4], false);

        let p_log_full = inp
            .poisson_nll_loss(&tgt, true, true, 1e-8, LossReduction::None)
            .unwrap();
        let expected_p = [
            0.5_f64.exp(),
            1.0_f64.exp() - 0.5,
            1.5_f64.exp() - 1.5,
            2.0_f64.exp() - 5.0
                + (2.5 * 2.5_f64.ln() - 2.5 + 0.5 * (std::f64::consts::TAU * 2.5).ln()),
        ];
        assert_close_f64(
            &p_log_full.to_f64_vec().unwrap(),
            &expected_p,
            1e-12,
            "poisson full",
        );

        for log_input in [true, false] {
            for full in [false, true] {
                for red in [LossReduction::None, LossReduction::Mean, LossReduction::Sum] {
                    gradcheck(
                        |ins| ins[0].poisson_nll_loss(&tgt, log_input, full, 1e-8, red),
                        &[&inp],
                        GradcheckConfig::default(),
                    )
                    .unwrap();
                }
            }
        }
        assert!(matches!(
            inp.poisson_nll_loss(&tgt, true, false, 1e-8, LossReduction::BatchMean),
            Err(FireError::InvalidArgument(_))
        ));

        // Gaussian NLL (heteroscedastic [2, 3] and homoscedastic [2, 1] / [2])
        let gx = f64_t(&[0.5, -0.3, 1.2, -0.7, 0.9, 0.1], &[2, 3], true);
        let gt = f64_t(&[0.2, 0.4, 0.8, -0.1, 0.5, -0.4], &[2, 3], false);
        let gv_full = f64_t(&[0.4, 0.8, 1.2, 0.5, 0.7, 1.1], &[2, 3], true);
        let gv_homo = f64_t(&[0.6, 1.3], &[2], true);
        let gv_homo2 = f64_t(&[0.6, 1.3], &[2, 1], true);

        for full in [false, true] {
            for red in [LossReduction::None, LossReduction::Mean, LossReduction::Sum] {
                gradcheck(
                    |ins| ins[0].gaussian_nll_loss(&gt, &ins[1], full, 1e-6, red),
                    &[&gx, &gv_full],
                    GradcheckConfig::default(),
                )
                .unwrap();
            }
            gradcheck(
                |ins| ins[0].gaussian_nll_loss(&gt, &ins[1], full, 1e-6, LossReduction::Mean),
                &[&gx, &gv_homo],
                GradcheckConfig::default(),
            )
            .unwrap();
            gradcheck(
                |ins| ins[0].gaussian_nll_loss(&gt, &ins[1], full, 1e-6, LossReduction::Sum),
                &[&gx, &gv_homo2],
                GradcheckConfig::default(),
            )
            .unwrap();
        }

        // Error contracts: negative var, eps <= 0, bad var shape, BatchMean
        let neg_v = f64_t(&[0.5, -0.1], &[2], false);
        assert!(matches!(
            gx.gaussian_nll_loss(&gt, &neg_v, false, 1e-6, LossReduction::Mean),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            gx.gaussian_nll_loss(&gt, &gv_full, false, 0.0, LossReduction::Mean),
            Err(FireError::InvalidArgument(_))
        ));
        let bad_v = f64_t(&[1.0], &[1, 1], false);
        assert!(matches!(
            gx.gaussian_nll_loss(&gt, &bad_v, false, 1e-6, LossReduction::Mean),
            Err(FireError::ShapeMismatch(_))
        ));
        let gx3 = f64_t(&seq_f64(2 * 3 * 4, 0.1, 0.05), &[2, 3, 4], false);
        let gt3 = f64_t(&seq_f64(2 * 3 * 4, 0.0, 0.05), &[2, 3, 4], false);
        let bad_v3 = f64_t(&[], &[2, 0, 1], false);
        assert!(matches!(
            gx3.gaussian_nll_loss(&gt3, &bad_v3, false, 1e-6, LossReduction::Mean),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            gx.gaussian_nll_loss(&gt, &gv_full, false, 1e-6, LossReduction::BatchMean),
            Err(FireError::InvalidArgument(_))
        ));
    }

    #[test]
    fn test_error_contracts_all_ops() {
        let s0 = f64_t(&[1.0], &[], false);
        assert!(matches!(
            s0.pairwise_distance(&s0, 2.0, 1e-6, false),
            Err(FireError::ShapeMismatch(_))
        ));

        let x2 = f64_t(&[1.0, 2.0, 3.0, 4.0], &[2, 2], false);
        let x1 = f64_t(&[1.0, 2.0], &[2], false);
        assert!(matches!(
            x2.triplet_margin_loss(&x1, &x2, 1.0, 2.0, 1e-6, false, LossReduction::Mean),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            x2.margin_ranking_loss(&x1, &x2, 0.5, LossReduction::Mean),
            Err(FireError::ShapeMismatch(_))
        ));

        // batch_norm3d / instance_norm3d rank & eval checks
        let x4 = f64_t(&[1.0; 16], &[2, 2, 2, 2], false);
        let x3 = f64_t(&[1.0; 8], &[2, 2, 2], false);
        assert!(matches!(
            x4.batch_norm3d(None, None, None, None, true, 0.1, 1e-5),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            x3.instance_norm3d(None, None, None, None, true, 0.1, 1e-5),
            Err(FireError::ShapeMismatch(_))
        ));

        // bilinear validation
        let w = f64_t(&[1.0; 12], &[2, 3, 2], false);
        let bad_b = f64_t(&[1.0; 3], &[3], false);
        let b1 = f64_t(&[1.0; 6], &[2, 3], false);
        let b2 = f64_t(&[1.0; 4], &[2, 2], false);
        let b2_bad = f64_t(&[1.0; 6], &[3, 2], false);
        assert!(matches!(
            b1.bilinear(&b2_bad, &w, None),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            b1.bilinear(&b2, &w, Some(&bad_b)),
            Err(FireError::ShapeMismatch(_))
        ));

        // pooling / unpool validation
        assert!(matches!(
            x1.max_pool1d(2, None, 0, 1, false),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            x3.max_pool1d(0, None, 0, 1, false),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            x3.max_pool3d([2, 2, 2], None, [0, 0, 0], [1, 1, 1], false),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            x4.max_unpool2d(&x4, [2, 2], None, [0, 0], None),
            Err(FireError::DTypeMismatch(_))
        ));
    }

    // ---------------- 1D & 3D Pooling + MaxUnpool2d ----------------

    #[test]
    fn test_pool1d_and_pool3d_and_max_unpool2d_gradcheck() {
        let x1 = f64_t(&seq_f64(2 * 2 * 7, -1.3, 0.19), &[2, 2, 7], true);
        gradcheck(
            |ins| ins[0].max_pool1d(3, Some(2), 1, 1, false),
            &[&x1],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| ins[0].max_pool1d(2, Some(2), 0, 2, true),
            &[&x1],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| ins[0].avg_pool1d(3, Some(2), 1, false, true),
            &[&x1],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| ins[0].avg_pool1d(3, Some(2), 1, true, false),
            &[&x1],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| ins[0].adaptive_avg_pool1d(3),
            &[&x1],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| Ok(ins[0].adaptive_max_pool1d(3)?.0),
            &[&x1],
            GradcheckConfig::default(),
        )
        .unwrap();

        let x3 = f64_t(
            &seq_f64(2 * 2 * 3 * 4 * 4, -2.0, 0.043),
            &[2, 2, 3, 4, 4],
            true,
        );
        gradcheck(
            |ins| ins[0].max_pool3d([2, 2, 2], Some([1, 2, 2]), [0, 0, 0], [1, 1, 1], false),
            &[&x3],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| ins[0].avg_pool3d([2, 2, 2], Some([1, 2, 2]), [0, 1, 0], false, false),
            &[&x3],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| ins[0].adaptive_avg_pool3d([2, 2, 3]),
            &[&x3],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| Ok(ins[0].adaptive_max_pool3d([2, 2, 2])?.0),
            &[&x3],
            GradcheckConfig::default(),
        )
        .unwrap();

        // max_pool2d -> max_unpool2d roundtrip + gradcheck
        let x2 = f64_t(&seq_f64(2 * 2 * 4 * 5, -1.7, 0.089), &[2, 2, 4, 5], true);
        let (pv, pi) = x2.max_pool2d([2, 2], [2, 2], [0, 0]).unwrap();
        let pv_leaf = pv.detach().with_requires_grad(true);
        let unp = pv_leaf
            .max_unpool2d(&pi, [2, 2], Some([2, 2]), [0, 0], Some([4, 5]))
            .unwrap();
        assert_eq!(unp.dims(), &[2, 2, 4, 5]);
        gradcheck(
            |ins| ins[0].max_unpool2d(&pi, [2, 2], Some([2, 2]), [0, 0], Some([4, 5])),
            &[&pv_leaf],
            GradcheckConfig::default(),
        )
        .unwrap();
    }

    // ---------------- 3D Norm, LRN, ChannelShuffle & Bilinear ----------------

    #[test]
    fn test_batch_norm3d_and_instance_norm3d_gradcheck() {
        let x = f64_t(
            &seq_f64(2 * 3 * 2 * 2 * 2, -1.2, 0.07),
            &[2, 3, 2, 2, 2],
            true,
        );
        let w = f64_t(&[1.1, 0.8, 1.3], &[3], true);
        let b = f64_t(&[-0.2, 0.3, 0.1], &[3], true);
        let rm = f64_t(&[0.0, 0.0, 0.0], &[3], false);
        let rv = f64_t(&[1.0, 1.0, 1.0], &[3], false);

        // Training mode updates running_mean/running_var in place
        let y_bn = x
            .batch_norm3d(Some(&rm), Some(&rv), Some(&w), Some(&b), true, 0.1, 1e-5)
            .unwrap();
        assert_eq!(y_bn.dims(), &[2, 3, 2, 2, 2]);
        assert!(rm.to_f64_vec().unwrap().iter().any(|&v| v.abs() > 1e-6));

        gradcheck(
            |ins| ins[0].batch_norm3d(None, None, Some(&ins[1]), Some(&ins[2]), true, 0.1, 1e-5),
            &[&x, &w, &b],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| {
                ins[0].batch_norm3d(
                    Some(&rm),
                    Some(&rv),
                    Some(&ins[1]),
                    Some(&ins[2]),
                    false,
                    0.1,
                    1e-5,
                )
            },
            &[&x, &w, &b],
            GradcheckConfig::default(),
        )
        .unwrap();

        // instance_norm3d (5D and unbatched 4D)
        let irm = f64_t(&[0.0, 0.0, 0.0], &[3], false);
        let irv = f64_t(&[1.0, 1.0, 1.0], &[3], false);
        let y_in5 = x
            .instance_norm3d(Some(&irm), Some(&irv), Some(&w), Some(&b), true, 0.1, 1e-5)
            .unwrap();
        assert_eq!(y_in5.dims(), &[2, 3, 2, 2, 2]);
        gradcheck(
            |ins| ins[0].instance_norm3d(None, None, Some(&ins[1]), Some(&ins[2]), true, 0.1, 1e-5),
            &[&x, &w, &b],
            GradcheckConfig::default(),
        )
        .unwrap();

        let x4 = f64_t(&seq_f64(3 * 2 * 2 * 2, -0.9, 0.09), &[3, 2, 2, 2], true);
        let y_in4 = x4
            .instance_norm3d(Some(&irm), Some(&irv), Some(&w), Some(&b), false, 0.1, 1e-5)
            .unwrap();
        assert_eq!(y_in4.dims(), &[3, 2, 2, 2]);
        gradcheck(
            |ins| ins[0].instance_norm3d(None, None, Some(&ins[1]), Some(&ins[2]), true, 0.1, 1e-5),
            &[&x4, &w, &b],
            GradcheckConfig::default(),
        )
        .unwrap();
    }

    #[test]
    fn test_local_response_norm_channel_shuffle_and_bilinear_gradcheck() {
        // LRN on 3D, 4D, 5D with odd and even sizes
        for shape in [&[2, 4, 3][..], &[2, 5, 2, 2][..], &[1, 4, 2, 2, 2][..]] {
            let numel: usize = shape.iter().copied().product();
            let x = f64_t(&seq_f64(numel, -0.8, 0.07), shape, true);
            for sz in [1, 2, 3, 4] {
                gradcheck(
                    |ins| ins[0].local_response_norm(sz, 0.25, 0.75, 1.0),
                    &[&x],
                    GradcheckConfig::default(),
                )
                .unwrap();
            }
        }
        let x2d = f64_t(&[1.0, 2.0, 3.0, 4.0], &[2, 2], false);
        assert!(matches!(
            x2d.local_response_norm(3, 1e-4, 0.75, 1.0),
            Err(FireError::ShapeMismatch(_))
        ));
        let x3d = f64_t(&[1.0; 8], &[2, 2, 2], false);
        assert!(matches!(
            x3d.local_response_norm(0, 1e-4, 0.75, 1.0),
            Err(FireError::InvalidArgument(_))
        ));

        // channel_shuffle
        let cs_x = f64_t(&seq_f64(2 * 6 * 2 * 2, 0.0, 1.0), &[2, 6, 2, 2], true);
        let cs_y = cs_x.channel_shuffle(3).unwrap();
        assert_eq!(cs_y.dims(), &[2, 6, 2, 2]);
        // Applying channel_shuffle(c/g) after channel_shuffle(g) restores input
        let cs_inv = cs_y.channel_shuffle(2).unwrap();
        assert_close_f64(
            &cs_inv.to_f64_vec().unwrap(),
            &cs_x.to_f64_vec().unwrap(),
            1e-12,
            "channel_shuffle inverse",
        );
        gradcheck(
            |ins| ins[0].channel_shuffle(3),
            &[&cs_x],
            GradcheckConfig::default(),
        )
        .unwrap();
        assert!(matches!(
            cs_x.channel_shuffle(4),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            cs_x.channel_shuffle(0),
            Err(FireError::InvalidArgument(_))
        ));

        // bilinear (1D, 2D, 3D batch, with and without bias)
        let w = f64_t(&seq_f64(4 * 3 * 2, -0.5, 0.06), &[4, 3, 2], true);
        let b = f64_t(&[0.1, -0.2, 0.3, -0.4], &[4], true);
        let bx1 = f64_t(&seq_f64(2 * 3, -0.4, 0.21), &[2, 3], true);
        let bx2 = f64_t(&seq_f64(2 * 2, 0.3, -0.27), &[2, 2], true);
        gradcheck(
            |ins| ins[0].bilinear(&ins[1], &ins[2], Some(&ins[3])),
            &[&bx1, &bx2, &w, &b],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| ins[0].bilinear(&ins[1], &ins[2], None),
            &[&bx1, &bx2, &w],
            GradcheckConfig::default(),
        )
        .unwrap();
        let bx1_3d = f64_t(&seq_f64(2 * 2 * 3, -0.3, 0.11), &[2, 2, 3], true);
        let bx2_3d = f64_t(&seq_f64(2 * 2 * 2, 0.5, -0.13), &[2, 2, 2], true);
        let by_3d = bx1_3d.bilinear(&bx2_3d, &w, Some(&b)).unwrap();
        assert_eq!(by_3d.dims(), &[2, 2, 4]);
    }

    // ---------------- Live OpenCL iGPU Zero-Fallback Parity ----------------

    #[test]
    fn test_live_igpu_zero_fallback_all_metric_pool_ops() {
        if !fire_backend::igpu_is_available() {
            return;
        }

        // 1) cosine_similarity, pairwise_distance (p=2, p=3, p=+inf), triplet, margin_ranking,
        //    hinge_embedding, poisson_nll, gaussian_nll
        {
            let av = vec![0.4f32, -0.8, 1.3, -0.5, 0.7, 0.2];
            let bv = vec![-0.3f32, 0.9, 0.4, 0.8, -0.2, 1.1];
            let cv = vec![0.6f32, -0.2, 0.9, -0.3, 0.5, -0.7];
            let yv = vec![1.0f32, -1.0, 1.0, -1.0, 1.0, -1.0];
            let tv = vec![0.0f32, 0.5, 1.0, 2.5, 3.0, 0.2];
            let vv = vec![0.4f32, 0.9, 1.2, 0.7, 0.5, 1.4];

            let ca = f32_t(&av, &[2, 3], Device::Cpu, true);
            let cb = f32_t(&bv, &[2, 3], Device::Cpu, true);
            let cc = f32_t(&cv, &[2, 3], Device::Cpu, true);
            let cy = f32_t(&yv, &[2, 3], Device::Cpu, false);
            let ct = f32_t(&tv, &[2, 3], Device::Cpu, false);
            let cvt = f32_t(&vv, &[2, 3], Device::Cpu, true);

            let c_loss = ca
                .cosine_similarity(&cb, 1, 1e-8)
                .unwrap()
                .sum_dims(&[], false)
                .unwrap()
                .add(
                    &ca.pairwise_distance(&cb, 2.0, 1e-6, false)
                        .unwrap()
                        .sum_dims(&[], false)
                        .unwrap(),
                )
                .unwrap()
                .add(
                    &ca.pairwise_distance(&cb, 3.0, 1e-6, false)
                        .unwrap()
                        .sum_dims(&[], false)
                        .unwrap(),
                )
                .unwrap()
                .add(
                    &ca.pairwise_distance(&cb, f64::INFINITY, 1e-6, false)
                        .unwrap()
                        .sum_dims(&[], false)
                        .unwrap(),
                )
                .unwrap()
                .add(
                    &ca.triplet_margin_loss(&cb, &cc, 1.5, 2.0, 1e-6, true, LossReduction::Mean)
                        .unwrap(),
                )
                .unwrap()
                .add(
                    &ca.margin_ranking_loss(&cb, &cy, 0.5, LossReduction::Mean)
                        .unwrap(),
                )
                .unwrap()
                .add(
                    &ca.hinge_embedding_loss(&cy, 1.0, LossReduction::Mean)
                        .unwrap(),
                )
                .unwrap()
                .add(
                    &ca.poisson_nll_loss(&ct, true, true, 1e-8, LossReduction::Mean)
                        .unwrap(),
                )
                .unwrap()
                .add(
                    &ca.gaussian_nll_loss(&cb, &cvt, true, 1e-6, LossReduction::Mean)
                        .unwrap(),
                )
                .unwrap();
            c_loss.backward().unwrap();

            let ga = f32_t(&av, &[2, 3], Device::Igpu, true);
            let gb = f32_t(&bv, &[2, 3], Device::Igpu, true);
            let gc = f32_t(&cv, &[2, 3], Device::Igpu, true);
            let gy = f32_t(&yv, &[2, 3], Device::Igpu, false);
            let gt = f32_t(&tv, &[2, 3], Device::Igpu, false);
            let gvt = f32_t(&vv, &[2, 3], Device::Igpu, true);

            let before = fire_backend::execution_stats();
            let g_loss = ga
                .cosine_similarity(&gb, 1, 1e-8)
                .unwrap()
                .sum_dims(&[], false)
                .unwrap()
                .add(
                    &ga.pairwise_distance(&gb, 2.0, 1e-6, false)
                        .unwrap()
                        .sum_dims(&[], false)
                        .unwrap(),
                )
                .unwrap()
                .add(
                    &ga.pairwise_distance(&gb, 3.0, 1e-6, false)
                        .unwrap()
                        .sum_dims(&[], false)
                        .unwrap(),
                )
                .unwrap()
                .add(
                    &ga.pairwise_distance(&gb, f64::INFINITY, 1e-6, false)
                        .unwrap()
                        .sum_dims(&[], false)
                        .unwrap(),
                )
                .unwrap()
                .add(
                    &ga.triplet_margin_loss(&gb, &gc, 1.5, 2.0, 1e-6, true, LossReduction::Mean)
                        .unwrap(),
                )
                .unwrap()
                .add(
                    &ga.margin_ranking_loss(&gb, &gy, 0.5, LossReduction::Mean)
                        .unwrap(),
                )
                .unwrap()
                .add(
                    &ga.hinge_embedding_loss(&gy, 1.0, LossReduction::Mean)
                        .unwrap(),
                )
                .unwrap()
                .add(
                    &ga.poisson_nll_loss(&gt, true, true, 1e-8, LossReduction::Mean)
                        .unwrap(),
                )
                .unwrap()
                .add(
                    &ga.gaussian_nll_loss(&gb, &gvt, true, 1e-6, LossReduction::Mean)
                        .unwrap(),
                )
                .unwrap();
            g_loss.backward().unwrap();
            let after = fire_backend::execution_stats();

            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "metric/ranking/NLL losses triggered CPU fallback on iGPU"
            );
            assert!(after.igpu_ops > before.igpu_ops);
            assert_close_f32(
                &g_loss.to_f32_vec().unwrap(),
                &c_loss.to_f32_vec().unwrap(),
                1e-3,
                "metric losses fwd",
            );
            assert_close_f32(
                &ga.grad().unwrap().to_f32_vec().unwrap(),
                &ca.grad().unwrap().to_f32_vec().unwrap(),
                1e-3,
                "metric losses grad_a",
            );
            assert_close_f32(
                &gvt.grad().unwrap().to_f32_vec().unwrap(),
                &cvt.grad().unwrap().to_f32_vec().unwrap(),
                1e-3,
                "metric losses grad_var",
            );
        }

        // 2) 1D/3D pooling + max_unpool2d on live iGPU
        {
            let v1: Vec<f32> = (0..2 * 2 * 8).map(|i| (i as f32) * 0.13 - 1.5).collect();
            let cx1 = f32_t(&v1, &[2, 2, 8], Device::Cpu, true);
            let cy1 = cx1
                .max_pool1d(2, Some(2), 0, 1, false)
                .unwrap()
                .add(&cx1.avg_pool1d(2, Some(2), 0, false, true).unwrap())
                .unwrap()
                .add(&cx1.adaptive_avg_pool1d(4).unwrap())
                .unwrap()
                .add(&cx1.adaptive_max_pool1d(4).unwrap().0)
                .unwrap();
            weighted_backward(&cy1);

            let gx1 = f32_t(&v1, &[2, 2, 8], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gy1 = gx1
                .max_pool1d(2, Some(2), 0, 1, false)
                .unwrap()
                .add(&gx1.avg_pool1d(2, Some(2), 0, false, true).unwrap())
                .unwrap()
                .add(&gx1.adaptive_avg_pool1d(4).unwrap())
                .unwrap()
                .add(&gx1.adaptive_max_pool1d(4).unwrap().0)
                .unwrap();
            weighted_backward(&gy1);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "pool1d ops triggered CPU fallback on iGPU"
            );
            assert_close_f32(
                &gy1.to_f32_vec().unwrap(),
                &cy1.to_f32_vec().unwrap(),
                1e-4,
                "pool1d fwd",
            );
            assert_close_f32(
                &gx1.grad().unwrap().to_f32_vec().unwrap(),
                &cx1.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "pool1d bwd",
            );

            let v3: Vec<f32> = (0..2 * 2 * 4 * 4 * 4)
                .map(|i| (i as f32) * 0.03 - 1.1)
                .collect();
            let cx3 = f32_t(&v3, &[2, 2, 4, 4, 4], Device::Cpu, true);
            let cy3 = cx3
                .max_pool3d([2, 2, 2], Some([2, 2, 2]), [0, 0, 0], [1, 1, 1], false)
                .unwrap()
                .add(
                    &cx3.avg_pool3d([2, 2, 2], Some([2, 2, 2]), [0, 0, 0], false, true)
                        .unwrap(),
                )
                .unwrap()
                .add(&cx3.adaptive_avg_pool3d([2, 2, 2]).unwrap())
                .unwrap()
                .add(&cx3.adaptive_max_pool3d([2, 2, 2]).unwrap().0)
                .unwrap();
            weighted_backward(&cy3);

            let gx3 = f32_t(&v3, &[2, 2, 4, 4, 4], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gy3 = gx3
                .max_pool3d([2, 2, 2], Some([2, 2, 2]), [0, 0, 0], [1, 1, 1], false)
                .unwrap()
                .add(
                    &gx3.avg_pool3d([2, 2, 2], Some([2, 2, 2]), [0, 0, 0], false, true)
                        .unwrap(),
                )
                .unwrap()
                .add(&gx3.adaptive_avg_pool3d([2, 2, 2]).unwrap())
                .unwrap()
                .add(&gx3.adaptive_max_pool3d([2, 2, 2]).unwrap().0)
                .unwrap();
            weighted_backward(&gy3);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "pool3d ops triggered CPU fallback on iGPU"
            );
            assert_close_f32(
                &gy3.to_f32_vec().unwrap(),
                &cy3.to_f32_vec().unwrap(),
                1e-4,
                "pool3d fwd",
            );
            assert_close_f32(
                &gx3.grad().unwrap().to_f32_vec().unwrap(),
                &cx3.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "pool3d bwd",
            );

            // max_unpool2d on live iGPU
            let v2: Vec<f32> = (0..2 * 2 * 4 * 4)
                .map(|i| (i as f32) * 0.11 - 2.0)
                .collect();
            let cx2 = f32_t(&v2, &[2, 2, 4, 4], Device::Cpu, true);
            let (cpv, cpi) = cx2.max_pool2d([2, 2], [2, 2], [0, 0]).unwrap();
            let cunp = cpv
                .max_unpool2d(&cpi, [2, 2], Some([2, 2]), [0, 0], None)
                .unwrap();
            weighted_backward(&cunp);

            let gx2 = f32_t(&v2, &[2, 2, 4, 4], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let (gpv, gpi) = gx2.max_pool2d([2, 2], [2, 2], [0, 0]).unwrap();
            let gunp = gpv
                .max_unpool2d(&gpi, [2, 2], Some([2, 2]), [0, 0], None)
                .unwrap();
            weighted_backward(&gunp);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "max_unpool2d triggered CPU fallback on iGPU"
            );
            assert_close_f32(
                &gunp.to_f32_vec().unwrap(),
                &cunp.to_f32_vec().unwrap(),
                1e-4,
                "max_unpool2d fwd",
            );
            assert_close_f32(
                &gx2.grad().unwrap().to_f32_vec().unwrap(),
                &cx2.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "max_unpool2d bwd",
            );
        }

        // 3) batch_norm3d, instance_norm3d, local_response_norm, channel_shuffle, bilinear
        {
            let v5: Vec<f32> = (0..2 * 4 * 2 * 2 * 2)
                .map(|i| (i as f32) * 0.05 - 1.2)
                .collect();
            let wv = vec![1.1f32, 0.9, 1.3, 0.7];
            let bv = vec![-0.1f32, 0.2, -0.3, 0.4];

            let cx = f32_t(&v5, &[2, 4, 2, 2, 2], Device::Cpu, true);
            let cw = f32_t(&wv, &[4], Device::Cpu, true);
            let cb = f32_t(&bv, &[4], Device::Cpu, true);
            let crm = f32_t(&[0.0; 4], &[4], Device::Cpu, false);
            let crv = f32_t(&[1.0; 4], &[4], Device::Cpu, false);
            let cy = cx
                .batch_norm3d(
                    Some(&crm),
                    Some(&crv),
                    Some(&cw),
                    Some(&cb),
                    true,
                    0.1,
                    1e-5,
                )
                .unwrap()
                .instance_norm3d(None, None, Some(&cw), Some(&cb), true, 0.1, 1e-5)
                .unwrap()
                .local_response_norm(3, 0.2, 0.75, 1.0)
                .unwrap()
                .channel_shuffle(2)
                .unwrap();
            weighted_backward(&cy);

            let gx = f32_t(&v5, &[2, 4, 2, 2, 2], Device::Igpu, true);
            let gw = f32_t(&wv, &[4], Device::Igpu, true);
            let gb = f32_t(&bv, &[4], Device::Igpu, true);
            let grm = f32_t(&[0.0; 4], &[4], Device::Igpu, false);
            let grv = f32_t(&[1.0; 4], &[4], Device::Igpu, false);
            let before = fire_backend::execution_stats();
            let gy = gx
                .batch_norm3d(
                    Some(&grm),
                    Some(&grv),
                    Some(&gw),
                    Some(&gb),
                    true,
                    0.1,
                    1e-5,
                )
                .unwrap()
                .instance_norm3d(None, None, Some(&gw), Some(&gb), true, 0.1, 1e-5)
                .unwrap()
                .local_response_norm(3, 0.2, 0.75, 1.0)
                .unwrap()
                .channel_shuffle(2)
                .unwrap();
            weighted_backward(&gy);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "bn3d/in3d/lrn/channel_shuffle triggered CPU fallback on iGPU"
            );
            assert_close_f32(
                &gy.to_f32_vec().unwrap(),
                &cy.to_f32_vec().unwrap(),
                1e-3,
                "norm/lrn/shuffle fwd",
            );
            assert_close_f32(
                &gx.grad().unwrap().to_f32_vec().unwrap(),
                &cx.grad().unwrap().to_f32_vec().unwrap(),
                1e-3,
                "norm/lrn/shuffle gx",
            );

            // bilinear on live iGPU
            let b1v = vec![0.3f32, -0.5, 0.8, 1.1, -0.2, 0.6];
            let b2v = vec![-0.4f32, 0.7, 0.2, -0.9];
            let bwv: Vec<f32> = (0..4 * 3 * 2).map(|i| (i as f32) * 0.08 - 0.9).collect();
            let bbv = vec![0.1f32, -0.2, 0.3, -0.4];
            let cb1 = f32_t(&b1v, &[2, 3], Device::Cpu, true);
            let cb2 = f32_t(&b2v, &[2, 2], Device::Cpu, true);
            let cbw = f32_t(&bwv, &[4, 3, 2], Device::Cpu, true);
            let cbb = f32_t(&bbv, &[4], Device::Cpu, true);
            let cby = cb1.bilinear(&cb2, &cbw, Some(&cbb)).unwrap();
            weighted_backward(&cby);

            let gb1 = f32_t(&b1v, &[2, 3], Device::Igpu, true);
            let gb2 = f32_t(&b2v, &[2, 2], Device::Igpu, true);
            let gbw = f32_t(&bwv, &[4, 3, 2], Device::Igpu, true);
            let gbb = f32_t(&bbv, &[4], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gby = gb1.bilinear(&gb2, &gbw, Some(&gbb)).unwrap();
            weighted_backward(&gby);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "bilinear triggered CPU fallback on iGPU"
            );
            assert_close_f32(
                &gby.to_f32_vec().unwrap(),
                &cby.to_f32_vec().unwrap(),
                1e-4,
                "bilinear fwd",
            );
            assert_close_f32(
                &gbw.grad().unwrap().to_f32_vec().unwrap(),
                &cbw.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "bilinear gw",
            );
        }
    }

    // ---------------- Wave 9 Remediation Unit Tests (M3, M4, M5, Minor 3) ----------------

    #[test]
    fn test_m3_gaussian_nll_and_cosine_similarity_eps_boundary_and_create_graph() {
        use crate::autograd::{grad, grad_ext};

        // 1) gaussian_nll_loss counterexample: x=[2.0], t=[1.0], eps=1e-6, var in {0.0, 1e-8, 1e-6}
        //    Exact dL/dvar = 0.5 * (1/eps - 1/eps^2) = -499_999_500_000.0 (~ -5e11)
        let expected_gv = 0.5 * (1.0 / 1e-6 - 1.0 / 1e-12);
        for v_val in [0.0f64, 1e-8, 1e-6] {
            let x = f64_t(&[2.0], &[1], false);
            let t = f64_t(&[1.0], &[1], false);
            let var = f64_t(&[v_val], &[1], true);
            let loss = x
                .gaussian_nll_loss(&t, &var, false, 1e-6, LossReduction::Sum)
                .unwrap();
            let g1 = grad(&[&loss], &[&var], None, true, false).unwrap()[0]
                .clone()
                .unwrap();
            let g2 = grad(&[&loss], &[&var], None, false, false).unwrap()[0]
                .clone()
                .unwrap();
            assert_close_f64(
                &g1.to_f64_vec().unwrap(),
                &[expected_gv],
                1e3,
                "m3 gnll retain_graph g1",
            );
            assert_close_f64(
                &g2.to_f64_vec().unwrap(),
                &[expected_gv],
                1e3,
                "m3 gnll retain_graph g2",
            );
        }

        // create_graph=true on gaussian_nll_loss at var=0.0
        {
            let x = f64_t(&[2.0], &[1], false);
            let t = f64_t(&[1.0], &[1], false);
            let var = f64_t(&[0.0], &[1], true);
            let loss = x
                .gaussian_nll_loss(&t, &var, false, 1e-6, LossReduction::Sum)
                .unwrap();
            let g1 = grad_ext(
                &[loss],
                std::slice::from_ref(&var),
                None,
                false,
                true,
                false,
            )
            .unwrap()[0]
                .clone()
                .unwrap();
            assert!(g1.requires_grad());
            assert_close_f64(
                &g1.to_f64_vec().unwrap(),
                &[expected_gv],
                1e3,
                "m3 gnll create_graph g1",
            );
            let g2 = grad_ext(&[g1], std::slice::from_ref(&var), None, false, false, false)
                .unwrap()[0]
                .clone()
                .unwrap();
            // d^2L/dvar^2 = 0.5 * (-1/eps^2 + 2/eps^3)
            let expected_g2 = 0.5 * (-1.0 / 1e-12 + 2.0 / 1e-18);
            assert_close_f64(
                &g2.to_f64_vec().unwrap(),
                &[expected_g2],
                1e9,
                "m3 gnll create_graph g2",
            );
        }

        // 2) cosine_similarity counterexamples:
        //    x1=[1e-8, 0.0], x2=[1.0, 0.0], eps=1e-8 -> grad_x1=[0.0, 0.0]
        //    x1=[5e-9, 0.0], x2=[1.0, 0.0], eps=1e-8 -> grad_x1=[5e7, 0.0]
        {
            let x1_eq = f64_t(&[1e-8, 0.0], &[2], true);
            let x2 = f64_t(&[1.0, 0.0], &[2], false);
            let y_eq = x1_eq.cosine_similarity(&x2, 0, 1e-8).unwrap();
            y_eq.backward().unwrap();
            assert_close_f64(
                &x1_eq.grad().unwrap().to_f64_vec().unwrap(),
                &[0.0, 0.0],
                1e-6,
                "m3 cos_sim at eps",
            );

            let x1_lt = f64_t(&[5e-9, 0.0], &[2], true);
            let y_lt = x1_lt.cosine_similarity(&x2, 0, 1e-8).unwrap();
            let g1 = grad_ext(
                &[y_lt],
                std::slice::from_ref(&x1_lt),
                None,
                false,
                true,
                false,
            )
            .unwrap()[0]
                .clone()
                .unwrap();
            assert!(g1.requires_grad());
            assert_close_f64(
                &g1.to_f64_vec().unwrap(),
                &[5e7, 0.0],
                1e-2,
                "m3 cos_sim below eps",
            );
        }

        // Live iGPU zero-fallback verification for both counterexamples
        if fire_backend::igpu_is_available() {
            let before = fire_backend::execution_stats();
            let gx = f32_t(&[2.0], &[1], Device::Igpu, false);
            let gt = f32_t(&[1.0], &[1], Device::Igpu, false);
            let gv = f32_t(&[0.0], &[1], Device::Igpu, true);
            let gl = gx
                .gaussian_nll_loss(&gt, &gv, false, 1e-6, LossReduction::Sum)
                .unwrap();
            gl.backward().unwrap();

            let gc1_eq = f32_t(&[1e-8, 0.0], &[2], Device::Igpu, true);
            let gc1_lt = f32_t(&[5e-9, 0.0], &[2], Device::Igpu, true);
            let gc2 = f32_t(&[1.0, 0.0], &[2], Device::Igpu, false);
            gc1_eq
                .cosine_similarity(&gc2, 0, 1e-8)
                .unwrap()
                .backward()
                .unwrap();
            gc1_lt
                .cosine_similarity(&gc2, 0, 1e-8)
                .unwrap()
                .backward()
                .unwrap();
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "m3 igpu fallback"
            );
            let got_gv = gv.grad().unwrap().to_f32_vec().unwrap()[0];
            assert!(
                (got_gv - expected_gv as f32).abs() / (expected_gv.abs() as f32) < 1e-4,
                "m3 igpu gnll grad_var={got_gv}"
            );
            assert_close_f32(
                &gc1_eq.grad().unwrap().to_f32_vec().unwrap(),
                &[0.0, 0.0],
                1e-2,
                "m3 igpu cos_sim at eps",
            );
            let got_lt = gc1_lt.grad().unwrap().to_f32_vec().unwrap();
            assert!(
                (got_lt[0] - 5e7f32).abs() / 5e7f32 < 1e-4 && got_lt[1].abs() < 1e-2,
                "m3 igpu cos_sim below eps={got_lt:?}"
            );
        }
    }

    #[test]
    fn test_m4_pairwise_distance_p0_autograd_and_neg_p_underflow() {
        let mut devs = vec![Device::Cpu];
        if fire_backend::igpu_is_available() {
            devs.push(Device::Igpu);
        }
        for dev in devs {
            let before = fire_backend::execution_stats();
            // p == 0.0 preserves requires_grad and produces zero gradients
            let a0 = f32_t(&[1.0, 2.0, 3.0], &[1, 3], dev, true);
            let b0 = f32_t(&[1.0, 0.0, 3.0], &[1, 3], dev, true);
            let d0 = a0.pairwise_distance(&b0, 0.0, 0.0, false).unwrap();
            assert!(d0.requires_grad());
            assert_close_f32(&d0.to_f32_vec().unwrap(), &[1.0], 1e-6, "m4 p=0 fwd");
            d0.sum_dims(&[], false).unwrap().backward().unwrap();
            assert_close_f32(
                &a0.grad().unwrap().to_f32_vec().unwrap(),
                &[0.0, 0.0, 0.0],
                1e-6,
                "m4 p=0 grad_a",
            );
            assert_close_f32(
                &b0.grad().unwrap().to_f32_vec().unwrap(),
                &[0.0, 0.0, 0.0],
                1e-6,
                "m4 p=0 grad_b",
            );

            // p == -2.0, eps == 0.0 underflow counterexample: diff = [1e-25_f32, 2.0]
            for p in [-2.0, -1.0, -0.5, -3.0] {
                let x1 = f32_t(&[1e-25_f32, 2.0], &[1, 2], dev, true);
                let x2 = f32_t(&[0.0, 0.0], &[1, 2], dev, true);
                let d = x1.pairwise_distance(&x2, p, 0.0, false).unwrap();
                d.sum_dims(&[], false).unwrap().backward().unwrap();
                let gx1 = x1.grad().unwrap().to_f32_vec().unwrap();
                let gx2 = x2.grad().unwrap().to_f32_vec().unwrap();
                assert!(
                    gx1.iter().all(|v| v.is_finite()),
                    "m4 p={p} {dev:?} grad_x1 non-finite: {gx1:?}"
                );
                assert!(
                    gx2.iter().all(|v| v.is_finite()),
                    "m4 p={p} {dev:?} grad_x2 non-finite: {gx2:?}"
                );
                if p == -2.0 {
                    assert_close_f32(&d.to_f32_vec().unwrap(), &[0.0], 1e-6, "m4 p=-2 fwd");
                    assert_close_f32(&gx1, &[0.0, 0.0], 1e-6, "m4 p=-2 grad_x1");
                    assert_close_f32(&gx2, &[0.0, 0.0], 1e-6, "m4 p=-2 grad_x2");
                }
            }
            if dev == Device::Igpu {
                let after = fire_backend::execution_stats();
                assert_eq!(
                    after.cpu_fallback_ops - before.cpu_fallback_ops,
                    0,
                    "m4 igpu fallback"
                );
            }
        }
    }

    #[test]
    fn test_m5_bilinear_zero_sized_dims_autograd() {
        use crate::autograd::grad;

        let mut devs = vec![Device::Cpu];
        if fire_backend::igpu_is_available() {
            devs.push(Device::Igpu);
        }
        for dev in devs {
            let before = fire_backend::execution_stats();

            // 1) batch == 0
            let x1 = Tensor::zeros(&[0, 3], DType::F32, dev)
                .unwrap()
                .with_requires_grad(true);
            let x2 = Tensor::zeros(&[0, 2], DType::F32, dev)
                .unwrap()
                .with_requires_grad(true);
            let w = f32_t(&[1.0; 24], &[4, 3, 2], dev, true);
            let b = f32_t(&[0.5; 4], &[4], dev, true);
            let y = x1.bilinear(&x2, &w, Some(&b)).unwrap();
            assert_eq!(y.dims(), &[0, 4]);
            assert!(y.requires_grad());
            let go = Tensor::zeros(&[0, 4], DType::F32, dev).unwrap();
            let gs = grad(&[&y], &[&x1, &x2, &w, &b], Some(&[go]), false, false).unwrap();
            assert_eq!(gs[0].as_ref().unwrap().dims(), &[0, 3]);
            assert_eq!(gs[1].as_ref().unwrap().dims(), &[0, 2]);
            assert_close_f32(
                &gs[2].as_ref().unwrap().to_f32_vec().unwrap(),
                &[0.0; 24],
                1e-6,
                "m5 batch=0 gw",
            );
            assert_close_f32(
                &gs[3].as_ref().unwrap().to_f32_vec().unwrap(),
                &[0.0; 4],
                1e-6,
                "m5 batch=0 gb",
            );

            // 2) out_features == 0
            let x1o = f32_t(&[1.0; 6], &[2, 3], dev, true);
            let x2o = f32_t(&[2.0; 4], &[2, 2], dev, true);
            let wo = Tensor::zeros(&[0, 3, 2], DType::F32, dev)
                .unwrap()
                .with_requires_grad(true);
            let bo = Tensor::zeros(&[0], DType::F32, dev)
                .unwrap()
                .with_requires_grad(true);
            let yo = x1o.bilinear(&x2o, &wo, Some(&bo)).unwrap();
            assert_eq!(yo.dims(), &[2, 0]);
            assert!(yo.requires_grad());
            let goo = Tensor::zeros(&[2, 0], DType::F32, dev).unwrap();
            let gso = grad(&[&yo], &[&x1o, &x2o, &wo, &bo], Some(&[goo]), false, false).unwrap();
            assert_close_f32(
                &gso[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &[0.0; 6],
                1e-6,
                "m5 out=0 gx1",
            );
            assert_close_f32(
                &gso[1].as_ref().unwrap().to_f32_vec().unwrap(),
                &[0.0; 4],
                1e-6,
                "m5 out=0 gx2",
            );
            assert_eq!(gso[2].as_ref().unwrap().dims(), &[0, 3, 2]);
            assert_eq!(gso[3].as_ref().unwrap().dims(), &[0]);

            // 3) in1 == 0 with 3D batch [2, 3, 0] and bias [5] (plus retain_graph=true)
            let x1z = Tensor::zeros(&[2, 3, 0], DType::F32, dev)
                .unwrap()
                .with_requires_grad(true);
            let x2z = f32_t(&[1.0; 24], &[2, 3, 4], dev, true);
            let wz = Tensor::zeros(&[5, 0, 4], DType::F32, dev)
                .unwrap()
                .with_requires_grad(true);
            let bz = f32_t(&[0.1, 0.2, 0.3, 0.4, 0.5], &[5], dev, true);
            let yz = x1z.bilinear(&x2z, &wz, Some(&bz)).unwrap();
            assert_eq!(yz.dims(), &[2, 3, 5]);
            assert!(yz.requires_grad());
            let goz_vals: Vec<f32> = (0..30).map(|i| (i as f32) * 0.5 + 1.0).collect();
            let goz = f32_t(&goz_vals, &[2, 3, 5], dev, false);
            let gsz1 = grad(
                &[&yz],
                &[&x1z, &x2z, &wz, &bz],
                Some(std::slice::from_ref(&goz)),
                true,
                false,
            )
            .unwrap();
            let gsz2 = grad(&[&yz], &[&x1z, &x2z, &wz, &bz], Some(&[goz]), false, false).unwrap();
            let mut expected_gb = [0.0f32; 5];
            for (idx, &v) in goz_vals.iter().enumerate() {
                expected_gb[idx % 5] += v;
            }
            for gsz in [&gsz1, &gsz2] {
                assert_eq!(gsz[0].as_ref().unwrap().dims(), &[2, 3, 0]);
                assert_close_f32(
                    &gsz[1].as_ref().unwrap().to_f32_vec().unwrap(),
                    &[0.0; 24],
                    1e-6,
                    "m5 in1=0 gx2",
                );
                assert_eq!(gsz[2].as_ref().unwrap().dims(), &[5, 0, 4]);
                assert_close_f32(
                    &gsz[3].as_ref().unwrap().to_f32_vec().unwrap(),
                    &expected_gb,
                    1e-5,
                    "m5 in1=0 gb",
                );
            }

            if dev == Device::Igpu {
                let after = fire_backend::execution_stats();
                assert_eq!(
                    after.cpu_fallback_ops - before.cpu_fallback_ops,
                    0,
                    "m5 igpu fallback"
                );
            }
        }
    }

    #[test]
    fn test_minor3_adaptive_max_pool_rejects_zero_channels() {
        for shape1d in [&[2usize, 0, 4][..], &[0usize, 4][..]] {
            let x = Tensor::zeros(shape1d, DType::F32, Device::Cpu).unwrap();
            assert!(matches!(
                x.adaptive_max_pool1d(2),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(x.adaptive_avg_pool1d(2).is_ok());
        }
        for shape3d in [&[2usize, 0, 2, 2, 2][..], &[0usize, 2, 2, 2][..]] {
            let x = Tensor::zeros(shape3d, DType::F32, Device::Cpu).unwrap();
            assert!(matches!(
                x.adaptive_max_pool3d([1, 1, 1]),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(x.adaptive_avg_pool3d([1, 1, 1]).is_ok());
        }
    }
}
