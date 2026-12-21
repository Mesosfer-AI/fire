use std::sync::Arc;

pub use fire_backend::LossReduction;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot};
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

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
pub(super) fn positive_pow(base: &Tensor, exp: f64) -> FireResult<Tensor> {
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
}
