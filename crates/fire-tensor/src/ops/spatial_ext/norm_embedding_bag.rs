use std::sync::Arc;

use fire_backend::cpu::spatial_ext as be;
pub use fire_backend::cpu::spatial_ext::EmbeddingBagMode;
use fire_types::{DType, FireError, FireResult};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::{validate_float_dtype, validate_same_device};
use crate::tensor::Tensor;

type EmbeddingBagSavedState = (
    Tensor,
    SavedTensor,
    SavedTensor,
    Option<SavedTensor>,
    Option<Tensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
);

struct EmbeddingBagBackward {
    state: SavedSlot<EmbeddingBagSavedState>,
    mode: EmbeddingBagMode,
    padding_idx: Option<i64>,
}

impl GradNode for EmbeddingBagBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(weight, _, _, _, psw, _, _)| {
                let mut ins = vec![weight.clone()];
                if let Some(p) = psw {
                    ins.push(p.clone());
                }
                ins
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (
            weight_orig,
            saved_weight,
            saved_indices,
            saved_offsets,
            psw_orig_opt,
            saved_psw,
            saved_max,
        ) = self.state.get()?;
        let w = saved_weight.check_and_get()?;
        let idx = saved_indices.check_and_get()?;
        let off = saved_offsets
            .as_ref()
            .map(SavedTensor::check_and_get)
            .transpose()?;
        let psw = saved_psw
            .as_ref()
            .map(SavedTensor::check_and_get)
            .transpose()?;
        let max_i = saved_max
            .as_ref()
            .map(SavedTensor::check_and_get)
            .transpose()?;

        let need_w = weight_orig.requires_grad();
        let need_psw = psw_orig_opt.as_ref().is_some_and(Tensor::requires_grad);

        let mut refs: Vec<&Tensor> = Vec::with_capacity(6);
        refs.push(grad_output);
        refs.push(w);
        refs.push(idx);
        let off_slot = off.map(|t| {
            let pos = refs.len();
            refs.push(t);
            pos
        });
        let psw_slot = psw.map(|t| {
            let pos = refs.len();
            refs.push(t);
            pos
        });
        let max_slot = max_i.map(|t| {
            let pos = refs.len();
            refs.push(t);
            pos
        });

        let (gw_buf, gpsw_buf) = Tensor::with_views(&refs, |views| {
            be::run_embedding_bag_backward(
                views[0],
                views[1],
                views[2],
                off_slot.map(|i| views[i]),
                self.mode,
                psw_slot.map(|i| views[i]),
                max_slot.map(|i| views[i]),
                self.padding_idx,
                need_w,
                need_psw,
            )
        })?;

        let gw = if need_w {
            let buf = gw_buf.ok_or_else(|| {
                FireError::BackendError(
                    "embedding_bag_backward omitted required weight gradient".into(),
                )
            })?;
            Some(Tensor::from_storage_buffer(
                buf,
                w.shape().clone(),
                w.dtype(),
            ))
        } else {
            None
        };

        let mut grads = vec![gw];
        if let Some(ref psw_orig) = psw_orig_opt {
            let gpsw = if need_psw {
                let buf = gpsw_buf.ok_or_else(|| {
                    FireError::BackendError(
                        "embedding_bag_backward omitted required per_sample_weights gradient"
                            .into(),
                    )
                })?;
                Some(Tensor::from_storage_buffer(
                    buf,
                    psw_orig.shape().clone(),
                    psw_orig.dtype(),
                ))
            } else {
                None
            };
            grads.push(gpsw);
        }
        Ok(grads)
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

#[inline]
fn norm_acc_dtype(x_dtype: DType) -> DType {
    match x_dtype {
        DType::F64 => DType::F64,
        _ => DType::F32,
    }
}

fn cast_for_norm(t: &Tensor, dst: DType) -> FireResult<Tensor> {
    if t.dtype() == dst {
        Ok(t.clone())
    } else {
        t.to_dtype(dst)
    }
}

fn validate_norm_channel_tensor(
    op_name: &str,
    field_name: &str,
    t: &Tensor,
    channels: usize,
    x: &Tensor,
    acc_dtype: DType,
) -> FireResult<()> {
    validate_same_device(op_name, x, t)?;
    if !t.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op_name}: {field_name} must be floating-point, got {}",
            t.dtype()
        )));
    }
    if t.dtype() != x.dtype() && t.dtype() != acc_dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op_name}: {field_name} dtype {} incompatible with input dtype {}",
            t.dtype(),
            x.dtype()
        )));
    }
    if t.rank() != 1 || t.dims()[0] != channels {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name}: {field_name} expected 1D shape [{channels}], got {}",
            t.shape()
        )));
    }
    Ok(())
}

/// Functional 1D Batch Normalization over 2D `[N, C]` or 3D `[N, C, L]` inputs matching
/// `torch.nn.functional.batch_norm`.
///
/// - When `training == true`: normalizes with batch per-channel mean & biased variance, and
///   updates `running_mean` / `running_var` in place under `no_grad` (with Bessel-corrected
///   unbiased variance `biased_var * (m / (m - 1))`) whenever provided.
/// - When `training == false`: normalizes with `running_mean` and `running_var` (both required).
#[allow(clippy::too_many_arguments)]
pub fn batch_norm1d(
    x: &Tensor,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    training: bool,
    momentum: f64,
    eps: f64,
) -> FireResult<Tensor> {
    let rank = x.rank();
    if rank != 2 && rank != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "batch_norm1d expects 2D [N, C] or 3D [N, C, L] input, got {}",
            x.shape()
        )));
    }
    validate_float_dtype("batch_norm1d", x)?;
    if !eps.is_finite() || eps < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "batch_norm1d eps must be finite and >= 0, got {eps}"
        )));
    }
    if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
        return Err(FireError::InvalidArgument(format!(
            "batch_norm1d momentum must be in [0.0, 1.0], got {momentum}"
        )));
    }

    let x_dtype = x.dtype();
    let acc_dtype = norm_acc_dtype(x_dtype);
    let n = x.dims()[0];
    let c = x.dims()[1];
    let l = if rank == 3 { x.dims()[2] } else { 1 };
    let m = n
        .checked_mul(l)
        .ok_or_else(|| FireError::InvalidArgument("batch_norm1d: N * L overflow".into()))?;

    if let Some(rm) = running_mean {
        validate_norm_channel_tensor("batch_norm1d", "running_mean", rm, c, x, acc_dtype)?;
    }
    if let Some(rv) = running_var {
        validate_norm_channel_tensor("batch_norm1d", "running_var", rv, c, x, acc_dtype)?;
    }
    if let Some(wt) = weight {
        validate_norm_channel_tensor("batch_norm1d", "weight", wt, c, x, acc_dtype)?;
    }
    if let Some(bi) = bias {
        validate_norm_channel_tensor("batch_norm1d", "bias", bi, c, x, acc_dtype)?;
    }

    if !training && (running_mean.is_none() || running_var.is_none()) {
        return Err(FireError::InvalidArgument(
            "batch_norm1d requires running_mean and running_var when training=false".into(),
        ));
    }
    if training && (m <= 1 || c == 0) {
        return Err(FireError::InvalidArgument(format!(
            "batch_norm1d requires N*L > 1 and C > 0 during training, got shape {}",
            x.shape()
        )));
    }
    if x.numel() == 0 {
        return x.clone_tensor();
    }

    let x_acc = cast_for_norm(x, acc_dtype)?;
    let eps_t = Tensor::full_with_dtype(&[1], eps, acc_dtype, x.device())?;
    let bcast_shape: &[usize] = if rank == 2 { &[1, c] } else { &[1, c, 1] };

    let (mean_b, invstd_b) = if training {
        let x_ch = if rank == 2 {
            x_acc.permute(&[1, 0])?
        } else {
            x_acc.permute(&[1, 0, 2])?.reshape(&[c, m])?
        };
        let mean_c = x_ch.mean_dim(1, false)?;
        let centered = x_ch.sub(&mean_c.unsqueeze(1)?)?;
        let biased_var_c = centered.mul(&centered)?.mean_dim(1, false)?;

        if running_mean.is_some() || running_var.is_some() {
            no_grad(|| -> FireResult<()> {
                let mom_t = Tensor::full_with_dtype(&[1], momentum, acc_dtype, x.device())?;
                let keep_t = Tensor::full_with_dtype(&[1], 1.0 - momentum, acc_dtype, x.device())?;
                if let Some(rm) = running_mean {
                    let mean_det = mean_c.detach();
                    let rm_acc = cast_for_norm(&rm.detach(), acc_dtype)?;
                    let next_mean = rm_acc.mul(&keep_t)?.add(&mean_det.mul(&mom_t)?)?;
                    let next_dst = cast_for_norm(&next_mean, rm.dtype())?;
                    rm.copy_(&next_dst)?;
                }
                if let Some(rv) = running_var {
                    let var_det = biased_var_c.detach();
                    let bessel = (m as f64) / ((m - 1) as f64);
                    let bessel_t = Tensor::full_with_dtype(&[1], bessel, acc_dtype, x.device())?;
                    let unbiased_var = var_det.mul(&bessel_t)?;
                    let rv_acc = cast_for_norm(&rv.detach(), acc_dtype)?;
                    let next_var = rv_acc.mul(&keep_t)?.add(&unbiased_var.mul(&mom_t)?)?;
                    let next_dst = cast_for_norm(&next_var, rv.dtype())?;
                    rv.copy_(&next_dst)?;
                }
                Ok(())
            })?;
        }

        let invstd_c = biased_var_c.add(&eps_t)?.rsqrt()?;
        (mean_c.reshape(bcast_shape)?, invstd_c.reshape(bcast_shape)?)
    } else {
        let rm = running_mean.ok_or_else(|| {
            FireError::InvalidArgument("batch_norm1d: missing running_mean in eval mode".into())
        })?;
        let rv = running_var.ok_or_else(|| {
            FireError::InvalidArgument("batch_norm1d: missing running_var in eval mode".into())
        })?;
        let rm_acc = cast_for_norm(&rm.detach(), acc_dtype)?;
        let rv_acc = cast_for_norm(&rv.detach(), acc_dtype)?;
        (
            rm_acc.reshape(bcast_shape)?,
            rv_acc.add(&eps_t)?.rsqrt()?.reshape(bcast_shape)?,
        )
    };

    let mut out = x_acc.sub(&mean_b)?.mul(&invstd_b)?;
    if let Some(wt) = weight {
        let wt_acc = cast_for_norm(wt, acc_dtype)?;
        out = out.mul(&wt_acc.reshape(bcast_shape)?)?;
    }
    if let Some(bi) = bias {
        let bi_acc = cast_for_norm(bi, acc_dtype)?;
        out = out.add(&bi_acc.reshape(bcast_shape)?)?;
    }
    cast_for_norm(&out, x_dtype)
}

/// Functional 1D & 2D Instance Normalization over 3D `[N, C, L]` or 4D `[N, C, H, W]` inputs
/// matching `torch.nn.functional.instance_norm`.
///
/// - When `use_input_stats == true`: normalizes each `(n, c)` instance independently using its
///   own spatial mean & biased variance, and (when `running_mean`/`running_var` are provided)
///   updates running stats in place under `no_grad` with batch-averaged per-instance mean and
///   batch-averaged Bessel-unbiased variance (`spatial / (spatial - 1)`).
/// - When `use_input_stats == false`: normalizes with `running_mean` and `running_var` (both required).
#[allow(clippy::too_many_arguments)]
pub fn instance_norm(
    x: &Tensor,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    use_input_stats: bool,
    momentum: f64,
    eps: f64,
) -> FireResult<Tensor> {
    let rank = x.rank();
    if rank != 3 && rank != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "instance_norm expects 3D [N, C, L] or 4D [N, C, H, W] input, got {}",
            x.shape()
        )));
    }
    validate_float_dtype("instance_norm", x)?;
    if !eps.is_finite() || eps < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "instance_norm eps must be finite and >= 0, got {eps}"
        )));
    }
    if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
        return Err(FireError::InvalidArgument(format!(
            "instance_norm momentum must be in [0.0, 1.0], got {momentum}"
        )));
    }

    let x_dtype = x.dtype();
    let acc_dtype = norm_acc_dtype(x_dtype);
    let dims = x.dims();
    let (n, c) = (dims[0], dims[1]);
    let spatial = if rank == 3 {
        dims[2]
    } else {
        dims[2]
            .checked_mul(dims[3])
            .ok_or_else(|| FireError::InvalidArgument("instance_norm: H * W overflow".into()))?
    };

    if let Some(rm) = running_mean {
        validate_norm_channel_tensor("instance_norm", "running_mean", rm, c, x, acc_dtype)?;
    }
    if let Some(rv) = running_var {
        validate_norm_channel_tensor("instance_norm", "running_var", rv, c, x, acc_dtype)?;
    }
    if let Some(wt) = weight {
        validate_norm_channel_tensor("instance_norm", "weight", wt, c, x, acc_dtype)?;
    }
    if let Some(bi) = bias {
        validate_norm_channel_tensor("instance_norm", "bias", bi, c, x, acc_dtype)?;
    }

    if !use_input_stats && (running_mean.is_none() || running_var.is_none()) {
        return Err(FireError::InvalidArgument(
            "instance_norm requires running_mean and running_var when use_input_stats=false".into(),
        ));
    }
    if use_input_stats && spatial <= 1 {
        return Err(FireError::InvalidArgument(format!(
            "instance_norm expects more than 1 spatial element when use_input_stats=true, got shape {}",
            x.shape()
        )));
    }
    if x.numel() == 0 {
        return x.clone_tensor();
    }

    let x_acc = cast_for_norm(x, acc_dtype)?;
    let eps_t = Tensor::full_with_dtype(&[1], eps, acc_dtype, x.device())?;
    let bcast_affine: &[usize] = if rank == 3 { &[1, c, 1] } else { &[1, c, 1, 1] };

    let mut out = if use_input_stats {
        let x_flat = x_acc.reshape(&[n, c, spatial])?;
        let mean_nc = x_flat.mean_dim(2, true)?;
        let centered = x_flat.sub(&mean_nc)?;
        let biased_var_nc = centered.mul(&centered)?.mean_dim(2, true)?;

        if running_mean.is_some() || running_var.is_some() {
            no_grad(|| -> FireResult<()> {
                let mom_t = Tensor::full_with_dtype(&[1], momentum, acc_dtype, x.device())?;
                let keep_t = Tensor::full_with_dtype(&[1], 1.0 - momentum, acc_dtype, x.device())?;
                if let Some(rm) = running_mean {
                    let mean_c = mean_nc.detach().reshape(&[n, c])?.mean_dim(0, false)?;
                    let rm_acc = cast_for_norm(&rm.detach(), acc_dtype)?;
                    let next_mean = rm_acc.mul(&keep_t)?.add(&mean_c.mul(&mom_t)?)?;
                    let next_dst = cast_for_norm(&next_mean, rm.dtype())?;
                    rm.copy_(&next_dst)?;
                }
                if let Some(rv) = running_var {
                    let var_c = biased_var_nc
                        .detach()
                        .reshape(&[n, c])?
                        .mean_dim(0, false)?;
                    let bessel = (spatial as f64) / ((spatial - 1) as f64);
                    let bessel_t = Tensor::full_with_dtype(&[1], bessel, acc_dtype, x.device())?;
                    let unbiased_var_c = var_c.mul(&bessel_t)?;
                    let rv_acc = cast_for_norm(&rv.detach(), acc_dtype)?;
                    let next_var = rv_acc.mul(&keep_t)?.add(&unbiased_var_c.mul(&mom_t)?)?;
                    let next_dst = cast_for_norm(&next_var, rv.dtype())?;
                    rv.copy_(&next_dst)?;
                }
                Ok(())
            })?;
        }

        let invstd_nc = biased_var_nc.add(&eps_t)?.rsqrt()?;
        centered.mul(&invstd_nc)?.reshape(dims)?
    } else {
        let rm = running_mean.ok_or_else(|| {
            FireError::InvalidArgument(
                "instance_norm: missing running_mean when use_input_stats=false".into(),
            )
        })?;
        let rv = running_var.ok_or_else(|| {
            FireError::InvalidArgument(
                "instance_norm: missing running_var when use_input_stats=false".into(),
            )
        })?;
        let rm_b = cast_for_norm(&rm.detach(), acc_dtype)?.reshape(bcast_affine)?;
        let invstd_b = cast_for_norm(&rv.detach(), acc_dtype)?
            .add(&eps_t)?
            .rsqrt()?
            .reshape(bcast_affine)?;
        x_acc.sub(&rm_b)?.mul(&invstd_b)?
    };

    if let Some(wt) = weight {
        let wt_acc = cast_for_norm(wt, acc_dtype)?;
        out = out.mul(&wt_acc.reshape(bcast_affine)?)?;
    }
    if let Some(bi) = bias {
        let bi_acc = cast_for_norm(bi, acc_dtype)?;
        out = out.add(&bi_acc.reshape(bcast_affine)?)?;
    }
    cast_for_norm(&out, x_dtype)
}

/// Bagged embedding lookup (`Sum`, `Mean`, or `Max`) matching `torch.nn.functional.embedding_bag`,
/// supporting 1D `indices` + `offsets` or 2D fixed-length `indices`, optional `per_sample_weights`
/// (in `Sum` mode), and optional `padding_idx` (with negative-index wrapping).
pub fn embedding_bag(
    weight: &Tensor,
    indices: &Tensor,
    offsets: Option<&Tensor>,
    mode: EmbeddingBagMode,
    per_sample_weights: Option<&Tensor>,
    padding_idx: Option<i64>,
) -> FireResult<Tensor> {
    validate_same_device("embedding_bag", weight, indices)?;
    if let Some(ov) = offsets {
        validate_same_device("embedding_bag", weight, ov)?;
    }
    if let Some(pv) = per_sample_weights {
        validate_same_device("embedding_bag", weight, pv)?;
    }
    validate_float_dtype("embedding_bag", weight)?;

    let mut refs: Vec<&Tensor> = Vec::with_capacity(4);
    refs.push(weight);
    refs.push(indices);
    let off_slot = offsets.map(|t| {
        let pos = refs.len();
        refs.push(t);
        pos
    });
    let psw_slot = per_sample_weights.map(|t| {
        let pos = refs.len();
        refs.push(t);
        pos
    });

    let (out_shape, out_buf, max_buf) = Tensor::with_views(&refs, |views| {
        be::run_embedding_bag(
            views[0],
            views[1],
            off_slot.map(|i| views[i]),
            mode,
            psw_slot.map(|i| views[i]),
            padding_idx,
        )
    })?;

    let need_grad = is_grad_enabled()
        && (weight.requires_grad() || per_sample_weights.is_some_and(Tensor::requires_grad));
    let grad_fn: Option<Arc<dyn GradNode>> = if need_grad {
        let saved_weight = SavedTensor::save(weight)?;
        let saved_indices = SavedTensor::save(indices)?;
        let saved_offsets = offsets.map(SavedTensor::save).transpose()?;
        let saved_psw = per_sample_weights.map(SavedTensor::save).transpose()?;
        let saved_max = match max_buf {
            Some(buf) => {
                let t = Tensor::from_storage_buffer(buf, out_shape.clone(), DType::I32);
                Some(SavedTensor::save(&t)?)
            }
            None => None,
        };
        Some(Arc::new(EmbeddingBagBackward {
            state: SavedSlot::new((
                weight.clone(),
                saved_weight,
                saved_indices,
                saved_offsets,
                per_sample_weights.cloned(),
                saved_psw,
                saved_max,
            )),
            mode,
            padding_idx,
        }))
    } else {
        None
    };

    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        out_shape,
        weight.dtype(),
        grad_fn,
    ))
}

impl Tensor {
    /// Functional 1D Batch Normalization over `[N, C]` or `[N, C, L]`.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_norm1d(
        &self,
        running_mean: Option<&Tensor>,
        running_var: Option<&Tensor>,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        training: bool,
        momentum: f64,
        eps: f64,
    ) -> FireResult<Self> {
        batch_norm1d(
            self,
            running_mean,
            running_var,
            weight,
            bias,
            training,
            momentum,
            eps,
        )
    }

    /// Functional 1D & 2D Instance Normalization over `[N, C, L]` or `[N, C, H, W]`.
    #[allow(clippy::too_many_arguments)]
    pub fn instance_norm(
        &self,
        running_mean: Option<&Tensor>,
        running_var: Option<&Tensor>,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        use_input_stats: bool,
        momentum: f64,
        eps: f64,
    ) -> FireResult<Self> {
        instance_norm(
            self,
            running_mean,
            running_var,
            weight,
            bias,
            use_input_stats,
            momentum,
            eps,
        )
    }
}
