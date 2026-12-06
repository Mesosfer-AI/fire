//! Differentiable Wave 8 extended spatial vision and embedding operations:
//! - 3D convolution (`conv3d`) and 1D/2D/3D transposed convolutions (`conv_transpose1d/2d/3d`)
//! - Adaptive 2D pooling (`adaptive_avg_pool2d`, `adaptive_max_pool2d`)
//! - Multi-mode spatial interpolation (`interpolate`: `Nearest`, `Linear`, `Bilinear`, `Bicubic`, `Trilinear`)
//! - Sliding-block extraction/accumulation (`unfold_im2col`, `fold_col2im`)
//! - Sub-pixel rearrangement (`pixel_shuffle`, `pixel_unshuffle`)
//! - Normalization (`batch_norm1d`, `instance_norm`)
//! - Bagged embeddings (`embedding_bag`: `Sum`, `Mean`, `Max` with `per_sample_weights` & `padding_idx`)

use std::sync::Arc;

use fire_backend::cpu::spatial_ext as be;
pub use fire_backend::cpu::spatial_ext::{
    Conv3dParams, ConvTranspose1dParams, ConvTranspose2dParams, ConvTranspose3dParams,
    EmbeddingBagMode, InterpolateMode,
};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::amp::autocast_low_precision;
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

// ============================================================================
// Autograd Backward Nodes (every node uses SavedSlot + release_variables)
// ============================================================================

type ConvSavedState = (Tensor, Tensor, Option<Tensor>, SavedTensor, SavedTensor);

struct Conv3dBackward {
    state: SavedSlot<ConvSavedState>,
    params: Conv3dParams,
}

impl GradNode for Conv3dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, w, bias, _, _)| {
                let mut ins = vec![x.clone(), w.clone()];
                if let Some(b) = bias {
                    ins.push(b.clone());
                }
                ins
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, w_orig, bias, saved_x, saved_w) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        let w = saved_w.check_and_get()?;
        let need_bias = bias.as_ref().is_some_and(Tensor::requires_grad);
        let (gx_buf, gw_buf, gb_buf) =
            Tensor::with_three_views(grad_output, x, w, |vgo, vx, vw| {
                be::run_conv3d_backward(vgo, vx, vw, need_bias, self.params)
            })?;

        let gx = x_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(gx_buf, x.shape().clone(), x.dtype()));
        let gw = w_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(gw_buf, w.shape().clone(), w.dtype()));
        let mut grads = vec![gx, gw];
        if let Some(b) = &bias {
            let gb = if need_bias {
                let buf = gb_buf.ok_or_else(|| {
                    FireError::BackendError("conv3d_backward omitted required bias gradient".into())
                })?;
                Some(Tensor::from_storage_buffer(
                    buf,
                    b.shape().clone(),
                    b.dtype(),
                ))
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

struct ConvTranspose1dBackward {
    state: SavedSlot<ConvSavedState>,
    params: ConvTranspose1dParams,
}

impl GradNode for ConvTranspose1dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, w, bias, _, _)| {
                let mut ins = vec![x.clone(), w.clone()];
                if let Some(b) = bias {
                    ins.push(b.clone());
                }
                ins
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, w_orig, bias, saved_x, saved_w) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        let w = saved_w.check_and_get()?;
        let need_bias = bias.as_ref().is_some_and(Tensor::requires_grad);
        let (gx_buf, gw_buf, gb_buf) =
            Tensor::with_three_views(grad_output, x, w, |vgo, vx, vw| {
                be::run_conv_transpose1d_backward(vgo, vx, vw, need_bias, self.params)
            })?;

        let gx = x_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(gx_buf, x.shape().clone(), x.dtype()));
        let gw = w_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(gw_buf, w.shape().clone(), w.dtype()));
        let mut grads = vec![gx, gw];
        if let Some(b) = &bias {
            let gb = if need_bias {
                let buf = gb_buf.ok_or_else(|| {
                    FireError::BackendError(
                        "conv_transpose1d_backward omitted required bias gradient".into(),
                    )
                })?;
                Some(Tensor::from_storage_buffer(
                    buf,
                    b.shape().clone(),
                    b.dtype(),
                ))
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

struct ConvTranspose2dBackward {
    state: SavedSlot<ConvSavedState>,
    params: ConvTranspose2dParams,
}

impl GradNode for ConvTranspose2dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, w, bias, _, _)| {
                let mut ins = vec![x.clone(), w.clone()];
                if let Some(b) = bias {
                    ins.push(b.clone());
                }
                ins
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, w_orig, bias, saved_x, saved_w) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        let w = saved_w.check_and_get()?;
        let need_bias = bias.as_ref().is_some_and(Tensor::requires_grad);
        let (gx_buf, gw_buf, gb_buf) =
            Tensor::with_three_views(grad_output, x, w, |vgo, vx, vw| {
                be::run_conv_transpose2d_backward(vgo, vx, vw, need_bias, self.params)
            })?;

        let gx = x_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(gx_buf, x.shape().clone(), x.dtype()));
        let gw = w_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(gw_buf, w.shape().clone(), w.dtype()));
        let mut grads = vec![gx, gw];
        if let Some(b) = &bias {
            let gb = if need_bias {
                let buf = gb_buf.ok_or_else(|| {
                    FireError::BackendError(
                        "conv_transpose2d_backward omitted required bias gradient".into(),
                    )
                })?;
                Some(Tensor::from_storage_buffer(
                    buf,
                    b.shape().clone(),
                    b.dtype(),
                ))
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

struct ConvTranspose3dBackward {
    state: SavedSlot<ConvSavedState>,
    params: ConvTranspose3dParams,
}

impl GradNode for ConvTranspose3dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, w, bias, _, _)| {
                let mut ins = vec![x.clone(), w.clone()];
                if let Some(b) = bias {
                    ins.push(b.clone());
                }
                ins
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, w_orig, bias, saved_x, saved_w) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        let w = saved_w.check_and_get()?;
        let need_bias = bias.as_ref().is_some_and(Tensor::requires_grad);
        let (gx_buf, gw_buf, gb_buf) =
            Tensor::with_three_views(grad_output, x, w, |vgo, vx, vw| {
                be::run_conv_transpose3d_backward(vgo, vx, vw, need_bias, self.params)
            })?;

        let gx = x_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(gx_buf, x.shape().clone(), x.dtype()));
        let gw = w_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(gw_buf, w.shape().clone(), w.dtype()));
        let mut grads = vec![gx, gw];
        if let Some(b) = &bias {
            let gb = if need_bias {
                let buf = gb_buf.ok_or_else(|| {
                    FireError::BackendError(
                        "conv_transpose3d_backward omitted required bias gradient".into(),
                    )
                })?;
                Some(Tensor::from_storage_buffer(
                    buf,
                    b.shape().clone(),
                    b.dtype(),
                ))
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

struct AdaptiveAvgPool2dBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
}

impl GradNode for AdaptiveAvgPool2dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx_buf = grad_output
            .with_view(|vgo| be::run_adaptive_avg_pool2d_backward(vgo, &self.input_shape))?;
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

struct AdaptiveMaxPool2dBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    input_shape: Shape,
}

impl GradNode for AdaptiveMaxPool2dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_indices) = self.state.get()?;
        let indices = saved_indices.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, indices, |vgo, vi| {
            be::run_adaptive_max_pool2d_backward(vgo, vi, &self.input_shape)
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

struct InterpolateBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    mode: InterpolateMode,
    align_corners: bool,
}

impl GradNode for InterpolateBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx_buf = grad_output.with_view(|vgo| {
            be::run_interpolate_backward(vgo, &self.input_shape, self.mode, self.align_corners)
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

struct UnfoldIm2ColBackward {
    input: SavedSlot<Tensor>,
    output_size: [usize; 2],
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
}

impl GradNode for UnfoldIm2ColBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (gx_shape, gx_buf) = grad_output.with_view(|vgo| {
            be::run_fold_col2im(
                vgo,
                self.output_size,
                self.kernel_size,
                self.dilation,
                self.padding,
                self.stride,
            )
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            gx_shape,
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct FoldCol2ImBackward {
    input: SavedSlot<Tensor>,
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
}

impl GradNode for FoldCol2ImBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (gx_shape, gx_buf) = grad_output.with_view(|vgo| {
            be::run_unfold_im2col(
                vgo,
                self.kernel_size,
                self.dilation,
                self.padding,
                self.stride,
            )
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            gx_shape,
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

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

// ============================================================================
// Normalization Helpers (BatchNorm1d & InstanceNorm)
// ============================================================================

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

// ============================================================================
// Public Free Functions
// ============================================================================

/// 3D convolution over `[N, C_in, D, H, W]` with weight `[C_out, C_in / groups, Kd, Kh, Kw]`
/// and optional bias `[C_out]`, matching `torch.nn.functional.conv3d`.
pub fn conv3d(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    params: Conv3dParams,
) -> FireResult<Tensor> {
    validate_same_device("conv3d", x, weight)?;
    if let Some(b) = bias {
        validate_same_device("conv3d", x, b)?;
    }
    let x = autocast_low_precision(x)?;
    let w = autocast_low_precision(weight)?;
    let bias_owned = bias.map(autocast_low_precision).transpose()?;
    let bias_ref = bias_owned.as_ref();
    validate_same_dtype("conv3d", &x, &w)?;
    validate_float_dtype("conv3d", &x)?;
    if let Some(b) = bias_ref {
        validate_same_dtype("conv3d", &x, b)?;
    }

    let (out_shape, out_buf) = match bias_ref {
        Some(b) => Tensor::with_three_views(&x, &w, b, |vx, vw, vb| {
            be::run_conv3d(vx, vw, Some(vb), params)
        })?,
        None => Tensor::with_two_views(&x, &w, |vx, vw| be::run_conv3d(vx, vw, None, params))?,
    };

    let out_dtype = x.dtype();
    let need_grad = is_grad_enabled()
        && (x.requires_grad() || w.requires_grad() || bias_ref.is_some_and(Tensor::requires_grad));
    let grad_fn: Option<Arc<dyn GradNode>> = if need_grad {
        let saved_x = SavedTensor::save(&x)?;
        let saved_w = SavedTensor::save(&w)?;
        Some(Arc::new(Conv3dBackward {
            state: SavedSlot::new((x, w, bias_owned, saved_x, saved_w)),
            params,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf, out_shape, out_dtype, grad_fn,
    ))
}

/// 1D transposed convolution over `[N, C_in, L]` with weight `[C_in, C_out / groups, K]`
/// and optional bias `[C_out]`, matching `torch.nn.functional.conv_transpose1d`.
pub fn conv_transpose1d(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    params: ConvTranspose1dParams,
) -> FireResult<Tensor> {
    validate_same_device("conv_transpose1d", x, weight)?;
    if let Some(b) = bias {
        validate_same_device("conv_transpose1d", x, b)?;
    }
    let x = autocast_low_precision(x)?;
    let w = autocast_low_precision(weight)?;
    let bias_owned = bias.map(autocast_low_precision).transpose()?;
    let bias_ref = bias_owned.as_ref();
    validate_same_dtype("conv_transpose1d", &x, &w)?;
    validate_float_dtype("conv_transpose1d", &x)?;
    if let Some(b) = bias_ref {
        validate_same_dtype("conv_transpose1d", &x, b)?;
    }

    let (out_shape, out_buf) = match bias_ref {
        Some(b) => Tensor::with_three_views(&x, &w, b, |vx, vw, vb| {
            be::run_conv_transpose1d(vx, vw, Some(vb), params)
        })?,
        None => Tensor::with_two_views(&x, &w, |vx, vw| {
            be::run_conv_transpose1d(vx, vw, None, params)
        })?,
    };

    let out_dtype = x.dtype();
    let need_grad = is_grad_enabled()
        && (x.requires_grad() || w.requires_grad() || bias_ref.is_some_and(Tensor::requires_grad));
    let grad_fn: Option<Arc<dyn GradNode>> = if need_grad {
        let saved_x = SavedTensor::save(&x)?;
        let saved_w = SavedTensor::save(&w)?;
        Some(Arc::new(ConvTranspose1dBackward {
            state: SavedSlot::new((x, w, bias_owned, saved_x, saved_w)),
            params,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf, out_shape, out_dtype, grad_fn,
    ))
}

/// 2D transposed convolution over `[N, C_in, H, W]` with weight `[C_in, C_out / groups, Kh, Kw]`
/// and optional bias `[C_out]`, matching `torch.nn.functional.conv_transpose2d`.
pub fn conv_transpose2d(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    params: ConvTranspose2dParams,
) -> FireResult<Tensor> {
    validate_same_device("conv_transpose2d", x, weight)?;
    if let Some(b) = bias {
        validate_same_device("conv_transpose2d", x, b)?;
    }
    let x = autocast_low_precision(x)?;
    let w = autocast_low_precision(weight)?;
    let bias_owned = bias.map(autocast_low_precision).transpose()?;
    let bias_ref = bias_owned.as_ref();
    validate_same_dtype("conv_transpose2d", &x, &w)?;
    validate_float_dtype("conv_transpose2d", &x)?;
    if let Some(b) = bias_ref {
        validate_same_dtype("conv_transpose2d", &x, b)?;
    }

    let (out_shape, out_buf) = match bias_ref {
        Some(b) => Tensor::with_three_views(&x, &w, b, |vx, vw, vb| {
            be::run_conv_transpose2d(vx, vw, Some(vb), params)
        })?,
        None => Tensor::with_two_views(&x, &w, |vx, vw| {
            be::run_conv_transpose2d(vx, vw, None, params)
        })?,
    };

    let out_dtype = x.dtype();
    let need_grad = is_grad_enabled()
        && (x.requires_grad() || w.requires_grad() || bias_ref.is_some_and(Tensor::requires_grad));
    let grad_fn: Option<Arc<dyn GradNode>> = if need_grad {
        let saved_x = SavedTensor::save(&x)?;
        let saved_w = SavedTensor::save(&w)?;
        Some(Arc::new(ConvTranspose2dBackward {
            state: SavedSlot::new((x, w, bias_owned, saved_x, saved_w)),
            params,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf, out_shape, out_dtype, grad_fn,
    ))
}

/// 3D transposed convolution over `[N, C_in, D, H, W]` with weight
/// `[C_in, C_out / groups, Kd, Kh, Kw]` and optional bias `[C_out]`, matching
/// `torch.nn.functional.conv_transpose3d`.
pub fn conv_transpose3d(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    params: ConvTranspose3dParams,
) -> FireResult<Tensor> {
    validate_same_device("conv_transpose3d", x, weight)?;
    if let Some(b) = bias {
        validate_same_device("conv_transpose3d", x, b)?;
    }
    let x = autocast_low_precision(x)?;
    let w = autocast_low_precision(weight)?;
    let bias_owned = bias.map(autocast_low_precision).transpose()?;
    let bias_ref = bias_owned.as_ref();
    validate_same_dtype("conv_transpose3d", &x, &w)?;
    validate_float_dtype("conv_transpose3d", &x)?;
    if let Some(b) = bias_ref {
        validate_same_dtype("conv_transpose3d", &x, b)?;
    }

    let (out_shape, out_buf) = match bias_ref {
        Some(b) => Tensor::with_three_views(&x, &w, b, |vx, vw, vb| {
            be::run_conv_transpose3d(vx, vw, Some(vb), params)
        })?,
        None => Tensor::with_two_views(&x, &w, |vx, vw| {
            be::run_conv_transpose3d(vx, vw, None, params)
        })?,
    };

    let out_dtype = x.dtype();
    let need_grad = is_grad_enabled()
        && (x.requires_grad() || w.requires_grad() || bias_ref.is_some_and(Tensor::requires_grad));
    let grad_fn: Option<Arc<dyn GradNode>> = if need_grad {
        let saved_x = SavedTensor::save(&x)?;
        let saved_w = SavedTensor::save(&w)?;
        Some(Arc::new(ConvTranspose3dBackward {
            state: SavedSlot::new((x, w, bias_owned, saved_x, saved_w)),
            params,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf, out_shape, out_dtype, grad_fn,
    ))
}

/// 2D adaptive average pooling over 3D `[C, H, W]` or 4D `[N, C, H, W]` inputs matching
/// `torch.nn.functional.adaptive_avg_pool2d`.
pub fn adaptive_avg_pool2d(x: &Tensor, output_size: [usize; 2]) -> FireResult<Tensor> {
    validate_float_dtype("adaptive_avg_pool2d", x)?;
    let (out_shape, out_buf) = x.with_view(|vx| be::run_adaptive_avg_pool2d(vx, output_size))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(AdaptiveAvgPool2dBackward {
            input: SavedSlot::new(x.clone()),
            input_shape: x.shape().clone(),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        out_shape,
        x.dtype(),
        grad_fn,
    ))
}

/// 2D adaptive max pooling over 3D `[C, H, W]` or 4D `[N, C, H, W]` inputs returning
/// `(values, i32_argmax_indices)`, matching `torch.nn.functional.adaptive_max_pool2d`.
pub fn adaptive_max_pool2d(x: &Tensor, output_size: [usize; 2]) -> FireResult<(Tensor, Tensor)> {
    validate_float_dtype("adaptive_max_pool2d", x)?;
    let (out_shape, val_buf, idx_buf) =
        x.with_view(|vx| be::run_adaptive_max_pool2d(vx, output_size))?;
    let indices = Tensor::from_storage_buffer(idx_buf, out_shape.clone(), DType::I32);
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(AdaptiveMaxPool2dBackward {
            state: SavedSlot::new((x.clone(), SavedTensor::save(&indices)?)),
            input_shape: x.shape().clone(),
        }))
    } else {
        None
    };
    let values = Tensor::from_buffer_with_grad(val_buf, out_shape, x.dtype(), grad_fn);
    Ok((values, indices))
}

/// Spatial interpolation matching `torch.nn.functional.interpolate` across `Nearest`, `Linear`,
/// `Bilinear`, `Bicubic`, and `Trilinear` modes.
pub fn interpolate(
    x: &Tensor,
    size: Option<&[usize]>,
    scale_factor: Option<&[f64]>,
    mode: InterpolateMode,
    align_corners: Option<bool>,
) -> FireResult<Tensor> {
    validate_float_dtype("interpolate", x)?;
    let rank = x.rank();
    let valid_rank = match mode {
        InterpolateMode::Nearest => matches!(rank, 3..=5),
        InterpolateMode::Linear => rank == 3,
        InterpolateMode::Bilinear | InterpolateMode::Bicubic => rank == 4,
        InterpolateMode::Trilinear => rank == 5,
    };
    if !valid_rank {
        return Err(FireError::ShapeMismatch(format!(
            "interpolate({mode:?}): unsupported input rank {rank} for shape {}",
            x.shape()
        )));
    }
    if mode == InterpolateMode::Nearest && align_corners.is_some() {
        return Err(FireError::InvalidArgument(
            "interpolate: align_corners option can only be set with linear, bilinear, bicubic, or trilinear modes"
                .into(),
        ));
    }
    let ac = align_corners.unwrap_or(false);
    let spatial_dims = rank - 2;
    let in_spatial = &x.dims()[2..];

    let out_spatial: Vec<usize> = match (size, scale_factor) {
        (Some(_), Some(_)) => {
            return Err(FireError::InvalidArgument(
                "interpolate: only one of size or scale_factor should be defined".into(),
            ));
        }
        (None, None) => {
            return Err(FireError::InvalidArgument(
                "interpolate: either size or scale_factor should be defined".into(),
            ));
        }
        (Some(sz), None) => {
            if sz.len() == 1 {
                vec![sz[0]; spatial_dims]
            } else if sz.len() == spatial_dims {
                sz.to_vec()
            } else {
                return Err(FireError::InvalidArgument(format!(
                    "interpolate: size length {} must be 1 or match spatial dims ({spatial_dims})",
                    sz.len()
                )));
            }
        }
        (None, Some(sf)) => {
            let factors: Vec<f64> = if sf.len() == 1 {
                vec![sf[0]; spatial_dims]
            } else if sf.len() == spatial_dims {
                sf.to_vec()
            } else {
                return Err(FireError::InvalidArgument(format!(
                    "interpolate: scale_factor length {} must be 1 or match spatial dims ({spatial_dims})",
                    sf.len()
                )));
            };
            let mut computed = Vec::with_capacity(spatial_dims);
            for (&in_d, &f) in in_spatial.iter().zip(factors.iter()) {
                if !f.is_finite() || f <= 0.0 {
                    return Err(FireError::InvalidArgument(format!(
                        "interpolate: scale_factor must be finite and > 0, got {f}"
                    )));
                }
                let out_f = ((in_d as f64) * f).floor();
                if !out_f.is_finite() || out_f < 1.0 || out_f > (usize::MAX as f64) {
                    return Err(FireError::InvalidArgument(format!(
                        "interpolate: computed output size {out_f} from input dim {in_d} and scale_factor {f} is invalid"
                    )));
                }
                computed.push(out_f as usize);
            }
            computed
        }
    };

    let (out_shape, out_buf) = x.with_view(|vx| be::run_interpolate(vx, &out_spatial, mode, ac))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(InterpolateBackward {
            input: SavedSlot::new(x.clone()),
            input_shape: x.shape().clone(),
            mode,
            align_corners: ac,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        out_shape,
        x.dtype(),
        grad_fn,
    ))
}

/// Extracts sliding local 2D blocks (`im2col`) from 3D `[C, H, W]` or 4D `[N, C, H, W]` input
/// into `[C * kH * kW, L]` or `[N, C * kH * kW, L]`, matching `torch.nn.functional.unfold`.
pub fn unfold_im2col(
    x: &Tensor,
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<Tensor> {
    validate_float_dtype("unfold_im2col", x)?;
    let (out_shape, out_buf) =
        x.with_view(|vx| be::run_unfold_im2col(vx, kernel_size, dilation, padding, stride))?;
    let dims = x.dims();
    let spatial = if x.rank() == 4 {
        [dims[2], dims[3]]
    } else {
        [dims[1], dims[2]]
    };
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(UnfoldIm2ColBackward {
            input: SavedSlot::new(x.clone()),
            output_size: spatial,
            kernel_size,
            dilation,
            padding,
            stride,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        out_shape,
        x.dtype(),
        grad_fn,
    ))
}

/// Combines sliding local 2D blocks (`col2im`) from 2D `[C * kH * kW, L]` or 3D
/// `[N, C * kH * kW, L]` input into `[C, H, W]` or `[N, C, H, W]`, matching
/// `torch.nn.functional.fold`.
pub fn fold_col2im(
    x: &Tensor,
    output_size: [usize; 2],
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<Tensor> {
    validate_float_dtype("fold_col2im", x)?;
    let (out_shape, out_buf) = x.with_view(|vx| {
        be::run_fold_col2im(vx, output_size, kernel_size, dilation, padding, stride)
    })?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(FoldCol2ImBackward {
            input: SavedSlot::new(x.clone()),
            kernel_size,
            dilation,
            padding,
            stride,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        out_shape,
        x.dtype(),
        grad_fn,
    ))
}

/// Rearranges elements of `[..., C * r^2, H, W]` into `[..., C, H * r, W * r]`,
/// matching `torch.nn.functional.pixel_shuffle`.
pub fn pixel_shuffle(x: &Tensor, upscale_factor: usize) -> FireResult<Tensor> {
    if upscale_factor == 0 {
        return Err(FireError::InvalidArgument(
            "pixel_shuffle expects a positive upscale_factor, got 0".into(),
        ));
    }
    let rank = x.rank();
    if rank < 3 {
        return Err(FireError::InvalidArgument(format!(
            "pixel_shuffle expects input to have at least 3 dimensions, got rank {rank} ({})",
            x.shape()
        )));
    }
    let r = upscale_factor;
    let r2 = r.checked_mul(r).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "pixel_shuffle: upscale_factor^2 overflow for r={r}"
        ))
    })?;
    let dims = x.dims();
    let batch = &dims[..rank - 3];
    let c_in = dims[rank - 3];
    let h = dims[rank - 2];
    let w = dims[rank - 1];
    if !c_in.is_multiple_of(r2) {
        return Err(FireError::InvalidArgument(format!(
            "pixel_shuffle expects input channel dimension ({c_in}) to be divisible by upscale_factor^2 ({r2})"
        )));
    }
    let c_out = c_in / r2;
    let h_out = h.checked_mul(r).ok_or_else(|| {
        FireError::InvalidArgument("pixel_shuffle: output height overflow".into())
    })?;
    let w_out = w
        .checked_mul(r)
        .ok_or_else(|| FireError::InvalidArgument("pixel_shuffle: output width overflow".into()))?;

    let nb = batch.len();
    let mut view_shape = Vec::with_capacity(nb + 5);
    view_shape.extend_from_slice(batch);
    view_shape.extend_from_slice(&[c_out, r, r, h, w]);

    let mut perm = Vec::with_capacity(nb + 5);
    for i in 0..nb {
        perm.push(i);
    }
    // [..., c_out, r_h, r_w, h, w] -> [..., c_out, h, r_h, w, r_w]
    perm.extend_from_slice(&[nb, nb + 3, nb + 1, nb + 4, nb + 2]);

    let mut out_shape = Vec::with_capacity(nb + 3);
    out_shape.extend_from_slice(batch);
    out_shape.extend_from_slice(&[c_out, h_out, w_out]);

    x.reshape(&view_shape)?
        .permute(&perm)?
        .clone_tensor()?
        .reshape(&out_shape)
}

/// Rearranges elements of `[..., C, H * r, W * r]` into `[..., C * r^2, H, W]`,
/// matching `torch.nn.functional.pixel_unshuffle`.
pub fn pixel_unshuffle(x: &Tensor, downscale_factor: usize) -> FireResult<Tensor> {
    if downscale_factor == 0 {
        return Err(FireError::InvalidArgument(
            "pixel_unshuffle expects a positive downscale_factor, got 0".into(),
        ));
    }
    let rank = x.rank();
    if rank < 3 {
        return Err(FireError::InvalidArgument(format!(
            "pixel_unshuffle expects input to have at least 3 dimensions, got rank {rank} ({})",
            x.shape()
        )));
    }
    let r = downscale_factor;
    let r2 = r.checked_mul(r).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "pixel_unshuffle: downscale_factor^2 overflow for r={r}"
        ))
    })?;
    let dims = x.dims();
    let batch = &dims[..rank - 3];
    let c_in = dims[rank - 3];
    let h = dims[rank - 2];
    let w = dims[rank - 1];
    if !h.is_multiple_of(r) || !w.is_multiple_of(r) {
        return Err(FireError::InvalidArgument(format!(
            "pixel_unshuffle expects input height ({h}) and width ({w}) to be divisible by downscale_factor ({r})"
        )));
    }
    let c_out = c_in.checked_mul(r2).ok_or_else(|| {
        FireError::InvalidArgument("pixel_unshuffle: output channels overflow".into())
    })?;
    let h_out = h / r;
    let w_out = w / r;

    let nb = batch.len();
    let mut view_shape = Vec::with_capacity(nb + 5);
    view_shape.extend_from_slice(batch);
    view_shape.extend_from_slice(&[c_in, h_out, r, w_out, r]);

    let mut perm = Vec::with_capacity(nb + 5);
    for i in 0..nb {
        perm.push(i);
    }
    // [..., c_in, h_out, r_h, w_out, r_w] -> [..., c_in, r_h, r_w, h_out, w_out]
    perm.extend_from_slice(&[nb, nb + 2, nb + 4, nb + 1, nb + 3]);

    let mut out_shape = Vec::with_capacity(nb + 3);
    out_shape.extend_from_slice(batch);
    out_shape.extend_from_slice(&[c_out, h_out, w_out]);

    x.reshape(&view_shape)?
        .permute(&perm)?
        .clone_tensor()?
        .reshape(&out_shape)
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

// ============================================================================
// Ergonomic `Tensor` Methods
// ============================================================================

impl Tensor {
    /// 3D convolution over `[N, C_in, D, H, W]` matching `torch.nn.functional.conv3d`.
    pub fn conv3d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: Conv3dParams,
    ) -> FireResult<Self> {
        conv3d(self, weight, bias, params)
    }

    /// 1D transposed convolution over `[N, C_in, L]` matching `torch.nn.functional.conv_transpose1d`.
    pub fn conv_transpose1d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: ConvTranspose1dParams,
    ) -> FireResult<Self> {
        conv_transpose1d(self, weight, bias, params)
    }

    /// 2D transposed convolution over `[N, C_in, H, W]` matching `torch.nn.functional.conv_transpose2d`.
    pub fn conv_transpose2d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: ConvTranspose2dParams,
    ) -> FireResult<Self> {
        conv_transpose2d(self, weight, bias, params)
    }

    /// 3D transposed convolution over `[N, C_in, D, H, W]` matching `torch.nn.functional.conv_transpose3d`.
    pub fn conv_transpose3d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: ConvTranspose3dParams,
    ) -> FireResult<Self> {
        conv_transpose3d(self, weight, bias, params)
    }

    /// 2D adaptive average pooling matching `torch.nn.functional.adaptive_avg_pool2d`.
    pub fn adaptive_avg_pool2d(&self, output_size: [usize; 2]) -> FireResult<Self> {
        adaptive_avg_pool2d(self, output_size)
    }

    /// 2D adaptive max pooling returning `(values, i32_argmax_indices)`.
    pub fn adaptive_max_pool2d(&self, output_size: [usize; 2]) -> FireResult<(Self, Self)> {
        adaptive_max_pool2d(self, output_size)
    }

    /// Spatial interpolation matching `torch.nn.functional.interpolate`.
    pub fn interpolate(
        &self,
        size: Option<&[usize]>,
        scale_factor: Option<&[f64]>,
        mode: InterpolateMode,
        align_corners: Option<bool>,
    ) -> FireResult<Self> {
        interpolate(self, size, scale_factor, mode, align_corners)
    }

    /// Extracts sliding 2D local blocks (`im2col`) matching `torch.nn.functional.unfold`.
    pub fn unfold_im2col(
        &self,
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<Self> {
        unfold_im2col(self, kernel_size, dilation, padding, stride)
    }

    /// Accumulates sliding 2D local blocks (`col2im`) matching `torch.nn.functional.fold`.
    pub fn fold_col2im(
        &self,
        output_size: [usize; 2],
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<Self> {
        fold_col2im(self, output_size, kernel_size, dilation, padding, stride)
    }

    /// Rearranges `[..., C * r^2, H, W]` into `[..., C, H * r, W * r]`.
    pub fn pixel_shuffle(&self, upscale_factor: usize) -> FireResult<Self> {
        pixel_shuffle(self, upscale_factor)
    }

    /// Rearranges `[..., C, H * r, W * r]` into `[..., C * r^2, H, W]`.
    pub fn pixel_unshuffle(&self, downscale_factor: usize) -> FireResult<Self> {
        pixel_unshuffle(self, downscale_factor)
    }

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

// ============================================================================
// Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
    use fire_types::Device;

    fn f64_tensor(data: &[f64], shape: &[usize], req_grad: bool) -> Tensor {
        Tensor::from_f64(data, shape, Device::Cpu)
            .unwrap()
            .with_requires_grad(req_grad)
    }

    fn f32_tensor(data: &[f32], shape: &[usize], dev: Device, req_grad: bool) -> Tensor {
        Tensor::from_f32(data, shape, dev)
            .unwrap()
            .with_requires_grad(req_grad)
    }

    fn i32_tensor(data: &[i32], shape: &[usize], dev: Device) -> Tensor {
        Tensor::from_i32(data, shape, dev).unwrap()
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

    fn i64_tensor(data: &[i64], shape: &[usize], dev: Device) -> Tensor {
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Tensor::from_bytes(&bytes, shape, DType::I64, dev).unwrap()
    }

    fn assert_close_f64(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "{label}[{i}]: actual={a}, expected={e}, diff={}",
                (a - e).abs()
            );
        }
    }

    fn assert_close_f32(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "{label}[{i}]: actual={a}, expected={e}, diff={}",
                (a - e).abs()
            );
        }
    }

    fn seq_f64(len: usize, start: f64, step: f64) -> Vec<f64> {
        (0..len).map(|i| start + (i as f64) * step).collect()
    }

    // ---------------- Conv3d & ConvTranspose1d/2d/3d ----------------

    #[test]
    fn test_conv3d_forward_and_gradcheck() {
        let x_vals = seq_f64(2 * 4 * 3 * 3 * 3, -0.5, 0.03);
        let w_vals = seq_f64(4 * 2 * 2 * 2 * 2, 0.1, -0.02);
        let b_vals = vec![0.25, -0.1, 0.05, 0.3];

        let x = f64_tensor(&x_vals, &[2, 4, 3, 3, 3], true);
        let w = f64_tensor(&w_vals, &[4, 2, 2, 2, 2], true);
        let b = f64_tensor(&b_vals, &[4], true);
        let params = Conv3dParams {
            stride: [1, 2, 1],
            padding: [0, 1, 0],
            dilation: [1, 1, 2],
            groups: 2,
        };

        let y = conv3d(&x, &w, Some(&b), params).unwrap();
        // D_out = (3 - 2)/1 + 1 = 2, H_out = (3 + 2 - 2)/2 + 1 = 2, W_out = (3 - 3)/1 + 1 = 1
        assert_eq!(y.dims(), &[2, 4, 2, 2, 1]);

        gradcheck(
            |ins| conv3d(&ins[0], &ins[1], Some(&ins[2]), params),
            &[&x, &w, &b],
            GradcheckConfig::default(),
        )
        .unwrap();
    }

    #[test]
    fn test_conv_transpose1d_parity_and_gradcheck() {
        // Exact manual check: x=[1, 1, 2] = [1, 2], w=[1, 1, 2] = [3, 5], stride=2, output_padding=1
        // O = (2-1)*2 - 0 + 1*(2-1) + 1 + 1 = 5
        // il=0: o=0 (+1*3=3), o=1 (+1*5=5); il=1: o=2 (+2*3=6), o=3 (+2*5=10); o=4 (0) + bias 0.5
        let x1 = f64_tensor(&[1.0, 2.0], &[1, 1, 2], false);
        let w1 = f64_tensor(&[3.0, 5.0], &[1, 1, 2], false);
        let b1 = f64_tensor(&[0.5], &[1], false);
        let p1 = ConvTranspose1dParams {
            stride: 2,
            padding: 0,
            output_padding: 1,
            dilation: 1,
            groups: 1,
        };
        let y1 = conv_transpose1d(&x1, &w1, Some(&b1), p1).unwrap();
        assert_eq!(y1.dims(), &[1, 1, 5]);
        assert_close_f64(
            &y1.to_f64_vec().unwrap(),
            &[3.5, 5.5, 6.5, 10.5, 0.5],
            1e-12,
            "conv_transpose1d exact",
        );

        // Grouped + dilated + padded + output_padding gradcheck
        let x = f64_tensor(&seq_f64(2 * 4 * 3, -0.4, 0.09), &[2, 4, 3], true);
        let w = f64_tensor(&seq_f64(4 * 3 * 2, 0.2, -0.05), &[4, 3, 2], true);
        let b = f64_tensor(&[0.1, -0.2, 0.3, -0.4, 0.5, -0.1], &[6], true);
        let params = ConvTranspose1dParams {
            stride: 2,
            padding: 1,
            output_padding: 1,
            dilation: 2,
            groups: 2,
        };
        // O = (3-1)*2 - 2 + 2*(2-1) + 1 + 1 = 6, C_out = 3 * 2 = 6
        let y = conv_transpose1d(&x, &w, Some(&b), params).unwrap();
        assert_eq!(y.dims(), &[2, 6, 6]);
        gradcheck(
            |ins| conv_transpose1d(&ins[0], &ins[1], Some(&ins[2]), params),
            &[&x, &w, &b],
            GradcheckConfig::default(),
        )
        .unwrap();
    }

    #[test]
    fn test_conv_transpose2d_and_3d_gradcheck() {
        // ConvTranspose2d with groups=2, output_padding=[1, 0], dilation=[1, 2]
        let x2 = f64_tensor(&seq_f64(2 * 4 * 2 * 3, -0.3, 0.04), &[2, 4, 2, 3], true);
        let w2 = f64_tensor(&seq_f64(4 * 2 * 2 * 2, 0.15, -0.03), &[4, 2, 2, 2], true);
        let b2 = f64_tensor(&[0.1, -0.2, 0.3, 0.0], &[4], true);
        let p2 = ConvTranspose2dParams {
            stride: [2, 1],
            padding: [1, 0],
            output_padding: [1, 0],
            dilation: [1, 2],
            groups: 2,
        };
        let y2 = conv_transpose2d(&x2, &w2, Some(&b2), p2).unwrap();
        // H_out = (2-1)*2 - 2 + 1 + 1 + 1 = 3, W_out = (3-1)*1 - 0 + 2 + 0 + 1 = 5
        assert_eq!(y2.dims(), &[2, 4, 3, 5]);
        gradcheck(
            |ins| conv_transpose2d(&ins[0], &ins[1], Some(&ins[2]), p2),
            &[&x2, &w2, &b2],
            GradcheckConfig::default(),
        )
        .unwrap();

        // ConvTranspose2d with output_padding >= stride BUT output_padding < dilation (valid per PyTorch!)
        let x2_dil = f64_tensor(&seq_f64(2 * 2 * 2, 0.2, 0.1), &[1, 2, 2, 2], true);
        let w2_dil = f64_tensor(&seq_f64(2 * 2 * 2 * 2, -0.3, 0.05), &[2, 2, 2, 2], true);
        let p2_dil = ConvTranspose2dParams {
            stride: [1, 1],
            padding: [0, 0],
            output_padding: [2, 0],
            dilation: [3, 1],
            groups: 1,
        };
        let y2_dil = conv_transpose2d(&x2_dil, &w2_dil, None, p2_dil).unwrap();
        // H_out = (2-1)*1 - 0 + 3*(2-1) + 2 + 1 = 7, W_out = (2-1)*1 + 1 + 0 + 1 = 3
        assert_eq!(y2_dil.dims(), &[1, 2, 7, 3]);
        gradcheck(
            |ins| conv_transpose2d(&ins[0], &ins[1], None, p2_dil),
            &[&x2_dil, &w2_dil],
            GradcheckConfig::default(),
        )
        .unwrap();

        // ConvTranspose3d with stride/padding/output_padding/dilation/groups
        let x3 = f64_tensor(&seq_f64(2 * 2 * 2 * 2, -0.2, 0.07), &[1, 2, 2, 2, 2], true);
        let w3 = f64_tensor(&seq_f64(2 * 2 * 2 * 2, 0.3, -0.04), &[2, 1, 2, 2, 2], true);
        let b3 = f64_tensor(&[0.2, -0.3], &[2], true);
        let p3 = ConvTranspose3dParams {
            stride: [2, 1, 2],
            padding: [0, 1, 1],
            output_padding: [1, 0, 1],
            dilation: [1, 1, 1],
            groups: 2,
        };
        let y3 = conv_transpose3d(&x3, &w3, Some(&b3), p3).unwrap();
        // D: (2-1)*2+1+1+1=5, H: (2-1)*1-2+1+0+1=1, W: (2-1)*2-2+1+1+1=3
        assert_eq!(y3.dims(), &[1, 2, 5, 1, 3]);
        gradcheck(
            |ins| conv_transpose3d(&ins[0], &ins[1], Some(&ins[2]), p3),
            &[&x3, &w3, &b3],
            GradcheckConfig::default(),
        )
        .unwrap();
    }

    // ---------------- Adaptive Avg & Max Pool 2D ----------------

    #[test]
    fn test_adaptive_pools_exact_bins_and_gradcheck() {
        // 3D [1, 5, 5] -> [1, 3, 3] verifies exact PyTorch bin formula:
        // bins: [0..2), [1..4), [3..5)
        let data: Vec<f64> = (0..25).map(|i| i as f64).collect();
        let x3d = f64_tensor(&data, &[1, 5, 5], true);
        let avg3 = adaptive_avg_pool2d(&x3d, [3, 3]).unwrap();
        assert_eq!(avg3.dims(), &[1, 3, 3]);
        // Bin (0,0): rows 0..2, cols 0..2 => mean(0,1,5,6) = 3.0
        // Bin (1,1): rows 1..4, cols 1..4 => center is 12.0
        // Bin (2,2): rows 3..5, cols 3..5 => mean(18,19,23,24) = 21.0
        let avg_v = avg3.to_f64_vec().unwrap();
        assert_close_f64(
            &[avg_v[0], avg_v[4], avg_v[8]],
            &[3.0, 12.0, 21.0],
            1e-12,
            "adaptive_avg_pool2d 3D",
        );

        // Max pool on same 3D tensor
        let (max3, idx3) = adaptive_max_pool2d(&x3d, [3, 3]).unwrap();
        let max_v = max3.to_f64_vec().unwrap();
        let idx_v = idx3.to_i32_vec().unwrap();
        assert_close_f64(
            &[max_v[0], max_v[4], max_v[8]],
            &[6.0, 18.0, 24.0],
            1e-12,
            "adaptive_max_pool2d 3D",
        );
        assert_eq!([idx_v[0], idx_v[4], idx_v[8]], [6, 18, 24]);

        // Gradcheck for 3D and 4D (including upsampling 3 -> 5)
        gradcheck(
            |ins| adaptive_avg_pool2d(&ins[0], [3, 2]),
            &[&x3d],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| adaptive_max_pool2d(&ins[0], [3, 2]).map(|(v, _)| v),
            &[&x3d],
            GradcheckConfig::default(),
        )
        .unwrap();

        let x4d = f64_tensor(&seq_f64(2 * 2 * 3 * 4, -1.0, 0.17), &[2, 2, 3, 4], true);
        gradcheck(
            |ins| adaptive_avg_pool2d(&ins[0], [5, 2]),
            &[&x4d],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| adaptive_max_pool2d(&ins[0], [2, 3]).map(|(v, _)| v),
            &[&x4d],
            GradcheckConfig::default(),
        )
        .unwrap();
    }

    // ---------------- Interpolation (all 5 modes) ----------------

    #[test]
    fn test_interpolate_parity_and_all_5_modes_gradcheck() {
        // 1) Nearest 2x upsample + scale_factor
        let x2d = f64_tensor(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2], true);
        let y_near = interpolate(&x2d, None, Some(&[2.0]), InterpolateMode::Nearest, None).unwrap();
        assert_eq!(y_near.dims(), &[1, 1, 4, 4]);
        assert_close_f64(
            &y_near.to_f64_vec().unwrap(),
            &[
                1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0,
            ],
            1e-12,
            "nearest 2x",
        );

        // 2) Linear align_corners=true & false exact check on [1, 1, 2] -> [1, 1, 4]
        let x1d = f64_tensor(&[0.0, 3.0], &[1, 1, 2], true);
        let y_lin_ac =
            interpolate(&x1d, Some(&[4]), None, InterpolateMode::Linear, Some(true)).unwrap();
        assert_close_f64(
            &y_lin_ac.to_f64_vec().unwrap(),
            &[0.0, 1.0, 2.0, 3.0],
            1e-12,
            "linear align_corners=true",
        );
        let y_lin_no =
            interpolate(&x1d, Some(&[4]), None, InterpolateMode::Linear, Some(false)).unwrap();
        // dst=0 -> (0.5*0.5-0.5)=-0.25 -> clamped 0 => 0.0
        // dst=1 -> (1.5*0.5-0.5)=0.25 => 0.75
        // dst=2 -> (2.5*0.5-0.5)=0.75 => 2.25
        // dst=3 -> (3.5*0.5-0.5)=1.25 -> clamped i0=1,i1=1 => 3.0
        assert_close_f64(
            &y_lin_no.to_f64_vec().unwrap(),
            &[0.0, 0.75, 2.25, 3.0],
            1e-12,
            "linear align_corners=false",
        );

        // 3) Bilinear align_corners=true exact check on [1, 1, 2, 2] -> [1, 1, 3, 3]
        let y_bil = interpolate(
            &x2d,
            Some(&[3, 3]),
            None,
            InterpolateMode::Bilinear,
            Some(true),
        )
        .unwrap();
        assert_close_f64(
            &y_bil.to_f64_vec().unwrap(),
            &[1.0, 1.5, 2.0, 2.0, 2.5, 3.0, 3.0, 3.5, 4.0],
            1e-12,
            "bilinear align_corners=true",
        );

        // 4) Bicubic Keys a=-0.75 exact check on constant ramp / [1, 1, 2, 2] -> [1, 1, 3, 3]
        // At align_corners=true, dst=0,1,2 -> real=0.0, 0.5, 1.0.
        // For t=0.5: w0 = ((-0.75*1.5+3.75)*1.5-6)*1.5+3 = -0.09375, w1 = 0.59375, w2 = 0.59375, w3 = -0.09375.
        // Sum of weights = 1.0, so constant tensor stays exact, and linear ramp with clamped edges gives exact value.
        let x_const = f64_tensor(&[7.5; 9], &[1, 1, 3, 3], false);
        let y_bic_const = interpolate(
            &x_const,
            Some(&[5, 4]),
            None,
            InterpolateMode::Bicubic,
            Some(false),
        )
        .unwrap();
        assert_close_f64(
            &y_bic_const.to_f64_vec().unwrap(),
            &[7.5; 20],
            1e-12,
            "bicubic partition of unity",
        );

        // Non-linear 1x4 -> 1x3 Keys bicubic (a=-0.75) exact parity check:
        // At align_corners=true, dst=1 -> real=1.5, base=1, t=0.5, taps=[0,1,2,3],
        // weights = [-0.09375, 0.59375, 0.59375, -0.09375] => -0.09375*1 + 0.59375*2 + 0.59375*5 - 0.09375*10 = 3.125
        let x_nonlin = f64_tensor(&[1.0, 2.0, 5.0, 10.0], &[1, 1, 1, 4], false);
        let y_bic_nl = interpolate(
            &x_nonlin,
            Some(&[1, 3]),
            None,
            InterpolateMode::Bicubic,
            Some(true),
        )
        .unwrap();
        assert_close_f64(
            &y_bic_nl.to_f64_vec().unwrap(),
            &[1.0, 3.125, 10.0],
            1e-12,
            "bicubic Keys a=-0.75 exact",
        );

        // Gradcheck ALL 5 modes (both align_corners=false and true where applicable)
        let x1 = f64_tensor(&seq_f64(2 * 2 * 4, -0.5, 0.13), &[2, 2, 4], true);
        let x2 = f64_tensor(&seq_f64(2 * 3 * 4, -0.6, 0.09), &[1, 2, 3, 4], true);
        let x3 = f64_tensor(&seq_f64(2 * 2 * 3 * 2, -0.4, 0.11), &[1, 2, 2, 3, 2], true);

        gradcheck(
            |ins| interpolate(&ins[0], Some(&[5, 3]), None, InterpolateMode::Nearest, None),
            &[&x2],
            GradcheckConfig::default(),
        )
        .unwrap();

        for ac in [false, true] {
            gradcheck(
                |ins| interpolate(&ins[0], Some(&[6]), None, InterpolateMode::Linear, Some(ac)),
                &[&x1],
                GradcheckConfig::default(),
            )
            .unwrap();
            gradcheck(
                |ins| {
                    interpolate(
                        &ins[0],
                        Some(&[5, 3]),
                        None,
                        InterpolateMode::Bilinear,
                        Some(ac),
                    )
                },
                &[&x2],
                GradcheckConfig::default(),
            )
            .unwrap();
            gradcheck(
                |ins| {
                    interpolate(
                        &ins[0],
                        Some(&[5, 6]),
                        None,
                        InterpolateMode::Bicubic,
                        Some(ac),
                    )
                },
                &[&x2],
                GradcheckConfig::default(),
            )
            .unwrap();
            gradcheck(
                |ins| {
                    interpolate(
                        &ins[0],
                        Some(&[3, 2, 4]),
                        None,
                        InterpolateMode::Trilinear,
                        Some(ac),
                    )
                },
                &[&x3],
                GradcheckConfig::default(),
            )
            .unwrap();
        }
    }

    // ---------------- Unfold, Fold, PixelShuffle, PixelUnshuffle ----------------

    #[test]
    fn test_unfold_fold_and_pixel_shuffle_gradcheck() {
        let x = f64_tensor(&seq_f64(2 * 2 * 4 * 5, 0.1, 0.05), &[2, 2, 4, 5], true);
        let cols = unfold_im2col(&x, [2, 3], [1, 1], [1, 0], [2, 1]).unwrap();
        // H_out = (4 + 2 - 2)/2 + 1 = 3, W_out = (5 + 0 - 3)/1 + 1 = 3 => L = 9, C*kH*kW = 12
        assert_eq!(cols.dims(), &[2, 12, 9]);

        // Fold of all-ones unfolded equals overlap multiplicity
        let ones = f64_tensor(&[1.0; 3 * 3], &[1, 1, 3, 3], false);
        let u_ones = unfold_im2col(&ones, [2, 2], [1, 1], [0, 0], [1, 1]).unwrap();
        let folded = fold_col2im(&u_ones, [3, 3], [2, 2], [1, 1], [0, 0], [1, 1]).unwrap();
        assert_close_f64(
            &folded.to_f64_vec().unwrap(),
            &[1.0, 2.0, 1.0, 2.0, 4.0, 2.0, 1.0, 2.0, 1.0],
            1e-12,
            "fold overlap counts",
        );

        gradcheck(
            |ins| unfold_im2col(&ins[0], [2, 2], [1, 2], [1, 0], [1, 2]),
            &[&x],
            GradcheckConfig::default(),
        )
        .unwrap();

        let cols_leaf = f64_tensor(&seq_f64(2 * 8 * 6, -0.3, 0.04), &[2, 8, 6], true);
        gradcheck(
            |ins| fold_col2im(&ins[0], [4, 4], [2, 2], [1, 1], [0, 0], [1, 2]),
            &[&cols_leaf],
            GradcheckConfig::default(),
        )
        .unwrap();

        // PixelShuffle / PixelUnshuffle exact inverse & multi-batch gradcheck
        let ps_in = f64_tensor(&seq_f64(2 * 8 * 2 * 3, -0.5, 0.03), &[2, 1, 8, 2, 3], true);
        let shuffled = pixel_shuffle(&ps_in, 2).unwrap();
        assert_eq!(shuffled.dims(), &[2, 1, 2, 4, 6]);
        let roundtrip = pixel_unshuffle(&shuffled, 2).unwrap();
        assert_eq!(roundtrip.dims(), ps_in.dims());
        assert_close_f64(
            &roundtrip.to_f64_vec().unwrap(),
            &ps_in.to_f64_vec().unwrap(),
            1e-12,
            "pixel_shuffle/unshuffle roundtrip",
        );

        gradcheck(
            |ins| pixel_shuffle(&ins[0], 2),
            &[&ps_in],
            GradcheckConfig::default(),
        )
        .unwrap();
        let pu_in = f64_tensor(&seq_f64(2 * 3 * 4 * 6, -0.2, 0.02), &[2, 3, 4, 6], true);
        gradcheck(
            |ins| pixel_unshuffle(&ins[0], 2),
            &[&pu_in],
            GradcheckConfig::default(),
        )
        .unwrap();
    }

    // ---------------- BatchNorm1d & InstanceNorm ----------------

    #[test]
    fn test_batch_norm1d_and_instance_norm_parity_and_gradcheck() {
        // BatchNorm1d 2D [3, 2]
        let x2 = f64_tensor(&[1.0, 10.0, 2.0, 20.0, 3.0, 30.0], &[3, 2], true);
        let rm = f64_tensor(&[0.0, 0.0], &[2], false);
        let rv = f64_tensor(&[1.0, 1.0], &[2], false);
        let w = f64_tensor(&[1.5, 0.5], &[2], true);
        let b = f64_tensor(&[0.1, -0.2], &[2], true);

        let y2 = batch_norm1d(
            &x2,
            Some(&rm),
            Some(&rv),
            Some(&w),
            Some(&b),
            true,
            0.1,
            1e-5,
        )
        .unwrap();
        assert_eq!(y2.dims(), &[3, 2]);
        // Channel 0: vals [1,2,3], mean=2, unbiased_var=1.0 => rm=0.2, rv=0.9*1+0.1*1=1.0
        // Channel 1: vals [10,20,30], mean=20, unbiased_var=100.0 => rm=2.0, rv=0.9*1+0.1*100=10.9
        assert_close_f64(
            &rm.to_f64_vec().unwrap(),
            &[0.2, 2.0],
            1e-12,
            "bn1d running_mean",
        );
        assert_close_f64(
            &rv.to_f64_vec().unwrap(),
            &[1.0, 10.9],
            1e-12,
            "bn1d running_var",
        );

        // Gradcheck BatchNorm1d 2D train & eval, and 3D train
        gradcheck(
            |ins| {
                batch_norm1d(
                    &ins[0],
                    None,
                    None,
                    Some(&ins[1]),
                    Some(&ins[2]),
                    true,
                    0.1,
                    1e-5,
                )
            },
            &[&x2, &w, &b],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| {
                batch_norm1d(
                    &ins[0],
                    Some(&rm),
                    Some(&rv),
                    Some(&ins[1]),
                    Some(&ins[2]),
                    false,
                    0.1,
                    1e-5,
                )
            },
            &[&x2, &w, &b],
            GradcheckConfig::default(),
        )
        .unwrap();

        let x3 = f64_tensor(&seq_f64(2 * 3 * 4, -0.5, 0.11), &[2, 3, 4], true);
        let w3 = f64_tensor(&[1.2, 0.8, -0.5], &[3], true);
        let b3 = f64_tensor(&[0.05, -0.1, 0.2], &[3], true);
        gradcheck(
            |ins| {
                batch_norm1d(
                    &ins[0],
                    None,
                    None,
                    Some(&ins[1]),
                    Some(&ins[2]),
                    true,
                    0.1,
                    1e-5,
                )
            },
            &[&x3, &w3, &b3],
            GradcheckConfig::default(),
        )
        .unwrap();

        // InstanceNorm 1D [2, 2, 3] running stats check
        // Sample 0 ch 0: [1, 2, 3] -> mean=2, unbiased_var=1
        // Sample 1 ch 0: [4, 5, 6] -> mean=5, unbiased_var=1 => batch mean_c=3.5, var_c=1.0
        // Sample 0 ch 1: [0, 2, 4] -> mean=2, unbiased_var=4
        // Sample 1 ch 1: [0, 4, 8] -> mean=4, unbiased_var=16 => batch mean_c=3.0, var_c=10.0
        let ix = f64_tensor(
            &[1.0, 2.0, 3.0, 0.0, 2.0, 4.0, 4.0, 5.0, 6.0, 0.0, 4.0, 8.0],
            &[2, 2, 3],
            true,
        );
        let irm = f64_tensor(&[0.0, 0.0], &[2], false);
        let irv = f64_tensor(&[1.0, 1.0], &[2], false);
        let iw = f64_tensor(&[1.1, 0.9], &[2], true);
        let ib = f64_tensor(&[0.2, -0.3], &[2], true);
        let _iy = instance_norm(
            &ix,
            Some(&irm),
            Some(&irv),
            Some(&iw),
            Some(&ib),
            true,
            0.2,
            1e-5,
        )
        .unwrap();
        assert_close_f64(
            &irm.to_f64_vec().unwrap(),
            &[0.7, 0.6],
            1e-12,
            "inorm running_mean",
        );
        assert_close_f64(
            &irv.to_f64_vec().unwrap(),
            &[1.0, 2.8],
            1e-12,
            "inorm running_var",
        );

        // Gradcheck InstanceNorm 1D (use_input_stats=true & false) and 2D [2, 2, 2, 3]
        gradcheck(
            |ins| {
                instance_norm(
                    &ins[0],
                    None,
                    None,
                    Some(&ins[1]),
                    Some(&ins[2]),
                    true,
                    0.1,
                    1e-5,
                )
            },
            &[&ix, &iw, &ib],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| {
                instance_norm(
                    &ins[0],
                    Some(&irm),
                    Some(&irv),
                    Some(&ins[1]),
                    Some(&ins[2]),
                    false,
                    0.1,
                    1e-5,
                )
            },
            &[&ix, &iw, &ib],
            GradcheckConfig::default(),
        )
        .unwrap();

        let ix4 = f64_tensor(&seq_f64(2 * 2 * 2 * 3, -0.7, 0.13), &[2, 2, 2, 3], true);
        gradcheck(
            |ins| {
                instance_norm(
                    &ins[0],
                    None,
                    None,
                    Some(&ins[1]),
                    Some(&ins[2]),
                    true,
                    0.1,
                    1e-5,
                )
            },
            &[&ix4, &iw, &ib],
            GradcheckConfig::default(),
        )
        .unwrap();
    }

    // ---------------- EmbeddingBag ----------------

    #[test]
    fn test_embedding_bag_modes_and_gradcheck() {
        // Weight [5, 3], padding_idx = -1 (resolves to row 4)
        let w = f64_tensor(
            &[
                1.0, 2.0, 3.0, // row 0
                4.0, 1.0, -2.0, // row 1
                -1.0, 5.0, 0.5, // row 2
                2.5, -3.0, 4.0, // row 3
                99.0, 99.0, 99.0, // row 4 (padding)
            ],
            &[5, 3],
            true,
        );
        // 1D indices with 3 bags: [0, 4, 1], [] (empty), [2, 4]
        let idx = i64_tensor(&[0, 4, 1, 2, 4], &[5], Device::Cpu);
        let off = i64_tensor(&[0, 3, 3], &[3], Device::Cpu);
        let psw = f64_tensor(&[0.5, 10.0, 2.0, -1.5, 5.0], &[5], true);

        // Sum + per_sample_weights + padding_idx
        let y_sum = embedding_bag(
            &w,
            &idx,
            Some(&off),
            EmbeddingBagMode::Sum,
            Some(&psw),
            Some(-1),
        )
        .unwrap();
        assert_eq!(y_sum.dims(), &[3, 3]);
        // Bag 0: 0.5*[1,2,3] + 2.0*[4,1,-2] = [8.5, 3.0, -2.5] (row 4 ignored!)
        // Bag 1 (empty): [0, 0, 0]
        // Bag 2: -1.5*[-1, 5, 0.5] = [1.5, -7.5, -0.75]
        assert_close_f64(
            &y_sum.to_f64_vec().unwrap(),
            &[8.5, 3.0, -2.5, 0.0, 0.0, 0.0, 1.5, -7.5, -0.75],
            1e-12,
            "embedding_bag sum+psw+pad",
        );

        // Mean + padding_idx
        let y_mean =
            embedding_bag(&w, &idx, Some(&off), EmbeddingBagMode::Mean, None, Some(-1)).unwrap();
        // Bag 0: ([1,2,3] + [4,1,-2]) / 2 = [2.5, 1.5, 0.5]
        // Bag 1: [0, 0, 0]
        // Bag 2: [-1, 5, 0.5] / 1
        assert_close_f64(
            &y_mean.to_f64_vec().unwrap(),
            &[2.5, 1.5, 0.5, 0.0, 0.0, 0.0, -1.0, 5.0, 0.5],
            1e-12,
            "embedding_bag mean+pad",
        );

        // Max + 2D fixed-bag indices + padding_idx
        let idx_2d = i32_tensor(&[0, 1, 4, 4, 2, 3], &[3, 2], Device::Cpu);
        let y_max = embedding_bag(&w, &idx_2d, None, EmbeddingBagMode::Max, None, Some(4)).unwrap();
        // Bag 0: max([1,2,3], [4,1,-2]) = [4, 2, 3]
        // Bag 1 (all pad): [0, 0, 0]
        // Bag 2: max([-1,5,0.5], [2.5,-3,4]) = [2.5, 5, 4]
        assert_close_f64(
            &y_max.to_f64_vec().unwrap(),
            &[4.0, 2.0, 3.0, 0.0, 0.0, 0.0, 2.5, 5.0, 4.0],
            1e-12,
            "embedding_bag max 2D+pad",
        );

        // Gradcheck Sum (wrt weight AND per_sample_weights), Mean, and Max
        gradcheck(
            |ins| {
                embedding_bag(
                    &ins[0],
                    &idx,
                    Some(&off),
                    EmbeddingBagMode::Sum,
                    Some(&ins[1]),
                    Some(-1),
                )
            },
            &[&w, &psw],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| {
                embedding_bag(
                    &ins[0],
                    &idx,
                    Some(&off),
                    EmbeddingBagMode::Mean,
                    None,
                    Some(-1),
                )
            },
            &[&w],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| embedding_bag(&ins[0], &idx_2d, None, EmbeddingBagMode::Max, None, Some(4)),
            &[&w],
            GradcheckConfig::default(),
        )
        .unwrap();
    }

    // ---------------- Error Contracts & Device::Meta ----------------

    #[test]
    fn test_error_contracts_and_meta_dry_run() {
        // 1) ConvTranspose output_padding >= stride && output_padding >= dilation
        let x = f32_tensor(&[1.0; 4], &[1, 1, 2, 2], Device::Cpu, false);
        let w = f32_tensor(&[1.0; 4], &[1, 1, 2, 2], Device::Cpu, false);
        let bad_p = ConvTranspose2dParams {
            stride: [2, 2],
            padding: [0, 0],
            output_padding: [2, 0],
            dilation: [1, 1],
            groups: 1,
        };
        assert!(matches!(
            conv_transpose2d(&x, &w, None, bad_p),
            Err(FireError::InvalidArgument(_))
        ));

        // 2) interpolate align_corners rejected on Nearest + both/neither size/scale_factor
        assert!(matches!(
            interpolate(
                &x,
                Some(&[4, 4]),
                None,
                InterpolateMode::Nearest,
                Some(false)
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            interpolate(
                &x,
                Some(&[4, 4]),
                Some(&[2.0]),
                InterpolateMode::Bilinear,
                Some(false)
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            interpolate(&x, None, None, InterpolateMode::Bilinear, None),
            Err(FireError::InvalidArgument(_))
        ));

        // 3) pixel_shuffle / pixel_unshuffle invalid args
        assert!(matches!(
            pixel_shuffle(&x, 0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            pixel_shuffle(&x, 2),
            Err(FireError::InvalidArgument(_))
        )); // C=1 not div by 4
        let x_odd = f32_tensor(&[1.0; 9], &[1, 1, 3, 3], Device::Cpu, false);
        assert!(matches!(
            pixel_unshuffle(&x_odd, 0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            pixel_unshuffle(&x_odd, 2),
            Err(FireError::InvalidArgument(_))
        ));

        // 4) embedding_bag contract errors
        let ew = f32_tensor(&[1.0; 12], &[4, 3], Device::Cpu, false);
        let eidx_1d = i32_tensor(&[0, 1, 2], &[3], Device::Cpu);
        let eidx_2d = i32_tensor(&[0, 1, 2, 3], &[2, 2], Device::Cpu);
        let eoff = i32_tensor(&[0, 2], &[2], Device::Cpu);
        let epsw = f32_tensor(&[1.0; 3], &[3], Device::Cpu, false);
        assert!(matches!(
            embedding_bag(
                &ew,
                &eidx_1d,
                Some(&eoff),
                EmbeddingBagMode::Mean,
                Some(&epsw),
                None
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            embedding_bag(
                &ew,
                &eidx_2d,
                Some(&eoff),
                EmbeddingBagMode::Sum,
                None,
                None
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            embedding_bag(&ew, &eidx_1d, None, EmbeddingBagMode::Sum, None, None),
            Err(FireError::InvalidArgument(_))
        ));
        let oob_idx = i32_tensor(&[0, 9], &[2], Device::Cpu);
        assert!(matches!(
            embedding_bag(
                &ew,
                &oob_idx,
                Some(&eoff),
                EmbeddingBagMode::Sum,
                None,
                None
            ),
            Err(FireError::OutOfBounds(_))
        ));

        // 5) batch_norm1d / instance_norm error contracts
        let bn_x = f32_tensor(&[1.0; 6], &[3, 2], Device::Cpu, false);
        assert!(matches!(
            batch_norm1d(&bn_x, None, None, None, None, false, 0.1, 1e-5),
            Err(FireError::InvalidArgument(_))
        ));
        let in_x1 = f32_tensor(&[1.0; 4], &[2, 2, 1], Device::Cpu, false);
        assert!(matches!(
            instance_norm(&in_x1, None, None, None, None, true, 0.1, 1e-5),
            Err(FireError::InvalidArgument(_))
        ));

        // 6) Device::Meta zero-byte dry-run checks
        let mx3 = Tensor::zeros(&[2, 4, 4, 4, 4], DType::F32, Device::Meta).unwrap();
        let mw3 = Tensor::zeros(&[6, 2, 3, 3, 3], DType::F32, Device::Meta).unwrap();
        let my3 = conv3d(
            &mx3,
            &mw3,
            None,
            Conv3dParams {
                stride: [1, 1, 1],
                padding: [1, 1, 1],
                dilation: [1, 1, 1],
                groups: 2,
            },
        )
        .unwrap();
        assert_eq!(my3.device(), Device::Meta);
        assert_eq!(my3.dims(), &[2, 6, 4, 4, 4]);

        let mxt = Tensor::zeros(&[2, 4, 3, 3], DType::F32, Device::Meta).unwrap();
        let mwt = Tensor::zeros(&[4, 3, 2, 2], DType::F32, Device::Meta).unwrap();
        let myt = conv_transpose2d(
            &mxt,
            &mwt,
            None,
            ConvTranspose2dParams {
                stride: [2, 2],
                padding: [0, 0],
                output_padding: [1, 1],
                dilation: [1, 1],
                groups: 2,
            },
        )
        .unwrap();
        assert_eq!(myt.dims(), &[2, 6, 7, 7]);

        let m_ap = adaptive_avg_pool2d(&mxt, [2, 5]).unwrap();
        assert_eq!(m_ap.dims(), &[2, 4, 2, 5]);
        let (m_mp, m_mi) = adaptive_max_pool2d(&mxt, [2, 5]).unwrap();
        assert_eq!(m_mp.dims(), &[2, 4, 2, 5]);
        assert_eq!(m_mi.dtype(), DType::I32);
        let m_int = interpolate(
            &mxt,
            Some(&[6, 6]),
            None,
            InterpolateMode::Bilinear,
            Some(false),
        )
        .unwrap();
        assert_eq!(m_int.dims(), &[2, 4, 6, 6]);
        let m_ps = pixel_shuffle(&mxt, 2).unwrap();
        assert_eq!(m_ps.dims(), &[2, 1, 6, 6]);
        let m_pu = pixel_unshuffle(&m_ps, 2).unwrap();
        assert_eq!(m_pu.dims(), &[2, 4, 3, 3]);

        // Meta backward + release_variables() double-backward check
        let mx_req = Tensor::zeros(&[1, 2, 3, 3], DType::F32, Device::Meta)
            .unwrap()
            .with_requires_grad(true);
        let my_meta = interpolate(
            &mx_req,
            Some(&[4, 4]),
            None,
            InterpolateMode::Bilinear,
            Some(false),
        )
        .unwrap();
        my_meta.sum_dims(&[], false).unwrap().backward().unwrap();
        assert_eq!(mx_req.grad().unwrap().dims(), &[1, 2, 3, 3]);
        // Second backward without retain_graph must fail because release_variables() cleared SavedSlot
        let loss_cpu = conv_transpose1d(
            &f32_tensor(&[1.0; 4], &[1, 2, 2], Device::Cpu, true),
            &f32_tensor(&[0.5; 4], &[2, 1, 2], Device::Cpu, true),
            None,
            ConvTranspose1dParams::default(),
        )
        .unwrap()
        .sum_dims(&[], false)
        .unwrap();
        loss_cpu.backward().unwrap();
        assert!(
            loss_cpu.backward().is_err(),
            "SavedSlot must be released after backward"
        );
    }

    // ---------------- CSR SpMM CPU + Live iGPU Zero-Fallback ----------------

    #[test]
    fn test_csr_spmm_cpu_and_igpu_zero_fallback() {
        // A = [[1, 0, 2, 0],
        //      [0, 0, 0, 0],
        //      [0, 3, 0, -1]]  (3x4)
        // B = [[1, 2], [3, 4], [5, 6], [7, 8]] (4x2)
        // C = [[11, 14], [0, 0], [2, 4]]
        let crow = i32_tensor(&[0, 2, 2, 4], &[4], Device::Cpu);
        let col = i64_tensor(&[0, 2, 1, 3], &[4], Device::Cpu);
        let vals = f32_tensor(&[1.0, 2.0, 3.0, -1.0], &[4], Device::Cpu, false);
        // Test strided transposed B as well!
        let b_t = f32_tensor(
            &[1.0, 3.0, 5.0, 7.0, 2.0, 4.0, 6.0, 8.0],
            &[2, 4],
            Device::Cpu,
            false,
        );
        let b = b_t.t().unwrap(); // [4, 2], non-contiguous!
        let cpu_buf = Tensor::with_views(&[&crow, &col, &vals, &b], |v| {
            be::run_csr_spmm_dispatch(v[0], v[1], v[2], v[3], 3, 4, 2)
        })
        .unwrap();
        let cpu_out = cpu_buf.copy_to_host_f32().unwrap();
        assert_close_f32(
            &cpu_out,
            &[11.0, 14.0, 0.0, 0.0, 2.0, 4.0],
            1e-6,
            "csr_spmm cpu",
        );

        // Empty nnz=0 case
        let z_crow = i32_tensor(&[0, 0, 0], &[3], Device::Cpu);
        let z_col = i32_tensor(&[], &[0], Device::Cpu);
        let z_vals = f32_tensor(&[], &[0], Device::Cpu, false);
        let z_buf = Tensor::with_views(&[&z_crow, &z_col, &z_vals, &b], |v| {
            be::run_csr_spmm_dispatch(v[0], v[1], v[2], v[3], 2, 4, 2)
        })
        .unwrap();
        assert_close_f32(
            &z_buf.copy_to_host_f32().unwrap(),
            &[0.0; 4],
            1e-6,
            "csr_spmm nnz=0",
        );

        if !fire_backend::igpu_is_available() {
            return;
        }
        let g_crow = i32_tensor(&[0, 2, 2, 4], &[4], Device::Igpu);
        let g_col = i64_tensor(&[0, 2, 1, 3], &[4], Device::Igpu);
        let g_vals = f32_tensor(&[1.0, 2.0, 3.0, -1.0], &[4], Device::Igpu, false);
        let g_bt = f32_tensor(
            &[1.0, 3.0, 5.0, 7.0, 2.0, 4.0, 6.0, 8.0],
            &[2, 4],
            Device::Igpu,
            false,
        );
        let g_b = g_bt.t().unwrap();

        let before = fire_backend::execution_stats();
        let g_buf = Tensor::with_views(&[&g_crow, &g_col, &g_vals, &g_b], |v| {
            be::run_csr_spmm_dispatch(v[0], v[1], v[2], v[3], 3, 4, 2)
        })
        .unwrap();
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "csr_spmm on iGPU must have zero CPU fallback"
        );
        assert!(after.igpu_ops > before.igpu_ops);
        assert_close_f32(
            &g_buf.copy_to_host_f32().unwrap(),
            &cpu_out,
            1e-5,
            "csr_spmm igpu",
        );
    }

    // ---------------- Live OpenCL iGPU Parity & Zero Fallback ----------------

    #[test]
    fn test_live_igpu_spatial_ops_zero_fallback_parity() {
        if !fire_backend::igpu_is_available() {
            return;
        }

        // Helper: compare CPU vs iGPU forward + backward and assert delta cpu_fallback_ops == 0
        // 1) conv3d
        {
            let xv: Vec<f32> = (0..2 * 4 * 3 * 3 * 3)
                .map(|i| (i as f32) * 0.03 - 0.5)
                .collect();
            let wv: Vec<f32> = (0..4 * 2 * 2 * 2 * 2)
                .map(|i| 0.2 - (i as f32) * 0.015)
                .collect();
            let bv = vec![0.1f32, -0.2, 0.3, -0.05];
            let p = Conv3dParams {
                stride: [1, 2, 1],
                padding: [0, 1, 0],
                dilation: [1, 1, 2],
                groups: 2,
            };
            let cx = f32_tensor(&xv, &[2, 4, 3, 3, 3], Device::Cpu, true);
            let cw = f32_tensor(&wv, &[4, 2, 2, 2, 2], Device::Cpu, true);
            let cb = f32_tensor(&bv, &[4], Device::Cpu, true);
            let cy = conv3d(&cx, &cw, Some(&cb), p).unwrap();
            weighted_backward(&cy);

            let gx = f32_tensor(&xv, &[2, 4, 3, 3, 3], Device::Igpu, true);
            let gw = f32_tensor(&wv, &[4, 2, 2, 2, 2], Device::Igpu, true);
            let gb = f32_tensor(&bv, &[4], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gy = conv3d(&gx, &gw, Some(&gb), p).unwrap();
            weighted_backward(&gy);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "conv3d fallback"
            );
            assert!(after.igpu_ops > before.igpu_ops, "conv3d must run on iGPU");
            assert_close_f32(
                &gy.to_f32_vec().unwrap(),
                &cy.to_f32_vec().unwrap(),
                1e-4,
                "conv3d fwd",
            );
            assert_close_f32(
                &gx.grad().unwrap().to_f32_vec().unwrap(),
                &cx.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "conv3d gx",
            );
            assert_close_f32(
                &gw.grad().unwrap().to_f32_vec().unwrap(),
                &cw.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "conv3d gw",
            );
            assert_close_f32(
                &gb.grad().unwrap().to_f32_vec().unwrap(),
                &cb.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "conv3d gb",
            );
        }

        // 2) conv_transpose1d, conv_transpose2d, conv_transpose3d
        {
            let xv: Vec<f32> = (0..2 * 4 * 3).map(|i| (i as f32) * 0.07 - 0.3).collect();
            let wv: Vec<f32> = (0..4 * 2 * 2).map(|i| 0.25 - (i as f32) * 0.02).collect();
            let bv = vec![0.1f32, -0.1, 0.2, -0.2];
            let p1 = ConvTranspose1dParams {
                stride: 2,
                padding: 1,
                output_padding: 1,
                dilation: 2,
                groups: 2,
            };
            let cx = f32_tensor(&xv, &[2, 4, 3], Device::Cpu, true);
            let cw = f32_tensor(&wv, &[4, 2, 2], Device::Cpu, true);
            let cb = f32_tensor(&bv, &[4], Device::Cpu, true);
            let cy = conv_transpose1d(&cx, &cw, Some(&cb), p1).unwrap();
            weighted_backward(&cy);

            let gx = f32_tensor(&xv, &[2, 4, 3], Device::Igpu, true);
            let gw = f32_tensor(&wv, &[4, 2, 2], Device::Igpu, true);
            let gb = f32_tensor(&bv, &[4], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gy = conv_transpose1d(&gx, &gw, Some(&gb), p1).unwrap();
            weighted_backward(&gy);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "conv_t1d fallback"
            );
            assert_close_f32(
                &gy.to_f32_vec().unwrap(),
                &cy.to_f32_vec().unwrap(),
                1e-4,
                "conv_t1d fwd",
            );
            assert_close_f32(
                &gx.grad().unwrap().to_f32_vec().unwrap(),
                &cx.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "conv_t1d gx",
            );
            assert_close_f32(
                &gw.grad().unwrap().to_f32_vec().unwrap(),
                &cw.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "conv_t1d gw",
            );
        }

        {
            let xv: Vec<f32> = (0..2 * 4 * 2 * 3)
                .map(|i| (i as f32) * 0.04 - 0.5)
                .collect();
            let wv: Vec<f32> = (0..4 * 2 * 2 * 2)
                .map(|i| 0.2 - (i as f32) * 0.01)
                .collect();
            let bv = vec![0.1f32, -0.2, 0.3, 0.0];
            let p2 = ConvTranspose2dParams {
                stride: [2, 1],
                padding: [1, 0],
                output_padding: [1, 0],
                dilation: [1, 2],
                groups: 2,
            };
            let cx = f32_tensor(&xv, &[2, 4, 2, 3], Device::Cpu, true);
            let cw = f32_tensor(&wv, &[4, 2, 2, 2], Device::Cpu, true);
            let cb = f32_tensor(&bv, &[4], Device::Cpu, true);
            let cy = conv_transpose2d(&cx, &cw, Some(&cb), p2).unwrap();
            weighted_backward(&cy);

            let gx = f32_tensor(&xv, &[2, 4, 2, 3], Device::Igpu, true);
            let gw = f32_tensor(&wv, &[4, 2, 2, 2], Device::Igpu, true);
            let gb = f32_tensor(&bv, &[4], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gy = conv_transpose2d(&gx, &gw, Some(&gb), p2).unwrap();
            weighted_backward(&gy);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "conv_t2d fallback"
            );
            assert_close_f32(
                &gy.to_f32_vec().unwrap(),
                &cy.to_f32_vec().unwrap(),
                1e-4,
                "conv_t2d fwd",
            );
            assert_close_f32(
                &gx.grad().unwrap().to_f32_vec().unwrap(),
                &cx.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "conv_t2d gx",
            );
            assert_close_f32(
                &gw.grad().unwrap().to_f32_vec().unwrap(),
                &cw.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "conv_t2d gw",
            );
        }

        {
            let xv: Vec<f32> = (0..2 * 2 * 2 * 2)
                .map(|i| (i as f32) * 0.05 - 0.3)
                .collect();
            let wv: Vec<f32> = (0..2 * 2 * 2 * 2)
                .map(|i| 0.3 - (i as f32) * 0.03)
                .collect();
            let p3 = ConvTranspose3dParams {
                stride: [2, 1, 2],
                padding: [0, 1, 1],
                output_padding: [1, 0, 1],
                dilation: [1, 1, 1],
                groups: 2,
            };
            let cx = f32_tensor(&xv, &[1, 2, 2, 2, 2], Device::Cpu, true);
            let cw = f32_tensor(&wv, &[2, 1, 2, 2, 2], Device::Cpu, true);
            let cy = conv_transpose3d(&cx, &cw, None, p3).unwrap();
            weighted_backward(&cy);

            let gx = f32_tensor(&xv, &[1, 2, 2, 2, 2], Device::Igpu, true);
            let gw = f32_tensor(&wv, &[2, 1, 2, 2, 2], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gy = conv_transpose3d(&gx, &gw, None, p3).unwrap();
            weighted_backward(&gy);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "conv_t3d fallback"
            );
            assert_close_f32(
                &gy.to_f32_vec().unwrap(),
                &cy.to_f32_vec().unwrap(),
                1e-4,
                "conv_t3d fwd",
            );
            assert_close_f32(
                &gx.grad().unwrap().to_f32_vec().unwrap(),
                &cx.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "conv_t3d gx",
            );
        }

        // 3) adaptive_avg_pool2d & adaptive_max_pool2d (fwd + bwd)
        {
            let xv: Vec<f32> = (0..2 * 2 * 5 * 5)
                .map(|i| (i as f32) * 0.13 - 2.0)
                .collect();
            let cx = f32_tensor(&xv, &[2, 2, 5, 5], Device::Cpu, true);
            let ca = adaptive_avg_pool2d(&cx, [3, 2]).unwrap();
            weighted_backward(&ca);
            let gx = f32_tensor(&xv, &[2, 2, 5, 5], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let ga = adaptive_avg_pool2d(&gx, [3, 2]).unwrap();
            weighted_backward(&ga);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "adaptive_avg fallback"
            );
            assert_close_f32(
                &ga.to_f32_vec().unwrap(),
                &ca.to_f32_vec().unwrap(),
                1e-5,
                "adaptive_avg fwd",
            );
            assert_close_f32(
                &gx.grad().unwrap().to_f32_vec().unwrap(),
                &cx.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
                "adaptive_avg bwd",
            );

            let cxm = f32_tensor(&xv, &[2, 2, 5, 5], Device::Cpu, true);
            let (cm, ci) = adaptive_max_pool2d(&cxm, [3, 2]).unwrap();
            weighted_backward(&cm);
            let gxm = f32_tensor(&xv, &[2, 2, 5, 5], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let (gm, gi) = adaptive_max_pool2d(&gxm, [3, 2]).unwrap();
            weighted_backward(&gm);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "adaptive_max fallback"
            );
            assert_close_f32(
                &gm.to_f32_vec().unwrap(),
                &cm.to_f32_vec().unwrap(),
                1e-5,
                "adaptive_max fwd",
            );
            assert_eq!(gi.to_i32_vec().unwrap(), ci.to_i32_vec().unwrap());
            assert_close_f32(
                &gxm.grad().unwrap().to_f32_vec().unwrap(),
                &cxm.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
                "adaptive_max bwd",
            );
            // 3D adaptive avg + max pool on live iGPU
            let xv3: Vec<f32> = (0..3 * 5 * 4).map(|i| (i as f32) * 0.11 - 1.5).collect();
            let cx3a = f32_tensor(&xv3, &[3, 5, 4], Device::Cpu, true);
            let ca3 = adaptive_avg_pool2d(&cx3a, [2, 3]).unwrap();
            weighted_backward(&ca3);
            let gx3a = f32_tensor(&xv3, &[3, 5, 4], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let ga3 = adaptive_avg_pool2d(&gx3a, [2, 3]).unwrap();
            weighted_backward(&ga3);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "adaptive_avg 3D fallback"
            );
            assert!(after.igpu_ops > before.igpu_ops);
            assert_close_f32(
                &ga3.to_f32_vec().unwrap(),
                &ca3.to_f32_vec().unwrap(),
                1e-5,
                "adaptive_avg 3D fwd",
            );
            assert_close_f32(
                &gx3a.grad().unwrap().to_f32_vec().unwrap(),
                &cx3a.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
                "adaptive_avg 3D bwd",
            );
        }

        // 4) interpolate (Nearest, Linear, Bilinear, Bicubic, Trilinear fwd + bwd)
        {
            let x2v: Vec<f32> = (0..2 * 3 * 4).map(|i| (i as f32) * 0.11 - 0.5).collect();
            for (mode, ac) in [
                (InterpolateMode::Nearest, None),
                (InterpolateMode::Bilinear, Some(false)),
                (InterpolateMode::Bilinear, Some(true)),
                (InterpolateMode::Bicubic, Some(false)),
                (InterpolateMode::Bicubic, Some(true)),
            ] {
                let cx = f32_tensor(&x2v, &[1, 2, 3, 4], Device::Cpu, true);
                let cy = interpolate(&cx, Some(&[5, 6]), None, mode, ac).unwrap();
                weighted_backward(&cy);

                let gx = f32_tensor(&x2v, &[1, 2, 3, 4], Device::Igpu, true);
                let before = fire_backend::execution_stats();
                let gy = interpolate(&gx, Some(&[5, 6]), None, mode, ac).unwrap();
                weighted_backward(&gy);
                let after = fire_backend::execution_stats();
                assert_eq!(
                    after.cpu_fallback_ops - before.cpu_fallback_ops,
                    0,
                    "interpolate({mode:?}, {ac:?}) fallback"
                );
                assert_close_f32(
                    &gy.to_f32_vec().unwrap(),
                    &cy.to_f32_vec().unwrap(),
                    1e-4,
                    "interpolate fwd",
                );
                assert_close_f32(
                    &gx.grad().unwrap().to_f32_vec().unwrap(),
                    &cx.grad().unwrap().to_f32_vec().unwrap(),
                    1e-4,
                    "interpolate bwd",
                );
            }

            // Linear & Trilinear on iGPU too
            let x1v: Vec<f32> = (0..2 * 2 * 4).map(|i| (i as f32) * 0.2 - 0.5).collect();
            let cx1 = f32_tensor(&x1v, &[2, 2, 4], Device::Cpu, true);
            let cy1 =
                interpolate(&cx1, Some(&[7]), None, InterpolateMode::Linear, Some(false)).unwrap();
            weighted_backward(&cy1);
            let gx1 = f32_tensor(&x1v, &[2, 2, 4], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gy1 =
                interpolate(&gx1, Some(&[7]), None, InterpolateMode::Linear, Some(false)).unwrap();
            weighted_backward(&gy1);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "interp linear fallback"
            );
            assert_close_f32(
                &gy1.to_f32_vec().unwrap(),
                &cy1.to_f32_vec().unwrap(),
                1e-4,
                "linear fwd",
            );
            assert_close_f32(
                &gx1.grad().unwrap().to_f32_vec().unwrap(),
                &cx1.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "linear bwd",
            );

            let x3v: Vec<f32> = (0..2 * 2 * 3 * 2).map(|i| (i as f32) * 0.1 - 0.4).collect();
            let cx3 = f32_tensor(&x3v, &[1, 2, 2, 3, 2], Device::Cpu, true);
            let cy3 = interpolate(
                &cx3,
                Some(&[3, 4, 3]),
                None,
                InterpolateMode::Trilinear,
                Some(true),
            )
            .unwrap();
            weighted_backward(&cy3);
            let gx3 = f32_tensor(&x3v, &[1, 2, 2, 3, 2], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gy3 = interpolate(
                &gx3,
                Some(&[3, 4, 3]),
                None,
                InterpolateMode::Trilinear,
                Some(true),
            )
            .unwrap();
            weighted_backward(&gy3);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "interp trilinear fallback"
            );
            assert_close_f32(
                &gy3.to_f32_vec().unwrap(),
                &cy3.to_f32_vec().unwrap(),
                1e-4,
                "trilinear fwd",
            );
            assert_close_f32(
                &gx3.grad().unwrap().to_f32_vec().unwrap(),
                &cx3.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "trilinear bwd",
            );
        }

        // 5) unfold_im2col, fold_col2im, pixel_shuffle, batch_norm1d, instance_norm, embedding_bag
        {
            let xv: Vec<f32> = (0..2 * 4 * 4 * 4)
                .map(|i| (i as f32) * 0.05 - 1.0)
                .collect();
            let cx = f32_tensor(&xv, &[2, 4, 4, 4], Device::Cpu, true);
            let cu = unfold_im2col(&cx, [2, 2], [1, 1], [0, 0], [2, 2]).unwrap();
            let cf = fold_col2im(&cu, [4, 4], [2, 2], [1, 1], [0, 0], [2, 2]).unwrap();
            let cps = pixel_shuffle(&cf, 2).unwrap();
            let cpu_pu = pixel_unshuffle(&cps, 2).unwrap();
            let cin = instance_norm(&cpu_pu, None, None, None, None, true, 0.1, 1e-5).unwrap();
            weighted_backward(&cin);

            let gx = f32_tensor(&xv, &[2, 4, 4, 4], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gu = unfold_im2col(&gx, [2, 2], [1, 1], [0, 0], [2, 2]).unwrap();
            let gf = fold_col2im(&gu, [4, 4], [2, 2], [1, 1], [0, 0], [2, 2]).unwrap();
            let gps = pixel_shuffle(&gf, 2).unwrap();
            let gpu_pu = pixel_unshuffle(&gps, 2).unwrap();
            let gin = instance_norm(&gpu_pu, None, None, None, None, true, 0.1, 1e-5).unwrap();
            weighted_backward(&gin);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "unfold/fold/pixel_shuffle/instance_norm fallback"
            );
            assert_close_f32(
                &gin.to_f32_vec().unwrap(),
                &cin.to_f32_vec().unwrap(),
                1e-4,
                "pipeline fwd",
            );
            assert_close_f32(
                &gx.grad().unwrap().to_f32_vec().unwrap(),
                &cx.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "pipeline bwd",
            );

            // batch_norm1d on iGPU (with in-place running stats update)
            let bnv: Vec<f32> = (0..2 * 3 * 4).map(|i| (i as f32) * 0.17 - 1.2).collect();
            let cbnx = f32_tensor(&bnv, &[2, 3, 4], Device::Cpu, true);
            let crm = f32_tensor(&[0.0; 3], &[3], Device::Cpu, false);
            let crv = f32_tensor(&[1.0; 3], &[3], Device::Cpu, false);
            let cbny =
                batch_norm1d(&cbnx, Some(&crm), Some(&crv), None, None, true, 0.1, 1e-5).unwrap();
            weighted_backward(&cbny);

            let gbnx = f32_tensor(&bnv, &[2, 3, 4], Device::Igpu, true);
            let grm = f32_tensor(&[0.0; 3], &[3], Device::Igpu, false);
            let grv = f32_tensor(&[1.0; 3], &[3], Device::Igpu, false);
            let before = fire_backend::execution_stats();
            let gbny =
                batch_norm1d(&gbnx, Some(&grm), Some(&grv), None, None, true, 0.1, 1e-5).unwrap();
            weighted_backward(&gbny);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "batch_norm1d fallback"
            );
            assert_close_f32(
                &gbny.to_f32_vec().unwrap(),
                &cbny.to_f32_vec().unwrap(),
                1e-4,
                "bn1d fwd",
            );
            assert_close_f32(
                &grm.to_f32_vec().unwrap(),
                &crm.to_f32_vec().unwrap(),
                1e-5,
                "bn1d rm",
            );
            assert_close_f32(
                &grv.to_f32_vec().unwrap(),
                &crv.to_f32_vec().unwrap(),
                1e-5,
                "bn1d rv",
            );
            assert_close_f32(
                &gbnx.grad().unwrap().to_f32_vec().unwrap(),
                &cbnx.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "bn1d gx",
            );

            // embedding_bag on iGPU (Sum + per_sample_weights + padding_idx, Mean, and Max)
            let wv: Vec<f32> = (0..5 * 4).map(|i| (i as f32) * 0.2 - 1.0).collect();
            let pswv = vec![0.5f32, 1.5, -0.7, 2.0, 0.3];
            let cw = f32_tensor(&wv, &[5, 4], Device::Cpu, true);
            let cidx = i32_tensor(&[0, 4, 1, 2, 3], &[5], Device::Cpu);
            let coff = i32_tensor(&[0, 3, 3], &[3], Device::Cpu);
            let cpsw = f32_tensor(&pswv, &[5], Device::Cpu, true);
            let cy = embedding_bag(
                &cw,
                &cidx,
                Some(&coff),
                EmbeddingBagMode::Sum,
                Some(&cpsw),
                Some(4),
            )
            .unwrap();
            weighted_backward(&cy);

            let gw = f32_tensor(&wv, &[5, 4], Device::Igpu, true);
            let gidx = i32_tensor(&[0, 4, 1, 2, 3], &[5], Device::Igpu);
            let goff = i32_tensor(&[0, 3, 3], &[3], Device::Igpu);
            let gpsw = f32_tensor(&pswv, &[5], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gy = embedding_bag(
                &gw,
                &gidx,
                Some(&goff),
                EmbeddingBagMode::Sum,
                Some(&gpsw),
                Some(4),
            )
            .unwrap();
            weighted_backward(&gy);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "embedding_bag sum fallback"
            );
            assert_close_f32(
                &gy.to_f32_vec().unwrap(),
                &cy.to_f32_vec().unwrap(),
                1e-4,
                "emb_bag fwd",
            );
            assert_close_f32(
                &gw.grad().unwrap().to_f32_vec().unwrap(),
                &cw.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "emb_bag gw",
            );
            assert_close_f32(
                &gpsw.grad().unwrap().to_f32_vec().unwrap(),
                &cpsw.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "emb_bag gpsw",
            );

            // Mean mode + 2D fixed-bag indices on live iGPU
            let cidx2 = i32_tensor(&[0, 1, 4, 2, 3, 0], &[3, 2], Device::Cpu);
            let gidx2 = i32_tensor(&[0, 1, 4, 2, 3, 0], &[3, 2], Device::Igpu);
            let cw_mean = f32_tensor(&wv, &[5, 4], Device::Cpu, true);
            let cy_mean = embedding_bag(
                &cw_mean,
                &cidx2,
                None,
                EmbeddingBagMode::Mean,
                None,
                Some(4),
            )
            .unwrap();
            weighted_backward(&cy_mean);
            let gw_mean = f32_tensor(&wv, &[5, 4], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gy_mean = embedding_bag(
                &gw_mean,
                &gidx2,
                None,
                EmbeddingBagMode::Mean,
                None,
                Some(4),
            )
            .unwrap();
            weighted_backward(&gy_mean);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "embedding_bag mean 2D fallback"
            );
            assert!(after.igpu_ops > before.igpu_ops);
            assert_close_f32(
                &gy_mean.to_f32_vec().unwrap(),
                &cy_mean.to_f32_vec().unwrap(),
                1e-4,
                "emb_bag mean 2D fwd",
            );
            assert_close_f32(
                &gw_mean.grad().unwrap().to_f32_vec().unwrap(),
                &cw_mean.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "emb_bag mean 2D gw",
            );

            // Max mode on iGPU
            let cwm = f32_tensor(&wv, &[5, 4], Device::Cpu, true);
            let cym = embedding_bag(
                &cwm,
                &cidx,
                Some(&coff),
                EmbeddingBagMode::Max,
                None,
                Some(4),
            )
            .unwrap();
            weighted_backward(&cym);
            let gwm = f32_tensor(&wv, &[5, 4], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gym = embedding_bag(
                &gwm,
                &gidx,
                Some(&goff),
                EmbeddingBagMode::Max,
                None,
                Some(4),
            )
            .unwrap();
            weighted_backward(&gym);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "embedding_bag max fallback"
            );
            assert_close_f32(
                &gym.to_f32_vec().unwrap(),
                &cym.to_f32_vec().unwrap(),
                1e-4,
                "emb_bag max fwd",
            );
            assert_close_f32(
                &gwm.grad().unwrap().to_f32_vec().unwrap(),
                &cwm.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "emb_bag max gw",
            );
        }
    }
}
