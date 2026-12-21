use std::sync::Arc;

use fire_backend::cpu::spatial_ext as be;
pub use fire_backend::cpu::spatial_ext::{
    Conv3dParams, ConvTranspose1dParams, ConvTranspose2dParams, ConvTranspose3dParams,
};
use fire_types::{FireError, FireResult};

use crate::autograd::{is_grad_enabled, GradNode, SavedSlot, SavedTensor};
use crate::ops::amp::autocast_low_precision;
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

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
}
