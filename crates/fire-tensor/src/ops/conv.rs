//! Differentiable 1D/2D convolutions (`conv1d`, `conv2d`), 2D pooling (`max_pool2d`, `avg_pool2d`),
//! and N-D constant padding (`pad`).

use std::sync::Arc;

use fire_backend::{Conv1dParams, Conv2dParams, Pool2dParams, Pool3dParams};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::amp::autocast_low_precision;
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

type ConvSavedState = (Tensor, Tensor, Option<Tensor>, SavedTensor, SavedTensor);

struct Conv1dBackward {
    state: SavedSlot<ConvSavedState>,
    params: Conv1dParams,
}

impl GradNode for Conv1dBackward {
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
                fire_backend::run_conv1d_backward(vgo, vx, vw, need_bias, self.params)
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
                    FireError::BackendError("conv1d_backward omitted required bias gradient".into())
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

struct Conv2dBackward {
    state: SavedSlot<ConvSavedState>,
    params: Conv2dParams,
}

impl GradNode for Conv2dBackward {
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
                fire_backend::run_conv2d_backward(vgo, vx, vw, need_bias, self.params)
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
                    FireError::BackendError("conv2d_backward omitted required bias gradient".into())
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

struct MaxPool2dBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    input_shape: Shape,
}

impl GradNode for MaxPool2dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_indices) = self.state.get()?;
        let indices = saved_indices.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, indices, |vgo, vi| {
            fire_backend::run_max_pool2d_backward(vgo, vi, &self.input_shape)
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

struct AvgPool2dBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    params: Pool2dParams,
}

impl GradNode for AvgPool2dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx_buf = grad_output.with_view(|vgo| {
            fire_backend::run_avg_pool2d_backward(vgo, &self.input_shape, self.params)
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

struct PadBackward {
    input: SavedSlot<Tensor>,
    pad: Vec<isize>,
}

impl GradNode for PadBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let pad_neg: Vec<isize> = self
            .pad
            .iter()
            .map(|&p| {
                p.checked_neg().ok_or_else(|| {
                    FireError::InvalidArgument(format!("pad backward negation overflow for {p}"))
                })
            })
            .collect::<FireResult<_>>()?;
        Ok(vec![Some(grad_output.pad(&pad_neg, 0.0)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

impl Tensor {
    /// 1D convolution over `[N, C_in, L]` with weight `[C_out, C_in / groups, K]` and optional
    /// bias `[C_out]`, matching `torch.nn.functional.conv1d`.
    pub fn conv1d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> FireResult<Self> {
        validate_same_device("conv1d", self, weight)?;
        if let Some(b) = bias {
            validate_same_device("conv1d", self, b)?;
        }
        let x = autocast_low_precision(self)?;
        let w = autocast_low_precision(weight)?;
        let bias_owned = bias.map(autocast_low_precision).transpose()?;
        let bias_ref = bias_owned.as_ref();
        validate_same_dtype("conv1d", &x, &w)?;
        validate_float_dtype("conv1d", &x)?;
        if let Some(b) = bias_ref {
            validate_same_dtype("conv1d", &x, b)?;
        }
        if stride == 0 || dilation == 0 || groups == 0 {
            return Err(FireError::InvalidArgument(format!(
                "conv1d requires stride ({stride}), dilation ({dilation}), and groups ({groups}) >= 1"
            )));
        }
        if x.rank() != 3 || w.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "conv1d expects 3D input and weight, got {} and {}",
                x.shape(),
                w.shape()
            )));
        }
        let (c_in, c_out, w_c_in) = (x.dims()[1], w.dims()[0], w.dims()[1]);
        if !c_out.is_multiple_of(groups) || c_in != w_c_in.saturating_mul(groups) {
            return Err(FireError::ShapeMismatch(format!(
                "conv1d channel/groups mismatch: input {}, weight {}, groups={groups}",
                x.shape(),
                w.shape()
            )));
        }
        if let Some(b) = bias_ref {
            if b.rank() != 1 || b.dims()[0] != c_out {
                return Err(FireError::ShapeMismatch(format!(
                    "conv1d bias shape {} must match [C_out={c_out}]",
                    b.shape()
                )));
            }
        }

        let params = Conv1dParams {
            stride,
            padding,
            dilation,
            groups,
        };
        let (out_shape, out_buf) = match bias_ref {
            Some(b) => Tensor::with_three_views(&x, &w, b, |vx, vw, vb| {
                fire_backend::run_conv1d(vx, vw, Some(vb), params)
            })?,
            None => Tensor::with_two_views(&x, &w, |vx, vw| {
                fire_backend::run_conv1d(vx, vw, None, params)
            })?,
        };

        let out_dtype = x.dtype();
        let need_grad = is_grad_enabled()
            && (x.requires_grad()
                || w.requires_grad()
                || bias_ref.is_some_and(Tensor::requires_grad));
        let grad_fn: Option<Arc<dyn GradNode>> = if need_grad {
            let saved_x = SavedTensor::save(&x)?;
            let saved_w = SavedTensor::save(&w)?;
            Some(Arc::new(Conv1dBackward {
                state: SavedSlot::new((x, w, bias_owned, saved_x, saved_w)),
                params,
            }))
        } else {
            None
        };

        Ok(Self::from_buffer_with_grad(
            out_buf, out_shape, out_dtype, grad_fn,
        ))
    }

    /// 2D convolution over `[N, C_in, H, W]` with weight `[C_out, C_in / groups, KH, KW]` and
    /// optional bias `[C_out]`, matching `torch.nn.functional.conv2d`.
    pub fn conv2d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> FireResult<Self> {
        validate_same_device("conv2d", self, weight)?;
        if let Some(b) = bias {
            validate_same_device("conv2d", self, b)?;
        }
        let x = autocast_low_precision(self)?;
        let w = autocast_low_precision(weight)?;
        let bias_owned = bias.map(autocast_low_precision).transpose()?;
        let bias_ref = bias_owned.as_ref();
        validate_same_dtype("conv2d", &x, &w)?;
        validate_float_dtype("conv2d", &x)?;
        if let Some(b) = bias_ref {
            validate_same_dtype("conv2d", &x, b)?;
        }
        if stride[0] == 0 || stride[1] == 0 || dilation[0] == 0 || dilation[1] == 0 || groups == 0 {
            return Err(FireError::InvalidArgument(format!(
                "conv2d requires positive stride ({stride:?}), dilation ({dilation:?}), and groups ({groups})"
            )));
        }
        if x.rank() != 4 || w.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "conv2d expects 4D input and weight, got {} and {}",
                x.shape(),
                w.shape()
            )));
        }
        let (c_in, c_out, w_c_in) = (x.dims()[1], w.dims()[0], w.dims()[1]);
        if !c_out.is_multiple_of(groups) || c_in != w_c_in.saturating_mul(groups) {
            return Err(FireError::ShapeMismatch(format!(
                "conv2d channel/groups mismatch: input {}, weight {}, groups={groups}",
                x.shape(),
                w.shape()
            )));
        }
        if let Some(b) = bias_ref {
            if b.rank() != 1 || b.dims()[0] != c_out {
                return Err(FireError::ShapeMismatch(format!(
                    "conv2d bias shape {} must match [C_out={c_out}]",
                    b.shape()
                )));
            }
        }

        let params = Conv2dParams {
            stride,
            padding,
            dilation,
            groups,
        };
        let (out_shape, out_buf) = match bias_ref {
            Some(b) => Tensor::with_three_views(&x, &w, b, |vx, vw, vb| {
                fire_backend::run_conv2d(vx, vw, Some(vb), params)
            })?,
            None => Tensor::with_two_views(&x, &w, |vx, vw| {
                fire_backend::run_conv2d(vx, vw, None, params)
            })?,
        };

        let out_dtype = x.dtype();
        let need_grad = is_grad_enabled()
            && (x.requires_grad()
                || w.requires_grad()
                || bias_ref.is_some_and(Tensor::requires_grad));
        let grad_fn: Option<Arc<dyn GradNode>> = if need_grad {
            let saved_x = SavedTensor::save(&x)?;
            let saved_w = SavedTensor::save(&w)?;
            Some(Arc::new(Conv2dBackward {
                state: SavedSlot::new((x, w, bias_owned, saved_x, saved_w)),
                params,
            }))
        } else {
            None
        };

        Ok(Self::from_buffer_with_grad(
            out_buf, out_shape, out_dtype, grad_fn,
        ))
    }

    /// 2D max pooling over `[N, C, H, W]`, returning `(values, i32_argmax_indices)`.
    pub fn max_pool2d(
        &self,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> FireResult<(Self, Self)> {
        validate_float_dtype("max_pool2d", self)?;
        if self.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "max_pool2d expects 4D [N, C, H, W] input, got {}",
                self.shape()
            )));
        }
        if kernel_size[0] == 0 || kernel_size[1] == 0 || stride[0] == 0 || stride[1] == 0 {
            return Err(FireError::InvalidArgument(format!(
                "max_pool2d requires positive kernel_size ({kernel_size:?}) and stride ({stride:?})"
            )));
        }

        let params = Pool2dParams {
            kernel_size,
            stride,
            padding,
            count_include_pad: false,
        };
        let (out_shape, val_buf, idx_buf) =
            self.with_view(|vx| fire_backend::run_max_pool2d(vx, params))?;
        let indices = Self::from_storage_buffer(idx_buf, out_shape.clone(), DType::I32);
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(MaxPool2dBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(&indices)?)),
                input_shape: self.shape().clone(),
            }))
        } else {
            None
        };
        let values = Self::from_buffer_with_grad(val_buf, out_shape, self.dtype(), grad_fn);
        Ok((values, indices))
    }

    /// Extended 2D max pooling supporting 3D `[C, H, W]` or 4D `[N, C, H, W]` inputs, `dilation`,
    /// and `ceil_mode`, returning `(values, i32_argmax_indices)` matching
    /// `torch.nn.functional.max_pool2d(..., return_indices=True)`.
    pub fn max_pool2d_ext(
        &self,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        ceil_mode: bool,
    ) -> FireResult<(Self, Self)> {
        validate_float_dtype("max_pool2d", self)?;
        if self.rank() == 3 {
            let x4 = self.unsqueeze(0)?;
            let (vals4, idxs4) =
                x4.max_pool2d_ext(kernel_size, stride, padding, dilation, ceil_mode)?;
            return Ok((vals4.squeeze_dim(0)?, idxs4.squeeze_dim(0)?));
        }
        if self.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "max_pool2d expects 3D [C, H, W] or 4D [N, C, H, W] input, got {}",
                self.shape()
            )));
        }
        if kernel_size[0] == 0
            || kernel_size[1] == 0
            || stride[0] == 0
            || stride[1] == 0
            || dilation[0] == 0
            || dilation[1] == 0
        {
            return Err(FireError::InvalidArgument(format!(
                "max_pool2d requires positive kernel_size ({kernel_size:?}), stride ({stride:?}), and dilation ({dilation:?})"
            )));
        }
        if dilation == [1, 1] && !ceil_mode {
            return self.max_pool2d(kernel_size, stride, padding);
        }

        let params3d = Pool3dParams {
            kernel_size: [1, kernel_size[0], kernel_size[1]],
            stride: [1, stride[0], stride[1]],
            padding: [0, padding[0], padding[1]],
            dilation: [1, dilation[0], dilation[1]],
            ceil_mode,
            count_include_pad: false,
        };
        let x5 = no_grad(|| self.unsqueeze(2))?;
        let (out_shape_5d, val_buf, idx_buf) =
            x5.with_view(|vx| fire_backend::run_max_pool3d(vx, params3d))?;
        let dims5 = out_shape_5d.dims();
        let out_shape = Shape::try_new(&[dims5[0], dims5[1], dims5[3], dims5[4]])?;
        let indices = Self::from_storage_buffer(idx_buf, out_shape.clone(), DType::I32);
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(MaxPool2dBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(&indices)?)),
                input_shape: self.shape().clone(),
            }))
        } else {
            None
        };
        let values = Self::from_buffer_with_grad(val_buf, out_shape, self.dtype(), grad_fn);
        Ok((values, indices))
    }

    /// 2D average pooling over `[N, C, H, W]`, matching `torch.nn.functional.avg_pool2d`.
    pub fn avg_pool2d(
        &self,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        count_include_pad: bool,
    ) -> FireResult<Self> {
        validate_float_dtype("avg_pool2d", self)?;
        if self.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "avg_pool2d expects 4D [N, C, H, W] input, got {}",
                self.shape()
            )));
        }
        if kernel_size[0] == 0 || kernel_size[1] == 0 || stride[0] == 0 || stride[1] == 0 {
            return Err(FireError::InvalidArgument(format!(
                "avg_pool2d requires positive kernel_size ({kernel_size:?}) and stride ({stride:?})"
            )));
        }

        let params = Pool2dParams {
            kernel_size,
            stride,
            padding,
            count_include_pad,
        };
        let (out_shape, out_buf) = self.with_view(|vx| fire_backend::run_avg_pool2d(vx, params))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(AvgPool2dBackward {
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

    /// Constant N-D padding with PyTorch last-dim-first `(left, right, ...)` pairs (supporting
    /// negative cropping), matching `torch.nn.functional.pad(..., mode="constant")`.
    pub fn pad(&self, pad: &[isize], value: f64) -> FireResult<Self> {
        validate_float_dtype("pad", self)?;
        if !pad.len().is_multiple_of(2) || pad.len() / 2 > self.rank() {
            return Err(FireError::InvalidArgument(format!(
                "pad length ({}) must be even and <= 2 * rank ({})",
                pad.len(),
                self.rank()
            )));
        }

        let (out_shape, out_buf) = self.with_view(|vx| fire_backend::run_pad(vx, pad, value))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(PadBackward {
                input: SavedSlot::new(self.clone()),
                pad: pad.to_vec(),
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
}

#[cfg(test)]
mod tests {
    use fire_types::{Device, FireResult};

    use crate::autograd::grad_ext;
    use crate::tensor::Tensor;

    fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn pad_and_narrow_preserve_third_order_create_graph() -> FireResult<()> {
        // 1. Direct pad: p = pad(x, [1, 2], 0), y = sum(p^3)
        //    g1 = 3x^2 = [3, 12, 27], g2 = 6x = [6, 12, 18], g3 = [6, 6, 6].
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let p = x.pad(&[1, 2], 0.0)?;
        let y = p.mul(&p)?.mul(&p)?.sum_dims(&[], false)?;
        let g1 = grad_ext(&[y], std::slice::from_ref(&x), None, false, true, false)?[0]
            .clone()
            .expect("g1");
        assert!(g1.requires_grad());
        assert_close("pad.g1", &g1.to_f32_vec()?, &[3.0, 12.0, 27.0], 1e-4);

        let g2 = grad_ext(
            &[g1.sum_dims(&[], false)?],
            std::slice::from_ref(&x),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("g2");
        assert!(g2.requires_grad());
        assert_close("pad.g2", &g2.to_f32_vec()?, &[6.0, 12.0, 18.0], 1e-4);

        let g3 = grad_ext(&[g2.sum_dims(&[], false)?], &[x], None, false, false, false)?[0]
            .clone()
            .expect("g3");
        assert_close("pad.g3", &g3.to_f32_vec()?, &[6.0, 6.0, 6.0], 1e-4);

        // 2. Narrow -> NarrowBackward calls pad() -> 2nd backward flows a grad-requiring `x`
        //    through PadBackward -> 3rd backward differentiates through PadBackward's output!
        //    y = sum(x[1..4]^3), g1 = [0, 3x1^2, 3x2^2, 3x3^2, 0]
        //    loss2 = sum(g1 * x) = 3 * sum(x[1..4]^3) => g2 = [0, 9x1^2, 9x2^2, 9x3^2, 0]
        //    g3 = d(sum(g2))/dx = [0, 18x1, 18x2, 18x3, 0] = [0, 36, 54, 72, 0].
        let xn = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let n = xn.narrow(0, 1, 3)?;
        let yn = n.mul(&n)?.mul(&n)?.sum_dims(&[], false)?;
        let gn1 = grad_ext(&[yn], std::slice::from_ref(&xn), None, false, true, false)?[0]
            .clone()
            .expect("gn1");
        let loss2 = gn1.mul(&xn)?.sum_dims(&[], false)?;
        let gn2 = grad_ext(
            &[loss2],
            std::slice::from_ref(&xn),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("gn2");
        assert!(gn2.requires_grad());
        assert_close(
            "narrow.g2",
            &gn2.to_f32_vec()?,
            &[0.0, 36.0, 81.0, 144.0, 0.0],
            1e-4,
        );
        let gn3 = grad_ext(
            &[gn2.sum_dims(&[], false)?],
            &[xn],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("gn3");
        assert_close(
            "narrow.g3",
            &gn3.to_f32_vec()?,
            &[0.0, 36.0, 54.0, 72.0, 0.0],
            1e-4,
        );

        // 3. Slice (step=2) 3rd-order create_graph through PadBackward.
        let xs = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let sl = xs.slice(0, Some(0), Some(5), 2)?; // indices 0, 2, 4
        let ys = sl.mul(&sl)?.mul(&sl)?.sum_dims(&[], false)?;
        let gs1 = grad_ext(&[ys], std::slice::from_ref(&xs), None, false, true, false)?[0]
            .clone()
            .expect("gs1");
        let gs2 = grad_ext(
            &[gs1.mul(&xs)?.sum_dims(&[], false)?],
            std::slice::from_ref(&xs),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("gs2");
        let gs3 = grad_ext(
            &[gs2.sum_dims(&[], false)?],
            &[xs],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("gs3");
        assert_close(
            "slice_step2.g3",
            &gs3.to_f32_vec()?,
            &[18.0, 0.0, 54.0, 0.0, 90.0],
            1e-4,
        );
        Ok(())
    }
}
