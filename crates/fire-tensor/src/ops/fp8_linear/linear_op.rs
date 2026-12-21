use std::sync::Arc;

use fire_backend::StorageBuffer;
use fire_types::{DType, FireError, FireResult, Shape};

use super::{
    check_version, checked_leading_rows, is_fp8_linear_dtype, make_out_shape, quantize_grad_e5m2,
    quantize_pair_e4m3, require_saved, scaled_mm_buf,
};
use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::validate_same_device;
use crate::tensor::{checked_byte_len, Tensor};

type Fp8LinearSavedState = (
    Tensor,
    Tensor,
    Option<Tensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
);

struct Fp8LinearBackward {
    state: SavedSlot<Fp8LinearSavedState>,
    x_ver: Option<usize>,
    w_ver: Option<usize>,
    rows: usize,
    k: usize,
    n: usize,
    x_dims: Shape,
    x_dtype: DType,
    w_dtype: DType,
    b_dtype: Option<DType>,
    has_bias: bool,
}

impl GradNode for Fp8LinearBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, w, b, _, _, _, _)| match b {
                Some(bias) => vec![x.clone(), w.clone(), bias.clone()],
                None => vec![x.clone(), w.clone()],
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_edge, w_edge, b_edge, saved_in_t, saved_in_inv, saved_w_t, saved_w_inv) =
            self.state.get()?;

        let need_x = x_edge.requires_grad();
        let need_w = w_edge.requires_grad();
        if need_w {
            check_version(self.x_ver, &x_edge, "fp8_linear", "input")?;
        }
        if need_x {
            check_version(self.w_ver, &w_edge, "fp8_linear", "weight")?;
        }

        let dev = grad_output.device();
        let gb = match b_edge.as_ref().filter(|b| b.requires_grad()) {
            Some(b) => {
                let b_dt = self.b_dtype.unwrap_or_else(|| b.dtype());
                let db = if self.rows == 0 || self.n == 0 {
                    Tensor::zeros(&[self.n], b_dt, dev)?
                } else {
                    let reduce_bias = |src: &Tensor| -> FireResult<Tensor> {
                        if !is_grad_enabled() && src.rank() > 2 {
                            let flat = if src.is_contiguous() {
                                src.reshape(&[self.rows, self.n])?
                            } else {
                                src.contiguous()?.reshape(&[self.rows, self.n])?
                            };
                            flat.sum_dim(0, false)
                        } else if src.rank() == 1 {
                            Ok(src.clone())
                        } else {
                            reduce_grad_to_shape(src, b.shape())
                        }
                    };
                    if b_dt.byte_size() > grad_output.dtype().byte_size() {
                        let go_wide = grad_output.to_dtype(b_dt)?;
                        if go_wide.rank() == 1 {
                            go_wide
                        } else {
                            reduce_bias(&go_wide)?
                        }
                    } else {
                        let reduced = reduce_bias(grad_output)?;
                        if reduced.dtype() == b_dt {
                            reduced
                        } else {
                            reduced.to_dtype(b_dt)?
                        }
                    }
                };
                Some(db)
            }
            None => None,
        };

        let (gx, gw) = if !need_x && !need_w {
            (None, None)
        } else {
            no_grad(|| -> FireResult<(Option<Tensor>, Option<Tensor>)> {
                if self.rows == 0 || self.k == 0 || self.n == 0 {
                    let gx = if need_x {
                        Some(Tensor::zeros(self.x_dims.dims(), self.x_dtype, dev)?)
                    } else {
                        None
                    };
                    let gw = if need_w {
                        Some(Tensor::zeros(&[self.n, self.k], self.w_dtype, dev)?)
                    } else {
                        None
                    };
                    return Ok((gx, gw));
                }

                let go_src = if grad_output.is_contiguous() {
                    grad_output.clone()
                } else {
                    grad_output.contiguous()?
                };
                let go_2d = go_src.reshape(&[self.rows, self.n])?;
                let (go_q_opt, go_t_opt, go_inv) =
                    quantize_grad_e5m2(&go_2d, self.rows, self.n, need_x, need_w)?;
                drop((go_2d, go_src));

                let gx = if need_x {
                    let w_t = require_saved(&saved_w_t, "Fp8LinearBackward", "w_t")?;
                    let w_inv = require_saved(&saved_w_inv, "Fp8LinearBackward", "w_inv")?;
                    let w_col = w_t.transpose(0, 1)?;
                    let go_q = go_q_opt.as_ref().ok_or_else(|| {
                        FireError::BackendError("Missing go_q in Fp8LinearBackward".into())
                    })?;
                    let dx_buf =
                        scaled_mm_buf(go_q, &w_col, &go_inv, w_inv, None, self.x_dtype, false)?;
                    Some(Tensor::from_storage_buffer(
                        dx_buf,
                        self.x_dims.clone(),
                        self.x_dtype,
                    ))
                } else {
                    None
                };
                drop(go_q_opt);

                let gw = if need_w {
                    let in_t = require_saved(&saved_in_t, "Fp8LinearBackward", "in_t")?;
                    let in_inv = require_saved(&saved_in_inv, "Fp8LinearBackward", "in_inv")?;
                    let in_col = in_t.transpose(0, 1)?;
                    let go_t = go_t_opt.as_ref().ok_or_else(|| {
                        FireError::BackendError("Missing go_t in Fp8LinearBackward".into())
                    })?;
                    let dw_buf =
                        scaled_mm_buf(go_t, &in_col, &go_inv, in_inv, None, self.w_dtype, false)?;
                    Some(Tensor::from_storage_buffer(
                        dw_buf,
                        Shape::new(&[self.n, self.k]),
                        self.w_dtype,
                    ))
                } else {
                    None
                };
                Ok((gx, gw))
            })?
        };

        if self.has_bias {
            Ok(vec![gx, gw, gb])
        } else {
            Ok(vec![gx, gw])
        }
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

impl Tensor {
    /// Differentiable dynamic tensorwise FP8 linear projection `self @ weight^T + bias`.
    ///
    /// Quantizes `self` and `weight` to `F8E4M3Fn` in forward (`use_fast_accum = true`) and
    /// quantizes `grad_output` to `F8E5M2` in backward (`use_fast_accum = false`), returning
    /// `dx` in `self.dtype()` and `dw` directly in `weight.dtype()` (preserving FP32 master
    /// weight gradients without intermediate casts).
    pub fn fp8_linear(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        out_dtype: Option<DType>,
    ) -> FireResult<Self> {
        validate_same_device("fp8_linear", self, weight)?;
        if let Some(b) = bias {
            validate_same_device("fp8_linear", self, b)?;
        }
        let x_dt = self.dtype();
        let w_dt = weight.dtype();
        if !is_fp8_linear_dtype(x_dt) || !is_fp8_linear_dtype(w_dt) {
            return Err(FireError::DTypeMismatch(format!(
                "fp8_linear requires F32, BF16, or F16 input and weight, got {x_dt} and {w_dt}"
            )));
        }
        let resolved_out = out_dtype.unwrap_or(x_dt);
        if !is_fp8_linear_dtype(resolved_out) {
            return Err(FireError::DTypeMismatch(format!(
                "fp8_linear out_dtype must be F32, BF16, or F16, got {resolved_out}"
            )));
        }
        if self.rank() < 1 {
            return Err(FireError::ShapeMismatch(format!(
                "fp8_linear requires at least 1D input, got {}",
                self.shape()
            )));
        }
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "fp8_linear requires a 2D weight matrix, got {}",
                weight.shape()
            )));
        }
        let (n, k) = (weight.dims()[0], weight.dims()[1]);
        let leading = &self.dims()[..self.rank() - 1];
        let in_features = self.dims()[self.rank() - 1];
        if in_features != k {
            return Err(FireError::ShapeMismatch(format!(
                "fp8_linear input feature dim {in_features} does not match weight in_features {k}"
            )));
        }
        if let Some(b) = bias {
            if b.rank() != 1 || b.dims()[0] != n {
                return Err(FireError::ShapeMismatch(format!(
                    "fp8_linear bias must have shape [{n}], got {}",
                    b.shape()
                )));
            }
            if !b.dtype().is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "fp8_linear bias must have a floating-point dtype, got {}",
                    b.dtype()
                )));
            }
        }

        let rows = checked_leading_rows("fp8_linear", leading)?;
        let out_shape = make_out_shape(leading, n);
        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_byte_len(out_numel, resolved_out)?;

        let grad_on = is_grad_enabled();
        let need_x = grad_on && self.requires_grad();
        let need_w = grad_on && weight.requires_grad();
        let need_b = grad_on && bias.is_some_and(Tensor::requires_grad);
        let track_grad = need_x || need_w || need_b;

        if track_grad
            && (self.is_inference()
                || weight.is_inference()
                || bias.is_some_and(Tensor::is_inference))
        {
            return Err(FireError::InvalidArgument(
                "Inference tensors cannot be saved for backward in fp8_linear; \
                 call clone_tensor() outside inference_mode first"
                    .into(),
            ));
        }

        let dev = self.device();
        let b_dt = bias.map(Tensor::dtype);
        let x_ver = need_w.then(|| self.storage_version());
        let w_ver = need_x.then(|| weight.storage_version());

        let (out_buf, in_t, in_inv, w_t, w_inv) = if rows == 0 || n == 0 {
            let buf = StorageBuffer::alloc_zeroed(dev, 0)?;
            (buf, None, None, None, None)
        } else if k == 0 {
            let buf = no_grad(|| -> FireResult<StorageBuffer> {
                if let Some(b) = bias {
                    let b_cast = if b.dtype() == resolved_out {
                        b.clone()
                    } else {
                        b.to_dtype(resolved_out)?
                    };
                    b_cast
                        .expand(&[rows, n])?
                        .with_view(fire_backend::materialize_contiguous)
                } else {
                    StorageBuffer::alloc_zeroed(dev, out_bytes)
                }
            })?;
            (buf, None, None, None, None)
        } else {
            no_grad(|| -> FireResult<_> {
                let src = if self.is_contiguous() {
                    self.clone()
                } else {
                    self.contiguous()?
                };
                let x_2d = src.reshape(&[rows, k])?;
                let w_2d = if weight.is_contiguous() {
                    weight.clone()
                } else {
                    weight.contiguous()?
                };
                let b_cast = match bias {
                    Some(b) => {
                        let b_typed = if b.dtype() == resolved_out {
                            b.clone()
                        } else {
                            b.to_dtype(resolved_out)?
                        };
                        Some(if b_typed.is_contiguous() {
                            b_typed
                        } else {
                            b_typed.contiguous()?
                        })
                    }
                    None => None,
                };

                let q = quantize_pair_e4m3(&x_2d, &w_2d, rows, k, n, need_w, need_x)?;
                let w_q_t = q.w_q.transpose(0, 1)?;
                let out_buf = scaled_mm_buf(
                    &q.in_q,
                    &w_q_t,
                    &q.in_inv,
                    &q.w_inv,
                    b_cast.as_ref(),
                    resolved_out,
                    true,
                )?;
                drop((q.in_q, w_q_t, q.w_q, b_cast, x_2d, w_2d, src));
                Ok((
                    out_buf,
                    q.in_t,
                    need_w.then_some(q.in_inv),
                    q.w_t,
                    need_x.then_some(q.w_inv),
                ))
            })?
        };

        let grad_fn: Option<Arc<dyn GradNode>> = if track_grad {
            let saved_in_t = in_t.as_ref().map(SavedTensor::save).transpose()?;
            let saved_in_inv = in_inv.as_ref().map(SavedTensor::save).transpose()?;
            let saved_w_t = w_t.as_ref().map(SavedTensor::save).transpose()?;
            let saved_w_inv = w_inv.as_ref().map(SavedTensor::save).transpose()?;
            drop((in_t, in_inv, w_t, w_inv));
            Some(Arc::new(Fp8LinearBackward {
                state: SavedSlot::new((
                    self.clone(),
                    weight.clone(),
                    bias.cloned(),
                    saved_in_t,
                    saved_in_inv,
                    saved_w_t,
                    saved_w_inv,
                )),
                x_ver,
                w_ver,
                rows,
                k,
                n,
                x_dims: self.shape().clone(),
                x_dtype: x_dt,
                w_dtype: w_dt,
                b_dtype: b_dt,
                has_bias: bias.is_some(),
            }))
        } else {
            drop((in_t, in_inv, w_t, w_inv));
            None
        };

        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            resolved_out,
            grad_fn,
        ))
    }
}
