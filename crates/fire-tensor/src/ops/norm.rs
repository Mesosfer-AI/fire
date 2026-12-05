//! Differentiable normalization primitives (`rms_norm`, `rms_norm_opt`, `layer_norm`)
//! backed by fused device-native forward and backward kernels.

use std::sync::Arc;

use fire_types::{FireError, FireResult};

use crate::autograd::{is_grad_enabled, GradNode, SavedSlot, SavedTensor};
use crate::ops::amp::autocast_fp32;
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

type RmsNormSavedState = (Tensor, Option<Tensor>, SavedTensor, Option<SavedTensor>);
type LayerNormSavedState = (Tensor, Tensor, Tensor, SavedTensor, SavedTensor);

struct RmsNormBackward {
    state: SavedSlot<RmsNormSavedState>,
    eps: f32,
}

impl GradNode for RmsNormBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, weight, _, _)| match weight {
                Some(w) => vec![x.clone(), w.clone()],
                None => vec![x.clone()],
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, weight, saved_x, saved_w) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        match (&weight, &saved_w) {
            (Some(w_orig), Some(saved_w)) => {
                let w = saved_w.check_and_get()?;
                let (gx_buf, gw_buf) = Tensor::with_views(&[grad_output, x, w], |views| {
                    fire_backend::run_rms_norm_backward(
                        views[0],
                        views[1],
                        Some(views[2]),
                        self.eps,
                    )
                })?;
                let gx = x_orig
                    .requires_grad()
                    .then(|| Tensor::from_storage_buffer(gx_buf, x.shape().clone(), x.dtype()));
                let gw = if w_orig.requires_grad() {
                    let buf = gw_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "run_rms_norm_backward returned None for grad_weight with weight present"
                                .into(),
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
                Ok(vec![gx, gw])
            }
            (None, None) => {
                let (gx_buf, _) = Tensor::with_views(&[grad_output, x], |views| {
                    fire_backend::run_rms_norm_backward(views[0], views[1], None, self.eps)
                })?;
                let gx = x_orig
                    .requires_grad()
                    .then(|| Tensor::from_storage_buffer(gx_buf, x.shape().clone(), x.dtype()));
                Ok(vec![gx])
            }
            _ => Err(FireError::BackendError(
                "Inconsistent optional weight state in RmsNormBackward".into(),
            )),
        }
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct LayerNormBackward {
    state: SavedSlot<LayerNormSavedState>,
    eps: f32,
}

impl GradNode for LayerNormBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, w, b, _, _)| vec![x.clone(), w.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, w_orig, b_orig, saved_x, saved_w) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        let w = saved_w.check_and_get()?;
        let (gx_buf, gw_buf, gb_buf) = Tensor::with_views(&[grad_output, x, w], |views| {
            fire_backend::run_layer_norm_backward(views[0], views[1], views[2], self.eps)
        })?;
        let gx = x_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(gx_buf, x.shape().clone(), x.dtype()));
        let gw = w_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(gw_buf, w.shape().clone(), w.dtype()));
        let gb = b_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(gb_buf, b_orig.shape().clone(), b_orig.dtype()));
        Ok(vec![gx, gw, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

impl Tensor {
    /// Root Mean Square normalization `x * rsqrt(mean(x^2, -1) + eps) * weight`.
    pub fn rms_norm(&self, weight: &Tensor, eps: f32) -> FireResult<Self> {
        self.rms_norm_opt(Some(weight), eps)
    }

    /// Root Mean Square normalization over the last dimension with optional affine `weight`.
    pub fn rms_norm_opt(&self, weight: Option<&Tensor>, eps: f32) -> FireResult<Self> {
        if let Some(w) = weight {
            validate_same_device("rms_norm", self, w)?;
        }
        let x = autocast_fp32(self)?;
        let w_owned = weight.map(autocast_fp32).transpose()?;
        let w_ref = w_owned.as_ref();
        validate_float_dtype("rms_norm", &x)?;
        if x.rank() == 0 {
            return Err(FireError::ShapeMismatch(
                "rms_norm requires input rank >= 1".into(),
            ));
        }
        if let Some(w) = w_ref {
            validate_same_dtype("rms_norm", &x, w)?;
            if w.rank() != 1 || x.dims()[x.rank() - 1] != w.dims()[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "rms_norm: weight shape {} incompatible with input shape {}",
                    w.shape(),
                    x.shape()
                )));
            }
        }

        let out_buf = match w_ref {
            Some(w) => Tensor::with_views(&[&x, w], |views| {
                fire_backend::run_rms_norm_opt(views[0], Some(views[1]), eps)
            })?,
            None => x.with_view(|vx| fire_backend::run_rms_norm_opt(vx, None, eps))?,
        };
        let out_shape = x.shape().clone();
        let out_dtype = x.dtype();
        let needs_grad =
            is_grad_enabled() && (x.requires_grad() || w_ref.is_some_and(Tensor::requires_grad));
        let grad_fn: Option<Arc<dyn GradNode>> = if needs_grad {
            let saved_x = SavedTensor::save(&x)?;
            let saved_w = w_ref.map(SavedTensor::save).transpose()?;
            Some(Arc::new(RmsNormBackward {
                state: SavedSlot::new((x, w_owned, saved_x, saved_w)),
                eps,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf, out_shape, out_dtype, grad_fn,
        ))
    }

    /// Standard Layer Normalization over the last dimension with affine `weight` and `bias`.
    pub fn layer_norm(&self, weight: &Tensor, bias: &Tensor, eps: f32) -> FireResult<Self> {
        validate_same_device("layer_norm", self, weight)?;
        validate_same_device("layer_norm", self, bias)?;
        let x = autocast_fp32(self)?;
        let w = autocast_fp32(weight)?;
        let b = autocast_fp32(bias)?;
        validate_same_dtype("layer_norm", &x, &w)?;
        validate_same_dtype("layer_norm", &x, &b)?;
        validate_float_dtype("layer_norm", &x)?;
        if x.rank() == 0
            || w.rank() != 1
            || b.rank() != 1
            || x.dims()[x.rank() - 1] != w.dims()[0]
            || w.dims()[0] != b.dims()[0]
        {
            return Err(FireError::ShapeMismatch(format!(
                "layer_norm: weight {} / bias {} incompatible with input {}",
                w.shape(),
                b.shape(),
                x.shape()
            )));
        }

        let out_buf = Tensor::with_views(&[&x, &w, &b], |views| {
            fire_backend::run_layer_norm(views[0], views[1], views[2], eps)
        })?;
        let out_shape = x.shape().clone();
        let out_dtype = x.dtype();
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && (x.requires_grad() || w.requires_grad() || b.requires_grad()) {
                let saved_x = SavedTensor::save(&x)?;
                let saved_w = SavedTensor::save(&w)?;
                Some(Arc::new(LayerNormBackward {
                    state: SavedSlot::new((x, w, b, saved_x, saved_w)),
                    eps,
                }))
            } else {
                None
            };
        Ok(Self::from_buffer_with_grad(
            out_buf, out_shape, out_dtype, grad_fn,
        ))
    }
}
