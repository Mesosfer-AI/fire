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

// Keep the two graph edges: gradients from the skip path and RMSNorm must
// accumulate in FP32 before casting the branch gradient back to its input dtype.
struct ResidualAddBackward(SavedSlot<(Tensor, Tensor)>);

impl GradNode for ResidualAddBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.0
            .with_ref(|(x, b)| vec![x.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x, branch) = self.0.get()?;
        let gx = x.requires_grad().then(|| grad.clone());
        let gb = branch
            .requires_grad()
            .then(|| grad.to_dtype(branch.dtype()))
            .transpose()?;
        Ok(vec![gx, gb])
    }

    fn release_variables(&self) {
        self.0.release();
    }
}

struct MlpResidualBackward(SavedSlot<(Tensor, Tensor)>);

impl GradNode for MlpResidualBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.0
            .with_ref(|(x, p)| vec![x.clone(), p.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x, projection) = self.0.get()?;
        let dp = if !projection.requires_grad() {
            None
        } else if is_grad_enabled() || projection.dtype() == fire_types::DType::F32 {
            // The dedicated half-gradient kernel rounds to FP16 on store.
            let scale = super::scalar_const_like(4., grad)?;
            Some(grad.mul(&scale)?.to_dtype(projection.dtype())?)
        } else {
            let buf = grad.with_view(|g| fire_backend::run_mlp_residual4_cuda(g, None))?;
            Some(Tensor::from_storage_buffer(
                buf,
                projection.shape().clone(),
                projection.dtype(),
            ))
        };
        Ok(vec![x.requires_grad().then(|| grad.clone()), dp])
    }

    fn release_variables(&self) {
        self.0.release();
    }
}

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
                // The fused residual path stores the normalized output in FP16.
                let promoted;
                let grad_output = if grad_output.dtype() != x.dtype() {
                    promoted = grad_output.to_dtype(x.dtype())?;
                    &promoted
                } else {
                    grad_output
                };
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
    /// CUDA D12 residual addition and unweighted RMSNorm with FP16 branch output.
    pub fn residual_rms768(&self, branch: &Tensor, eps: f32) -> FireResult<(Self, Self)> {
        self.residual_rms_impl(branch, eps, None)
    }

    /// Mix two FP32 streams using device scalar weights, then normalize to FP16.
    pub fn mix_rms768(
        &self,
        branch: &Tensor,
        a: &Tensor,
        b: &Tensor,
        eps: f32,
    ) -> FireResult<(Self, Self)> {
        self.residual_rms_impl(branch, eps, Some((a, b)))
    }

    fn residual_rms_impl(
        &self,
        branch: &Tensor,
        eps: f32,
        scales: Option<(&Tensor, &Tensor)>,
    ) -> FireResult<(Self, Self)> {
        use fire_types::DType;
        let (sum, norm) = if let Some((a, b)) = scales {
            Self::with_views(&[self, branch, a, b], |v| {
                fire_backend::run_weighted_residual_rms768_cuda(v[0], v[1], eps, Some([v[2], v[3]]))
            })?
        } else {
            Self::with_two_views(self, branch, |x, b| {
                fire_backend::run_residual_rms768_cuda(x, b, eps)
            })?
        };
        let mut stream = Self::from_storage_buffer(sum, self.shape().clone(), DType::F32);
        let mut y = Self::from_storage_buffer(norm, self.shape().clone(), DType::F16);
        let train_weights = scales.is_some_and(|(a, b)| a.requires_grad() || b.requires_grad());
        if is_grad_enabled() && (self.requires_grad() || branch.requires_grad() || train_weights) {
            // Keep independent multiply edges in the same order as eager.
            // In particular the shared embedding receives its contributions
            // in topological order, not when each residual addition executes.
            // These private handles only route gradients. Neither backward
            // reads their values, so they can share the input storage.
            let edge = |scale: &Tensor, input: &Tensor| -> FireResult<Tensor> {
                if !scale.requires_grad() && !input.requires_grad() {
                    return Ok(input.clone());
                }
                let mul = super::binary::MulBackward::saved(scale, input)?;
                Ok(input.attach_grad_fn(Arc::new(mul)))
            };
            let inputs = match scales {
                Some((a, b)) => (edge(a, self)?, edge(b, branch)?),
                None => (self.clone(), branch.clone()),
            };
            stream = stream.attach_grad_fn(Arc::new(ResidualAddBackward(SavedSlot::new(inputs))));
            let saved = SavedTensor::save(&stream)?;
            y = y.attach_grad_fn(Arc::new(RmsNormBackward {
                state: SavedSlot::new((stream.clone(), None, saved, None)),
                eps,
            }));
        }
        Ok((stream, y))
    }

    /// Restore scaled ReLU² projection and add it directly to the FP32 stream.
    pub fn mlp_residual4(&self, projection: &Tensor) -> FireResult<Self> {
        let buf = Self::with_two_views(self, projection, |s, p| {
            fire_backend::run_mlp_residual4_cuda(s, Some(p))
        })?;
        let y = Self::from_storage_buffer(buf, self.shape().clone(), self.dtype());
        if is_grad_enabled() && (self.requires_grad() || projection.requires_grad()) {
            let state = SavedSlot::new((self.clone(), projection.clone()));
            Ok(y.attach_grad_fn(Arc::new(MlpResidualBackward(state))))
        } else {
            Ok(y)
        }
    }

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
