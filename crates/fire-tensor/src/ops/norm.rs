//! Differentiable normalization primitives (`rms_norm`, `rms_norm_opt`, `layer_norm`)
//! backed by fused device-native forward and backward kernels.

use std::sync::Arc;

use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, GradNode, SavedSlot, SavedTensor};
use crate::ops::amp::{autocast_fp32, AutocastGuard};
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

type RmsNormSavedState = (Tensor, Option<Tensor>, SavedTensor, Option<SavedTensor>);
type LayerNormSavedState = (Tensor, Tensor, Tensor, SavedTensor, SavedTensor);
type RopeRmsNormSavedState = (Tensor, SavedTensor, SavedTensor, SavedTensor, SavedTensor);
type WeightedResidualSavedState = (
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Option<SavedTensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
);

// Keep the two graph edges: gradients from the skip path and RMSNorm accumulate
// on the residual stream before casting to each input's dtype.
struct ResidualAddBackward(SavedSlot<(Tensor, Tensor)>);

impl GradNode for ResidualAddBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.0
            .with_ref(|(x, b)| vec![x.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x, branch) = self.0.get()?;
        let gx = x
            .requires_grad()
            .then(|| {
                if grad.dtype() == x.dtype() {
                    Ok(grad.clone())
                } else {
                    grad.to_dtype(x.dtype())
                }
            })
            .transpose()?;
        let gb = branch
            .requires_grad()
            .then(|| {
                if grad.dtype() == branch.dtype() {
                    Ok(grad.clone())
                } else {
                    grad.to_dtype(branch.dtype())
                }
            })
            .transpose()?;
        Ok(vec![gx, gb])
    }

    fn release_variables(&self) {
        self.0.release();
    }
}

struct WeightedResidualBackward(SavedSlot<WeightedResidualSavedState>);

impl GradNode for WeightedResidualBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.0
            .with_ref(|(x, b, a, sb, _, _, _, _)| vec![x.clone(), b.clone(), a.clone(), sb.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, b_orig, a_orig, sb_orig, saved_x, saved_b, saved_a, saved_sb) =
            self.0.get()?;
        let need_dx = x_orig.requires_grad();
        let need_db = b_orig.requires_grad();
        let need_dsa = a_orig.requires_grad();
        let need_dsb = sb_orig.requires_grad();
        let x_val = saved_x
            .as_ref()
            .map(SavedTensor::check_and_get)
            .transpose()?;
        let b_val = saved_b
            .as_ref()
            .map(SavedTensor::check_and_get)
            .transpose()?;
        let a_val = saved_a
            .as_ref()
            .map(SavedTensor::check_and_get)
            .transpose()?;
        let sb_val = saved_sb
            .as_ref()
            .map(SavedTensor::check_and_get)
            .transpose()?;

        if is_grad_enabled() {
            let to_f32 = |t: &Tensor| -> FireResult<Tensor> {
                if t.dtype() == DType::F32 {
                    Ok(t.clone())
                } else {
                    t.to_dtype(DType::F32)
                }
            };
            let cast_back = |t: Tensor, dt: DType| -> FireResult<Tensor> {
                if t.dtype() == dt {
                    Ok(t)
                } else {
                    t.to_dtype(dt)
                }
            };
            let g32 = to_f32(grad)?;
            let dx = if need_dx {
                let a = a_val.ok_or_else(|| {
                    FireError::BackendError("Missing saved a in WeightedResidualBackward".into())
                })?;
                Some(cast_back(g32.mul(&to_f32(a)?)?, x_orig.dtype())?)
            } else {
                None
            };
            let db = if need_db {
                let b = sb_val.ok_or_else(|| {
                    FireError::BackendError("Missing saved b in WeightedResidualBackward".into())
                })?;
                Some(cast_back(g32.mul(&to_f32(b)?)?, b_orig.dtype())?)
            } else {
                None
            };
            let dsa = if need_dsa {
                let xv = x_val.ok_or_else(|| {
                    FireError::BackendError("Missing saved x in WeightedResidualBackward".into())
                })?;
                let sum = g32.mul(&to_f32(xv)?)?.sum_dims(&[], false)?;
                Some(cast_back(sum, a_orig.dtype())?)
            } else {
                None
            };
            let dsb = if need_dsb {
                let bv = b_val.ok_or_else(|| {
                    FireError::BackendError(
                        "Missing saved branch in WeightedResidualBackward".into(),
                    )
                })?;
                let sum = g32.mul(&to_f32(bv)?)?.sum_dims(&[], false)?;
                Some(cast_back(sum, sb_orig.dtype())?)
            } else {
                None
            };
            return Ok(vec![dx, db, dsa, dsb]);
        }

        let mut refs: Vec<&Tensor> = Vec::with_capacity(5);
        refs.push(grad);
        let x_idx = x_val.map(|t| {
            let idx = refs.len();
            refs.push(t);
            idx
        });
        let b_idx = b_val.map(|t| {
            let idx = refs.len();
            refs.push(t);
            idx
        });
        let a_idx = a_val.map(|t| {
            let idx = refs.len();
            refs.push(t);
            idx
        });
        let sb_idx = sb_val.map(|t| {
            let idx = refs.len();
            refs.push(t);
            idx
        });
        let (dx_buf, db_buf, dsa_buf, dsb_buf) = Tensor::with_views(&refs, |views| {
            fire_backend::run_weighted_residual_bwd_cuda(
                views[0],
                x_idx.map(|i| views[i]),
                b_idx.map(|i| views[i]),
                a_idx.map(|i| views[i]),
                sb_idx.map(|i| views[i]),
                need_dx,
                need_db,
                need_dsa,
                need_dsb,
                x_orig.dtype(),
                b_orig.dtype(),
            )
        })?;
        let dx = dx_buf
            .map(|buf| Tensor::from_storage_buffer(buf, x_orig.shape().clone(), x_orig.dtype()));
        let db = db_buf
            .map(|buf| Tensor::from_storage_buffer(buf, b_orig.shape().clone(), b_orig.dtype()));
        let wrap_scalar = |buf_opt: Option<fire_backend::StorageBuffer>,
                           dt: DType|
         -> FireResult<Option<Tensor>> {
            buf_opt
                .map(|buf| {
                    let t = Tensor::from_storage_buffer(buf, Shape::scalar(), DType::F32);
                    if dt == DType::F32 {
                        Ok(t)
                    } else {
                        t.to_dtype(dt)
                    }
                })
                .transpose()
        };
        let dsa = wrap_scalar(dsa_buf, a_orig.dtype())?;
        let dsb = wrap_scalar(dsb_buf, sb_orig.dtype())?;
        Ok(vec![dx, db, dsa, dsb])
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
        let gx = x
            .requires_grad()
            .then(|| {
                if grad.dtype() == x.dtype() {
                    Ok(grad.clone())
                } else {
                    grad.to_dtype(x.dtype())
                }
            })
            .transpose()?;
        let dp = if !projection.requires_grad() {
            None
        } else if is_grad_enabled() {
            let scale = super::scalar_const_like(4., grad)?;
            let scaled = grad.mul(&scale)?;
            Some(if scaled.dtype() == projection.dtype() {
                scaled
            } else {
                scaled.to_dtype(projection.dtype())?
            })
        } else {
            let buf = grad
                .with_view(|g| fire_backend::run_mlp_residual4_cuda(g, None, projection.dtype()))?;
            Some(Tensor::from_storage_buffer(
                buf,
                projection.shape().clone(),
                projection.dtype(),
            ))
        };
        Ok(vec![gx, dp])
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

struct RopeRmsNormBackward {
    state: SavedSlot<RopeRmsNormSavedState>,
    scale: f32,
    conj: bool,
}

impl GradNode for RopeRmsNormBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _, _, _, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_y, saved_rstd, saved_cos, saved_sin) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        if is_grad_enabled() {
            return Err(FireError::InvalidArgument(
                "rope_rms_norm does not support higher-order backward (create_graph=true)".into(),
            ));
        }
        let y = saved_y.check_and_get()?;
        let rstd = saved_rstd.check_and_get()?;
        let cos = saved_cos.check_and_get()?;
        let sin = saved_sin.check_and_get()?;
        if self.scale == 0.0 || y.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros(
                x_orig.dims(),
                x_orig.dtype(),
                grad_output.device(),
            )?)]);
        }
        let gx_buf = Tensor::with_views(&[grad_output, y, rstd, cos, sin], |v| {
            fire_backend::run_rope_rms_norm_backward(
                v[0], v[1], v[2], v[3], v[4], self.scale, self.conj,
            )
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            x_orig.shape().clone(),
            x_orig.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

fn validate_rope_cos_sin(op: &str, x_dims: &[usize], cos: &Tensor, sin: &Tensor) -> FireResult<()> {
    if cos.shape() != sin.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: cos shape {} != sin shape {}",
            cos.shape(),
            sin.shape()
        )));
    }
    let rank = cos.rank();
    if rank == 0 || rank > 4 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: cos/sin must have rank 1..=4, got {}",
            cos.shape()
        )));
    }
    let half = x_dims[3] / 2;
    let cs_dims = cos.dims();
    if cs_dims[rank - 1] != half {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: cos/sin last dim ({}) must equal head_dim/2 ({half})",
            cs_dims[rank - 1]
        )));
    }
    let pad = 4 - rank;
    for ax in pad..3 {
        let cd = cs_dims[ax - pad];
        if cd != 1 && cd != x_dims[ax] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: cos/sin shape {} cannot broadcast to [{}, {}, {}, {half}]",
                cos.shape(),
                x_dims[0],
                x_dims[1],
                x_dims[2]
            )));
        }
    }
    Ok(())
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
    /// CUDA residual addition and unweighted RMSNorm across F32/F16/BF16.
    pub fn residual_rms768(&self, branch: &Tensor, eps: f32) -> FireResult<(Self, Self)> {
        self.residual_rms_impl(branch, eps, None)
    }

    /// Mix two residual streams using device scalar weights, then apply unweighted RMSNorm.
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
        let norm_dtype = match (self.dtype(), branch.dtype()) {
            (DType::BF16, _) | (DType::F32, DType::BF16) => DType::BF16,
            _ => DType::F16,
        };
        let (sum, norm) = if let Some((a, b)) = scales {
            Self::with_views(&[self, branch, a, b], |v| {
                fire_backend::run_weighted_residual_rms768_cuda(
                    v[0],
                    v[1],
                    eps,
                    norm_dtype,
                    Some([v[2], v[3]]),
                )
            })?
        } else {
            Self::with_two_views(self, branch, |x, b| {
                fire_backend::run_residual_rms768_cuda(x, b, eps, norm_dtype)
            })?
        };
        let mut stream = Self::from_storage_buffer(sum, self.shape().clone(), self.dtype());
        let mut y = Self::from_storage_buffer(norm, self.shape().clone(), norm_dtype);
        let train_weights = scales.is_some_and(|(a, b)| a.requires_grad() || b.requires_grad());
        if is_grad_enabled() && (self.requires_grad() || branch.requires_grad() || train_weights) {
            if let Some((a, b)) = scales {
                let saved_x = a
                    .requires_grad()
                    .then(|| SavedTensor::save(self))
                    .transpose()?;
                let saved_b = b
                    .requires_grad()
                    .then(|| SavedTensor::save(branch))
                    .transpose()?;
                let saved_a = self
                    .requires_grad()
                    .then(|| SavedTensor::save(a))
                    .transpose()?;
                let saved_sb = branch
                    .requires_grad()
                    .then(|| SavedTensor::save(b))
                    .transpose()?;
                stream =
                    stream.attach_grad_fn(Arc::new(WeightedResidualBackward(SavedSlot::new((
                        self.clone(),
                        branch.clone(),
                        a.clone(),
                        b.clone(),
                        saved_x,
                        saved_b,
                        saved_a,
                        saved_sb,
                    )))));
            } else {
                stream = stream.attach_grad_fn(Arc::new(ResidualAddBackward(SavedSlot::new((
                    self.clone(),
                    branch.clone(),
                )))));
            }
            let saved = SavedTensor::save(&stream)?;
            y = y.attach_grad_fn(Arc::new(RmsNormBackward {
                state: SavedSlot::new((stream.clone(), None, saved, None)),
                eps,
            }));
        }
        Ok((stream, y))
    }

    /// Restore scaled ReLU² projection (`4 * projection`) and add it directly to the residual stream.
    pub fn mlp_residual4(&self, projection: &Tensor) -> FireResult<Self> {
        let buf = Self::with_two_views(self, projection, |s, p| {
            fire_backend::run_mlp_residual4_cuda(s, Some(p), self.dtype())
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

    /// Fused half-split RoPE + unweighted RMSNorm + scalar scale (`scale * rms_norm(rope(self))`).
    ///
    /// Saves only the normalized output `y` (shared zero-copy with downstream SDPA) and per-row
    /// `rstd` so the input tensor storage can be released immediately during forward.
    pub fn rope_rms_norm(
        &self,
        cos: &Tensor,
        sin: &Tensor,
        eps: f32,
        scale: f32,
        conj: bool,
    ) -> FireResult<Self> {
        validate_same_device("rope_rms_norm", self, cos)?;
        validate_same_device("rope_rms_norm", self, sin)?;
        validate_float_dtype("rope_rms_norm", self)?;
        validate_same_dtype("rope_rms_norm", self, cos)?;
        validate_same_dtype("rope_rms_norm", self, sin)?;
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "rope_rms_norm: eps must be finite and >= 0, got {eps}"
            )));
        }
        if !scale.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "rope_rms_norm: scale must be finite, got {scale}"
            )));
        }
        if self.rank() != 4 || self.dims()[3] < 2 || !self.dims()[3].is_multiple_of(2) {
            return Err(FireError::ShapeMismatch(format!(
                "rope_rms_norm: expected 4D tensor with positive even head_dim, got {}",
                self.shape()
            )));
        }
        validate_rope_cos_sin("rope_rms_norm", self.dims(), cos, sin)?;

        if cos.requires_grad()
            || sin.requires_grad()
            || scale == 0.0
            || !(1.0f32 / scale).is_finite()
        {
            let _amp_guard = AutocastGuard::disabled();
            let half = self.dims()[3] / 2;
            let x1 = self.narrow(3, 0, half)?;
            let x2 = self.narrow(3, half, half)?;
            let (r1, r2) = if conj {
                (
                    x1.mul(cos)?.add(&x2.mul(sin)?)?,
                    x2.mul(cos)?.sub(&x1.mul(sin)?)?,
                )
            } else {
                (
                    x1.mul(cos)?.sub(&x2.mul(sin)?)?,
                    x1.mul(sin)?.add(&x2.mul(cos)?)?,
                )
            };
            let rot = Tensor::cat(&[&r1, &r2], 3)?;
            let normed = rot.rms_norm_opt(None, eps)?;
            let scale_t = scalar_const_f64_like(scale as f64, &normed)?;
            return normed.mul(&scale_t);
        }

        let (out_buf, rstd_buf) = Tensor::with_views(&[self, cos, sin], |v| {
            fire_backend::run_rope_rms_norm(v[0], v[1], v[2], eps, scale, conj)
        })?;
        let out_shape = self.shape().clone();
        let out_dtype = self.dtype();
        let raw_out = Self::from_storage_buffer(out_buf, out_shape, out_dtype);
        if !is_grad_enabled() || !self.requires_grad() {
            return Ok(raw_out);
        }

        let dims = self.dims();
        let rstd_shape = Shape::new(&dims[..3]);
        let rstd_dtype = if out_dtype == DType::F64 {
            DType::F64
        } else {
            DType::F32
        };
        let rstd = Self::from_storage_buffer(rstd_buf, rstd_shape, rstd_dtype);
        let saved_y = SavedTensor::save(&raw_out)?;
        let saved_rstd = SavedTensor::save(&rstd)?;
        let saved_cos = SavedTensor::save(cos)?;
        let saved_sin = SavedTensor::save(sin)?;
        let node = RopeRmsNormBackward {
            state: SavedSlot::new((self.clone(), saved_y, saved_rstd, saved_cos, saved_sin)),
            scale,
            conj,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    }

    /// Fused half-split RoPE + unweighted RMSNorm + scalar scale for a `(Q, K)` pair sharing
    /// `(cos, sin)`, launching a single CUDA kernel in forward with independent per-output
    /// backward nodes so `(q -> yq)` and `(k -> yk)` autograd lifecycles remain decoupled.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_rope_rms_norm(
        &self,
        k: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        eps: f32,
        scale_q: f32,
        scale_k: f32,
        conj: bool,
    ) -> FireResult<(Self, Self)> {
        validate_same_device("qk_rope_rms_norm", self, k)?;
        validate_same_device("qk_rope_rms_norm", self, cos)?;
        validate_same_device("qk_rope_rms_norm", self, sin)?;
        validate_float_dtype("qk_rope_rms_norm", self)?;
        validate_same_dtype("qk_rope_rms_norm", self, k)?;
        validate_same_dtype("qk_rope_rms_norm", self, cos)?;
        validate_same_dtype("qk_rope_rms_norm", self, sin)?;
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "qk_rope_rms_norm: eps must be finite and >= 0, got {eps}"
            )));
        }
        if !scale_q.is_finite() || !scale_k.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "qk_rope_rms_norm: scale_q and scale_k must be finite, got {scale_q} and {scale_k}"
            )));
        }
        if self.rank() != 4 || k.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "qk_rope_rms_norm: expected 4D q and k tensors, got {} and {}",
                self.shape(),
                k.shape()
            )));
        }
        let qd = self.dims();
        let kd = k.dims();
        if qd[0] != kd[0]
            || qd[1] != kd[1]
            || qd[3] != kd[3]
            || qd[3] < 2
            || !qd[3].is_multiple_of(2)
        {
            return Err(FireError::ShapeMismatch(format!(
                "qk_rope_rms_norm: expected matching [B, T, H_q/H_k, D] with positive even D, got {} and {}",
                self.shape(),
                k.shape()
            )));
        }
        validate_rope_cos_sin("qk_rope_rms_norm", qd, cos, sin)?;
        validate_rope_cos_sin("qk_rope_rms_norm", kd, cos, sin)?;

        if cos.requires_grad()
            || sin.requires_grad()
            || scale_q == 0.0
            || scale_k == 0.0
            || !(1.0f32 / scale_q).is_finite()
            || !(1.0f32 / scale_k).is_finite()
            || !matches!(self.device(), Device::Cuda(_))
            || !matches!(self.dtype(), DType::F32 | DType::F16 | DType::BF16)
        {
            return Ok((
                self.rope_rms_norm(cos, sin, eps, scale_q, conj)?,
                k.rope_rms_norm(cos, sin, eps, scale_k, conj)?,
            ));
        }

        let (q_buf, k_buf, rq_buf, rk_buf) = Tensor::with_views(&[self, k, cos, sin], |v| {
            fire_backend::run_qk_rope_rms_norm_cuda(
                v[0], v[1], v[2], v[3], eps, scale_q, scale_k, conj,
            )
        })?;
        let out_dtype = self.dtype();
        let q_raw = Self::from_storage_buffer(q_buf, self.shape().clone(), out_dtype);
        let k_raw = Self::from_storage_buffer(k_buf, k.shape().clone(), out_dtype);
        let grad_on = is_grad_enabled();
        let q_out = if grad_on && self.requires_grad() {
            let rq = Self::from_storage_buffer(rq_buf, Shape::new(&qd[..3]), DType::F32);
            let node = RopeRmsNormBackward {
                state: SavedSlot::new((
                    self.clone(),
                    SavedTensor::save(&q_raw)?,
                    SavedTensor::save(&rq)?,
                    SavedTensor::save(cos)?,
                    SavedTensor::save(sin)?,
                )),
                scale: scale_q,
                conj,
            };
            q_raw.attach_grad_fn(Arc::new(node))
        } else {
            drop(rq_buf);
            q_raw
        };
        let k_out = if grad_on && k.requires_grad() {
            let rk = Self::from_storage_buffer(rk_buf, Shape::new(&kd[..3]), DType::F32);
            let node = RopeRmsNormBackward {
                state: SavedSlot::new((
                    k.clone(),
                    SavedTensor::save(&k_raw)?,
                    SavedTensor::save(&rk)?,
                    SavedTensor::save(cos)?,
                    SavedTensor::save(sin)?,
                )),
                scale: scale_k,
                conj,
            };
            k_raw.attach_grad_fn(Arc::new(node))
        } else {
            drop(rk_buf);
            k_raw
        };
        Ok((q_out, k_out))
    }
}

#[cfg(test)]
mod rope_rms_norm_tests {
    use fire_types::{DType, Device, FireResult};

    use crate::Tensor;

    fn unfused_rope_rms_norm(
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        eps: f32,
        scale: f32,
        conj: bool,
    ) -> FireResult<Tensor> {
        let half = x.dims()[3] / 2;
        let x1 = x.narrow(3, 0, half)?;
        let x2 = x.narrow(3, half, half)?;
        let (r1, r2) = if conj {
            (
                x1.mul(cos)?.add(&x2.mul(sin)?)?,
                x2.mul(cos)?.sub(&x1.mul(sin)?)?,
            )
        } else {
            (
                x1.mul(cos)?.sub(&x2.mul(sin)?)?,
                x1.mul(sin)?.add(&x2.mul(cos)?)?,
            )
        };
        let rot = Tensor::cat(&[&r1, &r2], 3)?;
        let normed = rot.rms_norm_opt(None, eps)?;
        let sc = Tensor::full_with_dtype(&[1], scale as f64, normed.dtype(), normed.device())?;
        normed.mul(&sc)
    }

    #[test]
    fn rope_rms_norm_forward_backward_parity_and_strided_grad() -> FireResult<()> {
        for &(dtype, tol) in &[(DType::F32, 1e-5f32), (DType::F16, 4e-3f32)] {
            for &dim in &[64usize, 128usize] {
                let half = dim / 2;
                let (b, t, h) = (2usize, 5usize, 3usize);
                let x_base = Tensor::deterministic_sin(&[b, t, h, dim], 17.0, 1.3, Device::Cpu)?
                    .to_dtype(dtype)?;
                let cos_full =
                    Tensor::deterministic_sin(&[1, t + 4, 1, half], 23.0, 0.9, Device::Cpu)?
                        .to_dtype(dtype)?;
                let sin_full =
                    Tensor::deterministic_sin(&[1, t + 4, 1, half], 31.0, 0.9, Device::Cpu)?
                        .to_dtype(dtype)?;
                // Non-zero storage offset slice matching KV-cache / sequence slicing.
                let cos = cos_full.narrow(1, 3, t)?;
                let sin = sin_full.narrow(1, 3, t)?;
                let w_grad = Tensor::deterministic_sin(&[b, h, t, dim], 41.0, 0.7, Device::Cpu)?
                    .to_dtype(dtype)?;

                for &conj in &[false, true] {
                    let x_fused = x_base.clone().with_requires_grad(true);
                    let x_ref = x_base.clone().with_requires_grad(true);

                    // Transpose before loss so backward receives a non-contiguous [B, T, H, D] grad_out.
                    let y_fused = x_fused
                        .rope_rms_norm(&cos, &sin, 1e-6, 1.2, conj)?
                        .transpose(1, 2)?;
                    let y_ref = unfused_rope_rms_norm(&x_ref, &cos, &sin, 1e-6, 1.2, conj)?
                        .transpose(1, 2)?;

                    let vf = y_fused.to_f32_vec()?;
                    let vr = y_ref.to_f32_vec()?;
                    let max_fwd = vf
                        .iter()
                        .zip(&vr)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_fwd <= tol,
                        "rope_rms_norm fwd mismatch dtype={dtype} D={dim} conj={conj}: {max_fwd} > {tol}"
                    );

                    y_fused.mul(&w_grad)?.sum_dims(&[], false)?.backward()?;
                    y_ref.mul(&w_grad)?.sum_dims(&[], false)?.backward()?;

                    let gf = x_fused.grad().expect("fused grad").to_f32_vec()?;
                    let gr = x_ref.grad().expect("ref grad").to_f32_vec()?;
                    let max_bwd = gf
                        .iter()
                        .zip(&gr)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_bwd <= tol,
                        "rope_rms_norm bwd mismatch dtype={dtype} D={dim} conj={conj}: {max_bwd} > {tol}"
                    );
                }
            }
        }

        // Meta device shape/dtype propagation.
        let xm = Tensor::zeros(&[2, 4, 3, 128], DType::F16, Device::Meta)?;
        let cm = Tensor::zeros(&[1, 4, 1, 64], DType::F16, Device::Meta)?;
        let ym = xm.rope_rms_norm(&cm, &cm, 1e-6, 1.2, true)?;
        assert_eq!(ym.device(), Device::Meta);
        assert_eq!(ym.dims(), &[2, 4, 3, 128]);
        assert_eq!(ym.dtype(), DType::F16);
        Ok(())
    }

    #[test]
    fn rope_rms_norm_releases_input_storage_and_shares_output_with_sdpa() -> FireResult<()> {
        let x = Tensor::deterministic_sin(&[2, 4, 2, 16], 11.0, 0.8, Device::Cpu)?
            .with_requires_grad(true);
        let two = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?;
        let cos = Tensor::deterministic_sin(&[1, 4, 1, 8], 13.0, 0.5, Device::Cpu)?;
        let sin = Tensor::deterministic_sin(&[1, 4, 1, 8], 19.0, 0.5, Device::Cpu)?;

        let (loss, weak_q_in, q_out_sid, q_t_sid) = {
            let q_in = x.mul(&two)?;
            let weak_q_in = q_in.storage().downgrade();
            let q = q_in.rope_rms_norm(&cos, &sin, 1e-6, 1.2, true)?;
            drop(q_in);
            let k = x.rope_rms_norm(&cos, &sin, 1e-6, 1.2, true)?;
            let q_out_sid = q.storage_id();
            let q_t = q.transpose(1, 2)?;
            let q_t_sid = q_t.storage_id();
            let k_t = k.transpose(1, 2)?;
            let v_t = x.transpose(1, 2)?;
            let attn = q_t.sdpa(&k_t, &v_t, true)?;
            let loss = attn.sum_dims(&[], false)?;
            (loss, weak_q_in, q_out_sid, q_t_sid)
        };

        assert!(
            weak_q_in.upgrade().is_none(),
            "RopeRmsNormBackward must not pin input q_in storage during forward"
        );
        assert_eq!(
            q_out_sid, q_t_sid,
            "transposed SDPA input must share rope_rms_norm output storage zero-copy"
        );

        loss.backward()?;
        assert!(x.grad().is_some(), "backward must populate leaf x.grad");
        Ok(())
    }

    struct MockCudaGuard {
        ordinal: usize,
    }

    impl MockCudaGuard {
        fn install(ordinal: usize) -> FireResult<Self> {
            let ctx = fire_backend::cuda::ops_dispatch::new_mock_cuda_context(ordinal)?;
            let _ = fire_backend::cuda::ops_dispatch::install_test_cuda_context(ordinal, ctx);
            Ok(Self { ordinal })
        }
    }

    impl Drop for MockCudaGuard {
        fn drop(&mut self) {
            let _ = fire_backend::cuda::ops_dispatch::remove_test_cuda_context(self.ordinal);
        }
    }

    fn assert_close_slice(label: &str, got: &[f32], exp: &[f32], tol: f32) {
        assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
        for (i, (&a, &b)) in got.iter().zip(exp).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn bf16_and_f32_mix_rms768_with_sliced_lambdas_forward_backward_parity() -> FireResult<()> {
        let _guard = MockCudaGuard::install(933)?;
        let dev = Device::Cuda(933);
        let eps = 1e-5f32;

        for &(stream_dt, branch_dt, expected_norm_dt, tol) in &[
            (DType::BF16, DType::BF16, DType::BF16, 4e-2f32),
            (DType::F32, DType::F32, DType::F16, 2e-2f32),
            (DType::F32, DType::BF16, DType::BF16, 4e-2f32),
        ] {
            let x_cpu =
                Tensor::deterministic_sin(&[2, 16], 11.0, 0.8, Device::Cpu)?.to_dtype(stream_dt)?;
            let b_cpu =
                Tensor::deterministic_sin(&[2, 16], 17.0, 0.7, Device::Cpu)?.to_dtype(branch_dt)?;
            let g_res_cpu =
                Tensor::deterministic_sin(&[2, 16], 23.0, 0.5, Device::Cpu)?.to_dtype(stream_dt)?;
            let g_norm_cpu = Tensor::deterministic_sin(&[2, 16], 29.0, 0.5, Device::Cpu)?
                .to_dtype(expected_norm_dt)?;
            let lambdas_data: Vec<f32> = (0..12).map(|i| 0.3 + 0.1 * (i as f32)).collect();
            let x0_data: Vec<f32> = (0..12).map(|i| 0.2 + 0.08 * (i as f32)).collect();

            // Fused CUDA path with non-zero sliced scalar views (index 5 and index 9).
            let x_gpu = x_cpu.to_device(dev)?.detach().with_requires_grad(true);
            let b_gpu = b_cpu.to_device(dev)?.detach().with_requires_grad(true);
            let resid_lambdas =
                Tensor::from_f32(&lambdas_data, &[12], dev)?.with_requires_grad(true);
            let x0_lambdas = Tensor::from_f32(&x0_data, &[12], dev)?.with_requires_grad(true);
            let a_view = resid_lambdas.select(0, 5)?;
            let b_view = x0_lambdas.select(0, 9)?;
            let (res_gpu, norm_gpu) = x_gpu.mix_rms768(&b_gpu, &a_view, &b_view, eps)?;
            assert_eq!(res_gpu.dtype(), stream_dt);
            assert_eq!(norm_gpu.dtype(), expected_norm_dt);

            let loss_gpu = res_gpu
                .mul(&g_res_cpu.to_device(dev)?)?
                .to_dtype(DType::F32)?
                .sum_dims(&[], false)?
                .add(
                    &norm_gpu
                        .mul(&g_norm_cpu.to_device(dev)?)?
                        .to_dtype(DType::F32)?
                        .sum_dims(&[], false)?,
                )?;
            loss_gpu.backward()?;

            // CPU FP32 reference path.
            let x_ref = x_cpu
                .to_dtype(DType::F32)?
                .detach()
                .with_requires_grad(true);
            let b_ref = b_cpu
                .to_dtype(DType::F32)?
                .detach()
                .with_requires_grad(true);
            let a_ref =
                Tensor::from_f32(&[lambdas_data[5]], &[], Device::Cpu)?.with_requires_grad(true);
            let sb_ref =
                Tensor::from_f32(&[x0_data[9]], &[], Device::Cpu)?.with_requires_grad(true);
            let res_ref = x_ref.mul(&a_ref)?.add(&b_ref.mul(&sb_ref)?)?;
            let norm_ref = res_ref.rms_norm_opt(None, eps)?;
            let loss_ref = res_ref
                .mul(&g_res_cpu.to_dtype(DType::F32)?)?
                .sum_dims(&[], false)?
                .add(
                    &norm_ref
                        .mul(&g_norm_cpu.to_dtype(DType::F32)?)?
                        .sum_dims(&[], false)?,
                )?;
            loss_ref.backward()?;

            assert_close_slice(
                "mix_rms768.res",
                &res_gpu.to_device(Device::Cpu)?.to_f32_vec()?,
                &res_ref.to_f32_vec()?,
                tol,
            );
            assert_close_slice(
                "mix_rms768.norm",
                &norm_gpu.to_device(Device::Cpu)?.to_f32_vec()?,
                &norm_ref.to_f32_vec()?,
                tol,
            );
            let gx_gpu = x_gpu.grad().expect("x grad");
            let gb_gpu = b_gpu.grad().expect("b grad");
            assert_eq!(gx_gpu.dtype(), stream_dt);
            assert_eq!(gb_gpu.dtype(), branch_dt);
            assert_close_slice(
                "mix_rms768.dx",
                &gx_gpu.to_device(Device::Cpu)?.to_f32_vec()?,
                &x_ref.grad().expect("ref x grad").to_f32_vec()?,
                tol,
            );
            assert_close_slice(
                "mix_rms768.db",
                &gb_gpu.to_device(Device::Cpu)?.to_f32_vec()?,
                &b_ref.grad().expect("ref b grad").to_f32_vec()?,
                tol,
            );
            let rl_grad = resid_lambdas
                .grad()
                .expect("resid_lambdas grad")
                .to_device(Device::Cpu)?
                .to_f32_vec()?;
            let x0_grad = x0_lambdas
                .grad()
                .expect("x0_lambdas grad")
                .to_device(Device::Cpu)?
                .to_f32_vec()?;
            let exp_da = a_ref.grad().expect("ref da").to_f32_vec()?[0];
            let exp_db = sb_ref.grad().expect("ref db").to_f32_vec()?[0];
            assert!(
                (rl_grad[5] - exp_da).abs() <= 0.15,
                "resid_lambdas.grad[5] {} vs {exp_da}",
                rl_grad[5]
            );
            assert!(
                (x0_grad[9] - exp_db).abs() <= 0.15,
                "x0_lambdas.grad[9] {} vs {exp_db}",
                x0_grad[9]
            );
        }
        Ok(())
    }

    #[test]
    fn bf16_and_f32_residual_rms768_and_mlp_residual4_forward_backward_parity() -> FireResult<()> {
        let _guard = MockCudaGuard::install(934)?;
        let dev = Device::Cuda(934);
        let eps = 1e-5f32;

        // Unweighted residual_rms768 across BF16, F32+BF16, and F32+F16.
        for &(s_dt, b_dt, norm_dt, tol) in &[
            (DType::BF16, DType::BF16, DType::BF16, 4e-2f32),
            (DType::F32, DType::BF16, DType::BF16, 4e-2f32),
            (DType::F32, DType::F16, DType::F16, 2e-2f32),
        ] {
            let s_cpu =
                Tensor::deterministic_sin(&[2, 16], 3.0, 0.7, Device::Cpu)?.to_dtype(s_dt)?;
            let b_cpu =
                Tensor::deterministic_sin(&[2, 16], 5.0, 0.6, Device::Cpu)?.to_dtype(b_dt)?;
            let g_cpu =
                Tensor::deterministic_sin(&[2, 16], 7.0, 0.5, Device::Cpu)?.to_dtype(norm_dt)?;

            let s_gpu = s_cpu.to_device(dev)?.detach().with_requires_grad(true);
            let b_gpu = b_cpu.to_device(dev)?.detach().with_requires_grad(true);
            let (res, norm) = s_gpu.residual_rms768(&b_gpu, eps)?;
            assert_eq!(res.dtype(), s_dt);
            assert_eq!(norm.dtype(), norm_dt);
            norm.mul(&g_cpu.to_device(dev)?)?
                .to_dtype(DType::F32)?
                .sum_dims(&[], false)?
                .backward()?;

            let s_ref = s_cpu
                .to_dtype(DType::F32)?
                .detach()
                .with_requires_grad(true);
            let b_ref = b_cpu
                .to_dtype(DType::F32)?
                .detach()
                .with_requires_grad(true);
            let res_ref = s_ref.add(&b_ref)?;
            let norm_ref = res_ref.rms_norm_opt(None, eps)?;
            norm_ref
                .mul(&g_cpu.to_dtype(DType::F32)?)?
                .sum_dims(&[], false)?
                .backward()?;

            assert_close_slice(
                "residual_rms768.res",
                &res.to_device(Device::Cpu)?.to_f32_vec()?,
                &res_ref.to_f32_vec()?,
                tol,
            );
            assert_close_slice(
                "residual_rms768.norm",
                &norm.to_device(Device::Cpu)?.to_f32_vec()?,
                &norm_ref.to_f32_vec()?,
                tol,
            );
            let gs = s_gpu.grad().expect("s grad");
            let gb = b_gpu.grad().expect("b grad");
            assert_eq!(gs.dtype(), s_dt);
            assert_eq!(gb.dtype(), b_dt);
            assert_close_slice(
                "residual_rms768.ds",
                &gs.to_device(Device::Cpu)?.to_f32_vec()?,
                &s_ref.grad().expect("ref ds").to_f32_vec()?,
                tol,
            );
            assert_close_slice(
                "residual_rms768.db",
                &gb.to_device(Device::Cpu)?.to_f32_vec()?,
                &b_ref.grad().expect("ref db").to_f32_vec()?,
                tol,
            );
        }

        // mlp_residual4 forward & backward across BF16, F32+BF16, and F32+F16.
        for &(s_dt, p_dt, tol) in &[
            (DType::BF16, DType::BF16, 4e-2f32),
            (DType::F32, DType::BF16, 4e-2f32),
            (DType::F32, DType::F16, 2e-2f32),
        ] {
            let s_cpu =
                Tensor::deterministic_sin(&[2, 12], 13.0, 0.5, Device::Cpu)?.to_dtype(s_dt)?;
            let p_cpu =
                Tensor::deterministic_sin(&[2, 12], 19.0, 0.4, Device::Cpu)?.to_dtype(p_dt)?;
            let go_cpu =
                Tensor::deterministic_sin(&[2, 12], 21.0, 0.3, Device::Cpu)?.to_dtype(s_dt)?;

            let s_gpu = s_cpu.to_device(dev)?.detach().with_requires_grad(true);
            let p_gpu = p_cpu.to_device(dev)?.detach().with_requires_grad(true);
            let y_gpu = s_gpu.mlp_residual4(&p_gpu)?;
            assert_eq!(y_gpu.dtype(), s_dt);
            y_gpu
                .mul(&go_cpu.to_device(dev)?)?
                .to_dtype(DType::F32)?
                .sum_dims(&[], false)?
                .backward()?;

            let s_ref = s_cpu
                .to_dtype(DType::F32)?
                .detach()
                .with_requires_grad(true);
            let p_ref = p_cpu
                .to_dtype(DType::F32)?
                .detach()
                .with_requires_grad(true);
            let four = Tensor::full_with_dtype(&[1], 4.0, DType::F32, Device::Cpu)?;
            let y_ref = s_ref.add(&p_ref.mul(&four)?)?;
            y_ref
                .mul(&go_cpu.to_dtype(DType::F32)?)?
                .sum_dims(&[], false)?
                .backward()?;

            assert_close_slice(
                "mlp_residual4.fwd",
                &y_gpu.to_device(Device::Cpu)?.to_f32_vec()?,
                &y_ref.to_f32_vec()?,
                tol,
            );
            let gs = s_gpu.grad().expect("s grad");
            let gp = p_gpu.grad().expect("p grad");
            assert_eq!(gs.dtype(), s_dt);
            assert_eq!(gp.dtype(), p_dt);
            assert_close_slice(
                "mlp_residual4.ds",
                &gs.to_device(Device::Cpu)?.to_f32_vec()?,
                &s_ref.grad().expect("ref ds").to_f32_vec()?,
                tol,
            );
            assert_close_slice(
                "mlp_residual4.dp",
                &gp.to_device(Device::Cpu)?.to_f32_vec()?,
                &p_ref.grad().expect("ref dp").to_f32_vec()?,
                tol,
            );
        }
        Ok(())
    }

    #[test]
    fn qk_rope_rms_norm_decoupled_autograd_autocast_subnormal_and_validation() -> FireResult<()> {
        use fire_types::FireError;

        use crate::autograd::{grad_ext, no_grad};
        use crate::ops::amp::autocast;

        let _guard = MockCudaGuard::install(882)?;
        let dev = Device::Cuda(882);

        // 1. Decoupled (q->yq) and (k->yk) autograd: backward on yq must not release k's
        //    upstream graph, block later backward on yk, or check saved_yk/saved_rk.
        let q_leaf = Tensor::deterministic_sin(&[1, 2, 2, 8], 11.0, 0.6, Device::Cpu)?
            .to_device(dev)?
            .detach()
            .with_requires_grad(true);
        let k_leaf = Tensor::deterministic_sin(&[1, 2, 2, 8], 17.0, 0.6, Device::Cpu)?
            .to_device(dev)?
            .detach()
            .with_requires_grad(true);
        let cos = Tensor::deterministic_sin(&[1, 2, 1, 4], 23.0, 0.7, Device::Cpu)?
            .to_device(dev)?
            .detach();
        let sin = Tensor::deterministic_sin(&[1, 2, 1, 4], 29.0, 0.7, Device::Cpu)?
            .to_device(dev)?
            .detach();
        let two = Tensor::full(&[1], 2.0, dev)?;
        let three = Tensor::full(&[1], 3.0, dev)?;

        let q_in = q_leaf.mul(&two)?;
        let k_in = k_leaf.mul(&three)?;
        let (yq, yk) = q_in.qk_rope_rms_norm(&k_in, &cos, &sin, 1e-6, 1.1, 0.9, false)?;

        yq.sum_dims(&[], false)?.backward()?;
        assert!(q_leaf.grad().is_some());
        assert!(k_leaf.grad().is_none());

        // Subsequent backward on yk must still succeed with intact k_in upstream graph.
        yk.sum_dims(&[], false)?.backward()?;
        let dk_actual = k_leaf.grad().expect("k_leaf grad after decoupled backward");

        let k_ref = k_leaf.detach().clone_tensor()?.with_requires_grad(true);
        let yk_ref = k_ref
            .mul(&three)?
            .rope_rms_norm(&cos, &sin, 1e-6, 0.9, false)?;
        yk_ref.sum_dims(&[], false)?.backward()?;
        assert_close_slice(
            "decoupled_dk",
            &dk_actual.to_f32_vec()?,
            &k_ref.grad().unwrap().to_f32_vec()?,
            1e-4,
        );

        // Mutating yk in-place must not trigger VersionMismatch when only yq backward runs.
        let q_m = q_leaf.detach().clone_tensor()?.with_requires_grad(true);
        let k_m = k_leaf.detach().clone_tensor()?.with_requires_grad(true);
        let (yq_m, yk_m) = q_m.qk_rope_rms_norm(&k_m, &cos, &sin, 1e-6, 1.1, 0.9, false)?;
        no_grad(|| yk_m.fill_(0.0))?;
        yq_m.sum_dims(&[], false)?.backward()?;
        assert!(q_m.grad().is_some());

        // 2. Autocast guard preserves F16 dtype on unfused fallbacks (scale==0, cos req_grad,
        //    and subnormal scale where 1.0f32 / scale is non-finite).
        let x_f16 = Tensor::deterministic_sin(&[1, 2, 2, 8], 31.0, 0.5, Device::Cpu)?
            .to_dtype(DType::F16)?
            .detach()
            .with_requires_grad(true);
        let c_f16 = Tensor::deterministic_sin(&[1, 2, 1, 4], 37.0, 0.5, Device::Cpu)?
            .to_dtype(DType::F16)?
            .detach();
        let s_f16 = Tensor::deterministic_sin(&[1, 2, 1, 4], 41.0, 0.5, Device::Cpu)?
            .to_dtype(DType::F16)?
            .detach();
        let c_req = c_f16.clone().with_requires_grad(true);
        let (y_zero, y_creq, y_sub) = autocast(DType::F16, || -> FireResult<_> {
            let a = x_f16.rope_rms_norm(&c_f16, &s_f16, 1e-6, 0.0, false)?;
            let b = x_f16.rope_rms_norm(&c_req, &s_f16, 1e-6, 1.0, false)?;
            let c = x_f16.rope_rms_norm(&c_f16, &s_f16, 1e-6, 1e-40f32, false)?;
            Ok((a, b, c))
        })??;
        assert_eq!(y_zero.dtype(), DType::F16);
        assert_eq!(y_creq.dtype(), DType::F16);
        assert_eq!(y_sub.dtype(), DType::F16);

        // Subnormal scale backward stays finite via unfused fallback.
        let x_sub = Tensor::deterministic_sin(&[1, 2, 2, 8], 43.0, 0.5, Device::Cpu)?
            .with_requires_grad(true);
        let c_sub = Tensor::deterministic_sin(&[1, 2, 1, 4], 47.0, 0.5, Device::Cpu)?;
        let s_sub = Tensor::deterministic_sin(&[1, 2, 1, 4], 53.0, 0.5, Device::Cpu)?;
        let out_sub = x_sub.rope_rms_norm(&c_sub, &s_sub, 1e-6, 1e-40f32, false)?;
        out_sub.sum_dims(&[], false)?.backward()?;
        assert!(x_sub
            .grad()
            .expect("subnormal grad")
            .to_f32_vec()?
            .iter()
            .all(|v| v.is_finite()));

        // 3. Fused rope_rms_norm rejects create_graph=true instead of returning wrong 2nd grads.
        let x_cg = Tensor::deterministic_sin(&[1, 2, 2, 8], 59.0, 0.5, Device::Cpu)?
            .with_requires_grad(true);
        let y_cg = x_cg.rope_rms_norm(&c_sub, &s_sub, 1e-6, 1.0, false)?;
        let cg_err = grad_ext(
            &[y_cg.sum_dims(&[], false)?],
            std::slice::from_ref(&x_cg),
            None,
            false,
            true,
            false,
        )
        .expect_err("fused rope_rms_norm must reject create_graph=true");
        assert!(matches!(cg_err, FireError::InvalidArgument(_)));

        // 4. Uniform cos/sin shape validation even on fallback paths (scale == 0.0).
        let c_bad_rank0 = Tensor::full(&[], 1.0, Device::Cpu)?;
        let c_bad_last = Tensor::ones(&[1, 2, 1, 1], DType::F32, Device::Cpu)?;
        let s_mismatch = Tensor::ones(&[2, 1, 4], DType::F32, Device::Cpu)?;
        assert!(matches!(
            x_sub.rope_rms_norm(&c_bad_rank0, &c_bad_rank0, 1e-6, 0.0, false),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            x_sub.rope_rms_norm(&c_bad_last, &c_bad_last, 1e-6, 0.0, false),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            x_sub.rope_rms_norm(&c_sub, &s_mismatch, 1e-6, 0.0, false),
            Err(FireError::ShapeMismatch(_))
        ));
        Ok(())
    }
}
