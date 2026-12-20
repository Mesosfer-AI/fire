//! Differentiable normalization primitives (`rms_norm`, `rms_norm_opt`, `layer_norm`)
//! backed by fused device-native forward and backward kernels.

use std::sync::Arc;

use fire_types::{DType, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, GradNode, SavedSlot, SavedTensor};
use crate::ops::amp::autocast_fp32;
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

type RmsNormSavedState = (Tensor, Option<Tensor>, SavedTensor, Option<SavedTensor>);
type LayerNormSavedState = (Tensor, Tensor, Tensor, SavedTensor, SavedTensor);
type RopeRmsNormSavedState = (Tensor, SavedTensor, SavedTensor, SavedTensor, SavedTensor);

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
        if is_grad_enabled() {
            let inv_scale = scalar_const_f64_like(1.0 / (self.scale as f64), y)?;
            let scale_t = scalar_const_f64_like(self.scale as f64, y)?;
            let u = y.mul(&inv_scale)?;
            let delta = grad_output.mul(&u)?.mean_dim(-1, true)?;
            let rstd_cast = if rstd.dtype() == y.dtype() {
                rstd.clone()
            } else {
                rstd.to_dtype(y.dtype())?
            };
            let sr = rstd_cast.unsqueeze(-1)?.mul(&scale_t)?;
            let gr = grad_output.sub(&u.mul(&delta)?)?.mul(&sr)?;
            let half = gr.dims()[3] / 2;
            let gr1 = gr.narrow(3, 0, half)?;
            let gr2 = gr.narrow(3, half, half)?;
            let (gx1, gx2) = if self.conj {
                (
                    gr1.mul(cos)?.sub(&gr2.mul(sin)?)?,
                    gr1.mul(sin)?.add(&gr2.mul(cos)?)?,
                )
            } else {
                (
                    gr1.mul(cos)?.add(&gr2.mul(sin)?)?,
                    gr2.mul(cos)?.sub(&gr1.mul(sin)?)?,
                )
            };
            return Ok(vec![Some(Tensor::cat(&[&gx1, &gx2], 3)?)]);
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

        if cos.requires_grad() || sin.requires_grad() || scale == 0.0 {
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
}
