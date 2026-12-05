//! Differentiable normalization primitives (`rms_norm`, `layer_norm`) with exact analytical backward passes.

use std::sync::Arc;

use fire_types::{FireError, FireResult};

use crate::autograd::{is_grad_enabled, reduce_grad_to_shape, GradNode, SavedTensor};
use crate::ops::{
    scalar_const_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

struct RmsNormBackward {
    x: Tensor,
    weight: Tensor,
    saved_x: SavedTensor,
    saved_w: SavedTensor,
    eps: f32,
}

impl GradNode for RmsNormBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.x.clone(), self.weight.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let x = self.saved_x.check_and_get()?;
        let w = self.saved_w.check_and_get()?;
        let eps_t = scalar_const_like(self.eps, x)?;

        let mean_sq = x.mul(x)?.mean_dim(-1, true)?;
        let r = mean_sq.add(&eps_t)?.rsqrt()?;

        let gx = if self.x.requires_grad() {
            let dy_w = grad_output.mul(w)?;
            let mean_dy_w_x = dy_w.mul(x)?.mean_dim(-1, true)?;
            let r_sq = r.mul(&r)?;
            let correction = x.mul(&r_sq)?.mul(&mean_dy_w_x)?;
            Some(r.mul(&dy_w.sub(&correction)?)?)
        } else {
            None
        };

        let gw = if self.weight.requires_grad() {
            let dw_full = grad_output.mul(x)?.mul(&r)?;
            Some(reduce_grad_to_shape(&dw_full, w.shape())?)
        } else {
            None
        };

        Ok(vec![gx, gw])
    }
}

struct LayerNormBackward {
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    saved_x: SavedTensor,
    saved_w: SavedTensor,
    eps: f32,
}

impl GradNode for LayerNormBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.x.clone(), self.weight.clone(), self.bias.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let x = self.saved_x.check_and_get()?;
        let w = self.saved_w.check_and_get()?;
        let eps_t = scalar_const_like(self.eps, x)?;

        let mean = x.mean_dim(-1, true)?;
        let centered = x.sub(&mean)?;
        let var = centered.mul(&centered)?.mean_dim(-1, true)?;
        let r = var.add(&eps_t)?.rsqrt()?;
        let x_hat = centered.mul(&r)?;

        let gx = if self.x.requires_grad() {
            let g = grad_output.mul(w)?;
            let mean_g = g.mean_dim(-1, true)?;
            let mean_g_xhat = g.mul(&x_hat)?.mean_dim(-1, true)?;
            let inner = g.sub(&mean_g)?.sub(&x_hat.mul(&mean_g_xhat)?)?;
            Some(r.mul(&inner)?)
        } else {
            None
        };

        let gw = if self.weight.requires_grad() {
            Some(reduce_grad_to_shape(&grad_output.mul(&x_hat)?, w.shape())?)
        } else {
            None
        };

        let gb = if self.bias.requires_grad() {
            Some(reduce_grad_to_shape(grad_output, self.bias.shape())?)
        } else {
            None
        };

        Ok(vec![gx, gw, gb])
    }
}

impl Tensor {
    /// Root Mean Square normalization `x * rsqrt(mean(x^2, -1) + eps) * weight`.
    pub fn rms_norm(&self, weight: &Tensor, eps: f32) -> FireResult<Self> {
        validate_same_device("rms_norm", self, weight)?;
        validate_same_dtype("rms_norm", self, weight)?;
        validate_float_dtype("rms_norm", self)?;
        if self.rank() == 0
            || weight.rank() != 1
            || self.dims()[self.rank() - 1] != weight.dims()[0]
        {
            return Err(FireError::ShapeMismatch(format!(
                "rms_norm: weight shape {} incompatible with input shape {}",
                weight.shape(),
                self.shape()
            )));
        }

        let out_buf = Tensor::with_two_views(self, weight, |vx, vw| {
            fire_backend::run_rms_norm(vx, vw, eps)
        })?;
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && (self.requires_grad() || weight.requires_grad()) {
                Some(Arc::new(RmsNormBackward {
                    x: self.clone(),
                    weight: weight.clone(),
                    saved_x: SavedTensor::save(self),
                    saved_w: SavedTensor::save(weight),
                    eps,
                }))
            } else {
                None
            };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            self.shape().clone(),
            self.dtype(),
            grad_fn,
        ))
    }

    /// Standard Layer Normalization over the last dimension with affine `weight` and `bias`.
    pub fn layer_norm(&self, weight: &Tensor, bias: &Tensor, eps: f32) -> FireResult<Self> {
        validate_same_device("layer_norm", self, weight)?;
        validate_same_device("layer_norm", self, bias)?;
        validate_same_dtype("layer_norm", self, weight)?;
        validate_same_dtype("layer_norm", self, bias)?;
        validate_float_dtype("layer_norm", self)?;
        if self.rank() == 0
            || weight.rank() != 1
            || bias.rank() != 1
            || self.dims()[self.rank() - 1] != weight.dims()[0]
            || weight.dims()[0] != bias.dims()[0]
        {
            return Err(FireError::ShapeMismatch(format!(
                "layer_norm: weight {} / bias {} incompatible with input {}",
                weight.shape(),
                bias.shape(),
                self.shape()
            )));
        }

        let out_buf = Tensor::with_three_views(self, weight, bias, |vx, vw, vb| {
            fire_backend::run_layer_norm(vx, vw, vb, eps)
        })?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled()
            && (self.requires_grad() || weight.requires_grad() || bias.requires_grad())
        {
            Some(Arc::new(LayerNormBackward {
                x: self.clone(),
                weight: weight.clone(),
                bias: bias.clone(),
                saved_x: SavedTensor::save(self),
                saved_w: SavedTensor::save(weight),
                eps,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            self.shape().clone(),
            self.dtype(),
            grad_fn,
        ))
    }
}
