//! Differentiable scaled dot-product attention (`sdpa`) for 4D `[B, H, T, D]` tensors.

use std::sync::Arc;

use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, GradNode, SavedTensor};
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

struct SdpaBackward {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    saved_q: SavedTensor,
    saved_k: SavedTensor,
    saved_v: SavedTensor,
    is_causal: bool,
}

impl GradNode for SdpaBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.q.clone(), self.k.clone(), self.v.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let q = self.saved_q.check_and_get()?;
        let k = self.saved_k.check_and_get()?;
        let v = self.saved_v.check_and_get()?;

        let (need_q, need_k, need_v) = (
            self.q.requires_grad(),
            self.k.requires_grad(),
            self.v.requires_grad(),
        );
        if q.device() == Device::Meta || q.numel() == 0 || k.numel() == 0 || v.numel() == 0 {
            return Ok(vec![
                if need_q {
                    Some(Tensor::zeros(q.dims(), q.dtype(), q.device())?)
                } else {
                    None
                },
                if need_k {
                    Some(Tensor::zeros(k.dims(), k.dtype(), k.device())?)
                } else {
                    None
                },
                if need_v {
                    Some(Tensor::zeros(v.dims(), v.dtype(), v.device())?)
                } else {
                    None
                },
            ]);
        }

        let orig_dtype = q.dtype();
        let (b, h, t_q, d_qk) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
        let (t_k, d_v) = (k.dims()[2], v.dims()[3]);
        let bh = b * h;

        let q3 = q.to_dtype(DType::F32)?.reshape(&[bh, t_q, d_qk])?;
        let k3 = k.to_dtype(DType::F32)?.reshape(&[bh, t_k, d_qk])?;
        let v3 = v.to_dtype(DType::F32)?.reshape(&[bh, t_k, d_v])?;
        let do3 = grad_output.to_dtype(DType::F32)?.reshape(&[bh, t_q, d_v])?;

        let scale = Tensor::full(&[1], 1.0 / (d_qk as f32).sqrt(), q.device())?;
        let mut scores = q3.matmul(&k3.transpose(1, 2)?)?.mul(&scale)?;
        if self.is_causal {
            let mut mask = vec![0.0f32; t_q * t_k];
            for (r, row) in mask.chunks_exact_mut(t_k).enumerate() {
                if r + 1 < t_k {
                    row[(r + 1)..].fill(-1e30);
                }
            }
            let mask_t = Tensor::from_f32(&mask, &[1, t_q, t_k], q.device())?;
            scores = scores.add(&mask_t)?;
        }

        let probs = scores.softmax(-1)?;
        let gv = if need_v {
            let dv3 = probs.transpose(1, 2)?.matmul(&do3)?;
            Some(dv3.reshape(v.dims())?.to_dtype(orig_dtype)?)
        } else {
            None
        };

        let (gq, gk) = if need_q || need_k {
            let dp = do3.matmul(&v3.transpose(1, 2)?)?;
            let row_dot = dp.mul(&probs)?.sum_dim(-1, true)?;
            let ds = probs.mul(&dp.sub(&row_dot)?)?.mul(&scale)?;
            let gq = if need_q {
                Some(ds.matmul(&k3)?.reshape(q.dims())?.to_dtype(orig_dtype)?)
            } else {
                None
            };
            let gk = if need_k {
                Some(
                    ds.transpose(1, 2)?
                        .matmul(&q3)?
                        .reshape(k.dims())?
                        .to_dtype(orig_dtype)?,
                )
            } else {
                None
            };
            (gq, gk)
        } else {
            (None, None)
        };

        Ok(vec![gq, gk, gv])
    }
}

impl Tensor {
    /// Scaled dot-product attention for 4D `[B, H, T, D]` query (`self`), key `k`, and value `v`.
    pub fn sdpa(&self, k: &Tensor, v: &Tensor, is_causal: bool) -> FireResult<Self> {
        validate_same_device("sdpa", self, k)?;
        validate_same_device("sdpa", self, v)?;
        validate_same_dtype("sdpa", self, k)?;
        validate_same_dtype("sdpa", self, v)?;
        validate_float_dtype("sdpa", self)?;
        if self.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "sdpa expects 4D [B, H, T, D] tensors, got {}, {}, {}",
                self.shape(),
                k.shape(),
                v.shape()
            )));
        }
        if self.dims()[..2] != k.dims()[..2]
            || k.dims()[..3] != v.dims()[..3]
            || self.dims()[3] != k.dims()[3]
        {
            return Err(FireError::ShapeMismatch(format!(
                "sdpa q/k/v shapes incompatible: {}, {}, {}",
                self.shape(),
                k.shape(),
                v.shape()
            )));
        }

        let out_shape = Shape::new(&[self.dims()[0], self.dims()[1], self.dims()[2], v.dims()[3]]);
        let out_buf = Tensor::with_three_views(self, k, v, |vq, vk, vv| {
            fire_backend::run_sdpa(vq, vk, vv, is_causal)
        })?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled()
            && (self.requires_grad() || k.requires_grad() || v.requires_grad())
        {
            Some(Arc::new(SdpaBackward {
                q: self.clone(),
                k: k.clone(),
                v: v.clone(),
                saved_q: SavedTensor::save(self),
                saved_k: SavedTensor::save(k),
                saved_v: SavedTensor::save(v),
                is_causal,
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
