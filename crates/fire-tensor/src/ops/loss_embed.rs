//! Differentiable `cross_entropy` loss and `embedding` table lookup with scatter-add backward.

use std::sync::Arc;

use fire_backend::StorageBuffer;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, GradNode, SavedTensor};
use crate::ops::{validate_float_dtype, validate_same_device};
use crate::tensor::Tensor;

struct CrossEntropyBackward {
    logits: Tensor,
    saved_logits: SavedTensor,
    saved_targets: SavedTensor,
}

impl GradNode for CrossEntropyBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.logits.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let logits = self.saved_logits.check_and_get()?;
        let targets = self.saved_targets.check_and_get()?;
        let grad_loss = if grad_output.device() == Device::Meta {
            1.0
        } else {
            grad_output.item_f32()?
        };
        let grad_buf = Tensor::with_two_views(logits, targets, |vl, vt| {
            fire_backend::run_cross_entropy_backward(vl, vt, grad_loss)
        })?;
        let grad_logits =
            Tensor::from_storage_buffer(grad_buf, logits.shape().clone(), logits.dtype());
        Ok(vec![Some(grad_logits)])
    }
}

struct EmbeddingBackward {
    weight: Tensor,
    saved_weight: SavedTensor,
    saved_indices: SavedTensor,
}

impl GradNode for EmbeddingBackward {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let weight = self.saved_weight.check_and_get()?;
        let indices = self.saved_indices.check_and_get()?;
        let (vocab, dim) = (weight.dims()[0], weight.dims()[1]);

        if weight.device() == Device::Meta {
            return Ok(vec![Some(Tensor::zeros(
                &[vocab, dim],
                weight.dtype(),
                Device::Meta,
            )?)]);
        }

        crate::record_host_fallback(weight.device());
        let idx_vec = indices.to_i32_vec()?;
        let grad_vec = grad_output.to_f32_vec()?;
        let mut grad_w = vec![0.0f32; vocab * dim];

        for (n, &raw_idx) in idx_vec.iter().enumerate() {
            if raw_idx < 0 || (raw_idx as usize) >= vocab {
                return Err(FireError::OutOfBounds(format!(
                    "Embedding index {raw_idx} out of bounds for vocab {vocab}"
                )));
            }
            let dst_off = (raw_idx as usize) * dim;
            let src_off = n * dim;
            for (dst, &src) in grad_w[dst_off..dst_off + dim]
                .iter_mut()
                .zip(&grad_vec[src_off..src_off + dim])
            {
                *dst += src;
            }
        }

        let out = Tensor::from_f32(&grad_w, &[vocab, dim], weight.device())?;
        let out = if weight.dtype() == DType::F32 {
            out
        } else {
            out.to_dtype(weight.dtype())?
        };
        Ok(vec![Some(out)])
    }
}

impl Tensor {
    /// Mean cross-entropy loss over logits `[N, V]` and `I32` class targets `[N]`.
    pub fn cross_entropy(&self, targets: &Tensor) -> FireResult<Self> {
        validate_same_device("cross_entropy", self, targets)?;
        validate_float_dtype("cross_entropy", self)?;
        if targets.dtype() != DType::I32 {
            return Err(FireError::DTypeMismatch(format!(
                "cross_entropy targets must be I32, got {}",
                targets.dtype()
            )));
        }
        if self.rank() != 2 || targets.rank() != 1 || self.dims()[0] != targets.dims()[0] {
            return Err(FireError::ShapeMismatch(format!(
                "cross_entropy expects logits [N, V] and targets [N], got {} and {}",
                self.shape(),
                targets.shape()
            )));
        }

        let loss = Tensor::with_two_views(self, targets, fire_backend::run_cross_entropy)?;
        let out_buf = if self.device() == Device::Meta {
            StorageBuffer::alloc_zeroed(Device::Meta, 4)?
        } else {
            StorageBuffer::from_bytes(self.device(), &loss.to_le_bytes())?
        };
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(CrossEntropyBackward {
                logits: self.clone(),
                saved_logits: SavedTensor::save(self),
                saved_targets: SavedTensor::save(targets),
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            Shape::scalar(),
            DType::F32,
            grad_fn,
        ))
    }

    /// Embedding table lookup where `self` is weight `[V, D]` and `indices` is `I32 [...]`.
    pub fn embedding(&self, indices: &Tensor) -> FireResult<Self> {
        validate_same_device("embedding", self, indices)?;
        validate_float_dtype("embedding", self)?;
        if self.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "embedding weight must be 2D [V, D], got {}",
                self.shape()
            )));
        }
        if indices.dtype() != DType::I32 {
            return Err(FireError::DTypeMismatch(format!(
                "embedding indices must be I32, got {}",
                indices.dtype()
            )));
        }

        let (out_shape, out_buf) =
            Tensor::with_two_views(self, indices, fire_backend::run_embedding)?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(EmbeddingBackward {
                weight: self.clone(),
                saved_weight: SavedTensor::save(self),
                saved_indices: SavedTensor::save(indices),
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
