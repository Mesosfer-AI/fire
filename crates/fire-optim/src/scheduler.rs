//! Learning rate schedules (`WarmupCosineScheduler`) and global gradient norm clipping.

use std::f64::consts::PI;

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

/// Linear warmup followed by half-cycle cosine annealing down to `min_lr`.
#[derive(Debug, Clone, Copy)]
pub struct WarmupCosineScheduler {
    base_lr: f32,
    min_lr: f32,
    warmup_steps: usize,
    total_steps: usize,
}

impl WarmupCosineScheduler {
    /// Creates a warmup + cosine decay schedule.
    pub fn new(base_lr: f32, min_lr: f32, warmup_steps: usize, total_steps: usize) -> Self {
        Self {
            base_lr,
            min_lr,
            warmup_steps,
            total_steps,
        }
    }

    /// Returns the scheduled learning rate at 0-based training step `step`.
    pub fn lr_at(&self, step: usize) -> f32 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            let frac = (step + 1) as f64 / self.warmup_steps as f64;
            return (f64::from(self.base_lr) * frac) as f32;
        }
        if step >= self.total_steps {
            return self.min_lr;
        }
        let decay_steps = self.total_steps.saturating_sub(self.warmup_steps);
        if decay_steps == 0 {
            return self.min_lr;
        }
        let progress = ((step - self.warmup_steps) as f64 / decay_steps as f64).clamp(0.0, 1.0);
        let cosine = 0.5 * (1.0 + (PI * progress).cos());
        let min_lr = f64::from(self.min_lr);
        let base_lr = f64::from(self.base_lr);
        (min_lr + (base_lr - min_lr) * cosine) as f32
    }
}

/// Clips the global L2 norm of all parameter gradients in-place to at most `max_norm`.
///
/// Matches `torch.nn.utils.clip_grad_norm_` by returning the pre-clipping total L2 norm.
pub fn clip_grad_norm(params: &[Tensor], max_norm: f32) -> FireResult<f32> {
    if !max_norm.is_finite() || max_norm < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "clip_grad_norm max_norm must be finite and >= 0, got {max_norm}"
        )));
    }

    let mut grads_data: Vec<(usize, Tensor, Vec<f32>)> = Vec::new();
    let mut total_sq = 0.0f64;

    for (idx, param) in params.iter().enumerate() {
        if param.device() == Device::Meta {
            continue;
        }
        let Some(grad) = param.grad() else {
            continue;
        };
        if grad.dtype() != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "clip_grad_norm expects F32 gradients, got {}",
                grad.dtype()
            )));
        }
        fire_tensor::record_host_fallback(grad.device());
        let vals = grad.to_f32_vec()?;
        for &v in &vals {
            let dv = f64::from(v);
            total_sq += dv * dv;
        }
        grads_data.push((idx, grad, vals));
    }

    let total_norm = total_sq.sqrt() as f32;
    let clip_coef = max_norm / (total_norm + 1e-6);

    if clip_coef < 1.0 {
        for (idx, grad, mut vals) in grads_data {
            for v in &mut vals {
                *v *= clip_coef;
            }
            if grad.is_contiguous() {
                grad.copy_from_f32_(&vals)?;
            } else {
                let clipped = Tensor::from_f32(&vals, grad.dims(), grad.device())?;
                params[idx].set_grad(Some(clipped));
            }
        }
    }

    Ok(total_norm)
}
