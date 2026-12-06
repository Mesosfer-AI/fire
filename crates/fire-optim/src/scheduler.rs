//! Learning rate schedules (`WarmupCosineScheduler`, `LinearLR`, `CosineAnnealingLR`, `StepLR`)
//! and device-resident in-place gradient clipping (`clip_grad_norm_`, `clip_grad_norm`, `clip_grad_value_`).

use std::f64::consts::PI;

use fire_tensor::{no_grad, Tensor};
use fire_types::{Device, FireError, FireResult};

use crate::param_group::scale_tensor;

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

    /// Returns the base learning rate.
    #[inline]
    pub fn base_lr(&self) -> f32 {
        self.base_lr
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

/// Linearly interpolates the multiplicative LR factor from `start_factor` to `end_factor`
/// over `total_iters` steps, matching `torch.optim.lr_scheduler.LinearLR`.
#[derive(Debug, Clone, Copy)]
pub struct LinearLR {
    start_factor: f64,
    end_factor: f64,
    total_iters: usize,
    base_lr: f64,
    last_epoch: usize,
}

impl LinearLR {
    /// Creates a `LinearLR` scheduler starting at `base_lr * start_factor` (`last_epoch = 0`).
    pub fn new(base_lr: f64, start_factor: f64, end_factor: f64, total_iters: usize) -> Self {
        Self {
            start_factor,
            end_factor,
            total_iters,
            base_lr,
            last_epoch: 0,
        }
    }

    /// Closed-form learning rate at epoch/step `step` matching PyTorch `LinearLR`.
    pub fn lr_at(&self, step: usize) -> f64 {
        if self.total_iters == 0 {
            return self.base_lr * self.end_factor;
        }
        let progress = (step.min(self.total_iters) as f64) / (self.total_iters as f64);
        self.base_lr * (self.start_factor + (self.end_factor - self.start_factor) * progress)
    }

    /// Advances `last_epoch` by 1 and returns the updated learning rate.
    pub fn step(&mut self) -> f64 {
        self.last_epoch += 1;
        self.lr_at(self.last_epoch)
    }

    /// Returns the learning rate at the current `last_epoch`.
    #[inline]
    pub fn last_lr(&self) -> f64 {
        self.lr_at(self.last_epoch)
    }

    /// Current epoch/step counter.
    #[inline]
    pub fn last_epoch(&self) -> usize {
        self.last_epoch
    }

    /// Returns the base learning rate.
    #[inline]
    pub fn base_lr(&self) -> f64 {
        self.base_lr
    }
}

/// Cosine annealing learning rate schedule matching `torch.optim.lr_scheduler.CosineAnnealingLR`.
#[derive(Debug, Clone, Copy)]
pub struct CosineAnnealingLR {
    t_max: usize,
    eta_min: f64,
    base_lr: f64,
    last_epoch: usize,
}

impl CosineAnnealingLR {
    /// Creates a `CosineAnnealingLR` scheduler with half-period `t_max` and floor `eta_min`.
    pub fn new(base_lr: f64, t_max: usize, eta_min: f64) -> Self {
        Self {
            t_max,
            eta_min,
            base_lr,
            last_epoch: 0,
        }
    }

    /// Closed-form learning rate at epoch/step `step` matching PyTorch `CosineAnnealingLR`.
    pub fn lr_at(&self, step: usize) -> f64 {
        if self.t_max == 0 {
            return self.eta_min;
        }
        let cos_term = (PI * (step as f64) / (self.t_max as f64)).cos();
        self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (1.0 + cos_term)
    }

    /// Advances `last_epoch` by 1 and returns the updated learning rate.
    pub fn step(&mut self) -> f64 {
        self.last_epoch += 1;
        self.lr_at(self.last_epoch)
    }

    /// Returns the learning rate at the current `last_epoch`.
    #[inline]
    pub fn last_lr(&self) -> f64 {
        self.lr_at(self.last_epoch)
    }

    /// Current epoch/step counter.
    #[inline]
    pub fn last_epoch(&self) -> usize {
        self.last_epoch
    }

    /// Returns the base learning rate.
    #[inline]
    pub fn base_lr(&self) -> f64 {
        self.base_lr
    }
}

/// Decays the learning rate by `gamma` every `step_size` epochs, matching
/// `torch.optim.lr_scheduler.StepLR`.
#[derive(Debug, Clone, Copy)]
pub struct StepLR {
    step_size: usize,
    gamma: f64,
    base_lr: f64,
    last_epoch: usize,
}

impl StepLR {
    /// Creates a `StepLR` scheduler decaying `base_lr` by `gamma` every `step_size` steps.
    pub fn new(base_lr: f64, step_size: usize, gamma: f64) -> Self {
        Self {
            step_size,
            gamma,
            base_lr,
            last_epoch: 0,
        }
    }

    /// Closed-form learning rate at epoch/step `step` matching PyTorch `StepLR`.
    pub fn lr_at(&self, step: usize) -> f64 {
        if self.step_size == 0 {
            return self.base_lr;
        }
        let periods = step / self.step_size;
        let factor = if periods <= i32::MAX as usize {
            self.gamma.powi(periods as i32)
        } else {
            self.gamma.powf(periods as f64)
        };
        self.base_lr * factor
    }

    /// Advances `last_epoch` by 1 and returns the updated learning rate.
    pub fn step(&mut self) -> f64 {
        self.last_epoch += 1;
        self.lr_at(self.last_epoch)
    }

    /// Returns the learning rate at the current `last_epoch`.
    #[inline]
    pub fn last_lr(&self) -> f64 {
        self.lr_at(self.last_epoch)
    }

    /// Current epoch/step counter.
    #[inline]
    pub fn last_epoch(&self) -> usize {
        self.last_epoch
    }

    /// Returns the base learning rate.
    #[inline]
    pub fn base_lr(&self) -> f64 {
        self.base_lr
    }
}

fn aggregate_norms(norms: &[f64], norm_type: f64) -> f64 {
    if norms.is_empty() {
        return 0.0;
    }
    if norm_type == f64::INFINITY {
        norms.iter().copied().fold(0.0f64, |acc, v| {
            if acc.is_nan() || v.is_nan() {
                f64::NAN
            } else {
                acc.max(v)
            }
        })
    } else if norm_type == f64::NEG_INFINITY {
        norms.iter().copied().fold(f64::INFINITY, |acc, v| {
            if acc.is_nan() || v.is_nan() {
                f64::NAN
            } else {
                acc.min(v)
            }
        })
    } else if norm_type == 0.0 || norm_type == 1.0 {
        norms.iter().sum()
    } else if norm_type == 2.0 {
        norms.iter().map(|&n| n * n).sum::<f64>().sqrt()
    } else {
        norms
            .iter()
            .map(|&n| n.powf(norm_type))
            .sum::<f64>()
            .powf(1.0 / norm_type)
    }
}

/// Clips the global `norm_type`-norm of all parameter gradients in-place on-device to at most
/// `max_norm`, returning the pre-clipping total norm.
///
/// Matches `torch.nn.utils.clip_grad_norm_` across `norm_type == 2.0`, general finite `p`,
/// and `f64::INFINITY` with zero host-CPU fallbacks on `Device::Igpu`.
pub fn clip_grad_norm_(params: &[Tensor], max_norm: f64, norm_type: f64) -> FireResult<f64> {
    if !max_norm.is_finite() || max_norm < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "clip_grad_norm_ max_norm must be finite and >= 0, got {max_norm}"
        )));
    }
    if norm_type.is_nan() {
        return Err(FireError::InvalidArgument(
            "clip_grad_norm_ norm_type must not be NaN".into(),
        ));
    }

    no_grad(|| -> FireResult<f64> {
        let mut active_grads: Vec<(usize, Tensor)> = Vec::new();
        let mut norms: Vec<f64> = Vec::new();

        for (idx, param) in params.iter().enumerate() {
            if param.device() == Device::Meta {
                continue;
            }
            let Some(grad) = param.grad() else {
                continue;
            };
            if !grad.dtype().is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "clip_grad_norm_ expects floating-point gradients, got {}",
                    grad.dtype()
                )));
            }
            if grad.numel() > 0 {
                let norm_t = grad.vector_norm(norm_type, &[], false)?;
                let val = norm_t.to_f64_vec()?.first().copied().unwrap_or(0.0);
                norms.push(val);
            }
            active_grads.push((idx, grad));
        }

        if active_grads.is_empty() || norms.is_empty() {
            return Ok(0.0);
        }

        let total_norm = aggregate_norms(&norms, norm_type);
        let clip_coef = max_norm / (total_norm + 1e-6);

        if clip_coef < 1.0 {
            for (idx, grad) in active_grads {
                if grad.numel() == 0 {
                    continue;
                }
                let scaled = scale_tensor(&grad, clip_coef)?;
                if grad.is_contiguous() {
                    grad.copy_(&scaled)?;
                } else {
                    params[idx].set_grad(Some(scaled));
                }
            }
        }

        Ok(total_norm)
    })
}

/// Clips the global L2 norm of all parameter gradients in-place to at most `max_norm`.
///
/// Convenience `f32` wrapper delegating to [`clip_grad_norm_`] with `norm_type = 2.0`.
pub fn clip_grad_norm(params: &[Tensor], max_norm: f32) -> FireResult<f32> {
    clip_grad_norm_(params, f64::from(max_norm), 2.0).map(|n| n as f32)
}

/// Clips all parameter gradients in-place on-device to the closed interval `[-clip_value, clip_value]`.
///
/// Matches `torch.nn.utils.clip_grad_value_` with zero host-CPU fallbacks on `Device::Igpu`.
pub fn clip_grad_value_(params: &[Tensor], clip_value: f64) -> FireResult<()> {
    if !clip_value.is_finite() || clip_value < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "clip_grad_value_ clip_value must be finite and >= 0, got {clip_value}"
        )));
    }

    no_grad(|| -> FireResult<()> {
        for (idx, param) in params.iter().enumerate() {
            if param.device() == Device::Meta {
                continue;
            }
            let Some(grad) = param.grad() else {
                continue;
            };
            if !grad.dtype().is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "clip_grad_value_ expects floating-point gradients, got {}",
                    grad.dtype()
                )));
            }
            if grad.numel() == 0 {
                continue;
            }
            let clamped = grad.clamp(Some(-clip_value), Some(clip_value))?;
            if grad.is_contiguous() {
                grad.copy_(&clamped)?;
            } else {
                params[idx].set_grad(Some(clamped));
            }
        }
        Ok(())
    })
}
