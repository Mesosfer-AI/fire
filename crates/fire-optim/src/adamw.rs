//! Decoupled weight-decay AdamW optimizer matching `torch.optim.AdamW` semantics.

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

/// Hyperparameters for [`AdamW`] and [`crate::AdamW8bit`].
#[derive(Debug, Clone, Copy)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 1e-2,
        }
    }
}

struct ParamState {
    step: u64,
    m: Vec<f32>,
    v: Vec<f32>,
}

/// Standard FP32 AdamW optimizer with decoupled weight decay and exact PyTorch bias correction.
pub struct AdamW {
    params: Vec<Tensor>,
    states: Vec<ParamState>,
    cfg: AdamWConfig,
}

impl AdamW {
    /// Initializes an `AdamW` optimizer over `params` with configuration `cfg`.
    ///
    /// Allocates zeroed FP32 first/second moment buffers for non-Meta parameters (`0 B` on Meta).
    pub fn new(params: Vec<Tensor>, cfg: AdamWConfig) -> Self {
        let states = params
            .iter()
            .map(|p| {
                let n = if p.device() == Device::Meta {
                    0
                } else {
                    p.numel()
                };
                ParamState {
                    step: 0,
                    m: vec![0.0f32; n],
                    v: vec![0.0f32; n],
                }
            })
            .collect();
        Self {
            params,
            states,
            cfg,
        }
    }

    /// Performs one decoupled AdamW step across all parameters that currently hold a gradient.
    pub fn step(&mut self) -> FireResult<()> {
        let b1 = f64::from(self.cfg.beta1);
        let b2 = f64::from(self.cfg.beta2);
        let lr = f64::from(self.cfg.lr);
        let wd = f64::from(self.cfg.weight_decay);
        let beta1 = self.cfg.beta1;
        let beta2 = self.cfg.beta2;
        let one_minus_b1 = (1.0 - b1) as f32;
        let one_minus_b2 = (1.0 - b2) as f32;
        let wd_factor = (1.0 - lr * wd) as f32;
        let eps = self.cfg.eps;

        for (param, state) in self.params.iter().zip(self.states.iter_mut()) {
            if param.device() == Device::Meta {
                continue;
            }
            let Some(grad) = param.grad() else {
                continue;
            };
            if param.dtype() != DType::F32 || grad.dtype() != DType::F32 {
                return Err(FireError::DTypeMismatch(format!(
                    "AdamW expects F32 param and grad, got {} and {}",
                    param.dtype(),
                    grad.dtype()
                )));
            }

            fire_tensor::record_host_fallback(param.device());
            let mut p_vals = param.to_f32_vec()?;
            let g_vals = grad.to_f32_vec()?;
            if p_vals.len() != g_vals.len() {
                return Err(FireError::ShapeMismatch(format!(
                    "AdamW param numel {} differs from grad numel {}",
                    p_vals.len(),
                    g_vals.len()
                )));
            }
            if state.m.len() != p_vals.len() {
                state.m.resize(p_vals.len(), 0.0);
                state.v.resize(p_vals.len(), 0.0);
            }

            state.step += 1;
            let bc1 = 1.0 - b1.powf(state.step as f64);
            let bc2 = 1.0 - b2.powf(state.step as f64);
            let step_size = (lr / bc1) as f32;
            let bc2_sqrt = bc2.sqrt() as f32;
            let apply_wd = self.cfg.weight_decay != 0.0;

            for ((p, &g), (m_slot, v_slot)) in p_vals
                .iter_mut()
                .zip(g_vals.iter())
                .zip(state.m.iter_mut().zip(state.v.iter_mut()))
            {
                if apply_wd {
                    *p *= wd_factor;
                }
                let m = beta1 * *m_slot + one_minus_b1 * g;
                let v = beta2 * *v_slot + one_minus_b2 * (g * g);
                *m_slot = m;
                *v_slot = v;
                let denom = v.sqrt() / bc2_sqrt + eps;
                *p -= step_size * (m / denom);
            }

            param.copy_from_f32_(&p_vals)?;
        }

        Ok(())
    }

    /// Clears gradients on all tracked parameters (releasing grad buffers to `None`).
    pub fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }

    /// Total memory in bytes consumed by FP32 first and second moment state buffers.
    pub fn state_bytes(&self) -> usize {
        self.states
            .iter()
            .map(|s| (s.m.len() + s.v.len()) * std::mem::size_of::<f32>())
            .sum()
    }

    /// Updates the optimizer learning rate (e.g. from [`crate::WarmupCosineScheduler`]).
    #[inline]
    pub fn set_lr(&mut self, lr: f32) {
        self.cfg.lr = lr;
    }

    /// Current learning rate.
    #[inline]
    pub fn lr(&self) -> f32 {
        self.cfg.lr
    }
}
