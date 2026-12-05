//! Stochastic Gradient Descent (SGD) optimizer with optional momentum and weight decay.

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

/// SGD optimizer matching `torch.optim.SGD` update semantics (`dampening = 0`, `nesterov = false`).
pub struct Sgd {
    params: Vec<Tensor>,
    lr: f32,
    momentum: f32,
    weight_decay: f32,
    velocities: Vec<Option<Vec<f32>>>,
}

impl Sgd {
    /// Creates an `Sgd` optimizer over `params`.
    pub fn new(params: Vec<Tensor>, lr: f32, momentum: f32, weight_decay: f32) -> Self {
        let velocities = vec![None; params.len()];
        Self {
            params,
            lr,
            momentum,
            weight_decay,
            velocities,
        }
    }

    /// Executes one SGD parameter update across all parameters that hold a gradient.
    pub fn step(&mut self) -> FireResult<()> {
        let lr = self.lr;
        let momentum = self.momentum;
        let wd = self.weight_decay;

        for (param, vel_slot) in self.params.iter().zip(self.velocities.iter_mut()) {
            if param.device() == Device::Meta {
                continue;
            }
            let Some(grad) = param.grad() else {
                continue;
            };
            if param.dtype() != DType::F32 || grad.dtype() != DType::F32 {
                return Err(FireError::DTypeMismatch(format!(
                    "Sgd expects F32 param and grad, got {} and {}",
                    param.dtype(),
                    grad.dtype()
                )));
            }

            fire_tensor::record_host_fallback(param.device());
            let mut p_vals = param.to_f32_vec()?;
            let g_vals = grad.to_f32_vec()?;
            if p_vals.len() != g_vals.len() {
                return Err(FireError::ShapeMismatch(format!(
                    "Sgd param numel {} differs from grad numel {}",
                    p_vals.len(),
                    g_vals.len()
                )));
            }

            if momentum != 0.0 {
                match vel_slot {
                    Some(buf) if buf.len() == p_vals.len() => {
                        for ((p, &g), v) in p_vals.iter_mut().zip(g_vals.iter()).zip(buf.iter_mut())
                        {
                            let d_p = if wd != 0.0 { g + wd * *p } else { g };
                            *v = momentum * *v + d_p;
                            *p -= lr * *v;
                        }
                    }
                    _ => {
                        let mut buf = Vec::with_capacity(p_vals.len());
                        for (p, &g) in p_vals.iter_mut().zip(g_vals.iter()) {
                            let d_p = if wd != 0.0 { g + wd * *p } else { g };
                            buf.push(d_p);
                            *p -= lr * d_p;
                        }
                        *vel_slot = Some(buf);
                    }
                }
            } else {
                for (p, &g) in p_vals.iter_mut().zip(g_vals.iter()) {
                    let d_p = if wd != 0.0 { g + wd * *p } else { g };
                    *p -= lr * d_p;
                }
            }

            param.copy_from_f32_(&p_vals)?;
        }

        Ok(())
    }

    /// Clears gradients on all tracked parameters.
    pub fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }

    /// Updates the learning rate.
    #[inline]
    pub fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }

    /// Current learning rate.
    #[inline]
    pub fn lr(&self) -> f32 {
        self.lr
    }

    /// Total bytes held by momentum velocity buffers.
    pub fn state_bytes(&self) -> usize {
        self.velocities
            .iter()
            .filter_map(Option::as_ref)
            .map(|v| v.len() * std::mem::size_of::<f32>())
            .sum()
    }
}
