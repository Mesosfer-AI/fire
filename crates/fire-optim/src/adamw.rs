//! Decoupled weight-decay AdamW optimizer matching `torch.optim.AdamW` semantics
//! with device-resident first/second moment buffers and zero host-CPU fallbacks.

use std::collections::BTreeMap;

use fire_tensor::{no_grad, Tensor};
use fire_types::{Device, FireError, FireResult};

use crate::param_group::{scalar_like, scale_tensor, OptimizerStateDict, ParamGroup};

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

fn validate_adamw_group(group: &ParamGroup) -> FireResult<()> {
    if !group.lr.is_finite() || group.lr < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "AdamW invalid learning rate: {}",
            group.lr
        )));
    }
    if !group.eps.is_finite() || group.eps < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "AdamW invalid epsilon value: {}",
            group.eps
        )));
    }
    if !group.beta1.is_finite() || !(0.0..1.0).contains(&group.beta1) {
        return Err(FireError::InvalidArgument(format!(
            "AdamW invalid beta1 value: {} (expected in [0.0, 1.0))",
            group.beta1
        )));
    }
    if !group.beta2.is_finite() || !(0.0..1.0).contains(&group.beta2) {
        return Err(FireError::InvalidArgument(format!(
            "AdamW invalid beta2 value: {} (expected in [0.0, 1.0))",
            group.beta2
        )));
    }
    if !group.weight_decay.is_finite() || group.weight_decay < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "AdamW invalid weight_decay value: {}",
            group.weight_decay
        )));
    }
    Ok(())
}

/// Device-resident AdamW optimizer with decoupled weight decay, multi-group hyperparameters,
/// and exact PyTorch `torch.optim.AdamW` bias correction across `F32`, `F64`, `F16`, and `BF16`.
pub struct AdamW {
    groups: Vec<ParamGroup>,
    steps: Vec<Vec<u64>>,
    m: Vec<Vec<Option<Tensor>>>,
    v: Vec<Vec<Option<Tensor>>>,
}

impl AdamW {
    /// Initializes an `AdamW` optimizer over `params` with configuration `cfg`.
    ///
    /// First and second moment buffers are lazily allocated on each parameter's device
    /// on the first step where that parameter holds a gradient (`0 B` on `Device::Meta`).
    pub fn new(params: Vec<Tensor>, cfg: AdamWConfig) -> Self {
        let n = params.len();
        let group = ParamGroup {
            params,
            lr: f64::from(cfg.lr),
            weight_decay: f64::from(cfg.weight_decay),
            beta1: f64::from(cfg.beta1),
            beta2: f64::from(cfg.beta2),
            eps: f64::from(cfg.eps),
            momentum: 0.0,
            nesterov: false,
        };
        Self {
            groups: vec![group],
            steps: vec![vec![0; n]],
            m: vec![vec![None; n]],
            v: vec![vec![None; n]],
        }
    }

    /// Initializes a multi-group `AdamW` optimizer after validating every group's hyperparameters.
    pub fn from_groups(groups: Vec<ParamGroup>) -> FireResult<Self> {
        for group in &groups {
            validate_adamw_group(group)?;
        }
        let steps = groups.iter().map(|g| vec![0u64; g.params.len()]).collect();
        let m = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        let v = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        Ok(Self {
            groups,
            steps,
            m,
            v,
        })
    }

    /// Returns an immutable slice of all parameter groups.
    #[inline]
    pub fn param_groups(&self) -> &[ParamGroup] {
        &self.groups
    }

    /// Returns a mutable slice of all parameter groups (e.g. for dynamic LR / WD scheduling).
    #[inline]
    pub fn param_groups_mut(&mut self) -> &mut [ParamGroup] {
        &mut self.groups
    }

    fn sync_state_slots(&mut self) {
        self.steps.resize_with(self.groups.len(), Vec::new);
        self.m.resize_with(self.groups.len(), Vec::new);
        self.v.resize_with(self.groups.len(), Vec::new);
        for (g_idx, group) in self.groups.iter().enumerate() {
            let n = group.params.len();
            self.steps[g_idx].resize(n, 0);
            self.m[g_idx].resize(n, None);
            self.v[g_idx].resize(n, None);
        }
    }

    /// Performs one decoupled device-resident AdamW step across all parameter groups.
    pub fn step(&mut self) -> FireResult<()> {
        self.sync_state_slots();
        for group in &self.groups {
            validate_adamw_group(group)?;
        }

        no_grad(|| -> FireResult<()> {
            for (g_idx, group) in self.groups.iter().enumerate() {
                let lr = group.lr;
                let wd = group.weight_decay;
                let b1 = group.beta1;
                let b2 = group.beta2;
                let eps = group.eps;
                let one_minus_b1 = 1.0 - b1;
                let one_minus_b2 = 1.0 - b2;
                let apply_wd = wd != 0.0;
                let wd_factor = 1.0 - lr * wd;

                for (p_idx, param) in group.params.iter().enumerate() {
                    if param.device() == Device::Meta {
                        continue;
                    }
                    let Some(raw_grad) = param.grad() else {
                        continue;
                    };
                    if !param.dtype().is_floating_point() || !raw_grad.dtype().is_floating_point() {
                        return Err(FireError::DTypeMismatch(format!(
                            "AdamW expects floating-point param and grad, got {} and {}",
                            param.dtype(),
                            raw_grad.dtype()
                        )));
                    }
                    if param.device() != raw_grad.device() {
                        return Err(FireError::DeviceMismatch(format!(
                            "AdamW param device {} differs from grad device {}",
                            param.device(),
                            raw_grad.device()
                        )));
                    }
                    if param.shape() != raw_grad.shape() {
                        return Err(FireError::ShapeMismatch(format!(
                            "AdamW param shape {} differs from grad shape {}",
                            param.shape(),
                            raw_grad.shape()
                        )));
                    }

                    let grad = if raw_grad.dtype() == param.dtype() {
                        raw_grad.detach()
                    } else {
                        raw_grad.to_dtype(param.dtype())?.detach()
                    };

                    if param.numel() == 0 {
                        self.steps[g_idx][p_idx] += 1;
                        continue;
                    }

                    let need_init = match (&self.m[g_idx][p_idx], &self.v[g_idx][p_idx]) {
                        (Some(mt), Some(vt)) => {
                            mt.shape() != param.shape()
                                || mt.dtype() != param.dtype()
                                || mt.device() != param.device()
                                || vt.shape() != param.shape()
                                || vt.dtype() != param.dtype()
                                || vt.device() != param.device()
                        }
                        _ => true,
                    };
                    if need_init {
                        self.m[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                        self.v[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                    }

                    self.steps[g_idx][p_idx] += 1;
                    let step_f = self.steps[g_idx][p_idx] as f64;

                    let p_decayed = if apply_wd {
                        scale_tensor(param, wd_factor)?
                    } else {
                        param.detach()
                    };

                    let m_prev = self.m[g_idx][p_idx]
                        .as_ref()
                        .ok_or_else(|| FireError::BackendError("Missing AdamW m state".into()))?;
                    let v_prev = self.v[g_idx][p_idx]
                        .as_ref()
                        .ok_or_else(|| FireError::BackendError("Missing AdamW v state".into()))?;

                    let m_new =
                        scale_tensor(m_prev, b1)?.add(&scale_tensor(&grad, one_minus_b1)?)?;
                    let g_sq = grad.mul(&grad)?;
                    let v_new =
                        scale_tensor(v_prev, b2)?.add(&scale_tensor(&g_sq, one_minus_b2)?)?;

                    let bc1 = 1.0 - b1.powf(step_f);
                    let bc2 = 1.0 - b2.powf(step_f);
                    let bc2_sqrt = bc2.sqrt();
                    let step_size = lr / bc1;

                    let v_sqrt = v_new.sqrt()?;
                    let bc2_sqrt_t = scalar_like(bc2_sqrt, &v_sqrt)?;
                    let eps_t = scalar_like(eps, &v_sqrt)?;
                    let denom = v_sqrt.div(&bc2_sqrt_t)?.add(&eps_t)?;

                    let update = scale_tensor(&m_new.div(&denom)?, step_size)?;
                    let p_final = p_decayed.sub(&update)?;
                    param.copy_(&p_final)?;

                    self.m[g_idx][p_idx] = Some(m_new);
                    self.v[g_idx][p_idx] = Some(v_new);
                }
            }
            Ok(())
        })
    }

    /// Clears gradients on all tracked parameters (releasing grad buffers to `None`).
    pub fn zero_grad(&self) {
        for group in &self.groups {
            for p in &group.params {
                p.zero_grad();
            }
        }
    }

    /// Total physical bytes consumed by allocated device-resident first and second moment buffers.
    pub fn state_bytes(&self) -> usize {
        let mut total = 0usize;
        for (m_group, v_group) in self.m.iter().zip(self.v.iter()) {
            for (m_slot, v_slot) in m_group.iter().zip(v_group.iter()) {
                if let Some(t) = m_slot {
                    if t.device() != Device::Meta {
                        total += t.numel() * t.dtype().byte_size();
                    }
                }
                if let Some(t) = v_slot {
                    if t.device() != Device::Meta {
                        total += t.numel() * t.dtype().byte_size();
                    }
                }
            }
        }
        total
    }

    /// Updates the learning rate on all parameter groups (e.g. from [`crate::WarmupCosineScheduler`]).
    #[inline]
    pub fn set_lr(&mut self, lr: f32) {
        let lr64 = f64::from(lr);
        for group in &mut self.groups {
            group.lr = lr64;
        }
    }

    /// Current learning rate of the first parameter group (`0.0` if no groups exist).
    #[inline]
    pub fn lr(&self) -> f32 {
        self.groups.first().map_or(0.0, |g| g.lr as f32)
    }

    /// Updates the first-moment decay `beta1` on all parameter groups after validation.
    pub fn set_beta1(&mut self, beta1: f64) -> FireResult<()> {
        if !beta1.is_finite() || !(0.0..1.0).contains(&beta1) {
            return Err(FireError::InvalidArgument(format!(
                "AdamW invalid beta1 value: {beta1} (expected in [0.0, 1.0))"
            )));
        }
        for group in &mut self.groups {
            group.beta1 = beta1;
        }
        Ok(())
    }

    /// Exports optimizer moments, per-parameter steps, and group hyperparameters as an
    /// [`OptimizerStateDict`].
    pub fn state_dict(&self) -> OptimizerStateDict {
        let mut tensors = BTreeMap::new();
        let mut scalars = BTreeMap::new();
        let mut max_step = 0usize;

        for (g_idx, group) in self.groups.iter().enumerate() {
            scalars.insert(format!("g{g_idx}.lr"), group.lr);
            scalars.insert(format!("g{g_idx}.weight_decay"), group.weight_decay);
            scalars.insert(format!("g{g_idx}.beta1"), group.beta1);
            scalars.insert(format!("g{g_idx}.beta2"), group.beta2);
            scalars.insert(format!("g{g_idx}.eps"), group.eps);

            for p_idx in 0..group.params.len() {
                let s = self
                    .steps
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .copied()
                    .unwrap_or(0);
                max_step = max_step.max(s as usize);
                scalars.insert(format!("g{g_idx}.p{p_idx}.step"), s as f64);

                if let Some(mt) = self
                    .m
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.exp_avg"), mt.detach());
                }
                if let Some(vt) = self
                    .v
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.exp_avg_sq"), vt.detach());
                }
            }
        }

        OptimizerStateDict {
            step: max_step,
            tensors,
            scalars,
        }
    }

    /// Restores optimizer moments, per-parameter steps, and group hyperparameters from `state`.
    pub fn load_state_dict(&mut self, state: &OptimizerStateDict) -> FireResult<()> {
        self.sync_state_slots();

        // Validate updated hyperparameters before mutating state.
        let mut next_groups = self.groups.clone();
        for (g_idx, group) in next_groups.iter_mut().enumerate() {
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.lr")) {
                group.lr = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.weight_decay")) {
                group.weight_decay = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.beta1")) {
                group.beta1 = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.beta2")) {
                group.beta2 = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.eps")) {
                group.eps = v;
            }
            validate_adamw_group(group)?;
        }

        let mut next_steps = vec![Vec::new(); next_groups.len()];
        let mut next_m = vec![Vec::new(); next_groups.len()];
        let mut next_v = vec![Vec::new(); next_groups.len()];

        for (g_idx, group) in next_groups.iter().enumerate() {
            next_steps[g_idx].reserve(group.params.len());
            next_m[g_idx].reserve(group.params.len());
            next_v[g_idx].reserve(group.params.len());

            for (p_idx, param) in group.params.iter().enumerate() {
                let m_key = format!("g{g_idx}.p{p_idx}.exp_avg");
                let v_key = format!("g{g_idx}.p{p_idx}.exp_avg_sq");
                let step_key = format!("g{g_idx}.p{p_idx}.step");

                let loaded_m = match state.tensors.get(&m_key) {
                    Some(t) => {
                        if t.shape() != param.shape() {
                            return Err(FireError::ShapeMismatch(format!(
                                "AdamW load_state_dict {m_key} shape {} differs from param shape {}",
                                t.shape(),
                                param.shape()
                            )));
                        }
                        if param.device() == Device::Meta {
                            None
                        } else {
                            let placed = no_grad(|| -> FireResult<Tensor> {
                                t.detach()
                                    .to_device(param.device())?
                                    .to_dtype(param.dtype())?
                                    .clone_tensor()
                            })?;
                            Some(placed)
                        }
                    }
                    None => None,
                };

                let loaded_v = match state.tensors.get(&v_key) {
                    Some(t) => {
                        if t.shape() != param.shape() {
                            return Err(FireError::ShapeMismatch(format!(
                                "AdamW load_state_dict {v_key} shape {} differs from param shape {}",
                                t.shape(),
                                param.shape()
                            )));
                        }
                        if param.device() == Device::Meta {
                            None
                        } else {
                            let placed = no_grad(|| -> FireResult<Tensor> {
                                t.detach()
                                    .to_device(param.device())?
                                    .to_dtype(param.dtype())?
                                    .clone_tensor()
                            })?;
                            Some(placed)
                        }
                    }
                    None => None,
                };

                let step_val = if let Some(&s) = state.scalars.get(&step_key) {
                    if !s.is_finite() || s < 0.0 {
                        return Err(FireError::InvalidArgument(format!(
                            "AdamW load_state_dict invalid step {s} for {step_key}"
                        )));
                    }
                    s.round() as u64
                } else if loaded_m.is_some() || loaded_v.is_some() {
                    state.step as u64
                } else {
                    0
                };

                next_steps[g_idx].push(step_val);
                next_m[g_idx].push(loaded_m);
                next_v[g_idx].push(loaded_v);
            }
        }

        self.groups = next_groups;
        self.steps = next_steps;
        self.m = next_m;
        self.v = next_v;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_beta1_updates_next_step_and_validates() -> FireResult<()> {
        // Step 1 (lr=0.25, beta1=0.5, beta2=0.75, eps=0.0, wd=0.0, g1=2.0):
        //   m1 = 1.0, v1 = 1.0, bc1 = 0.5, bc2 = 0.25, denom = 2.0,
        //   update = (1.0 / 2.0) * (0.25 / 0.5) = 0.25 -> p1 = 3.75.
        // Step 2 after set_beta1(0.25) with g2 = -2.0:
        //   m2 = 0.25 * 1.0 + 0.75 * (-2.0) = -1.25, v2 = 1.75,
        //   bc1 = 1 - 0.25^2 = 0.9375, bc2 = 1 - 0.75^2 = 0.4375, denom = 2.0,
        //   update = (-1.25 / 2.0) * (0.25 / 0.9375) = -1/6 -> p2 = 3.75 + 1/6
        //   (vs 3.75 + 1/12 if beta1 remained 0.5).
        let p = Tensor::from_f64(&[4.0], &[1], Device::Cpu)?;
        let cfg = AdamWConfig {
            lr: 0.25,
            beta1: 0.5,
            beta2: 0.75,
            eps: 0.0,
            weight_decay: 0.0,
        };
        let mut opt = AdamW::new(vec![p.clone()], cfg);

        p.set_grad(Some(Tensor::from_f64(&[2.0], &[1], Device::Cpu)?));
        opt.step()?;
        let p1 = p.to_f64_vec()?[0];
        assert!((p1 - 3.75).abs() < 1e-12, "step 1: got {p1}");

        opt.set_beta1(0.25)?;
        assert!((opt.param_groups()[0].beta1 - 0.25).abs() < 1e-12);

        p.set_grad(Some(Tensor::from_f64(&[-2.0], &[1], Device::Cpu)?));
        opt.step()?;
        let p2 = p.to_f64_vec()?[0];
        let expected_p2 = 3.75 + 1.0 / 6.0;
        assert!(
            (p2 - expected_p2).abs() < 1e-12,
            "step 2: got {p2}, expected {expected_p2}"
        );

        // Reject out-of-range and non-finite beta1 values without mutating existing beta1.
        for bad in [-0.01, 1.0, 1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                matches!(opt.set_beta1(bad), Err(FireError::InvalidArgument(_))),
                "expected InvalidArgument for beta1={bad}"
            );
        }
        assert!((opt.param_groups()[0].beta1 - 0.25).abs() < 1e-12);

        // Lower boundary beta1 == 0.0 is valid.
        opt.set_beta1(0.0)?;
        assert!(opt.param_groups()[0].beta1.abs() < 1e-12);
        Ok(())
    }
}
