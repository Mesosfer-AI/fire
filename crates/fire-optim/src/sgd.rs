//! Device-resident Stochastic Gradient Descent (SGD) optimizer with optional momentum,
//! Nesterov acceleration, weight decay, and multi-group hyperparameters matching `torch.optim.SGD`.

use std::collections::BTreeMap;

use fire_tensor::{no_grad, Tensor};
use fire_types::{Device, FireError, FireResult};

use crate::param_group::{scale_tensor, OptimizerStateDict, ParamGroup};

fn validate_sgd_group(group: &ParamGroup) -> FireResult<()> {
    if !group.lr.is_finite() || group.lr < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "Sgd invalid learning rate: {}",
            group.lr
        )));
    }
    if !group.momentum.is_finite() || group.momentum < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "Sgd invalid momentum value: {}",
            group.momentum
        )));
    }
    if !group.weight_decay.is_finite() || group.weight_decay < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "Sgd invalid weight_decay value: {}",
            group.weight_decay
        )));
    }
    if group.nesterov && group.momentum <= 0.0 {
        return Err(FireError::InvalidArgument(
            "Nesterov momentum requires a positive momentum value".into(),
        ));
    }
    Ok(())
}

/// Device-resident SGD optimizer matching `torch.optim.SGD` update semantics
/// (`dampening = 0`, optional momentum, Nesterov momentum, and L2 weight decay).
pub struct Sgd {
    groups: Vec<ParamGroup>,
    velocities: Vec<Vec<Option<Tensor>>>,
    step_count: usize,
}

impl Sgd {
    /// Creates an `Sgd` optimizer over `params` (`nesterov = false`).
    pub fn new(params: Vec<Tensor>, lr: f32, momentum: f32, weight_decay: f32) -> Self {
        let n = params.len();
        let group = ParamGroup::new(params, f64::from(lr))
            .with_momentum(f64::from(momentum))
            .with_weight_decay(f64::from(weight_decay))
            .with_nesterov(false);
        Self {
            groups: vec![group],
            velocities: vec![vec![None; n]],
            step_count: 0,
        }
    }

    /// Creates an `Sgd` optimizer over `params` with explicit `nesterov` momentum configuration.
    pub fn new_with_nesterov(
        params: Vec<Tensor>,
        lr: f32,
        momentum: f32,
        weight_decay: f32,
        nesterov: bool,
    ) -> FireResult<Self> {
        let group = ParamGroup::new(params, f64::from(lr))
            .with_momentum(f64::from(momentum))
            .with_weight_decay(f64::from(weight_decay))
            .with_nesterov(nesterov);
        Self::from_groups(vec![group])
    }

    /// Creates a multi-group `Sgd` optimizer after validating every group's hyperparameters.
    pub fn from_groups(groups: Vec<ParamGroup>) -> FireResult<Self> {
        for group in &groups {
            validate_sgd_group(group)?;
        }
        let velocities = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        Ok(Self {
            groups,
            velocities,
            step_count: 0,
        })
    }

    /// Returns an immutable slice of all parameter groups.
    #[inline]
    pub fn param_groups(&self) -> &[ParamGroup] {
        &self.groups
    }

    /// Returns a mutable slice of all parameter groups.
    #[inline]
    pub fn param_groups_mut(&mut self) -> &mut [ParamGroup] {
        &mut self.groups
    }

    fn sync_state_slots(&mut self) {
        self.velocities.resize_with(self.groups.len(), Vec::new);
        for (g_idx, group) in self.groups.iter().enumerate() {
            self.velocities[g_idx].resize(group.params.len(), None);
        }
    }

    /// Executes one device-resident SGD parameter update across all parameter groups.
    pub fn step(&mut self) -> FireResult<()> {
        self.sync_state_slots();
        for group in &self.groups {
            validate_sgd_group(group)?;
        }

        no_grad(|| -> FireResult<()> {
            for (g_idx, group) in self.groups.iter().enumerate() {
                let lr = group.lr;
                let momentum = group.momentum;
                let wd = group.weight_decay;
                let nesterov = group.nesterov;

                for (p_idx, param) in group.params.iter().enumerate() {
                    if param.device() == Device::Meta {
                        continue;
                    }
                    let Some(raw_grad) = param.grad() else {
                        continue;
                    };
                    if !param.dtype().is_floating_point() || !raw_grad.dtype().is_floating_point() {
                        return Err(FireError::DTypeMismatch(format!(
                            "Sgd expects floating-point param and grad, got {} and {}",
                            param.dtype(),
                            raw_grad.dtype()
                        )));
                    }
                    if param.device() != raw_grad.device() {
                        return Err(FireError::DeviceMismatch(format!(
                            "Sgd param device {} differs from grad device {}",
                            param.device(),
                            raw_grad.device()
                        )));
                    }
                    if param.shape() != raw_grad.shape() {
                        return Err(FireError::ShapeMismatch(format!(
                            "Sgd param shape {} differs from grad shape {}",
                            param.shape(),
                            raw_grad.shape()
                        )));
                    }
                    if param.numel() == 0 {
                        continue;
                    }

                    let mut d_p = if raw_grad.dtype() == param.dtype() {
                        raw_grad.detach()
                    } else {
                        raw_grad.to_dtype(param.dtype())?.detach()
                    };

                    if wd != 0.0 {
                        d_p = d_p.add(&scale_tensor(param, wd)?)?;
                    }

                    if momentum != 0.0 {
                        let buf = match &self.velocities[g_idx][p_idx] {
                            Some(prev)
                                if prev.shape() == param.shape()
                                    && prev.dtype() == param.dtype()
                                    && prev.device() == param.device() =>
                            {
                                scale_tensor(prev, momentum)?.add(&d_p)?
                            }
                            _ => d_p.clone_tensor()?,
                        };

                        if nesterov {
                            d_p = d_p.add(&scale_tensor(&buf, momentum)?)?;
                        } else {
                            d_p = buf.clone();
                        }
                        self.velocities[g_idx][p_idx] = Some(buf);
                    }

                    let p_new = param.sub(&scale_tensor(&d_p, lr)?)?;
                    param.copy_(&p_new)?;
                }
            }
            Ok(())
        })?;

        self.step_count += 1;
        Ok(())
    }

    /// Clears gradients on all tracked parameters.
    pub fn zero_grad(&self) {
        for group in &self.groups {
            for p in &group.params {
                p.zero_grad();
            }
        }
    }

    /// Updates the learning rate on all parameter groups.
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

    /// Updates the momentum factor on all parameter groups after validation.
    pub fn set_momentum(&mut self, momentum: f64) -> FireResult<()> {
        if !momentum.is_finite() || momentum < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "Sgd invalid momentum value: {momentum}"
            )));
        }
        if momentum <= 0.0 && self.groups.iter().any(|g| g.nesterov) {
            return Err(FireError::InvalidArgument(
                "Nesterov momentum requires a positive momentum value".into(),
            ));
        }
        for group in &mut self.groups {
            group.momentum = momentum;
        }
        Ok(())
    }

    /// Total physical bytes held by allocated device-resident momentum velocity buffers.
    pub fn state_bytes(&self) -> usize {
        let mut total = 0usize;
        for group_vels in &self.velocities {
            for buf in group_vels.iter().flatten() {
                if buf.device() != Device::Meta {
                    total += buf.numel() * buf.dtype().byte_size();
                }
            }
        }
        total
    }

    /// Exports momentum buffers and group hyperparameters as an [`OptimizerStateDict`].
    pub fn state_dict(&self) -> OptimizerStateDict {
        let mut tensors = BTreeMap::new();
        let mut scalars = BTreeMap::new();

        for (g_idx, group) in self.groups.iter().enumerate() {
            scalars.insert(format!("g{g_idx}.lr"), group.lr);
            scalars.insert(format!("g{g_idx}.momentum"), group.momentum);
            scalars.insert(format!("g{g_idx}.weight_decay"), group.weight_decay);
            scalars.insert(
                format!("g{g_idx}.nesterov"),
                if group.nesterov { 1.0 } else { 0.0 },
            );

            for p_idx in 0..group.params.len() {
                if let Some(buf) = self
                    .velocities
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.momentum_buffer"), buf.detach());
                }
            }
        }

        OptimizerStateDict {
            step: self.step_count,
            tensors,
            scalars,
        }
    }

    /// Restores momentum buffers and group hyperparameters from `state`.
    pub fn load_state_dict(&mut self, state: &OptimizerStateDict) -> FireResult<()> {
        self.sync_state_slots();

        let mut next_groups = self.groups.clone();
        for (g_idx, group) in next_groups.iter_mut().enumerate() {
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.lr")) {
                group.lr = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.momentum")) {
                group.momentum = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.weight_decay")) {
                group.weight_decay = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.nesterov")) {
                group.nesterov = v != 0.0;
            }
            validate_sgd_group(group)?;
        }

        let mut next_vels = vec![Vec::new(); next_groups.len()];
        for (g_idx, group) in next_groups.iter().enumerate() {
            next_vels[g_idx].reserve(group.params.len());
            for (p_idx, param) in group.params.iter().enumerate() {
                let key = format!("g{g_idx}.p{p_idx}.momentum_buffer");
                let loaded = match state.tensors.get(&key) {
                    Some(t) => {
                        if t.shape() != param.shape() {
                            return Err(FireError::ShapeMismatch(format!(
                                "Sgd load_state_dict {key} shape {} differs from param shape {}",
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
                next_vels[g_idx].push(loaded);
            }
        }

        self.groups = next_groups;
        self.velocities = next_vels;
        self.step_count = state.step;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_momentum_updates_next_step_and_validates() -> FireResult<()> {
        // Step 1 with lr = 0.25, momentum = 0.75, g1 = 2.0:
        //   buf1 = 2.0, p1 = 10.0 - 0.25 * 2.0 = 9.5.
        // Step 2 after set_momentum(0.25) with g2 = 4.0:
        //   buf2 = 0.25 * 2.0 + 4.0 = 4.5, p2 = 9.5 - 0.25 * 4.5 = 8.375
        //   (vs 8.125 if momentum remained 0.75).
        let p = Tensor::from_f64(&[10.0], &[1], Device::Cpu)?;
        let mut opt = Sgd::new(vec![p.clone()], 0.25, 0.75, 0.0);

        p.set_grad(Some(Tensor::from_f64(&[2.0], &[1], Device::Cpu)?));
        opt.step()?;
        let p1 = p.to_f64_vec()?[0];
        assert!((p1 - 9.5).abs() < 1e-12, "step 1: got {p1}");

        opt.set_momentum(0.25)?;
        assert!((opt.param_groups()[0].momentum - 0.25).abs() < 1e-12);

        p.set_grad(Some(Tensor::from_f64(&[4.0], &[1], Device::Cpu)?));
        opt.step()?;
        let p2 = p.to_f64_vec()?[0];
        assert!((p2 - 8.375).abs() < 1e-12, "step 2: got {p2}");

        // Reject invalid values without mutating existing momentum.
        assert!(matches!(
            opt.set_momentum(-0.1),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            opt.set_momentum(f64::NAN),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            opt.set_momentum(f64::INFINITY),
            Err(FireError::InvalidArgument(_))
        ));
        assert!((opt.param_groups()[0].momentum - 0.25).abs() < 1e-12);

        // Zero momentum is allowed without Nesterov, but rejected when any group uses Nesterov.
        opt.set_momentum(0.0)?;
        assert!(opt.param_groups()[0].momentum.abs() < 1e-12);

        let p_nes = Tensor::from_f64(&[1.0], &[1], Device::Cpu)?;
        let mut nes_opt = Sgd::new_with_nesterov(vec![p_nes], 0.25, 0.75, 0.0, true)?;
        assert!(matches!(
            nes_opt.set_momentum(0.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!((nes_opt.param_groups()[0].momentum - 0.75).abs() < 1e-12);
        nes_opt.set_momentum(0.5)?;
        assert!((nes_opt.param_groups()[0].momentum - 0.5).abs() < 1e-12);
        Ok(())
    }
}
