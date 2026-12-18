//! Decoupled weight-decay AdamW optimizer matching `torch.optim.AdamW` semantics
//! with device-resident first/second moment buffers and zero host-CPU fallbacks.

use std::collections::BTreeMap;

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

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

fn is_dense_packed(t: &Tensor) -> bool {
    t.is_contiguous() && t.storage_offset() == 0 && t.storage_numel() == t.numel()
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
        self.step_scaled(1.0)
    }

    /// Performs one decoupled device-resident AdamW step with fused gradient scaling `grad_scale`.
    ///
    /// Dense CUDA FP32 parameters are dispatched in batched multi-tensor kernel launches; all
    /// other devices, dtypes, and aliased fallback paths use the general per-parameter update.
    pub fn step_scaled(&mut self, grad_scale: f32) -> FireResult<()> {
        if !grad_scale.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "AdamW invalid grad_scale value: {grad_scale}"
            )));
        }
        self.sync_state_slots();
        for group in &self.groups {
            validate_adamw_group(group)?;
        }

        let mut active_grads: Vec<(usize, usize, Tensor)> = Vec::new();
        for (g_idx, group) in self.groups.iter().enumerate() {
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
                active_grads.push((g_idx, p_idx, raw_grad));
            }
        }

        no_grad(|| -> FireResult<()> {
            struct CudaBatchItem {
                g_idx: usize,
                p_idx: usize,
                packed_grad: Tensor,
                raw_grad: Tensor,
                next_step: u64,
                coeffs: [f32; 7],
            }

            let mut cuda_batches: BTreeMap<usize, Vec<CudaBatchItem>> = BTreeMap::new();
            let mut general_items: Vec<(usize, usize, Tensor)> = Vec::new();

            for (g_idx, p_idx, raw_grad) in active_grads {
                let param = &self.groups[g_idx].params[p_idx];
                if let Device::Cuda(ord) = param.device() {
                    if param.dtype() == DType::F32
                        && raw_grad.dtype() == DType::F32
                        && param.numel() > 0
                        && is_dense_packed(param)
                    {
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
                        let m_ref = self.m[g_idx][p_idx].as_ref().ok_or_else(|| {
                            FireError::BackendError("Missing AdamW m state".into())
                        })?;
                        let v_ref = self.v[g_idx][p_idx].as_ref().ok_or_else(|| {
                            FireError::BackendError("Missing AdamW v state".into())
                        })?;
                        let grad_sid = raw_grad.storage_id();
                        let aliases_target = grad_sid == param.storage_id()
                            || grad_sid == m_ref.storage_id()
                            || grad_sid == v_ref.storage_id();
                        let packed_grad = if is_dense_packed(&raw_grad) || aliases_target {
                            raw_grad.detach()
                        } else {
                            raw_grad.detach().contiguous()?
                        };

                        let next_step = self.steps[g_idx][p_idx] + 1;
                        let step_f = next_step as f64;
                        let group = &self.groups[g_idx];
                        let lr = group.lr;
                        let wd = group.weight_decay;
                        let b1 = group.beta1;
                        let b2 = group.beta2;
                        let eps = group.eps;
                        let coeffs = [
                            (1.0 - lr * wd) as f32,
                            (1.0 - b1) as f32,
                            (1.0 - b2) as f32,
                            (1.0 - b2.powf(step_f)) as f32,
                            eps as f32,
                            (-(lr / (1.0 - b1.powf(step_f)))) as f32,
                            grad_scale,
                        ];
                        cuda_batches.entry(ord).or_default().push(CudaBatchItem {
                            g_idx,
                            p_idx,
                            packed_grad,
                            raw_grad,
                            next_step,
                            coeffs,
                        });
                        continue;
                    }
                }
                general_items.push((g_idx, p_idx, raw_grad));
            }

            for (_ord, batch) in cuda_batches {
                let applied = {
                    let mut refs: Vec<(&Tensor, &Tensor, &Tensor, &Tensor, [f32; 7])> =
                        Vec::with_capacity(batch.len());
                    for item in &batch {
                        let param = &self.groups[item.g_idx].params[item.p_idx];
                        let m_ref = self.m[item.g_idx][item.p_idx].as_ref().ok_or_else(|| {
                            FireError::BackendError("Missing AdamW m state".into())
                        })?;
                        let v_ref = self.v[item.g_idx][item.p_idx].as_ref().ok_or_else(|| {
                            FireError::BackendError("Missing AdamW v state".into())
                        })?;
                        refs.push((param, &item.packed_grad, m_ref, v_ref, item.coeffs));
                    }
                    Tensor::try_adamw_f32_multi_cuda_(&refs)?
                };
                if applied {
                    for item in batch {
                        self.steps[item.g_idx][item.p_idx] = item.next_step;
                    }
                } else {
                    for item in batch {
                        general_items.push((item.g_idx, item.p_idx, item.raw_grad));
                    }
                }
            }

            for (g_idx, p_idx, raw_grad) in general_items {
                let group = &self.groups[g_idx];
                let lr = group.lr;
                let wd = group.weight_decay;
                let b1 = group.beta1;
                let b2 = group.beta2;
                let eps = group.eps;
                let one_minus_b1 = 1.0 - b1;
                let one_minus_b2 = 1.0 - b2;
                let apply_wd = wd != 0.0;
                let wd_factor = 1.0 - lr * wd;
                let param = &group.params[p_idx];

                let grad = if raw_grad.dtype() == param.dtype() {
                    raw_grad.detach()
                } else {
                    raw_grad.to_dtype(param.dtype())?.detach()
                };

                if param.numel() == 0 {
                    self.steps[g_idx][p_idx] += 1;
                    continue;
                }

                let grad = if grad_scale != 1.0 {
                    scale_tensor(&grad, f64::from(grad_scale))?
                } else {
                    grad
                };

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

                let m_new = scale_tensor(m_prev, b1)?.add(&scale_tensor(&grad, one_minus_b1)?)?;
                let g_sq = grad.mul(&grad)?;
                let v_new = scale_tensor(v_prev, b2)?.add(&scale_tensor(&g_sq, one_minus_b2)?)?;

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
            Ok(())
        })
    }

    /// Exports `(step, exp_avg, exp_avg_sq)` for one parameter slot, returning detached cloned
    /// moment tensors when present.
    pub fn get_param_state(
        &self,
        group_idx: usize,
        param_idx: usize,
    ) -> FireResult<(u64, Option<Tensor>, Option<Tensor>)> {
        let group = self.groups.get(group_idx).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "AdamW::get_param_state: group_idx {group_idx} out of bounds for {} groups",
                self.groups.len()
            ))
        })?;
        if param_idx >= group.params.len() {
            return Err(FireError::OutOfBounds(format!(
                "AdamW::get_param_state: param_idx {param_idx} out of bounds for {} params in group {group_idx}",
                group.params.len()
            )));
        }
        let step = self
            .steps
            .get(group_idx)
            .and_then(|v| v.get(param_idx))
            .copied()
            .unwrap_or(0);
        let exp_avg = self
            .m
            .get(group_idx)
            .and_then(|v| v.get(param_idx))
            .and_then(Option::as_ref)
            .map(|t| no_grad(|| t.detach().clone_tensor()))
            .transpose()?;
        let exp_avg_sq = self
            .v
            .get(group_idx)
            .and_then(|v| v.get(param_idx))
            .and_then(Option::as_ref)
            .map(|t| no_grad(|| t.detach().clone_tensor()))
            .transpose()?;
        Ok((step, exp_avg, exp_avg_sq))
    }

    /// Restores the step count, optional moment buffers, and group hyperparameters for one
    /// parameter slot after validating `cfg` and tensor shapes.
    pub fn set_param_state(
        &mut self,
        group_idx: usize,
        param_idx: usize,
        step: u64,
        exp_avg: Option<Tensor>,
        exp_avg_sq: Option<Tensor>,
        cfg: AdamWConfig,
    ) -> FireResult<()> {
        self.sync_state_slots();
        let group = self.groups.get(group_idx).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "AdamW::set_param_state: group_idx {group_idx} out of bounds for {} groups",
                self.groups.len()
            ))
        })?;
        let param = group.params.get(param_idx).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "AdamW::set_param_state: param_idx {param_idx} out of bounds for {} params in group {group_idx}",
                group.params.len()
            ))
        })?;
        let mut candidate_group = group.clone();
        candidate_group.lr = f64::from(cfg.lr);
        candidate_group.beta1 = f64::from(cfg.beta1);
        candidate_group.beta2 = f64::from(cfg.beta2);
        candidate_group.eps = f64::from(cfg.eps);
        candidate_group.weight_decay = f64::from(cfg.weight_decay);
        validate_adamw_group(&candidate_group)?;

        let place = |tensor: Option<Tensor>, label: &str| -> FireResult<Option<Tensor>> {
            let Some(t) = tensor else {
                return Ok(None);
            };
            if t.shape() != param.shape() {
                return Err(FireError::ShapeMismatch(format!(
                    "AdamW::set_param_state {label} shape {} differs from param shape {}",
                    t.shape(),
                    param.shape()
                )));
            }
            if param.device() == Device::Meta {
                return Ok(None);
            }
            let placed = no_grad(|| -> FireResult<Tensor> {
                t.detach()
                    .to_device(param.device())?
                    .to_dtype(param.dtype())?
                    .clone_tensor()
            })?;
            Ok(Some(placed))
        };

        let next_m = place(exp_avg, "exp_avg")?;
        let next_v = place(exp_avg_sq, "exp_avg_sq")?;

        self.groups[group_idx].lr = candidate_group.lr;
        self.groups[group_idx].beta1 = candidate_group.beta1;
        self.groups[group_idx].beta2 = candidate_group.beta2;
        self.groups[group_idx].eps = candidate_group.eps;
        self.groups[group_idx].weight_decay = candidate_group.weight_decay;
        self.steps[group_idx][param_idx] = step;
        self.m[group_idx][param_idx] = next_m;
        self.v[group_idx][param_idx] = next_v;
        Ok(())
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

    #[test]
    fn step_scaled_matches_prescaled_grad_and_rejects_nonfinite() -> FireResult<()> {
        let cfg = AdamWConfig {
            lr: 0.05,
            beta1: 0.9,
            beta2: 0.99,
            eps: 1e-8,
            weight_decay: 0.01,
        };
        let p_scaled = Tensor::from_f32(&[1.0, -2.0, 3.5], &[3], Device::Cpu)?;
        let p_ref = Tensor::from_f32(&[1.0, -2.0, 3.5], &[3], Device::Cpu)?;
        let mut opt_scaled = AdamW::new(vec![p_scaled.clone()], cfg);
        let mut opt_ref = AdamW::new(vec![p_ref.clone()], cfg);

        p_scaled.set_grad(Some(Tensor::from_f32(
            &[8.0, -4.0, 12.0],
            &[3],
            Device::Cpu,
        )?));
        p_ref.set_grad(Some(Tensor::from_f32(
            &[2.0, -1.0, 3.0],
            &[3],
            Device::Cpu,
        )?));

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                opt_scaled.step_scaled(bad),
                Err(FireError::InvalidArgument(_))
            ));
        }
        assert_eq!(p_scaled.to_f32_vec()?, vec![1.0, -2.0, 3.5]);

        opt_scaled.step_scaled(0.25)?;
        opt_ref.step()?;
        for (a, b) in p_scaled
            .to_f32_vec()?
            .iter()
            .zip(p_ref.to_f32_vec()?.iter())
        {
            assert!((a - b).abs() < 1e-6, "mismatch {a} vs {b}");
        }
        Ok(())
    }

    #[test]
    fn get_and_set_param_state_roundtrip_and_validation() -> FireResult<()> {
        let p = Tensor::from_f32(&[2.0, -1.0], &[2], Device::Cpu)?;
        let cfg = AdamWConfig {
            lr: 0.1,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        };
        let mut opt = AdamW::new(vec![p.clone()], cfg);

        // Before first step, moments are None and step is 0.
        let (s0, m0, v0) = opt.get_param_state(0, 0)?;
        assert_eq!(s0, 0);
        assert!(m0.is_none());
        assert!(v0.is_none());

        // Out-of-bounds indices are rejected cleanly.
        assert!(matches!(
            opt.get_param_state(1, 0),
            Err(FireError::OutOfBounds(_))
        ));
        assert!(matches!(
            opt.get_param_state(0, 1),
            Err(FireError::OutOfBounds(_))
        ));

        p.set_grad(Some(Tensor::from_f32(&[0.5, -0.25], &[2], Device::Cpu)?));
        opt.step()?;
        let (s1, m1, v1) = opt.get_param_state(0, 0)?;
        assert_eq!(s1, 1);
        let m1_t = m1.expect("m1");
        let v1_t = v1.expect("v1");
        let m1_vals = m1_t.to_f32_vec()?;
        let v1_vals = v1_t.to_f32_vec()?;

        // Returned tensors are detached clones; subsequent steps do not mutate exported snapshots.
        opt.step()?;
        assert_eq!(m1_t.to_f32_vec()?, m1_vals);
        assert_eq!(v1_t.to_f32_vec()?, v1_vals);

        // Restore into a fresh optimizer (including dtype cast from F64 -> F32).
        let p2 = Tensor::from_f32(&[2.0, -1.0], &[2], Device::Cpu)?;
        let mut opt2 = AdamW::new(vec![p2], cfg);
        let m_f64 = m1_t.to_dtype(DType::F64)?;
        let v_f64 = v1_t.to_dtype(DType::F64)?;
        let updated_cfg = AdamWConfig {
            lr: 0.02,
            beta1: 0.8,
            beta2: 0.95,
            eps: 1e-6,
            weight_decay: 0.05,
        };
        opt2.set_param_state(0, 0, 5, Some(m_f64), Some(v_f64), updated_cfg)?;
        let (s2, m2, v2) = opt2.get_param_state(0, 0)?;
        assert_eq!(s2, 5);
        assert_eq!(m2.as_ref().expect("m2").dtype(), DType::F32);
        assert_eq!(v2.as_ref().expect("v2").dtype(), DType::F32);
        assert_eq!(m2.expect("m2").to_f32_vec()?, m1_vals);
        assert_eq!(v2.expect("v2").to_f32_vec()?, v1_vals);
        assert!((opt2.param_groups()[0].lr - f64::from(0.02f32)).abs() < 1e-12);

        // Reject invalid shape and invalid hyperparams without clobbering existing state.
        let bad_shape = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
        assert!(matches!(
            opt2.set_param_state(0, 0, 9, Some(bad_shape), None, updated_cfg),
            Err(FireError::ShapeMismatch(_))
        ));
        let bad_cfg = AdamWConfig {
            beta1: 1.0,
            ..updated_cfg
        };
        assert!(matches!(
            opt2.set_param_state(0, 0, 9, None, None, bad_cfg),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(opt2.get_param_state(0, 0)?.0, 5);
        Ok(())
    }
}
