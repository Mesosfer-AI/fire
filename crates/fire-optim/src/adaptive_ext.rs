//! Device-resident adaptive optimizers (`Adam`, `RMSprop`, `Adagrad`, `Adadelta`, `NAdam`,
//! `RAdam`, and `Adafactor`) with multi-`ParamGroup` support, checkpointable `OptimizerStateDict`
//! serialization, exact PyTorch 2.14.1 numerical parity, and zero host-CPU fallbacks on `Device::Igpu`.

use std::collections::BTreeMap;

use fire_tensor::{no_grad, Tensor};
use fire_types::{Device, FireError, FireResult, Shape};

use crate::param_group::{scalar_like, scale_tensor, OptimizerStateDict, ParamGroup};

// ============================================================================
// Shared Device-Resident Validation & State-Dict Helpers
// ============================================================================

fn validate_non_neg(opt: &str, name: &str, val: f64) -> FireResult<()> {
    if !val.is_finite() || val < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "{opt} invalid {name} value: {val} (expected finite >= 0.0)"
        )));
    }
    Ok(())
}

fn validate_beta(opt: &str, name: &str, val: f64) -> FireResult<()> {
    if !val.is_finite() || !(0.0..1.0).contains(&val) {
        return Err(FireError::InvalidArgument(format!(
            "{opt} invalid {name} value: {val} (expected in [0.0, 1.0))"
        )));
    }
    Ok(())
}

fn validate_unit_closed(opt: &str, name: &str, val: f64) -> FireResult<()> {
    if !val.is_finite() || !(0.0..=1.0).contains(&val) {
        return Err(FireError::InvalidArgument(format!(
            "{opt} invalid {name} value: {val} (expected in [0.0, 1.0])"
        )));
    }
    Ok(())
}

fn validate_param_and_grad(opt: &str, param: &Tensor, raw_grad: &Tensor) -> FireResult<Tensor> {
    if !param.dtype().is_floating_point() || !raw_grad.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{opt} expects floating-point param and grad, got {} and {}",
            param.dtype(),
            raw_grad.dtype()
        )));
    }
    if param.device() != raw_grad.device() {
        return Err(FireError::DeviceMismatch(format!(
            "{opt} param device {} differs from grad device {}",
            param.device(),
            raw_grad.device()
        )));
    }
    if param.shape() != raw_grad.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "{opt} param shape {} differs from grad shape {}",
            param.shape(),
            raw_grad.shape()
        )));
    }
    if raw_grad.dtype() == param.dtype() {
        Ok(raw_grad.detach())
    } else {
        Ok(raw_grad.to_dtype(param.dtype())?.detach())
    }
}

#[inline]
fn slot_matches(slot: &Option<Tensor>, shape: &Shape, param: &Tensor) -> bool {
    match slot {
        Some(t) => t.shape() == shape && t.dtype() == param.dtype() && t.device() == param.device(),
        None => false,
    }
}

#[inline]
fn opt_tensor_bytes(slot: &Option<Tensor>) -> usize {
    match slot {
        Some(t) if t.device() != Device::Meta => t.numel() * t.dtype().byte_size(),
        _ => 0,
    }
}

fn load_state_tensor(
    opt: &str,
    key: &str,
    state: &OptimizerStateDict,
    param: &Tensor,
    expected_shape: &Shape,
) -> FireResult<Option<Tensor>> {
    match state.tensors.get(key) {
        Some(t) => {
            if t.shape() != expected_shape {
                return Err(FireError::ShapeMismatch(format!(
                    "{opt} load_state_dict {key} shape {} differs from expected shape {expected_shape}",
                    t.shape()
                )));
            }
            if param.device() == Device::Meta {
                Ok(None)
            } else {
                let placed = no_grad(|| -> FireResult<Tensor> {
                    t.detach()
                        .to_device(param.device())?
                        .to_dtype(param.dtype())?
                        .clone_tensor()
                })?;
                Ok(Some(placed))
            }
        }
        None => Ok(None),
    }
}

fn load_step_scalar(
    opt: &str,
    key: &str,
    state: &OptimizerStateDict,
    has_state_tensor: bool,
) -> FireResult<u64> {
    if let Some(&s) = state.scalars.get(key) {
        if !s.is_finite() || s < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{opt} load_state_dict invalid step {s} for {key}"
            )));
        }
        Ok(s.round() as u64)
    } else if has_state_tensor {
        Ok(state.step as u64)
    } else {
        Ok(0)
    }
}

fn zero_grad_groups(groups: &[ParamGroup]) {
    for group in groups {
        for p in &group.params {
            p.zero_grad();
        }
    }
}

fn read_scalar_f64(t: &Tensor) -> FireResult<f64> {
    t.to_f64_vec()?
        .first()
        .copied()
        .ok_or_else(|| FireError::BackendError("Empty scalar reduction result".into()))
}

// ============================================================================
// 1. Adam (Coupled L2 Weight Decay, Optional AMSGrad & Maximize)
// ============================================================================

/// Hyperparameters for [`Adam`] matching `torch.optim.Adam`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamConfig {
    pub lr: f64,
    pub betas: (f64, f64),
    pub eps: f64,
    pub weight_decay: f64,
    pub amsgrad: bool,
    pub maximize: bool,
}

impl Default for AdamConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: 0.0,
            amsgrad: false,
            maximize: false,
        }
    }
}

fn validate_adam_group(group: &ParamGroup) -> FireResult<()> {
    validate_non_neg("Adam", "lr", group.lr)?;
    validate_non_neg("Adam", "eps", group.eps)?;
    validate_beta("Adam", "beta1", group.beta1)?;
    validate_beta("Adam", "beta2", group.beta2)?;
    validate_non_neg("Adam", "weight_decay", group.weight_decay)?;
    Ok(())
}

/// Device-resident Adam optimizer with coupled L2 weight decay, optional AMSGrad,
/// optional maximization mode, and exact `torch.optim.Adam` parity.
pub struct Adam {
    groups: Vec<ParamGroup>,
    amsgrad: bool,
    maximize: bool,
    steps: Vec<Vec<u64>>,
    exp_avg: Vec<Vec<Option<Tensor>>>,
    exp_avg_sq: Vec<Vec<Option<Tensor>>>,
    max_exp_avg_sq: Vec<Vec<Option<Tensor>>>,
}

impl Adam {
    /// Initializes an `Adam` optimizer over `params` with `config`.
    pub fn new(params: Vec<Tensor>, config: AdamConfig) -> FireResult<Self> {
        let group = ParamGroup::new(params, config.lr)
            .with_betas(config.betas.0, config.betas.1)
            .with_eps(config.eps)
            .with_weight_decay(config.weight_decay);
        Self::from_groups(vec![group], config)
    }

    /// Initializes a multi-group `Adam` optimizer using per-group `lr`, `betas`, `eps`,
    /// and `weight_decay` together with shared `amsgrad` and `maximize` flags from `config`.
    pub fn from_groups(groups: Vec<ParamGroup>, config: AdamConfig) -> FireResult<Self> {
        for group in &groups {
            validate_adam_group(group)?;
        }
        let steps = groups.iter().map(|g| vec![0u64; g.params.len()]).collect();
        let exp_avg = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        let exp_avg_sq = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        let max_exp_avg_sq = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        Ok(Self {
            groups,
            amsgrad: config.amsgrad,
            maximize: config.maximize,
            steps,
            exp_avg,
            exp_avg_sq,
            max_exp_avg_sq,
        })
    }

    #[inline]
    pub fn param_groups(&self) -> &[ParamGroup] {
        &self.groups
    }

    #[inline]
    pub fn param_groups_mut(&mut self) -> &mut [ParamGroup] {
        &mut self.groups
    }

    fn sync_state_slots(&mut self) {
        self.steps.resize_with(self.groups.len(), Vec::new);
        self.exp_avg.resize_with(self.groups.len(), Vec::new);
        self.exp_avg_sq.resize_with(self.groups.len(), Vec::new);
        self.max_exp_avg_sq.resize_with(self.groups.len(), Vec::new);
        for (g_idx, group) in self.groups.iter().enumerate() {
            let n = group.params.len();
            self.steps[g_idx].resize(n, 0);
            self.exp_avg[g_idx].resize(n, None);
            self.exp_avg_sq[g_idx].resize(n, None);
            self.max_exp_avg_sq[g_idx].resize(n, None);
        }
    }

    /// Executes one device-resident `Adam` step across all parameter groups.
    pub fn step(&mut self) -> FireResult<()> {
        self.sync_state_slots();
        for group in &self.groups {
            validate_adam_group(group)?;
        }
        let amsgrad = self.amsgrad;
        let maximize = self.maximize;

        no_grad(|| -> FireResult<()> {
            for (g_idx, group) in self.groups.iter().enumerate() {
                let lr = group.lr;
                let wd = group.weight_decay;
                let b1 = group.beta1;
                let b2 = group.beta2;
                let eps = group.eps;
                let one_minus_b1 = 1.0 - b1;
                let one_minus_b2 = 1.0 - b2;

                for (p_idx, param) in group.params.iter().enumerate() {
                    if param.device() == Device::Meta {
                        continue;
                    }
                    let Some(raw_grad) = param.grad() else {
                        continue;
                    };
                    let mut grad = validate_param_and_grad("Adam", param, &raw_grad)?;
                    if param.numel() == 0 {
                        self.steps[g_idx][p_idx] += 1;
                        continue;
                    }

                    if !slot_matches(&self.exp_avg[g_idx][p_idx], param.shape(), param)
                        || !slot_matches(&self.exp_avg_sq[g_idx][p_idx], param.shape(), param)
                    {
                        self.exp_avg[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                        self.exp_avg_sq[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                    }
                    if amsgrad
                        && !slot_matches(&self.max_exp_avg_sq[g_idx][p_idx], param.shape(), param)
                    {
                        self.max_exp_avg_sq[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                    }

                    if maximize {
                        grad = grad.neg()?;
                    }

                    self.steps[g_idx][p_idx] += 1;
                    let step_f = self.steps[g_idx][p_idx] as f64;

                    if wd != 0.0 {
                        grad = grad.add(&scale_tensor(param, wd)?)?;
                    }

                    let m_prev = self.exp_avg[g_idx][p_idx]
                        .as_ref()
                        .ok_or_else(|| FireError::BackendError("Missing Adam exp_avg".into()))?;
                    let v_prev = self.exp_avg_sq[g_idx][p_idx]
                        .as_ref()
                        .ok_or_else(|| FireError::BackendError("Missing Adam exp_avg_sq".into()))?;

                    let m_new = m_prev.lerp_scalar(&grad, one_minus_b1)?;
                    let g_sq = grad.mul(&grad)?;
                    let v_new =
                        scale_tensor(v_prev, b2)?.add(&scale_tensor(&g_sq, one_minus_b2)?)?;

                    let bc1 = 1.0 - b1.powf(step_f);
                    let bc2 = 1.0 - b2.powf(step_f);
                    let step_size = lr / bc1;
                    let bc2_sqrt = bc2.sqrt();

                    let denom_src = if amsgrad {
                        let max_prev =
                            self.max_exp_avg_sq[g_idx][p_idx].as_ref().ok_or_else(|| {
                                FireError::BackendError("Missing Adam max_exp_avg_sq".into())
                            })?;
                        let max_new = max_prev.maximum(&v_new)?;
                        self.max_exp_avg_sq[g_idx][p_idx] = Some(max_new.clone());
                        max_new
                    } else {
                        v_new.clone()
                    };

                    let v_sqrt = denom_src.sqrt()?;
                    let bc2_sqrt_t = scalar_like(bc2_sqrt, &v_sqrt)?;
                    let eps_t = scalar_like(eps, &v_sqrt)?;
                    let denom = v_sqrt.div(&bc2_sqrt_t)?.add(&eps_t)?;

                    let update = scale_tensor(&m_new.div(&denom)?, step_size)?;
                    let p_new = param.sub(&update)?;
                    param.copy_(&p_new)?;

                    self.exp_avg[g_idx][p_idx] = Some(m_new);
                    self.exp_avg_sq[g_idx][p_idx] = Some(v_new);
                }
            }
            Ok(())
        })
    }

    pub fn zero_grad(&self) {
        zero_grad_groups(&self.groups);
    }

    #[inline]
    pub fn set_lr(&mut self, lr: f64) {
        for group in &mut self.groups {
            group.lr = lr;
        }
    }

    #[inline]
    pub fn lr(&self) -> f64 {
        self.groups.first().map_or(0.0, |g| g.lr)
    }

    /// Updates the first-moment decay `beta1` on all parameter groups after validation.
    pub fn set_beta1(&mut self, beta1: f64) -> FireResult<()> {
        validate_beta("Adam", "beta1", beta1)?;
        for group in &mut self.groups {
            group.beta1 = beta1;
        }
        Ok(())
    }

    /// Total physical bytes held by device-resident moment buffers.
    pub fn state_bytes(&self) -> usize {
        self.exp_avg
            .iter()
            .chain(self.exp_avg_sq.iter())
            .chain(self.max_exp_avg_sq.iter())
            .flat_map(|g| g.iter())
            .map(opt_tensor_bytes)
            .sum()
    }

    pub fn state_dict(&self) -> OptimizerStateDict {
        let mut tensors = BTreeMap::new();
        let mut scalars = BTreeMap::new();
        let mut max_step = 0usize;

        scalars.insert("amsgrad".into(), if self.amsgrad { 1.0 } else { 0.0 });
        scalars.insert("maximize".into(), if self.maximize { 1.0 } else { 0.0 });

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

                if let Some(t) = self
                    .exp_avg
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.exp_avg"), t.detach());
                }
                if let Some(t) = self
                    .exp_avg_sq
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.exp_avg_sq"), t.detach());
                }
                if let Some(t) = self
                    .max_exp_avg_sq
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.max_exp_avg_sq"), t.detach());
                }
            }
        }

        OptimizerStateDict {
            step: max_step,
            tensors,
            scalars,
        }
    }

    pub fn load_state_dict(&mut self, state: &OptimizerStateDict) -> FireResult<()> {
        self.sync_state_slots();

        let next_amsgrad = state
            .scalars
            .get("amsgrad")
            .map_or(self.amsgrad, |&v| v != 0.0);
        let next_maximize = state
            .scalars
            .get("maximize")
            .map_or(self.maximize, |&v| v != 0.0);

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
            validate_adam_group(group)?;
        }

        let mut next_steps = vec![Vec::new(); next_groups.len()];
        let mut next_m = vec![Vec::new(); next_groups.len()];
        let mut next_v = vec![Vec::new(); next_groups.len()];
        let mut next_max_v = vec![Vec::new(); next_groups.len()];

        for (g_idx, group) in next_groups.iter().enumerate() {
            for (p_idx, param) in group.params.iter().enumerate() {
                let m = load_state_tensor(
                    "Adam",
                    &format!("g{g_idx}.p{p_idx}.exp_avg"),
                    state,
                    param,
                    param.shape(),
                )?;
                let v = load_state_tensor(
                    "Adam",
                    &format!("g{g_idx}.p{p_idx}.exp_avg_sq"),
                    state,
                    param,
                    param.shape(),
                )?;
                let mv = load_state_tensor(
                    "Adam",
                    &format!("g{g_idx}.p{p_idx}.max_exp_avg_sq"),
                    state,
                    param,
                    param.shape(),
                )?;
                let step = load_step_scalar(
                    "Adam",
                    &format!("g{g_idx}.p{p_idx}.step"),
                    state,
                    m.is_some() || v.is_some(),
                )?;
                next_steps[g_idx].push(step);
                next_m[g_idx].push(m);
                next_v[g_idx].push(v);
                next_max_v[g_idx].push(mv);
            }
        }

        self.amsgrad = next_amsgrad;
        self.maximize = next_maximize;
        self.groups = next_groups;
        self.steps = next_steps;
        self.exp_avg = next_m;
        self.exp_avg_sq = next_v;
        self.max_exp_avg_sq = next_max_v;
        Ok(())
    }
}

// ============================================================================
// 2. RMSprop (Centered & Momentum Variants)
// ============================================================================

/// Hyperparameters for [`RMSprop`] matching `torch.optim.RMSprop`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RMSpropConfig {
    pub lr: f64,
    pub alpha: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub momentum: f64,
    pub centered: bool,
}

impl Default for RMSpropConfig {
    fn default() -> Self {
        Self {
            lr: 1e-2,
            alpha: 0.99,
            eps: 1e-8,
            weight_decay: 0.0,
            momentum: 0.0,
            centered: false,
        }
    }
}

fn validate_rmsprop_group(group: &ParamGroup, alpha: f64) -> FireResult<()> {
    validate_non_neg("RMSprop", "lr", group.lr)?;
    validate_unit_closed("RMSprop", "alpha", alpha)?;
    validate_non_neg("RMSprop", "eps", group.eps)?;
    validate_non_neg("RMSprop", "weight_decay", group.weight_decay)?;
    validate_non_neg("RMSprop", "momentum", group.momentum)?;
    Ok(())
}

/// Device-resident RMSprop optimizer with optional centering and momentum buffer,
/// matching `torch.optim.RMSprop`.
pub struct RMSprop {
    groups: Vec<ParamGroup>,
    alpha: f64,
    centered: bool,
    steps: Vec<Vec<u64>>,
    square_avg: Vec<Vec<Option<Tensor>>>,
    grad_avg: Vec<Vec<Option<Tensor>>>,
    momentum_buffer: Vec<Vec<Option<Tensor>>>,
}

impl RMSprop {
    /// Initializes an `RMSprop` optimizer over `params` with `config`.
    pub fn new(params: Vec<Tensor>, config: RMSpropConfig) -> FireResult<Self> {
        let group = ParamGroup::new(params, config.lr)
            .with_eps(config.eps)
            .with_weight_decay(config.weight_decay)
            .with_momentum(config.momentum);
        Self::from_groups(vec![group], config)
    }

    /// Initializes a multi-group `RMSprop` optimizer using per-group `lr`, `eps`,
    /// `weight_decay`, and `momentum` together with shared `alpha` and `centered` from `config`.
    pub fn from_groups(groups: Vec<ParamGroup>, config: RMSpropConfig) -> FireResult<Self> {
        validate_unit_closed("RMSprop", "alpha", config.alpha)?;
        for group in &groups {
            validate_rmsprop_group(group, config.alpha)?;
        }
        let steps = groups.iter().map(|g| vec![0u64; g.params.len()]).collect();
        let square_avg = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        let grad_avg = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        let momentum_buffer = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        Ok(Self {
            groups,
            alpha: config.alpha,
            centered: config.centered,
            steps,
            square_avg,
            grad_avg,
            momentum_buffer,
        })
    }

    #[inline]
    pub fn param_groups(&self) -> &[ParamGroup] {
        &self.groups
    }

    #[inline]
    pub fn param_groups_mut(&mut self) -> &mut [ParamGroup] {
        &mut self.groups
    }

    fn sync_state_slots(&mut self) {
        self.steps.resize_with(self.groups.len(), Vec::new);
        self.square_avg.resize_with(self.groups.len(), Vec::new);
        self.grad_avg.resize_with(self.groups.len(), Vec::new);
        self.momentum_buffer
            .resize_with(self.groups.len(), Vec::new);
        for (g_idx, group) in self.groups.iter().enumerate() {
            let n = group.params.len();
            self.steps[g_idx].resize(n, 0);
            self.square_avg[g_idx].resize(n, None);
            self.grad_avg[g_idx].resize(n, None);
            self.momentum_buffer[g_idx].resize(n, None);
        }
    }

    /// Executes one device-resident `RMSprop` step across all parameter groups.
    pub fn step(&mut self) -> FireResult<()> {
        self.sync_state_slots();
        let alpha = self.alpha;
        let centered = self.centered;
        for group in &self.groups {
            validate_rmsprop_group(group, alpha)?;
        }
        let one_minus_alpha = 1.0 - alpha;

        no_grad(|| -> FireResult<()> {
            for (g_idx, group) in self.groups.iter().enumerate() {
                let lr = group.lr;
                let eps = group.eps;
                let wd = group.weight_decay;
                let momentum = group.momentum;

                for (p_idx, param) in group.params.iter().enumerate() {
                    if param.device() == Device::Meta {
                        continue;
                    }
                    let Some(raw_grad) = param.grad() else {
                        continue;
                    };
                    let mut grad = validate_param_and_grad("RMSprop", param, &raw_grad)?;
                    if param.numel() == 0 {
                        self.steps[g_idx][p_idx] += 1;
                        continue;
                    }

                    if !slot_matches(&self.square_avg[g_idx][p_idx], param.shape(), param) {
                        self.square_avg[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                    }
                    if centered && !slot_matches(&self.grad_avg[g_idx][p_idx], param.shape(), param)
                    {
                        self.grad_avg[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                    }
                    if momentum > 0.0
                        && !slot_matches(&self.momentum_buffer[g_idx][p_idx], param.shape(), param)
                    {
                        self.momentum_buffer[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                    }

                    self.steps[g_idx][p_idx] += 1;

                    if wd != 0.0 {
                        grad = grad.add(&scale_tensor(param, wd)?)?;
                    }

                    let v_prev = self.square_avg[g_idx][p_idx].as_ref().ok_or_else(|| {
                        FireError::BackendError("Missing RMSprop square_avg".into())
                    })?;
                    let g_sq = grad.mul(&grad)?;
                    let v_new =
                        scale_tensor(v_prev, alpha)?.add(&scale_tensor(&g_sq, one_minus_alpha)?)?;

                    let eps_t = scalar_like(eps, &v_new)?;
                    let avg = if centered {
                        let ga_prev = self.grad_avg[g_idx][p_idx].as_ref().ok_or_else(|| {
                            FireError::BackendError("Missing RMSprop grad_avg".into())
                        })?;
                        let ga_new = ga_prev.lerp_scalar(&grad, one_minus_alpha)?;
                        let centered_var = v_new.sub(&ga_new.mul(&ga_new)?)?;
                        self.grad_avg[g_idx][p_idx] = Some(ga_new);
                        centered_var.sqrt()?.add(&eps_t)?
                    } else {
                        v_new.sqrt()?.add(&eps_t)?
                    };

                    if momentum > 0.0 {
                        let buf_prev =
                            self.momentum_buffer[g_idx][p_idx].as_ref().ok_or_else(|| {
                                FireError::BackendError("Missing RMSprop momentum_buffer".into())
                            })?;
                        let buf_new = scale_tensor(buf_prev, momentum)?.add(&grad.div(&avg)?)?;
                        let p_new = param.sub(&scale_tensor(&buf_new, lr)?)?;
                        param.copy_(&p_new)?;
                        self.momentum_buffer[g_idx][p_idx] = Some(buf_new);
                    } else {
                        let p_new = param.sub(&scale_tensor(&grad.div(&avg)?, lr)?)?;
                        param.copy_(&p_new)?;
                    }

                    self.square_avg[g_idx][p_idx] = Some(v_new);
                }
            }
            Ok(())
        })
    }

    pub fn zero_grad(&self) {
        zero_grad_groups(&self.groups);
    }

    #[inline]
    pub fn set_lr(&mut self, lr: f64) {
        for group in &mut self.groups {
            group.lr = lr;
        }
    }

    #[inline]
    pub fn lr(&self) -> f64 {
        self.groups.first().map_or(0.0, |g| g.lr)
    }

    /// Updates the momentum factor on all parameter groups after validation.
    pub fn set_momentum(&mut self, momentum: f64) -> FireResult<()> {
        validate_non_neg("RMSprop", "momentum", momentum)?;
        for group in &mut self.groups {
            group.momentum = momentum;
        }
        Ok(())
    }

    pub fn state_bytes(&self) -> usize {
        self.square_avg
            .iter()
            .chain(self.grad_avg.iter())
            .chain(self.momentum_buffer.iter())
            .flat_map(|g| g.iter())
            .map(opt_tensor_bytes)
            .sum()
    }

    pub fn state_dict(&self) -> OptimizerStateDict {
        let mut tensors = BTreeMap::new();
        let mut scalars = BTreeMap::new();
        let mut max_step = 0usize;

        scalars.insert("alpha".into(), self.alpha);
        scalars.insert("centered".into(), if self.centered { 1.0 } else { 0.0 });

        for (g_idx, group) in self.groups.iter().enumerate() {
            scalars.insert(format!("g{g_idx}.lr"), group.lr);
            scalars.insert(format!("g{g_idx}.eps"), group.eps);
            scalars.insert(format!("g{g_idx}.weight_decay"), group.weight_decay);
            scalars.insert(format!("g{g_idx}.momentum"), group.momentum);

            for p_idx in 0..group.params.len() {
                let s = self
                    .steps
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .copied()
                    .unwrap_or(0);
                max_step = max_step.max(s as usize);
                scalars.insert(format!("g{g_idx}.p{p_idx}.step"), s as f64);

                if let Some(t) = self
                    .square_avg
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.square_avg"), t.detach());
                }
                if let Some(t) = self
                    .grad_avg
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.grad_avg"), t.detach());
                }
                if let Some(t) = self
                    .momentum_buffer
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.momentum_buffer"), t.detach());
                }
            }
        }

        OptimizerStateDict {
            step: max_step,
            tensors,
            scalars,
        }
    }

    pub fn load_state_dict(&mut self, state: &OptimizerStateDict) -> FireResult<()> {
        self.sync_state_slots();

        let next_alpha = state.scalars.get("alpha").copied().unwrap_or(self.alpha);
        let next_centered = state
            .scalars
            .get("centered")
            .map_or(self.centered, |&v| v != 0.0);
        validate_unit_closed("RMSprop", "alpha", next_alpha)?;

        let mut next_groups = self.groups.clone();
        for (g_idx, group) in next_groups.iter_mut().enumerate() {
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.lr")) {
                group.lr = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.eps")) {
                group.eps = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.weight_decay")) {
                group.weight_decay = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.momentum")) {
                group.momentum = v;
            }
            validate_rmsprop_group(group, next_alpha)?;
        }

        let mut next_steps = vec![Vec::new(); next_groups.len()];
        let mut next_sq = vec![Vec::new(); next_groups.len()];
        let mut next_ga = vec![Vec::new(); next_groups.len()];
        let mut next_mb = vec![Vec::new(); next_groups.len()];

        for (g_idx, group) in next_groups.iter().enumerate() {
            for (p_idx, param) in group.params.iter().enumerate() {
                let sq = load_state_tensor(
                    "RMSprop",
                    &format!("g{g_idx}.p{p_idx}.square_avg"),
                    state,
                    param,
                    param.shape(),
                )?;
                let ga = load_state_tensor(
                    "RMSprop",
                    &format!("g{g_idx}.p{p_idx}.grad_avg"),
                    state,
                    param,
                    param.shape(),
                )?;
                let mb = load_state_tensor(
                    "RMSprop",
                    &format!("g{g_idx}.p{p_idx}.momentum_buffer"),
                    state,
                    param,
                    param.shape(),
                )?;
                let step = load_step_scalar(
                    "RMSprop",
                    &format!("g{g_idx}.p{p_idx}.step"),
                    state,
                    sq.is_some(),
                )?;
                next_steps[g_idx].push(step);
                next_sq[g_idx].push(sq);
                next_ga[g_idx].push(ga);
                next_mb[g_idx].push(mb);
            }
        }

        self.alpha = next_alpha;
        self.centered = next_centered;
        self.groups = next_groups;
        self.steps = next_steps;
        self.square_avg = next_sq;
        self.grad_avg = next_ga;
        self.momentum_buffer = next_mb;
        Ok(())
    }
}

// ============================================================================
// 3. Adagrad
// ============================================================================

/// Hyperparameters for [`Adagrad`] matching `torch.optim.Adagrad`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdagradConfig {
    pub lr: f64,
    pub lr_decay: f64,
    pub weight_decay: f64,
    pub initial_accumulator_value: f64,
    pub eps: f64,
}

impl Default for AdagradConfig {
    fn default() -> Self {
        Self {
            lr: 1e-2,
            lr_decay: 0.0,
            weight_decay: 0.0,
            initial_accumulator_value: 0.0,
            eps: 1e-10,
        }
    }
}

fn validate_adagrad_group(
    group: &ParamGroup,
    lr_decay: f64,
    initial_accumulator_value: f64,
) -> FireResult<()> {
    validate_non_neg("Adagrad", "lr", group.lr)?;
    validate_non_neg("Adagrad", "lr_decay", lr_decay)?;
    validate_non_neg("Adagrad", "weight_decay", group.weight_decay)?;
    validate_non_neg(
        "Adagrad",
        "initial_accumulator_value",
        initial_accumulator_value,
    )?;
    validate_non_neg("Adagrad", "eps", group.eps)?;
    Ok(())
}

/// Device-resident Adagrad optimizer matching `torch.optim.Adagrad`.
pub struct Adagrad {
    groups: Vec<ParamGroup>,
    lr_decay: f64,
    initial_accumulator_value: f64,
    steps: Vec<Vec<u64>>,
    state_sums: Vec<Vec<Option<Tensor>>>,
}

impl Adagrad {
    /// Initializes an `Adagrad` optimizer over `params` with `config`.
    pub fn new(params: Vec<Tensor>, config: AdagradConfig) -> FireResult<Self> {
        let group = ParamGroup::new(params, config.lr)
            .with_weight_decay(config.weight_decay)
            .with_eps(config.eps);
        Self::from_groups(vec![group], config)
    }

    /// Initializes a multi-group `Adagrad` optimizer using per-group `lr`, `weight_decay`,
    /// and `eps` together with `lr_decay` and `initial_accumulator_value` from `config`.
    pub fn from_groups(groups: Vec<ParamGroup>, config: AdagradConfig) -> FireResult<Self> {
        validate_non_neg("Adagrad", "lr_decay", config.lr_decay)?;
        validate_non_neg(
            "Adagrad",
            "initial_accumulator_value",
            config.initial_accumulator_value,
        )?;
        for group in &groups {
            validate_adagrad_group(group, config.lr_decay, config.initial_accumulator_value)?;
        }
        let steps = groups.iter().map(|g| vec![0u64; g.params.len()]).collect();
        let state_sums = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        Ok(Self {
            groups,
            lr_decay: config.lr_decay,
            initial_accumulator_value: config.initial_accumulator_value,
            steps,
            state_sums,
        })
    }

    #[inline]
    pub fn param_groups(&self) -> &[ParamGroup] {
        &self.groups
    }

    #[inline]
    pub fn param_groups_mut(&mut self) -> &mut [ParamGroup] {
        &mut self.groups
    }

    fn sync_state_slots(&mut self) {
        self.steps.resize_with(self.groups.len(), Vec::new);
        self.state_sums.resize_with(self.groups.len(), Vec::new);
        for (g_idx, group) in self.groups.iter().enumerate() {
            let n = group.params.len();
            self.steps[g_idx].resize(n, 0);
            self.state_sums[g_idx].resize(n, None);
        }
    }

    /// Executes one device-resident `Adagrad` step across all parameter groups.
    pub fn step(&mut self) -> FireResult<()> {
        self.sync_state_slots();
        let lr_decay = self.lr_decay;
        let init_acc = self.initial_accumulator_value;
        for group in &self.groups {
            validate_adagrad_group(group, lr_decay, init_acc)?;
        }

        no_grad(|| -> FireResult<()> {
            for (g_idx, group) in self.groups.iter().enumerate() {
                let lr = group.lr;
                let wd = group.weight_decay;
                let eps = group.eps;

                for (p_idx, param) in group.params.iter().enumerate() {
                    if param.device() == Device::Meta {
                        continue;
                    }
                    let Some(raw_grad) = param.grad() else {
                        continue;
                    };
                    let mut grad = validate_param_and_grad("Adagrad", param, &raw_grad)?;
                    if param.numel() == 0 {
                        self.steps[g_idx][p_idx] += 1;
                        continue;
                    }

                    if !slot_matches(&self.state_sums[g_idx][p_idx], param.shape(), param) {
                        let init_t = if init_acc == 0.0 {
                            Tensor::zeros_like(param)?
                        } else {
                            Tensor::full_like(param, init_acc)?
                        };
                        self.state_sums[g_idx][p_idx] = Some(init_t);
                    }

                    self.steps[g_idx][p_idx] += 1;
                    let step_f = self.steps[g_idx][p_idx] as f64;

                    if wd != 0.0 {
                        grad = grad.add(&scale_tensor(param, wd)?)?;
                    }

                    let clr = lr / (1.0 + (step_f - 1.0) * lr_decay);
                    let sum_prev = self.state_sums[g_idx][p_idx]
                        .as_ref()
                        .ok_or_else(|| FireError::BackendError("Missing Adagrad sum".into()))?;
                    let sum_new = sum_prev.add(&grad.mul(&grad)?)?;

                    let eps_t = scalar_like(eps, &sum_new)?;
                    let std = sum_new.sqrt()?.add(&eps_t)?;
                    let p_new = param.sub(&scale_tensor(&grad.div(&std)?, clr)?)?;
                    param.copy_(&p_new)?;

                    self.state_sums[g_idx][p_idx] = Some(sum_new);
                }
            }
            Ok(())
        })
    }

    pub fn zero_grad(&self) {
        zero_grad_groups(&self.groups);
    }

    #[inline]
    pub fn set_lr(&mut self, lr: f64) {
        for group in &mut self.groups {
            group.lr = lr;
        }
    }

    #[inline]
    pub fn lr(&self) -> f64 {
        self.groups.first().map_or(0.0, |g| g.lr)
    }

    pub fn state_bytes(&self) -> usize {
        self.state_sums
            .iter()
            .flat_map(|g| g.iter())
            .map(opt_tensor_bytes)
            .sum()
    }

    pub fn state_dict(&self) -> OptimizerStateDict {
        let mut tensors = BTreeMap::new();
        let mut scalars = BTreeMap::new();
        let mut max_step = 0usize;

        scalars.insert("lr_decay".into(), self.lr_decay);
        scalars.insert(
            "initial_accumulator_value".into(),
            self.initial_accumulator_value,
        );

        for (g_idx, group) in self.groups.iter().enumerate() {
            scalars.insert(format!("g{g_idx}.lr"), group.lr);
            scalars.insert(format!("g{g_idx}.weight_decay"), group.weight_decay);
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

                if let Some(t) = self
                    .state_sums
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.sum"), t.detach());
                }
            }
        }

        OptimizerStateDict {
            step: max_step,
            tensors,
            scalars,
        }
    }

    pub fn load_state_dict(&mut self, state: &OptimizerStateDict) -> FireResult<()> {
        self.sync_state_slots();

        let next_lr_decay = state
            .scalars
            .get("lr_decay")
            .copied()
            .unwrap_or(self.lr_decay);
        let next_init_acc = state
            .scalars
            .get("initial_accumulator_value")
            .copied()
            .unwrap_or(self.initial_accumulator_value);
        validate_non_neg("Adagrad", "lr_decay", next_lr_decay)?;
        validate_non_neg("Adagrad", "initial_accumulator_value", next_init_acc)?;

        let mut next_groups = self.groups.clone();
        for (g_idx, group) in next_groups.iter_mut().enumerate() {
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.lr")) {
                group.lr = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.weight_decay")) {
                group.weight_decay = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.eps")) {
                group.eps = v;
            }
            validate_adagrad_group(group, next_lr_decay, next_init_acc)?;
        }

        let mut next_steps = vec![Vec::new(); next_groups.len()];
        let mut next_sums = vec![Vec::new(); next_groups.len()];

        for (g_idx, group) in next_groups.iter().enumerate() {
            for (p_idx, param) in group.params.iter().enumerate() {
                let sum_t = load_state_tensor(
                    "Adagrad",
                    &format!("g{g_idx}.p{p_idx}.sum"),
                    state,
                    param,
                    param.shape(),
                )?;
                let step = load_step_scalar(
                    "Adagrad",
                    &format!("g{g_idx}.p{p_idx}.step"),
                    state,
                    sum_t.is_some(),
                )?;
                next_steps[g_idx].push(step);
                next_sums[g_idx].push(sum_t);
            }
        }

        self.lr_decay = next_lr_decay;
        self.initial_accumulator_value = next_init_acc;
        self.groups = next_groups;
        self.steps = next_steps;
        self.state_sums = next_sums;
        Ok(())
    }
}

// ============================================================================
// 4. Adadelta
// ============================================================================

/// Hyperparameters for [`Adadelta`] matching `torch.optim.Adadelta`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdadeltaConfig {
    pub lr: f64,
    pub rho: f64,
    pub eps: f64,
    pub weight_decay: f64,
}

impl Default for AdadeltaConfig {
    fn default() -> Self {
        Self {
            lr: 1.0,
            rho: 0.9,
            eps: 1e-6,
            weight_decay: 0.0,
        }
    }
}

fn validate_adadelta_group(group: &ParamGroup, rho: f64) -> FireResult<()> {
    validate_non_neg("Adadelta", "lr", group.lr)?;
    validate_unit_closed("Adadelta", "rho", rho)?;
    validate_non_neg("Adadelta", "eps", group.eps)?;
    validate_non_neg("Adadelta", "weight_decay", group.weight_decay)?;
    Ok(())
}

/// Device-resident Adadelta optimizer matching `torch.optim.Adadelta`.
pub struct Adadelta {
    groups: Vec<ParamGroup>,
    rho: f64,
    steps: Vec<Vec<u64>>,
    square_avg: Vec<Vec<Option<Tensor>>>,
    acc_delta: Vec<Vec<Option<Tensor>>>,
}

impl Adadelta {
    /// Initializes an `Adadelta` optimizer over `params` with `config`.
    pub fn new(params: Vec<Tensor>, config: AdadeltaConfig) -> FireResult<Self> {
        let group = ParamGroup::new(params, config.lr)
            .with_eps(config.eps)
            .with_weight_decay(config.weight_decay);
        Self::from_groups(vec![group], config)
    }

    /// Initializes a multi-group `Adadelta` optimizer using per-group `lr`, `eps`,
    /// and `weight_decay` together with shared `rho` from `config`.
    pub fn from_groups(groups: Vec<ParamGroup>, config: AdadeltaConfig) -> FireResult<Self> {
        validate_unit_closed("Adadelta", "rho", config.rho)?;
        for group in &groups {
            validate_adadelta_group(group, config.rho)?;
        }
        let steps = groups.iter().map(|g| vec![0u64; g.params.len()]).collect();
        let square_avg = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        let acc_delta = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        Ok(Self {
            groups,
            rho: config.rho,
            steps,
            square_avg,
            acc_delta,
        })
    }

    #[inline]
    pub fn param_groups(&self) -> &[ParamGroup] {
        &self.groups
    }

    #[inline]
    pub fn param_groups_mut(&mut self) -> &mut [ParamGroup] {
        &mut self.groups
    }

    fn sync_state_slots(&mut self) {
        self.steps.resize_with(self.groups.len(), Vec::new);
        self.square_avg.resize_with(self.groups.len(), Vec::new);
        self.acc_delta.resize_with(self.groups.len(), Vec::new);
        for (g_idx, group) in self.groups.iter().enumerate() {
            let n = group.params.len();
            self.steps[g_idx].resize(n, 0);
            self.square_avg[g_idx].resize(n, None);
            self.acc_delta[g_idx].resize(n, None);
        }
    }

    /// Executes one device-resident `Adadelta` step across all parameter groups.
    pub fn step(&mut self) -> FireResult<()> {
        self.sync_state_slots();
        let rho = self.rho;
        for group in &self.groups {
            validate_adadelta_group(group, rho)?;
        }
        let one_minus_rho = 1.0 - rho;

        no_grad(|| -> FireResult<()> {
            for (g_idx, group) in self.groups.iter().enumerate() {
                let lr = group.lr;
                let eps = group.eps;
                let wd = group.weight_decay;

                for (p_idx, param) in group.params.iter().enumerate() {
                    if param.device() == Device::Meta {
                        continue;
                    }
                    let Some(raw_grad) = param.grad() else {
                        continue;
                    };
                    let mut grad = validate_param_and_grad("Adadelta", param, &raw_grad)?;
                    if param.numel() == 0 {
                        self.steps[g_idx][p_idx] += 1;
                        continue;
                    }

                    if !slot_matches(&self.square_avg[g_idx][p_idx], param.shape(), param)
                        || !slot_matches(&self.acc_delta[g_idx][p_idx], param.shape(), param)
                    {
                        self.square_avg[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                        self.acc_delta[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                    }

                    self.steps[g_idx][p_idx] += 1;

                    if wd != 0.0 {
                        grad = grad.add(&scale_tensor(param, wd)?)?;
                    }

                    let sq_prev = self.square_avg[g_idx][p_idx].as_ref().ok_or_else(|| {
                        FireError::BackendError("Missing Adadelta square_avg".into())
                    })?;
                    let acc_prev = self.acc_delta[g_idx][p_idx].as_ref().ok_or_else(|| {
                        FireError::BackendError("Missing Adadelta acc_delta".into())
                    })?;

                    let g_sq = grad.mul(&grad)?;
                    let sq_new =
                        scale_tensor(sq_prev, rho)?.add(&scale_tensor(&g_sq, one_minus_rho)?)?;

                    let eps_t = scalar_like(eps, &sq_new)?;
                    let std = sq_new.add(&eps_t)?.sqrt()?;
                    let delta = acc_prev.add(&eps_t)?.sqrt()?.div(&std)?.mul(&grad)?;

                    let d_sq = delta.mul(&delta)?;
                    let acc_new =
                        scale_tensor(acc_prev, rho)?.add(&scale_tensor(&d_sq, one_minus_rho)?)?;

                    let p_new = param.sub(&scale_tensor(&delta, lr)?)?;
                    param.copy_(&p_new)?;

                    self.square_avg[g_idx][p_idx] = Some(sq_new);
                    self.acc_delta[g_idx][p_idx] = Some(acc_new);
                }
            }
            Ok(())
        })
    }

    pub fn zero_grad(&self) {
        zero_grad_groups(&self.groups);
    }

    #[inline]
    pub fn set_lr(&mut self, lr: f64) {
        for group in &mut self.groups {
            group.lr = lr;
        }
    }

    #[inline]
    pub fn lr(&self) -> f64 {
        self.groups.first().map_or(0.0, |g| g.lr)
    }

    pub fn state_bytes(&self) -> usize {
        self.square_avg
            .iter()
            .chain(self.acc_delta.iter())
            .flat_map(|g| g.iter())
            .map(opt_tensor_bytes)
            .sum()
    }

    pub fn state_dict(&self) -> OptimizerStateDict {
        let mut tensors = BTreeMap::new();
        let mut scalars = BTreeMap::new();
        let mut max_step = 0usize;

        scalars.insert("rho".into(), self.rho);

        for (g_idx, group) in self.groups.iter().enumerate() {
            scalars.insert(format!("g{g_idx}.lr"), group.lr);
            scalars.insert(format!("g{g_idx}.eps"), group.eps);
            scalars.insert(format!("g{g_idx}.weight_decay"), group.weight_decay);

            for p_idx in 0..group.params.len() {
                let s = self
                    .steps
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .copied()
                    .unwrap_or(0);
                max_step = max_step.max(s as usize);
                scalars.insert(format!("g{g_idx}.p{p_idx}.step"), s as f64);

                if let Some(t) = self
                    .square_avg
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.square_avg"), t.detach());
                }
                if let Some(t) = self
                    .acc_delta
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.acc_delta"), t.detach());
                }
            }
        }

        OptimizerStateDict {
            step: max_step,
            tensors,
            scalars,
        }
    }

    pub fn load_state_dict(&mut self, state: &OptimizerStateDict) -> FireResult<()> {
        self.sync_state_slots();

        let next_rho = state.scalars.get("rho").copied().unwrap_or(self.rho);
        validate_unit_closed("Adadelta", "rho", next_rho)?;

        let mut next_groups = self.groups.clone();
        for (g_idx, group) in next_groups.iter_mut().enumerate() {
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.lr")) {
                group.lr = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.eps")) {
                group.eps = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.weight_decay")) {
                group.weight_decay = v;
            }
            validate_adadelta_group(group, next_rho)?;
        }

        let mut next_steps = vec![Vec::new(); next_groups.len()];
        let mut next_sq = vec![Vec::new(); next_groups.len()];
        let mut next_acc = vec![Vec::new(); next_groups.len()];

        for (g_idx, group) in next_groups.iter().enumerate() {
            for (p_idx, param) in group.params.iter().enumerate() {
                let sq = load_state_tensor(
                    "Adadelta",
                    &format!("g{g_idx}.p{p_idx}.square_avg"),
                    state,
                    param,
                    param.shape(),
                )?;
                let acc = load_state_tensor(
                    "Adadelta",
                    &format!("g{g_idx}.p{p_idx}.acc_delta"),
                    state,
                    param,
                    param.shape(),
                )?;
                let step = load_step_scalar(
                    "Adadelta",
                    &format!("g{g_idx}.p{p_idx}.step"),
                    state,
                    sq.is_some() || acc.is_some(),
                )?;
                next_steps[g_idx].push(step);
                next_sq[g_idx].push(sq);
                next_acc[g_idx].push(acc);
            }
        }

        self.rho = next_rho;
        self.groups = next_groups;
        self.steps = next_steps;
        self.square_avg = next_sq;
        self.acc_delta = next_acc;
        Ok(())
    }
}

// ============================================================================
// 5. NAdam (Nesterov-Accelerated Adam)
// ============================================================================

/// Hyperparameters for [`NAdam`] matching `torch.optim.NAdam`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NAdamConfig {
    pub lr: f64,
    pub betas: (f64, f64),
    pub eps: f64,
    pub weight_decay: f64,
    pub momentum_decay: f64,
    pub decoupled_weight_decay: bool,
}

impl Default for NAdamConfig {
    fn default() -> Self {
        Self {
            lr: 2e-3,
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: 0.0,
            momentum_decay: 4e-3,
            decoupled_weight_decay: false,
        }
    }
}

fn validate_nadam_group(group: &ParamGroup, momentum_decay: f64) -> FireResult<()> {
    validate_non_neg("NAdam", "lr", group.lr)?;
    validate_non_neg("NAdam", "eps", group.eps)?;
    validate_beta("NAdam", "beta1", group.beta1)?;
    validate_beta("NAdam", "beta2", group.beta2)?;
    validate_non_neg("NAdam", "weight_decay", group.weight_decay)?;
    validate_non_neg("NAdam", "momentum_decay", momentum_decay)?;
    Ok(())
}

/// Device-resident NAdam optimizer with scheduled Nesterov momentum decay and optional
/// decoupled weight decay, matching `torch.optim.NAdam`.
pub struct NAdam {
    groups: Vec<ParamGroup>,
    momentum_decay: f64,
    decoupled_weight_decay: bool,
    steps: Vec<Vec<u64>>,
    mu_products: Vec<Vec<f64>>,
    exp_avg: Vec<Vec<Option<Tensor>>>,
    exp_avg_sq: Vec<Vec<Option<Tensor>>>,
}

impl NAdam {
    /// Initializes an `NAdam` optimizer over `params` with `config`.
    pub fn new(params: Vec<Tensor>, config: NAdamConfig) -> FireResult<Self> {
        let group = ParamGroup::new(params, config.lr)
            .with_betas(config.betas.0, config.betas.1)
            .with_eps(config.eps)
            .with_weight_decay(config.weight_decay);
        Self::from_groups(vec![group], config)
    }

    /// Initializes a multi-group `NAdam` optimizer using per-group `lr`, `betas`, `eps`,
    /// and `weight_decay` together with `momentum_decay` and `decoupled_weight_decay` from `config`.
    pub fn from_groups(groups: Vec<ParamGroup>, config: NAdamConfig) -> FireResult<Self> {
        validate_non_neg("NAdam", "momentum_decay", config.momentum_decay)?;
        for group in &groups {
            validate_nadam_group(group, config.momentum_decay)?;
        }
        let steps = groups.iter().map(|g| vec![0u64; g.params.len()]).collect();
        let mu_products = groups
            .iter()
            .map(|g| vec![1.0f64; g.params.len()])
            .collect();
        let exp_avg = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        let exp_avg_sq = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        Ok(Self {
            groups,
            momentum_decay: config.momentum_decay,
            decoupled_weight_decay: config.decoupled_weight_decay,
            steps,
            mu_products,
            exp_avg,
            exp_avg_sq,
        })
    }

    #[inline]
    pub fn param_groups(&self) -> &[ParamGroup] {
        &self.groups
    }

    #[inline]
    pub fn param_groups_mut(&mut self) -> &mut [ParamGroup] {
        &mut self.groups
    }

    fn sync_state_slots(&mut self) {
        self.steps.resize_with(self.groups.len(), Vec::new);
        self.mu_products.resize_with(self.groups.len(), Vec::new);
        self.exp_avg.resize_with(self.groups.len(), Vec::new);
        self.exp_avg_sq.resize_with(self.groups.len(), Vec::new);
        for (g_idx, group) in self.groups.iter().enumerate() {
            let n = group.params.len();
            self.steps[g_idx].resize(n, 0);
            self.mu_products[g_idx].resize(n, 1.0);
            self.exp_avg[g_idx].resize(n, None);
            self.exp_avg_sq[g_idx].resize(n, None);
        }
    }

    /// Executes one device-resident `NAdam` step across all parameter groups.
    pub fn step(&mut self) -> FireResult<()> {
        self.sync_state_slots();
        let momentum_decay = self.momentum_decay;
        let decoupled_wd = self.decoupled_weight_decay;
        for group in &self.groups {
            validate_nadam_group(group, momentum_decay)?;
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

                for (p_idx, param) in group.params.iter().enumerate() {
                    if param.device() == Device::Meta {
                        continue;
                    }
                    let Some(raw_grad) = param.grad() else {
                        continue;
                    };
                    let mut grad = validate_param_and_grad("NAdam", param, &raw_grad)?;
                    if param.numel() == 0 {
                        self.steps[g_idx][p_idx] += 1;
                        continue;
                    }

                    if !slot_matches(&self.exp_avg[g_idx][p_idx], param.shape(), param)
                        || !slot_matches(&self.exp_avg_sq[g_idx][p_idx], param.shape(), param)
                    {
                        self.exp_avg[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                        self.exp_avg_sq[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                    }

                    self.steps[g_idx][p_idx] += 1;
                    let step_f = self.steps[g_idx][p_idx] as f64;
                    let bc2 = 1.0 - b2.powf(step_f);

                    let p_base = if wd != 0.0 {
                        if decoupled_wd {
                            scale_tensor(param, 1.0 - lr * wd)?
                        } else {
                            grad = grad.add(&scale_tensor(param, wd)?)?;
                            param.detach()
                        }
                    } else {
                        param.detach()
                    };

                    let mu_t = b1 * (1.0 - 0.5 * 0.96_f64.powf(step_f * momentum_decay));
                    let mu_next = b1 * (1.0 - 0.5 * 0.96_f64.powf((step_f + 1.0) * momentum_decay));

                    self.mu_products[g_idx][p_idx] *= mu_t;
                    let mu_product = self.mu_products[g_idx][p_idx];
                    let mu_product_next = mu_product * mu_next;

                    let m_prev = self.exp_avg[g_idx][p_idx]
                        .as_ref()
                        .ok_or_else(|| FireError::BackendError("Missing NAdam exp_avg".into()))?;
                    let v_prev = self.exp_avg_sq[g_idx][p_idx].as_ref().ok_or_else(|| {
                        FireError::BackendError("Missing NAdam exp_avg_sq".into())
                    })?;

                    let m_new = m_prev.lerp_scalar(&grad, one_minus_b1)?;
                    let g_sq = grad.mul(&grad)?;
                    let v_new =
                        scale_tensor(v_prev, b2)?.add(&scale_tensor(&g_sq, one_minus_b2)?)?;

                    let bc2_t = scalar_like(bc2, &v_new)?;
                    let eps_t = scalar_like(eps, &v_new)?;
                    let denom = v_new.div(&bc2_t)?.sqrt()?.add(&eps_t)?;

                    let grad_scale = lr * (1.0 - mu_t) / (1.0 - mu_product);
                    let m_scale = lr * mu_next / (1.0 - mu_product_next);

                    let numerator =
                        scale_tensor(&grad, grad_scale)?.add(&scale_tensor(&m_new, m_scale)?)?;
                    let p_new = p_base.sub(&numerator.div(&denom)?)?;
                    param.copy_(&p_new)?;

                    self.exp_avg[g_idx][p_idx] = Some(m_new);
                    self.exp_avg_sq[g_idx][p_idx] = Some(v_new);
                }
            }
            Ok(())
        })
    }

    pub fn zero_grad(&self) {
        zero_grad_groups(&self.groups);
    }

    #[inline]
    pub fn set_lr(&mut self, lr: f64) {
        for group in &mut self.groups {
            group.lr = lr;
        }
    }

    #[inline]
    pub fn lr(&self) -> f64 {
        self.groups.first().map_or(0.0, |g| g.lr)
    }

    /// Updates the first-moment decay `beta1` on all parameter groups after validation.
    pub fn set_beta1(&mut self, beta1: f64) -> FireResult<()> {
        validate_beta("NAdam", "beta1", beta1)?;
        for group in &mut self.groups {
            group.beta1 = beta1;
        }
        Ok(())
    }

    pub fn state_bytes(&self) -> usize {
        self.exp_avg
            .iter()
            .chain(self.exp_avg_sq.iter())
            .flat_map(|g| g.iter())
            .map(opt_tensor_bytes)
            .sum()
    }

    pub fn state_dict(&self) -> OptimizerStateDict {
        let mut tensors = BTreeMap::new();
        let mut scalars = BTreeMap::new();
        let mut max_step = 0usize;

        scalars.insert("momentum_decay".into(), self.momentum_decay);
        scalars.insert(
            "decoupled_weight_decay".into(),
            if self.decoupled_weight_decay {
                1.0
            } else {
                0.0
            },
        );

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

                let mp = self
                    .mu_products
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .copied()
                    .unwrap_or(1.0);
                scalars.insert(format!("g{g_idx}.p{p_idx}.mu_product"), mp);

                if let Some(t) = self
                    .exp_avg
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.exp_avg"), t.detach());
                }
                if let Some(t) = self
                    .exp_avg_sq
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.exp_avg_sq"), t.detach());
                }
            }
        }

        OptimizerStateDict {
            step: max_step,
            tensors,
            scalars,
        }
    }

    pub fn load_state_dict(&mut self, state: &OptimizerStateDict) -> FireResult<()> {
        self.sync_state_slots();

        let next_md = state
            .scalars
            .get("momentum_decay")
            .copied()
            .unwrap_or(self.momentum_decay);
        let next_decoupled = state
            .scalars
            .get("decoupled_weight_decay")
            .map_or(self.decoupled_weight_decay, |&v| v != 0.0);
        validate_non_neg("NAdam", "momentum_decay", next_md)?;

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
            validate_nadam_group(group, next_md)?;
        }

        let mut next_steps = vec![Vec::new(); next_groups.len()];
        let mut next_mu = vec![Vec::new(); next_groups.len()];
        let mut next_m = vec![Vec::new(); next_groups.len()];
        let mut next_v = vec![Vec::new(); next_groups.len()];

        for (g_idx, group) in next_groups.iter().enumerate() {
            for (p_idx, param) in group.params.iter().enumerate() {
                let m = load_state_tensor(
                    "NAdam",
                    &format!("g{g_idx}.p{p_idx}.exp_avg"),
                    state,
                    param,
                    param.shape(),
                )?;
                let v = load_state_tensor(
                    "NAdam",
                    &format!("g{g_idx}.p{p_idx}.exp_avg_sq"),
                    state,
                    param,
                    param.shape(),
                )?;
                let step = load_step_scalar(
                    "NAdam",
                    &format!("g{g_idx}.p{p_idx}.step"),
                    state,
                    m.is_some() || v.is_some(),
                )?;
                let mp_key = format!("g{g_idx}.p{p_idx}.mu_product");
                let mp = match state.scalars.get(&mp_key) {
                    Some(&val) => {
                        if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                            return Err(FireError::InvalidArgument(format!(
                                "NAdam load_state_dict invalid mu_product {val} for {mp_key}"
                            )));
                        }
                        val
                    }
                    None => 1.0,
                };
                next_steps[g_idx].push(step);
                next_mu[g_idx].push(mp);
                next_m[g_idx].push(m);
                next_v[g_idx].push(v);
            }
        }

        self.momentum_decay = next_md;
        self.decoupled_weight_decay = next_decoupled;
        self.groups = next_groups;
        self.steps = next_steps;
        self.mu_products = next_mu;
        self.exp_avg = next_m;
        self.exp_avg_sq = next_v;
        Ok(())
    }
}

// ============================================================================
// 6. RAdam (Rectified Adam)
// ============================================================================

/// Hyperparameters for [`RAdam`] matching `torch.optim.RAdam`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RAdamConfig {
    pub lr: f64,
    pub betas: (f64, f64),
    pub eps: f64,
    pub weight_decay: f64,
    pub decoupled_weight_decay: bool,
}

impl Default for RAdamConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: 0.0,
            decoupled_weight_decay: false,
        }
    }
}

fn validate_radam_group(group: &ParamGroup) -> FireResult<()> {
    validate_non_neg("RAdam", "lr", group.lr)?;
    validate_non_neg("RAdam", "eps", group.eps)?;
    validate_beta("RAdam", "beta1", group.beta1)?;
    validate_beta("RAdam", "beta2", group.beta2)?;
    validate_non_neg("RAdam", "weight_decay", group.weight_decay)?;
    Ok(())
}

/// Device-resident RAdam optimizer with adaptive variance rectification and optional
/// decoupled weight decay, matching `torch.optim.RAdam`.
pub struct RAdam {
    groups: Vec<ParamGroup>,
    decoupled_weight_decay: bool,
    steps: Vec<Vec<u64>>,
    exp_avg: Vec<Vec<Option<Tensor>>>,
    exp_avg_sq: Vec<Vec<Option<Tensor>>>,
}

impl RAdam {
    /// Initializes an `RAdam` optimizer over `params` with `config`.
    pub fn new(params: Vec<Tensor>, config: RAdamConfig) -> FireResult<Self> {
        let group = ParamGroup::new(params, config.lr)
            .with_betas(config.betas.0, config.betas.1)
            .with_eps(config.eps)
            .with_weight_decay(config.weight_decay);
        Self::from_groups(vec![group], config)
    }

    /// Initializes a multi-group `RAdam` optimizer using per-group `lr`, `betas`, `eps`,
    /// and `weight_decay` together with `decoupled_weight_decay` from `config`.
    pub fn from_groups(groups: Vec<ParamGroup>, config: RAdamConfig) -> FireResult<Self> {
        for group in &groups {
            validate_radam_group(group)?;
        }
        let steps = groups.iter().map(|g| vec![0u64; g.params.len()]).collect();
        let exp_avg = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        let exp_avg_sq = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        Ok(Self {
            groups,
            decoupled_weight_decay: config.decoupled_weight_decay,
            steps,
            exp_avg,
            exp_avg_sq,
        })
    }

    #[inline]
    pub fn param_groups(&self) -> &[ParamGroup] {
        &self.groups
    }

    #[inline]
    pub fn param_groups_mut(&mut self) -> &mut [ParamGroup] {
        &mut self.groups
    }

    fn sync_state_slots(&mut self) {
        self.steps.resize_with(self.groups.len(), Vec::new);
        self.exp_avg.resize_with(self.groups.len(), Vec::new);
        self.exp_avg_sq.resize_with(self.groups.len(), Vec::new);
        for (g_idx, group) in self.groups.iter().enumerate() {
            let n = group.params.len();
            self.steps[g_idx].resize(n, 0);
            self.exp_avg[g_idx].resize(n, None);
            self.exp_avg_sq[g_idx].resize(n, None);
        }
    }

    /// Executes one device-resident `RAdam` step across all parameter groups.
    pub fn step(&mut self) -> FireResult<()> {
        self.sync_state_slots();
        let decoupled_wd = self.decoupled_weight_decay;
        for group in &self.groups {
            validate_radam_group(group)?;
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
                let rho_inf = 2.0 / one_minus_b2 - 1.0;

                for (p_idx, param) in group.params.iter().enumerate() {
                    if param.device() == Device::Meta {
                        continue;
                    }
                    let Some(raw_grad) = param.grad() else {
                        continue;
                    };
                    let mut grad = validate_param_and_grad("RAdam", param, &raw_grad)?;
                    if param.numel() == 0 {
                        self.steps[g_idx][p_idx] += 1;
                        continue;
                    }

                    if !slot_matches(&self.exp_avg[g_idx][p_idx], param.shape(), param)
                        || !slot_matches(&self.exp_avg_sq[g_idx][p_idx], param.shape(), param)
                    {
                        self.exp_avg[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                        self.exp_avg_sq[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                    }

                    self.steps[g_idx][p_idx] += 1;
                    let step_f = self.steps[g_idx][p_idx] as f64;

                    let p_base = if wd != 0.0 {
                        if decoupled_wd {
                            scale_tensor(param, 1.0 - lr * wd)?
                        } else {
                            grad = grad.add(&scale_tensor(param, wd)?)?;
                            param.detach()
                        }
                    } else {
                        param.detach()
                    };

                    let m_prev = self.exp_avg[g_idx][p_idx]
                        .as_ref()
                        .ok_or_else(|| FireError::BackendError("Missing RAdam exp_avg".into()))?;
                    let v_prev = self.exp_avg_sq[g_idx][p_idx].as_ref().ok_or_else(|| {
                        FireError::BackendError("Missing RAdam exp_avg_sq".into())
                    })?;

                    let m_new = m_prev.lerp_scalar(&grad, one_minus_b1)?;
                    let g_sq = grad.mul(&grad)?;
                    let v_new =
                        scale_tensor(v_prev, b2)?.add(&scale_tensor(&g_sq, one_minus_b2)?)?;

                    let bc1 = 1.0 - b1.powf(step_f);
                    let b2_t = b2.powf(step_f);
                    let bc2 = 1.0 - b2_t;
                    let rho_t = rho_inf - 2.0 * step_f * b2_t / bc2;

                    let p_new = if rho_t > 5.0 {
                        // Exact PyTorch radam.py: adaptive_lr = sqrt(bc2) / (sqrt(v) + eps)
                        let rect = (((rho_t - 4.0) * (rho_t - 2.0) * rho_inf)
                            / ((rho_inf - 4.0) * (rho_inf - 2.0) * rho_t))
                            .sqrt();
                        let eps_t = scalar_like(eps, &v_new)?;
                        let denom = v_new.sqrt()?.add(&eps_t)?;
                        let step_scale = lr * rect * bc2.sqrt() / bc1;
                        let update = scale_tensor(&m_new.div(&denom)?, step_scale)?;
                        p_base.sub(&update)?
                    } else {
                        let step_scale = lr / bc1;
                        p_base.sub(&scale_tensor(&m_new, step_scale)?)?
                    };
                    param.copy_(&p_new)?;

                    self.exp_avg[g_idx][p_idx] = Some(m_new);
                    self.exp_avg_sq[g_idx][p_idx] = Some(v_new);
                }
            }
            Ok(())
        })
    }

    pub fn zero_grad(&self) {
        zero_grad_groups(&self.groups);
    }

    #[inline]
    pub fn set_lr(&mut self, lr: f64) {
        for group in &mut self.groups {
            group.lr = lr;
        }
    }

    #[inline]
    pub fn lr(&self) -> f64 {
        self.groups.first().map_or(0.0, |g| g.lr)
    }

    /// Updates the first-moment decay `beta1` on all parameter groups after validation.
    pub fn set_beta1(&mut self, beta1: f64) -> FireResult<()> {
        validate_beta("RAdam", "beta1", beta1)?;
        for group in &mut self.groups {
            group.beta1 = beta1;
        }
        Ok(())
    }

    pub fn state_bytes(&self) -> usize {
        self.exp_avg
            .iter()
            .chain(self.exp_avg_sq.iter())
            .flat_map(|g| g.iter())
            .map(opt_tensor_bytes)
            .sum()
    }

    pub fn state_dict(&self) -> OptimizerStateDict {
        let mut tensors = BTreeMap::new();
        let mut scalars = BTreeMap::new();
        let mut max_step = 0usize;

        scalars.insert(
            "decoupled_weight_decay".into(),
            if self.decoupled_weight_decay {
                1.0
            } else {
                0.0
            },
        );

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

                if let Some(t) = self
                    .exp_avg
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.exp_avg"), t.detach());
                }
                if let Some(t) = self
                    .exp_avg_sq
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.exp_avg_sq"), t.detach());
                }
            }
        }

        OptimizerStateDict {
            step: max_step,
            tensors,
            scalars,
        }
    }

    pub fn load_state_dict(&mut self, state: &OptimizerStateDict) -> FireResult<()> {
        self.sync_state_slots();

        let next_decoupled = state
            .scalars
            .get("decoupled_weight_decay")
            .map_or(self.decoupled_weight_decay, |&v| v != 0.0);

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
            validate_radam_group(group)?;
        }

        let mut next_steps = vec![Vec::new(); next_groups.len()];
        let mut next_m = vec![Vec::new(); next_groups.len()];
        let mut next_v = vec![Vec::new(); next_groups.len()];

        for (g_idx, group) in next_groups.iter().enumerate() {
            for (p_idx, param) in group.params.iter().enumerate() {
                let m = load_state_tensor(
                    "RAdam",
                    &format!("g{g_idx}.p{p_idx}.exp_avg"),
                    state,
                    param,
                    param.shape(),
                )?;
                let v = load_state_tensor(
                    "RAdam",
                    &format!("g{g_idx}.p{p_idx}.exp_avg_sq"),
                    state,
                    param,
                    param.shape(),
                )?;
                let step = load_step_scalar(
                    "RAdam",
                    &format!("g{g_idx}.p{p_idx}.step"),
                    state,
                    m.is_some() || v.is_some(),
                )?;
                next_steps[g_idx].push(step);
                next_m[g_idx].push(m);
                next_v[g_idx].push(v);
            }
        }

        self.decoupled_weight_decay = next_decoupled;
        self.groups = next_groups;
        self.steps = next_steps;
        self.exp_avg = next_m;
        self.exp_avg_sq = next_v;
        Ok(())
    }
}

// ============================================================================
// 7. Adafactor (Factored Row/Col Second Moments, Sublinear Memory)
// ============================================================================

/// Hyperparameters for [`Adafactor`] matching `torch.optim.Adafactor` (`_adafactor.py`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdafactorConfig {
    pub lr: f64,
    pub beta2_decay: f64,
    pub eps: (f64, f64),
    pub d: f64,
    pub weight_decay: f64,
}

impl Default for AdafactorConfig {
    fn default() -> Self {
        Self {
            lr: 1e-2,
            beta2_decay: -0.8,
            eps: (1e-30, 1e-3),
            d: 1.0,
            weight_decay: 0.0,
        }
    }
}

fn validate_adafactor_config(beta2_decay: f64, eps: (f64, f64), d: f64) -> FireResult<()> {
    if !beta2_decay.is_finite() || beta2_decay > 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "Adafactor beta2_decay must be <= 0.0, got {beta2_decay}"
        )));
    }
    validate_non_neg("Adafactor", "eps.0", eps.0)?;
    validate_non_neg("Adafactor", "eps.1", eps.1)?;
    if !d.is_finite() || d < 1.0 {
        return Err(FireError::InvalidArgument(format!(
            "Adafactor clipping threshold d must be >= 1.0, got {d}"
        )));
    }
    Ok(())
}

fn validate_adafactor_group(group: &ParamGroup) -> FireResult<()> {
    validate_non_neg("Adafactor", "lr", group.lr)?;
    validate_non_neg("Adafactor", "weight_decay", group.weight_decay)?;
    Ok(())
}

fn adafactor_factor_shapes(param: &Tensor) -> FireResult<(Shape, Shape)> {
    let dims = param.dims();
    let rank = dims.len();
    let mut row_dims = dims.to_vec();
    row_dims[rank - 1] = 1;
    let mut col_dims = dims.to_vec();
    col_dims[rank - 2] = 1;
    Ok((Shape::try_new(&row_dims)?, Shape::try_new(&col_dims)?))
}

/// Device-resident Adafactor optimizer with rank-1 row/column second-moment factorization
/// for tensors with `rank >= 2`, unfactored variance for `rank < 2`, RMS update clipping,
/// and decoupled weight decay matching `torch.optim.Adafactor` (`_adafactor.py`).
pub struct Adafactor {
    groups: Vec<ParamGroup>,
    beta2_decay: f64,
    eps: (f64, f64),
    d: f64,
    steps: Vec<Vec<u64>>,
    row_vars: Vec<Vec<Option<Tensor>>>,
    col_vars: Vec<Vec<Option<Tensor>>>,
    variances: Vec<Vec<Option<Tensor>>>,
}

impl Adafactor {
    /// Initializes an `Adafactor` optimizer over `params` with `config`.
    pub fn new(params: Vec<Tensor>, config: AdafactorConfig) -> FireResult<Self> {
        let group = ParamGroup::new(params, config.lr).with_weight_decay(config.weight_decay);
        Self::from_groups(vec![group], config)
    }

    /// Initializes a multi-group `Adafactor` optimizer using per-group `lr` and `weight_decay`
    /// together with shared `beta2_decay`, `eps`, and clipping threshold `d` from `config`.
    pub fn from_groups(groups: Vec<ParamGroup>, config: AdafactorConfig) -> FireResult<Self> {
        validate_adafactor_config(config.beta2_decay, config.eps, config.d)?;
        for group in &groups {
            validate_adafactor_group(group)?;
        }
        let steps = groups.iter().map(|g| vec![0u64; g.params.len()]).collect();
        let row_vars = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        let col_vars = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        let variances = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        Ok(Self {
            groups,
            beta2_decay: config.beta2_decay,
            eps: config.eps,
            d: config.d,
            steps,
            row_vars,
            col_vars,
            variances,
        })
    }

    #[inline]
    pub fn param_groups(&self) -> &[ParamGroup] {
        &self.groups
    }

    #[inline]
    pub fn param_groups_mut(&mut self) -> &mut [ParamGroup] {
        &mut self.groups
    }

    fn sync_state_slots(&mut self) {
        self.steps.resize_with(self.groups.len(), Vec::new);
        self.row_vars.resize_with(self.groups.len(), Vec::new);
        self.col_vars.resize_with(self.groups.len(), Vec::new);
        self.variances.resize_with(self.groups.len(), Vec::new);
        for (g_idx, group) in self.groups.iter().enumerate() {
            let n = group.params.len();
            self.steps[g_idx].resize(n, 0);
            self.row_vars[g_idx].resize(n, None);
            self.col_vars[g_idx].resize(n, None);
            self.variances[g_idx].resize(n, None);
        }
    }

    /// Executes one device-resident `Adafactor` step across all parameter groups.
    pub fn step(&mut self) -> FireResult<()> {
        self.sync_state_slots();
        let beta2_decay = self.beta2_decay;
        let (eps1, eps2) = self.eps;
        let d_clip = self.d;
        validate_adafactor_config(beta2_decay, (eps1, eps2), d_clip)?;
        for group in &self.groups {
            validate_adafactor_group(group)?;
        }

        no_grad(|| -> FireResult<()> {
            for (g_idx, group) in self.groups.iter().enumerate() {
                let lr = group.lr;
                let wd = group.weight_decay;

                for (p_idx, param) in group.params.iter().enumerate() {
                    if param.device() == Device::Meta {
                        continue;
                    }
                    let Some(raw_grad) = param.grad() else {
                        continue;
                    };
                    let grad = validate_param_and_grad("Adafactor", param, &raw_grad)?;
                    if param.numel() == 0 {
                        self.steps[g_idx][p_idx] += 1;
                        continue;
                    }

                    self.steps[g_idx][p_idx] += 1;
                    let step_f = self.steps[g_idx][p_idx] as f64;
                    let one_minus_beta2_t = step_f.powf(beta2_decay);
                    let rho_t = lr.min(1.0 / step_f.sqrt());

                    let p_norm = read_scalar_f64(&param.vector_norm(2.0, &[], false)?)?;
                    let p_rms = p_norm / (param.numel() as f64).sqrt();
                    let alpha = eps2.max(p_rms) * rho_t;

                    let p_decayed = if wd != 0.0 {
                        scale_tensor(param, 1.0 - lr * wd)?
                    } else {
                        param.detach()
                    };

                    let var_estimate = if grad.rank() > 1 {
                        let (row_shape, col_shape) = adafactor_factor_shapes(param)?;
                        if !slot_matches(&self.row_vars[g_idx][p_idx], &row_shape, param)
                            || !slot_matches(&self.col_vars[g_idx][p_idx], &col_shape, param)
                        {
                            self.row_vars[g_idx][p_idx] = Some(Tensor::zeros(
                                row_shape.dims(),
                                param.dtype(),
                                param.device(),
                            )?);
                            self.col_vars[g_idx][p_idx] = Some(Tensor::zeros(
                                col_shape.dims(),
                                param.dtype(),
                                param.device(),
                            )?);
                            self.variances[g_idx][p_idx] = None;
                        }

                        let rank = grad.rank();
                        let last_dim = grad.dims()[rank - 1] as f64;
                        let penult_dim = grad.dims()[rank - 2] as f64;

                        // Same as (g * g).mean(dim=-1, keepdim=True) without an extra full-size g^2
                        let row_mean = scale_tensor(
                            &grad.vector_norm(2.0, &[-1], true)?.square()?,
                            1.0 / last_dim,
                        )?;
                        let col_mean = scale_tensor(
                            &grad.vector_norm(2.0, &[-2], true)?.square()?,
                            1.0 / penult_dim,
                        )?;

                        let rv_prev = self.row_vars[g_idx][p_idx].as_ref().ok_or_else(|| {
                            FireError::BackendError("Missing Adafactor row_var".into())
                        })?;
                        let cv_prev = self.col_vars[g_idx][p_idx].as_ref().ok_or_else(|| {
                            FireError::BackendError("Missing Adafactor col_var".into())
                        })?;

                        let rv_new = rv_prev.lerp_scalar(&row_mean, one_minus_beta2_t)?;
                        let cv_new = cv_prev.lerp_scalar(&col_mean, one_minus_beta2_t)?;

                        // [..., M, 1] * [..., 1, N] == [..., M, 1] @ [..., 1, N] for all ranks >= 2
                        let row_var_mean = rv_new.mean_dim(-2, true)?.clamp(Some(eps1), None)?;
                        let est = rv_new.mul(&cv_new)?.div(&row_var_mean)?;

                        self.row_vars[g_idx][p_idx] = Some(rv_new);
                        self.col_vars[g_idx][p_idx] = Some(cv_new);
                        est
                    } else {
                        if !slot_matches(&self.variances[g_idx][p_idx], param.shape(), param) {
                            self.variances[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                            self.row_vars[g_idx][p_idx] = None;
                            self.col_vars[g_idx][p_idx] = None;
                        }
                        let v_prev = self.variances[g_idx][p_idx].as_ref().ok_or_else(|| {
                            FireError::BackendError("Missing Adafactor variance".into())
                        })?;
                        let g_sq = grad.mul(&grad)?;
                        let v_new = v_prev.lerp_scalar(&g_sq, one_minus_beta2_t)?;
                        self.variances[g_idx][p_idx] = Some(v_new.clone());
                        v_new
                    };

                    // Equivalent to grad / max(sqrt(var_estimate), eps1), avoiding F32 underflow of eps1^2
                    let sqrt_var = var_estimate.sqrt()?.clamp(Some(eps1), None)?;
                    let update = grad.div(&sqrt_var)?;

                    let u_norm = read_scalar_f64(&update.vector_norm(2.0, &[], false)?)?;
                    let denom = 1.0_f64.max(u_norm / ((update.numel() as f64).sqrt() * d_clip));
                    let p_new = p_decayed.sub(&scale_tensor(&update, alpha / denom)?)?;
                    param.copy_(&p_new)?;
                }
            }
            Ok(())
        })
    }

    pub fn zero_grad(&self) {
        zero_grad_groups(&self.groups);
    }

    #[inline]
    pub fn set_lr(&mut self, lr: f64) {
        for group in &mut self.groups {
            group.lr = lr;
        }
    }

    #[inline]
    pub fn lr(&self) -> f64 {
        self.groups.first().map_or(0.0, |g| g.lr)
    }

    pub fn state_bytes(&self) -> usize {
        self.row_vars
            .iter()
            .chain(self.col_vars.iter())
            .chain(self.variances.iter())
            .flat_map(|g| g.iter())
            .map(opt_tensor_bytes)
            .sum()
    }

    pub fn state_dict(&self) -> OptimizerStateDict {
        let mut tensors = BTreeMap::new();
        let mut scalars = BTreeMap::new();
        let mut max_step = 0usize;

        scalars.insert("beta2_decay".into(), self.beta2_decay);
        scalars.insert("eps1".into(), self.eps.0);
        scalars.insert("eps2".into(), self.eps.1);
        scalars.insert("d".into(), self.d);

        for (g_idx, group) in self.groups.iter().enumerate() {
            scalars.insert(format!("g{g_idx}.lr"), group.lr);
            scalars.insert(format!("g{g_idx}.weight_decay"), group.weight_decay);

            for p_idx in 0..group.params.len() {
                let s = self
                    .steps
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .copied()
                    .unwrap_or(0);
                max_step = max_step.max(s as usize);
                scalars.insert(format!("g{g_idx}.p{p_idx}.step"), s as f64);

                if let Some(t) = self
                    .row_vars
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.row_var"), t.detach());
                }
                if let Some(t) = self
                    .col_vars
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.col_var"), t.detach());
                }
                if let Some(t) = self
                    .variances
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.variance"), t.detach());
                }
            }
        }

        OptimizerStateDict {
            step: max_step,
            tensors,
            scalars,
        }
    }

    pub fn load_state_dict(&mut self, state: &OptimizerStateDict) -> FireResult<()> {
        self.sync_state_slots();

        let next_b2d = state
            .scalars
            .get("beta2_decay")
            .copied()
            .unwrap_or(self.beta2_decay);
        let next_eps1 = state.scalars.get("eps1").copied().unwrap_or(self.eps.0);
        let next_eps2 = state.scalars.get("eps2").copied().unwrap_or(self.eps.1);
        let next_d = state.scalars.get("d").copied().unwrap_or(self.d);
        validate_adafactor_config(next_b2d, (next_eps1, next_eps2), next_d)?;

        let mut next_groups = self.groups.clone();
        for (g_idx, group) in next_groups.iter_mut().enumerate() {
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.lr")) {
                group.lr = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.weight_decay")) {
                group.weight_decay = v;
            }
            validate_adafactor_group(group)?;
        }

        let mut next_steps = vec![Vec::new(); next_groups.len()];
        let mut next_rv = vec![Vec::new(); next_groups.len()];
        let mut next_cv = vec![Vec::new(); next_groups.len()];
        let mut next_var = vec![Vec::new(); next_groups.len()];

        for (g_idx, group) in next_groups.iter().enumerate() {
            for (p_idx, param) in group.params.iter().enumerate() {
                let (rv, cv, var) = if param.rank() > 1 {
                    let (row_shape, col_shape) = adafactor_factor_shapes(param)?;
                    let rv = load_state_tensor(
                        "Adafactor",
                        &format!("g{g_idx}.p{p_idx}.row_var"),
                        state,
                        param,
                        &row_shape,
                    )?;
                    let cv = load_state_tensor(
                        "Adafactor",
                        &format!("g{g_idx}.p{p_idx}.col_var"),
                        state,
                        param,
                        &col_shape,
                    )?;
                    (rv, cv, None)
                } else {
                    let var = load_state_tensor(
                        "Adafactor",
                        &format!("g{g_idx}.p{p_idx}.variance"),
                        state,
                        param,
                        param.shape(),
                    )?;
                    (None, None, var)
                };
                let step = load_step_scalar(
                    "Adafactor",
                    &format!("g{g_idx}.p{p_idx}.step"),
                    state,
                    rv.is_some() || cv.is_some() || var.is_some(),
                )?;
                next_steps[g_idx].push(step);
                next_rv[g_idx].push(rv);
                next_cv[g_idx].push(cv);
                next_var[g_idx].push(var);
            }
        }

        self.beta2_decay = next_b2d;
        self.eps = (next_eps1, next_eps2);
        self.d = next_d;
        self.groups = next_groups;
        self.steps = next_steps;
        self.row_vars = next_rv;
        self.col_vars = next_cv;
        self.variances = next_var;
        Ok(())
    }
}

// ============================================================================
// Unit Tests (PyTorch 2.14.1 Parity, State Dicts, Multi-Group, Live iGPU)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use fire_types::DType;

    fn assert_close(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn adam_coupled_wd_amsgrad_and_maximize_parity() -> FireResult<()> {
        let init = [1.5f64, -2.0, 0.25, 3.0];
        let grads = [[0.4f64, -0.8, 0.2, -0.5], [0.1, -0.2, 0.6, -0.1]];
        let cfg = AdamConfig {
            lr: 0.05,
            betas: (0.9, 0.99),
            eps: 1e-8,
            weight_decay: 0.02,
            amsgrad: true,
            maximize: true,
        };

        let p = Tensor::from_f64(&init, &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let mut opt = Adam::new(vec![p.clone()], cfg)?;
        assert_eq!(opt.state_bytes(), 0);

        let mut ref_p = init;
        let mut ref_m = [0.0f64; 4];
        let mut ref_v = [0.0f64; 4];
        let mut ref_vmax = [0.0f64; 4];

        for (idx, g_vals) in grads.iter().enumerate() {
            let t = (idx + 1) as f64;
            p.set_grad(Some(Tensor::from_f64(g_vals, &[2, 2], Device::Cpu)?));
            opt.step()?;

            let bc1 = 1.0 - cfg.betas.0.powf(t);
            let bc2 = 1.0 - cfg.betas.1.powf(t);
            for i in 0..4 {
                let g = -g_vals[i] + cfg.weight_decay * ref_p[i];
                ref_m[i] = cfg.betas.0 * ref_m[i] + (1.0 - cfg.betas.0) * g;
                ref_v[i] = cfg.betas.1 * ref_v[i] + (1.0 - cfg.betas.1) * g * g;
                ref_vmax[i] = ref_vmax[i].max(ref_v[i]);
                let denom = (ref_vmax[i] / bc2).sqrt() + cfg.eps;
                ref_p[i] -= (cfg.lr / bc1) * (ref_m[i] / denom);
            }
            assert_close("adam step", &p.to_f64_vec()?, &ref_p, 1e-12);
        }

        assert_close(
            "adam pytorch 2.14.1 golden",
            &p.to_f64_vec()?,
            &[
                1.5898430439362483,
                -2.090499079035269,
                0.34571426243896686,
                2.9075232115616565,
            ],
            1e-12,
        );

        // 3 F64 state tensors (m, v, v_max) * 4 elements * 8 bytes = 96 bytes
        assert_eq!(opt.state_bytes(), 96);

        // Checkpoint round-trip parity
        let sd = opt.state_dict();
        let p2 = Tensor::from_f64(&p.to_f64_vec()?, &[2, 2], Device::Cpu)?;
        let mut opt2 = Adam::new(vec![p2.clone()], AdamConfig::default())?;
        opt2.load_state_dict(&sd)?;
        let g3 = [0.3, -0.4, 0.5, 0.2];
        p.set_grad(Some(Tensor::from_f64(&g3, &[2, 2], Device::Cpu)?));
        p2.set_grad(Some(Tensor::from_f64(&g3, &[2, 2], Device::Cpu)?));
        opt.step()?;
        opt2.step()?;
        assert_close("adam resume", &p2.to_f64_vec()?, &p.to_f64_vec()?, 1e-13);
        Ok(())
    }

    #[test]
    fn rmsprop_centered_and_momentum_parity() -> FireResult<()> {
        let init = [1.0f64, -1.5, 2.5];
        let grads = [[0.5f64, -0.3, 0.8], [-0.2, 0.6, -0.4]];
        let cfg = RMSpropConfig {
            lr: 0.02,
            alpha: 0.9,
            eps: 1e-8,
            weight_decay: 0.01,
            momentum: 0.5,
            centered: true,
        };

        let p = Tensor::from_f64(&init, &[3], Device::Cpu)?;
        let mut opt = RMSprop::new(vec![p.clone()], cfg)?;

        let mut ref_p = init;
        let mut ref_v = [0.0f64; 3];
        let mut ref_ga = [0.0f64; 3];
        let mut ref_buf = [0.0f64; 3];

        for g_vals in &grads {
            p.set_grad(Some(Tensor::from_f64(g_vals, &[3], Device::Cpu)?));
            opt.step()?;
            for i in 0..3 {
                let g = g_vals[i] + cfg.weight_decay * ref_p[i];
                ref_v[i] = cfg.alpha * ref_v[i] + (1.0 - cfg.alpha) * g * g;
                ref_ga[i] = cfg.alpha * ref_ga[i] + (1.0 - cfg.alpha) * g;
                let avg = (ref_v[i] - ref_ga[i] * ref_ga[i]).sqrt() + cfg.eps;
                ref_buf[i] = cfg.momentum * ref_buf[i] + g / avg;
                ref_p[i] -= cfg.lr * ref_buf[i];
            }
            assert_close("rmsprop", &p.to_f64_vec()?, &ref_p, 1e-12);
        }
        assert_close(
            "rmsprop pytorch 2.14.1 golden",
            &p.to_f64_vec()?,
            &[0.9235031480054564, -1.456940239637206, 2.4276152506487025],
            1e-12,
        );
        // square_avg + grad_avg + momentum_buffer = 3 * 3 * 8 = 72 bytes
        assert_eq!(opt.state_bytes(), 72);

        let sd = opt.state_dict();
        let p2 = Tensor::from_f64(&p.to_f64_vec()?, &[3], Device::Cpu)?;
        let mut opt2 = RMSprop::new(vec![p2.clone()], RMSpropConfig::default())?;
        opt2.load_state_dict(&sd)?;
        let g3 = [0.1, 0.2, -0.3];
        p.set_grad(Some(Tensor::from_f64(&g3, &[3], Device::Cpu)?));
        p2.set_grad(Some(Tensor::from_f64(&g3, &[3], Device::Cpu)?));
        opt.step()?;
        opt2.step()?;
        assert_close("rmsprop resume", &p2.to_f64_vec()?, &p.to_f64_vec()?, 1e-13);
        Ok(())
    }

    #[test]
    fn adagrad_lr_decay_and_initial_accumulator_parity() -> FireResult<()> {
        let init = [2.0f64, -1.0];
        let grads = [[0.6f64, -0.4], [0.3, 0.8], [-0.5, 0.2]];
        let cfg = AdagradConfig {
            lr: 0.1,
            lr_decay: 0.25,
            weight_decay: 0.05,
            initial_accumulator_value: 0.1,
            eps: 1e-10,
        };

        let p = Tensor::from_f64(&init, &[2], Device::Cpu)?;
        let mut opt = Adagrad::new(vec![p.clone()], cfg)?;

        let mut ref_p = init;
        let mut ref_sum = [cfg.initial_accumulator_value; 2];

        for (step, g_vals) in grads.iter().enumerate() {
            p.set_grad(Some(Tensor::from_f64(g_vals, &[2], Device::Cpu)?));
            opt.step()?;
            let clr = cfg.lr / (1.0 + (step as f64) * cfg.lr_decay);
            for i in 0..2 {
                let g = g_vals[i] + cfg.weight_decay * ref_p[i];
                ref_sum[i] += g * g;
                ref_p[i] -= clr * g / (ref_sum[i].sqrt() + cfg.eps);
            }
            assert_close("adagrad", &p.to_f64_vec()?, &ref_p, 1e-12);
        }
        assert_close(
            "adagrad pytorch 2.14.1 golden",
            &p.to_f64_vec()?,
            &[1.9006265482146136, -0.9934539672391526],
            1e-12,
        );
        assert_eq!(opt.state_bytes(), 16);
        Ok(())
    }

    #[test]
    fn adadelta_exact_parity_and_state_dict() -> FireResult<()> {
        let init = [1.0f64, -2.0, 0.5];
        let grads = [[0.4f64, -0.7, 0.2], [0.9, 0.1, -0.3]];
        let cfg = AdadeltaConfig {
            lr: 1.0,
            rho: 0.9,
            eps: 1e-6,
            weight_decay: 0.01,
        };

        let p = Tensor::from_f64(&init, &[3], Device::Cpu)?;
        let mut opt = Adadelta::new(vec![p.clone()], cfg)?;

        let mut ref_p = init;
        let mut ref_sq = [0.0f64; 3];
        let mut ref_acc = [0.0f64; 3];

        for g_vals in &grads {
            p.set_grad(Some(Tensor::from_f64(g_vals, &[3], Device::Cpu)?));
            opt.step()?;
            for i in 0..3 {
                let g = g_vals[i] + cfg.weight_decay * ref_p[i];
                ref_sq[i] = cfg.rho * ref_sq[i] + (1.0 - cfg.rho) * g * g;
                let std = (ref_sq[i] + cfg.eps).sqrt();
                let delta = (ref_acc[i] + cfg.eps).sqrt() / std * g;
                ref_acc[i] = cfg.rho * ref_acc[i] + (1.0 - cfg.rho) * delta * delta;
                ref_p[i] -= cfg.lr * delta;
            }
            assert_close("adadelta", &p.to_f64_vec()?, &ref_p, 1e-12);
        }

        assert_close(
            "adadelta pytorch 2.14.1 golden",
            &p.to_f64_vec()?,
            &[0.9927256796310565, -1.9973581745482192, 0.5005716140930582],
            1e-12,
        );

        let sd = opt.state_dict();
        let p2 = Tensor::from_f64(&p.to_f64_vec()?, &[3], Device::Cpu)?;
        let mut opt2 = Adadelta::new(vec![p2.clone()], AdadeltaConfig::default())?;
        opt2.load_state_dict(&sd)?;
        let g3 = [-0.2, 0.5, 0.4];
        p.set_grad(Some(Tensor::from_f64(&g3, &[3], Device::Cpu)?));
        p2.set_grad(Some(Tensor::from_f64(&g3, &[3], Device::Cpu)?));
        opt.step()?;
        opt2.step()?;
        assert_close(
            "adadelta resume",
            &p2.to_f64_vec()?,
            &p.to_f64_vec()?,
            1e-13,
        );
        Ok(())
    }

    #[test]
    fn nadam_coupled_and_decoupled_parity() -> FireResult<()> {
        for decoupled in [false, true] {
            let init = [0.8f64, -1.2, 0.4];
            let grads = [[0.3f64, -0.6, 0.5], [-0.1, 0.4, -0.2], [0.2, -0.3, 0.7]];
            let cfg = NAdamConfig {
                lr: 0.02,
                betas: (0.9, 0.999),
                eps: 1e-8,
                weight_decay: 0.05,
                momentum_decay: 0.004,
                decoupled_weight_decay: decoupled,
            };

            let p = Tensor::from_f64(&init, &[3], Device::Cpu)?;
            let mut opt = NAdam::new(vec![p.clone()], cfg)?;

            let mut ref_p = init;
            let mut ref_m = [0.0f64; 3];
            let mut ref_v = [0.0f64; 3];
            let mut mu_prod = 1.0f64;

            for (idx, g_vals) in grads.iter().enumerate() {
                let t = (idx + 1) as f64;
                p.set_grad(Some(Tensor::from_f64(g_vals, &[3], Device::Cpu)?));
                opt.step()?;

                let mu_t = cfg.betas.0 * (1.0 - 0.5 * 0.96_f64.powf(t * cfg.momentum_decay));
                let mu_next =
                    cfg.betas.0 * (1.0 - 0.5 * 0.96_f64.powf((t + 1.0) * cfg.momentum_decay));
                mu_prod *= mu_t;
                let mu_prod_next = mu_prod * mu_next;
                let bc2 = 1.0 - cfg.betas.1.powf(t);

                for i in 0..3 {
                    let g = if decoupled {
                        ref_p[i] *= 1.0 - cfg.lr * cfg.weight_decay;
                        g_vals[i]
                    } else {
                        g_vals[i] + cfg.weight_decay * ref_p[i]
                    };
                    ref_m[i] = cfg.betas.0 * ref_m[i] + (1.0 - cfg.betas.0) * g;
                    ref_v[i] = cfg.betas.1 * ref_v[i] + (1.0 - cfg.betas.1) * g * g;
                    let denom = (ref_v[i] / bc2).sqrt() + cfg.eps;
                    let m_hat = (mu_next / (1.0 - mu_prod_next)) * ref_m[i]
                        + ((1.0 - mu_t) / (1.0 - mu_prod)) * g;
                    ref_p[i] -= cfg.lr * m_hat / denom;
                }
                assert_close("nadam", &p.to_f64_vec()?, &ref_p, 1e-12);
            }

            let golden_nadam = if decoupled {
                [0.7691869414436144, -1.1769150564315654, 0.36599110974416543]
            } else {
                [0.7676178436941506, -1.1770638260560644, 0.36616248884524955]
            };
            assert_close(
                "nadam pytorch 2.14.1 golden",
                &p.to_f64_vec()?,
                &golden_nadam,
                1e-12,
            );

            // State dict preserves mu_product across resume
            let sd = opt.state_dict();
            let p2 = Tensor::from_f64(&p.to_f64_vec()?, &[3], Device::Cpu)?;
            let mut opt2 = NAdam::new(vec![p2.clone()], NAdamConfig::default())?;
            opt2.load_state_dict(&sd)?;
            let g4 = [0.15, -0.25, 0.35];
            p.set_grad(Some(Tensor::from_f64(&g4, &[3], Device::Cpu)?));
            p2.set_grad(Some(Tensor::from_f64(&g4, &[3], Device::Cpu)?));
            opt.step()?;
            opt2.step()?;
            assert_close("nadam resume", &p2.to_f64_vec()?, &p.to_f64_vec()?, 1e-13);
        }
        Ok(())
    }

    #[test]
    fn radam_unrectified_and_rectified_phases_parity() -> FireResult<()> {
        // With beta2 = 0.999, steps 1..=4 have rho_t <= 5 (unrectified), step >= 5 has rho_t > 5 (rectified).
        let init = [1.2f64, -0.7];
        let cfg = RAdamConfig {
            lr: 0.05,
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: 0.01,
            decoupled_weight_decay: true,
        };
        let p = Tensor::from_f64(&init, &[2], Device::Cpu)?;
        let mut opt = RAdam::new(vec![p.clone()], cfg)?;

        let mut ref_p = init;
        let mut ref_m = [0.0f64; 2];
        let mut ref_v = [0.0f64; 2];
        let rho_inf = 2.0 / (1.0 - cfg.betas.1) - 1.0;

        let mut saw_unrect = false;
        let mut saw_rect = false;

        for step in 1..=7 {
            let t = step as f64;
            let g_vals = [0.3 * t.sin(), -0.4 * t.cos()];
            p.set_grad(Some(Tensor::from_f64(&g_vals, &[2], Device::Cpu)?));
            opt.step()?;

            let bc1 = 1.0 - cfg.betas.0.powf(t);
            let b2_t = cfg.betas.1.powf(t);
            let bc2 = 1.0 - b2_t;
            let rho_t = rho_inf - 2.0 * t * b2_t / bc2;

            for i in 0..2 {
                ref_p[i] *= 1.0 - cfg.lr * cfg.weight_decay;
                let g = g_vals[i];
                ref_m[i] = cfg.betas.0 * ref_m[i] + (1.0 - cfg.betas.0) * g;
                ref_v[i] = cfg.betas.1 * ref_v[i] + (1.0 - cfg.betas.1) * g * g;
                let m_hat = ref_m[i] / bc1;
                if rho_t > 5.0 {
                    saw_rect = true;
                    let rect = (((rho_t - 4.0) * (rho_t - 2.0) * rho_inf)
                        / ((rho_inf - 4.0) * (rho_inf - 2.0) * rho_t))
                        .sqrt();
                    let l_t = bc2.sqrt() / (ref_v[i].sqrt() + cfg.eps);
                    ref_p[i] -= cfg.lr * m_hat * rect * l_t;
                } else {
                    saw_unrect = true;
                    ref_p[i] -= cfg.lr * m_hat;
                }
            }
            assert_close("radam", &p.to_f64_vec()?, &ref_p, 1e-12);
        }
        assert!(saw_unrect && saw_rect);
        assert_close(
            "radam pytorch 2.14.1 golden",
            &p.to_f64_vec()?,
            &[1.1591784681398554, -0.7063139847172235],
            1e-12,
        );
        Ok(())
    }

    #[test]
    fn adafactor_factored_matrix_and_unfactored_vector_parity() -> FireResult<()> {
        let m_init = [1.0f64, -2.0, 0.5, 1.5, -0.5, 2.0]; // [2, 3]
        let v_init = [0.5f64, -1.0, 0.25]; // [3]
        let cfg = AdafactorConfig {
            lr: 0.05,
            beta2_decay: -0.8,
            eps: (1e-30, 1e-3),
            d: 1.0,
            weight_decay: 0.01,
        };

        let p_mat = Tensor::from_f64(&m_init, &[2, 3], Device::Cpu)?;
        let p_vec = Tensor::from_f64(&v_init, &[3], Device::Cpu)?;
        let mut opt = Adafactor::new(vec![p_mat.clone(), p_vec.clone()], cfg)?;

        let mut ref_m = m_init;
        let mut ref_row = [0.0f64; 2];
        let mut ref_col = [0.0f64; 3];
        let mut ref_v = v_init;
        let mut ref_vvar = [0.0f64; 3];

        let g_mats = [
            [0.2, -0.4, 0.6, -0.1, 0.3, -0.5],
            [-0.3, 0.5, -0.2, 0.4, -0.6, 0.1],
        ];
        let g_vecs = [[0.4, -0.8, 0.2], [-0.2, 0.3, -0.5]];

        for step in 0..2 {
            let t = (step + 1) as f64;
            p_mat.set_grad(Some(Tensor::from_f64(&g_mats[step], &[2, 3], Device::Cpu)?));
            p_vec.set_grad(Some(Tensor::from_f64(&g_vecs[step], &[3], Device::Cpu)?));
            opt.step()?;

            let one_minus_b2 = t.powf(cfg.beta2_decay);
            let rho_t = cfg.lr.min(1.0 / t.sqrt());

            // Matrix reference (2x3)
            let p_rms = (ref_m.iter().map(|x| x * x).sum::<f64>() / 6.0).sqrt();
            let alpha_m = cfg.eps.1.max(p_rms) * rho_t;
            for x in &mut ref_m {
                *x *= 1.0 - cfg.lr * cfg.weight_decay;
            }
            let gm = &g_mats[step];
            for r in 0..2 {
                let rm = (0..3).map(|c| gm[r * 3 + c].powi(2)).sum::<f64>() / 3.0;
                ref_row[r] = ref_row[r] + one_minus_b2 * (rm - ref_row[r]);
            }
            for c in 0..3 {
                let cm = (0..2).map(|r| gm[r * 3 + c].powi(2)).sum::<f64>() / 2.0;
                ref_col[c] = ref_col[c] + one_minus_b2 * (cm - ref_col[c]);
            }
            let row_mean = ((ref_row[0] + ref_row[1]) / 2.0).max(cfg.eps.0);
            let mut u_m = [0.0f64; 6];
            for r in 0..2 {
                for c in 0..3 {
                    let est = ref_row[r] * ref_col[c] / row_mean;
                    u_m[r * 3 + c] = gm[r * 3 + c] / est.sqrt().max(cfg.eps.0);
                }
            }
            let u_rms = (u_m.iter().map(|x| x * x).sum::<f64>() / 6.0).sqrt();
            let denom_m = 1.0f64.max(u_rms / cfg.d);
            for i in 0..6 {
                ref_m[i] -= (alpha_m / denom_m) * u_m[i];
            }
            assert_close("adafactor mat", &p_mat.to_f64_vec()?, &ref_m, 1e-12);

            // Vector reference (3)
            let v_rms = (ref_v.iter().map(|x| x * x).sum::<f64>() / 3.0).sqrt();
            let alpha_v = cfg.eps.1.max(v_rms) * rho_t;
            for x in &mut ref_v {
                *x *= 1.0 - cfg.lr * cfg.weight_decay;
            }
            let gv = &g_vecs[step];
            let mut u_v = [0.0f64; 3];
            for i in 0..3 {
                ref_vvar[i] = ref_vvar[i] + one_minus_b2 * (gv[i] * gv[i] - ref_vvar[i]);
                u_v[i] = gv[i] / ref_vvar[i].sqrt().max(cfg.eps.0);
            }
            let uv_rms = (u_v.iter().map(|x| x * x).sum::<f64>() / 3.0).sqrt();
            let denom_v = 1.0f64.max(uv_rms / cfg.d);
            for i in 0..3 {
                ref_v[i] -= (alpha_v / denom_v) * u_v[i];
            }
            assert_close("adafactor vec", &p_vec.to_f64_vec()?, &ref_v, 1e-12);
        }

        assert_close(
            "adafactor mat pytorch 2.14.1 golden",
            &p_mat.to_f64_vec()?,
            &[
                0.9919480750175542,
                -1.9994624356523425,
                0.4676534272647345,
                1.4516712988025602,
                -0.47951086535739873,
                2.0518068421595297,
            ],
            1e-12,
        );
        assert_close(
            "adafactor vec pytorch 2.14.1 golden",
            &p_vec.to_f64_vec()?,
            &[0.48739077894551064, -0.9826002799861968, 0.2561274956980815],
            1e-12,
        );

        // Sublinear memory check: row_var (2) + col_var (3) + vec_var (3) = 8 F64s = 64 bytes
        assert_eq!(opt.state_bytes(), 64);

        // State dict round-trip
        let sd = opt.state_dict();
        let p_mat2 = Tensor::from_f64(&p_mat.to_f64_vec()?, &[2, 3], Device::Cpu)?;
        let p_vec2 = Tensor::from_f64(&p_vec.to_f64_vec()?, &[3], Device::Cpu)?;
        let mut opt2 = Adafactor::new(
            vec![p_mat2.clone(), p_vec2.clone()],
            AdafactorConfig::default(),
        )?;
        opt2.load_state_dict(&sd)?;
        p_mat.set_grad(Some(Tensor::from_f64(&g_mats[0], &[2, 3], Device::Cpu)?));
        p_vec.set_grad(Some(Tensor::from_f64(&g_vecs[0], &[3], Device::Cpu)?));
        p_mat2.set_grad(Some(Tensor::from_f64(&g_mats[0], &[2, 3], Device::Cpu)?));
        p_vec2.set_grad(Some(Tensor::from_f64(&g_vecs[0], &[3], Device::Cpu)?));
        opt.step()?;
        opt2.step()?;
        assert_close(
            "adafactor mat resume",
            &p_mat2.to_f64_vec()?,
            &p_mat.to_f64_vec()?,
            1e-13,
        );
        assert_close(
            "adafactor vec resume",
            &p_vec2.to_f64_vec()?,
            &p_vec.to_f64_vec()?,
            1e-13,
        );
        Ok(())
    }

    #[test]
    fn multi_group_and_meta_zero_bytes() -> FireResult<()> {
        let p1 = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?;
        let p2 = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?;
        let g = Tensor::from_f64(&[0.5, 0.5], &[2], Device::Cpu)?;
        p1.set_grad(Some(g.clone()));
        p2.set_grad(Some(g));

        let mut opt = Adam::from_groups(
            vec![
                ParamGroup::new(vec![p1.clone()], 0.1),
                ParamGroup::new(vec![p2.clone()], 0.01),
            ],
            AdamConfig::default(),
        )?;
        opt.step()?;
        let v1 = p1.to_f64_vec()?;
        let v2 = p2.to_f64_vec()?;
        assert!((1.0 - v1[0]) > (1.0 - v2[0]) * 5.0);

        let meta_p = Tensor::zeros(&[4, 4], DType::F32, Device::Meta)?;
        let mut meta_opt = Adafactor::new(vec![meta_p], AdafactorConfig::default())?;
        meta_opt.step()?;
        assert_eq!(meta_opt.state_bytes(), 0);
        Ok(())
    }

    #[test]
    fn adaptive_optimizers_live_igpu_device_resident_parity() -> FireResult<()> {
        if Tensor::zeros(&[1], DType::F32, Device::Igpu).is_err() {
            return Ok(());
        }

        let init = [1.0f32, -1.5, 0.75, 2.25, -0.5, 1.25];
        let g1 = [0.2f32, -0.3, 0.4, -0.1, 0.5, -0.2];
        let g2 = [-0.15f32, 0.25, -0.35, 0.45, -0.1, 0.3];

        macro_rules! check_igpu_parity {
            ($name:expr, $ctor:expr) => {{
                let p_cpu = Tensor::from_f32(&init, &[2, 3], Device::Cpu)?;
                let p_gpu = Tensor::from_f32(&init, &[2, 3], Device::Igpu)?;
                let mut opt_cpu = ($ctor)(vec![p_cpu.clone()])?;
                let mut opt_gpu = ($ctor)(vec![p_gpu.clone()])?;

                for g_data in [&g1, &g2] {
                    p_cpu.set_grad(Some(Tensor::from_f32(g_data, &[2, 3], Device::Cpu)?));
                    p_gpu.set_grad(Some(Tensor::from_f32(g_data, &[2, 3], Device::Igpu)?));
                    opt_cpu.step()?;
                    opt_gpu.step()?;
                }

                assert_eq!(p_gpu.device(), Device::Igpu, "{}: param left iGPU", $name);
                let sd = opt_gpu.state_dict();
                assert!(!sd.tensors.is_empty(), "{}: expected state tensors", $name);
                for (k, t) in &sd.tensors {
                    assert_eq!(
                        t.device(),
                        Device::Igpu,
                        "{}: state tensor {k} must stay on Device::Igpu",
                        $name
                    );
                }
                assert_close($name, &p_gpu.to_f64_vec()?, &p_cpu.to_f64_vec()?, 1e-4);
            }};
        }

        check_igpu_parity!("Adam(amsgrad)", |ps| {
            Adam::new(
                ps,
                AdamConfig {
                    lr: 0.02,
                    amsgrad: true,
                    weight_decay: 0.01,
                    ..Default::default()
                },
            )
        });
        check_igpu_parity!("RMSprop(centered+mom)", |ps| {
            RMSprop::new(
                ps,
                RMSpropConfig {
                    lr: 0.02,
                    momentum: 0.5,
                    centered: true,
                    weight_decay: 0.01,
                    ..Default::default()
                },
            )
        });
        check_igpu_parity!("Adagrad", |ps| {
            Adagrad::new(
                ps,
                AdagradConfig {
                    lr: 0.05,
                    lr_decay: 0.1,
                    initial_accumulator_value: 0.05,
                    ..Default::default()
                },
            )
        });
        check_igpu_parity!("Adadelta", |ps| {
            Adadelta::new(ps, AdadeltaConfig::default())
        });
        check_igpu_parity!("NAdam", |ps| {
            NAdam::new(
                ps,
                NAdamConfig {
                    lr: 0.02,
                    weight_decay: 0.01,
                    ..Default::default()
                },
            )
        });
        check_igpu_parity!("RAdam", |ps| {
            RAdam::new(
                ps,
                RAdamConfig {
                    lr: 0.02,
                    betas: (0.9, 0.8), // enters rectified phase quickly
                    weight_decay: 0.01,
                    ..Default::default()
                },
            )
        });
        check_igpu_parity!("Adafactor", |ps| {
            Adafactor::new(
                ps,
                AdafactorConfig {
                    lr: 0.05,
                    weight_decay: 0.01,
                    ..Default::default()
                },
            )
        });

        Ok(())
    }
}
