//! Device-resident Adam-family optimizers (`Adam`, `NAdam`, `RAdam`) and shared
//! validation / state-dictionary helpers.

use std::collections::BTreeMap;

use fire_tensor::{no_grad, Tensor};
use fire_types::{Device, FireError, FireResult, Shape};

use crate::param_group::{scalar_like, scale_tensor, OptimizerStateDict, ParamGroup};

pub(super) fn validate_non_neg(opt: &str, name: &str, val: f64) -> FireResult<()> {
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

pub(super) fn validate_param_and_grad(
    opt: &str,
    param: &Tensor,
    raw_grad: &Tensor,
) -> FireResult<Tensor> {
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
pub(super) fn slot_matches(slot: &Option<Tensor>, shape: &Shape, param: &Tensor) -> bool {
    match slot {
        Some(t) => t.shape() == shape && t.dtype() == param.dtype() && t.device() == param.device(),
        None => false,
    }
}

#[inline]
pub(super) fn opt_tensor_bytes(slot: &Option<Tensor>) -> usize {
    match slot {
        Some(t) if t.device() != Device::Meta => t.numel() * t.dtype().byte_size(),
        _ => 0,
    }
}

pub(super) fn load_state_tensor(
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

pub(super) fn load_step_scalar(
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

pub(super) fn zero_grad_groups(groups: &[ParamGroup]) {
    for group in groups {
        for p in &group.params {
            p.zero_grad();
        }
    }
}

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
