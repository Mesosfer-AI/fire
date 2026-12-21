//! Device-resident adaptive optimizers (`RMSprop`, `Adagrad`, `Adadelta`).

use std::collections::BTreeMap;

use fire_tensor::{no_grad, Tensor};
use fire_types::{Device, FireError, FireResult};

use super::adam_nadam_radam::{
    load_state_tensor, load_step_scalar, opt_tensor_bytes, slot_matches, validate_non_neg,
    validate_param_and_grad, zero_grad_groups,
};
use crate::param_group::{scalar_like, scale_tensor, OptimizerStateDict, ParamGroup};

fn validate_unit_closed(opt: &str, name: &str, val: f64) -> FireResult<()> {
    if !val.is_finite() || !(0.0..=1.0).contains(&val) {
        return Err(FireError::InvalidArgument(format!(
            "{opt} invalid {name} value: {val} (expected in [0.0, 1.0])"
        )));
    }
    Ok(())
}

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
