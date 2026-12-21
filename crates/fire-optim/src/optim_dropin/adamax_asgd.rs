//! Device-resident `Adamax` and `ASGD` optimizers plus shared validation and state helpers.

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

fn validate_finite(opt: &str, name: &str, val: f64) -> FireResult<()> {
    if !val.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "{opt} invalid {name} value: {val} (expected finite)"
        )));
    }
    Ok(())
}

pub(super) fn validate_beta(opt: &str, name: &str, val: f64) -> FireResult<()> {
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

/// Hyperparameters for [`Adamax`] matching `torch.optim.Adamax`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamaxConfig {
    pub lr: f64,
    pub betas: (f64, f64),
    pub eps: f64,
    pub weight_decay: f64,
    pub maximize: bool,
}

impl Default for AdamaxConfig {
    fn default() -> Self {
        Self {
            lr: 2e-3,
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: 0.0,
            maximize: false,
        }
    }
}

fn validate_adamax_group(group: &ParamGroup) -> FireResult<()> {
    validate_non_neg("Adamax", "lr", group.lr)?;
    validate_beta("Adamax", "beta1", group.beta1)?;
    validate_beta("Adamax", "beta2", group.beta2)?;
    validate_non_neg("Adamax", "eps", group.eps)?;
    validate_non_neg("Adamax", "weight_decay", group.weight_decay)?;
    Ok(())
}

/// Device-resident Adamax optimizer matching `torch.optim.Adamax`:
///
/// - `g_t = grad + wd * p`
/// - `m_t = beta1 * m_{t-1} + (1 - beta1) * g_t`
/// - `u_t = max(beta2 * u_{t-1}, |g_t| + eps)`
/// - `p_t = p_{t-1} - (lr / (1 - beta1^t)) * m_t / u_t`
pub struct Adamax {
    groups: Vec<ParamGroup>,
    maximize: bool,
    steps: Vec<Vec<u64>>,
    exp_avg: Vec<Vec<Option<Tensor>>>,
    exp_inf: Vec<Vec<Option<Tensor>>>,
}

impl Adamax {
    /// Initializes an `Adamax` optimizer over `params` with `config`.
    pub fn new(params: Vec<Tensor>, config: AdamaxConfig) -> FireResult<Self> {
        let group = ParamGroup::new(params, config.lr)
            .with_betas(config.betas.0, config.betas.1)
            .with_eps(config.eps)
            .with_weight_decay(config.weight_decay);
        Self::from_groups(vec![group], config)
    }

    /// Initializes a multi-group `Adamax` optimizer using per-group `lr`, `betas`, `eps`,
    /// and `weight_decay` together with `maximize` from `config`.
    pub fn from_groups(groups: Vec<ParamGroup>, config: AdamaxConfig) -> FireResult<Self> {
        for group in &groups {
            validate_adamax_group(group)?;
        }
        let steps = groups.iter().map(|g| vec![0u64; g.params.len()]).collect();
        let exp_avg = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        let exp_inf = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        Ok(Self {
            groups,
            maximize: config.maximize,
            steps,
            exp_avg,
            exp_inf,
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
        self.exp_inf.resize_with(self.groups.len(), Vec::new);
        for (g_idx, group) in self.groups.iter().enumerate() {
            let n = group.params.len();
            self.steps[g_idx].resize(n, 0);
            self.exp_avg[g_idx].resize(n, None);
            self.exp_inf[g_idx].resize(n, None);
        }
    }

    /// Executes one device-resident `Adamax` step across all parameter groups.
    pub fn step(&mut self) -> FireResult<()> {
        self.sync_state_slots();
        for group in &self.groups {
            validate_adamax_group(group)?;
        }
        let maximize = self.maximize;

        no_grad(|| -> FireResult<()> {
            for (g_idx, group) in self.groups.iter().enumerate() {
                let lr = group.lr;
                let wd = group.weight_decay;
                let b1 = group.beta1;
                let b2 = group.beta2;
                let eps = group.eps;
                let one_minus_b1 = 1.0 - b1;

                for (p_idx, param) in group.params.iter().enumerate() {
                    if param.device() == Device::Meta {
                        continue;
                    }
                    let Some(raw_grad) = param.grad() else {
                        continue;
                    };
                    let mut grad = validate_param_and_grad("Adamax", param, &raw_grad)?;
                    if param.numel() == 0 {
                        self.steps[g_idx][p_idx] += 1;
                        continue;
                    }

                    if !slot_matches(&self.exp_avg[g_idx][p_idx], param.shape(), param)
                        || !slot_matches(&self.exp_inf[g_idx][p_idx], param.shape(), param)
                    {
                        self.exp_avg[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                        self.exp_inf[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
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
                        .ok_or_else(|| FireError::BackendError("Missing Adamax exp_avg".into()))?;
                    let u_prev = self.exp_inf[g_idx][p_idx]
                        .as_ref()
                        .ok_or_else(|| FireError::BackendError("Missing Adamax exp_inf".into()))?;

                    let m_new = m_prev.lerp_scalar(&grad, one_minus_b1)?;
                    let eps_t = scalar_like(eps, &grad)?;
                    let g_abs_eps = grad.abs()?.add(&eps_t)?;
                    let u_scaled = scale_tensor(u_prev, b2)?;
                    let u_new = u_scaled.maximum(&g_abs_eps)?;

                    let bias_correction = 1.0 - b1.powf(step_f);
                    let clr = lr / bias_correction;
                    let update = scale_tensor(&m_new.div(&u_new)?, clr)?;
                    let p_new = param.sub(&update)?;
                    param.copy_(&p_new)?;

                    self.exp_avg[g_idx][p_idx] = Some(m_new);
                    self.exp_inf[g_idx][p_idx] = Some(u_new);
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
        validate_beta("Adamax", "beta1", beta1)?;
        for group in &mut self.groups {
            group.beta1 = beta1;
        }
        Ok(())
    }

    pub fn state_bytes(&self) -> usize {
        self.exp_avg
            .iter()
            .chain(self.exp_inf.iter())
            .flat_map(|g| g.iter())
            .map(opt_tensor_bytes)
            .sum()
    }

    pub fn state_dict(&self) -> OptimizerStateDict {
        let mut tensors = BTreeMap::new();
        let mut scalars = BTreeMap::new();
        let mut max_step = 0usize;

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
                    .exp_inf
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.exp_inf"), t.detach());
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
            validate_adamax_group(group)?;
        }

        let mut next_steps = vec![Vec::new(); next_groups.len()];
        let mut next_m = vec![Vec::new(); next_groups.len()];
        let mut next_u = vec![Vec::new(); next_groups.len()];

        for (g_idx, group) in next_groups.iter().enumerate() {
            for (p_idx, param) in group.params.iter().enumerate() {
                let m = load_state_tensor(
                    "Adamax",
                    &format!("g{g_idx}.p{p_idx}.exp_avg"),
                    state,
                    param,
                    param.shape(),
                )?;
                let u = load_state_tensor(
                    "Adamax",
                    &format!("g{g_idx}.p{p_idx}.exp_inf"),
                    state,
                    param,
                    param.shape(),
                )?;
                let step = load_step_scalar(
                    "Adamax",
                    &format!("g{g_idx}.p{p_idx}.step"),
                    state,
                    m.is_some() || u.is_some(),
                )?;
                next_steps[g_idx].push(step);
                next_m[g_idx].push(m);
                next_u[g_idx].push(u);
            }
        }

        self.maximize = next_maximize;
        self.groups = next_groups;
        self.steps = next_steps;
        self.exp_avg = next_m;
        self.exp_inf = next_u;
        Ok(())
    }
}

/// Hyperparameters for [`ASGD`] matching `torch.optim.ASGD`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ASGDConfig {
    pub lr: f64,
    pub lambd: f64,
    pub alpha: f64,
    pub t0: f64,
    pub weight_decay: f64,
    pub maximize: bool,
}

impl Default for ASGDConfig {
    fn default() -> Self {
        Self {
            lr: 1e-2,
            lambd: 1e-4,
            alpha: 0.75,
            t0: 1e6,
            weight_decay: 0.0,
            maximize: false,
        }
    }
}

fn validate_asgd_config(config: ASGDConfig) -> FireResult<()> {
    validate_non_neg("ASGD", "lr", config.lr)?;
    validate_finite("ASGD", "lambd", config.lambd)?;
    validate_finite("ASGD", "alpha", config.alpha)?;
    validate_finite("ASGD", "t0", config.t0)?;
    validate_non_neg("ASGD", "weight_decay", config.weight_decay)?;
    Ok(())
}

fn validate_asgd_group(group: &ParamGroup) -> FireResult<()> {
    validate_non_neg("ASGD", "lr", group.lr)?;
    validate_non_neg("ASGD", "weight_decay", group.weight_decay)?;
    Ok(())
}

/// Device-resident Averaged Stochastic Gradient Descent optimizer matching `torch.optim.ASGD`:
///
/// - `step += 1`, `g = grad + wd * p`
/// - `p = p * (1 - lambd * eta) - eta * g` (using previous step's `eta`, initialized to `lr`)
/// - `ax = if mu != 1.0 { ax + (p - ax) * mu } else { p }` (using previous `mu`, initialized to `1.0`)
/// - `eta = lr / (1 + lambd * lr * step)^alpha`, `mu = 1 / max(1, step - t0)`
pub struct ASGD {
    groups: Vec<ParamGroup>,
    lambd: f64,
    alpha: f64,
    t0: f64,
    maximize: bool,
    steps: Vec<Vec<u64>>,
    etas: Vec<Vec<Option<f64>>>,
    mus: Vec<Vec<f64>>,
    ax: Vec<Vec<Option<Tensor>>>,
}

impl ASGD {
    /// Initializes an `ASGD` optimizer over `params` with `config`.
    pub fn new(params: Vec<Tensor>, config: ASGDConfig) -> FireResult<Self> {
        let group = ParamGroup::new(params, config.lr).with_weight_decay(config.weight_decay);
        Self::from_groups(vec![group], config)
    }

    /// Initializes a multi-group `ASGD` optimizer using per-group `lr` and `weight_decay`
    /// together with shared `lambd`, `alpha`, `t0`, and `maximize` from `config`.
    pub fn from_groups(groups: Vec<ParamGroup>, config: ASGDConfig) -> FireResult<Self> {
        validate_asgd_config(config)?;
        for group in &groups {
            validate_asgd_group(group)?;
        }
        let steps = groups.iter().map(|g| vec![0u64; g.params.len()]).collect();
        let etas = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        let mus = groups
            .iter()
            .map(|g| vec![1.0f64; g.params.len()])
            .collect();
        let ax = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        Ok(Self {
            groups,
            lambd: config.lambd,
            alpha: config.alpha,
            t0: config.t0,
            maximize: config.maximize,
            steps,
            etas,
            mus,
            ax,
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

    /// Returns the Polyak-Ruppert averaged parameter buffer `ax` for `(group_idx, param_idx)`, if initialized.
    pub fn averaged_param(&self, group_idx: usize, param_idx: usize) -> Option<&Tensor> {
        self.ax
            .get(group_idx)
            .and_then(|g| g.get(param_idx))
            .and_then(Option::as_ref)
    }

    fn sync_state_slots(&mut self) {
        self.steps.resize_with(self.groups.len(), Vec::new);
        self.etas.resize_with(self.groups.len(), Vec::new);
        self.mus.resize_with(self.groups.len(), Vec::new);
        self.ax.resize_with(self.groups.len(), Vec::new);
        for (g_idx, group) in self.groups.iter().enumerate() {
            let n = group.params.len();
            self.steps[g_idx].resize(n, 0);
            self.etas[g_idx].resize(n, None);
            self.mus[g_idx].resize(n, 1.0);
            self.ax[g_idx].resize(n, None);
        }
    }

    /// Executes one device-resident `ASGD` step across all parameter groups.
    pub fn step(&mut self) -> FireResult<()> {
        self.sync_state_slots();
        validate_finite("ASGD", "lambd", self.lambd)?;
        validate_finite("ASGD", "alpha", self.alpha)?;
        validate_finite("ASGD", "t0", self.t0)?;
        for group in &self.groups {
            validate_asgd_group(group)?;
        }
        let lambd = self.lambd;
        let alpha = self.alpha;
        let t0 = self.t0;
        let maximize = self.maximize;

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
                    let mut grad = validate_param_and_grad("ASGD", param, &raw_grad)?;

                    let eta = self.etas[g_idx][p_idx].unwrap_or(lr);
                    let mu = self.mus[g_idx][p_idx];

                    if param.numel() == 0 {
                        self.steps[g_idx][p_idx] += 1;
                        let step_f = self.steps[g_idx][p_idx] as f64;
                        self.etas[g_idx][p_idx] =
                            Some(lr / (1.0 + lambd * lr * step_f).powf(alpha));
                        self.mus[g_idx][p_idx] = 1.0 / (step_f - t0).max(1.0);
                        continue;
                    }

                    if !slot_matches(&self.ax[g_idx][p_idx], param.shape(), param) {
                        self.ax[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                    }

                    if maximize {
                        grad = grad.neg()?;
                    }

                    self.steps[g_idx][p_idx] += 1;
                    let step_f = self.steps[g_idx][p_idx] as f64;

                    if wd != 0.0 {
                        grad = grad.add(&scale_tensor(param, wd)?)?;
                    }

                    // Decay term: param = param * (1 - lambd * eta) - eta * grad
                    let decayed = scale_tensor(param, 1.0 - lambd * eta)?;
                    let p_new = decayed.sub(&scale_tensor(&grad, eta)?)?;
                    param.copy_(&p_new)?;

                    // Averaging: if mu != 1 { ax += (param - ax) * mu } else { ax = param }
                    let ax_new = if mu != 1.0 {
                        let ax_prev = self.ax[g_idx][p_idx]
                            .as_ref()
                            .ok_or_else(|| FireError::BackendError("Missing ASGD ax".into()))?;
                        ax_prev.add(&scale_tensor(&p_new.sub(ax_prev)?, mu)?)?
                    } else {
                        p_new.clone_tensor()?
                    };
                    self.ax[g_idx][p_idx] = Some(ax_new);

                    // Update eta and mu for the next step
                    self.etas[g_idx][p_idx] = Some(lr / (1.0 + lambd * lr * step_f).powf(alpha));
                    self.mus[g_idx][p_idx] = 1.0 / (step_f - t0).max(1.0);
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
        self.ax
            .iter()
            .flat_map(|g| g.iter())
            .map(opt_tensor_bytes)
            .sum()
    }

    pub fn state_dict(&self) -> OptimizerStateDict {
        let mut tensors = BTreeMap::new();
        let mut scalars = BTreeMap::new();
        let mut max_step = 0usize;

        scalars.insert("lambd".into(), self.lambd);
        scalars.insert("alpha".into(), self.alpha);
        scalars.insert("t0".into(), self.t0);
        scalars.insert("maximize".into(), if self.maximize { 1.0 } else { 0.0 });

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

                if let Some(eta) = self
                    .etas
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .copied()
                    .flatten()
                {
                    scalars.insert(format!("g{g_idx}.p{p_idx}.eta"), eta);
                }
                let mu = self
                    .mus
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .copied()
                    .unwrap_or(1.0);
                scalars.insert(format!("g{g_idx}.p{p_idx}.mu"), mu);

                if let Some(t) = self
                    .ax
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.ax"), t.detach());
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

        let next_lambd = state.scalars.get("lambd").copied().unwrap_or(self.lambd);
        let next_alpha = state.scalars.get("alpha").copied().unwrap_or(self.alpha);
        let next_t0 = state.scalars.get("t0").copied().unwrap_or(self.t0);
        let next_maximize = state
            .scalars
            .get("maximize")
            .map_or(self.maximize, |&v| v != 0.0);
        validate_finite("ASGD", "lambd", next_lambd)?;
        validate_finite("ASGD", "alpha", next_alpha)?;
        validate_finite("ASGD", "t0", next_t0)?;

        let mut next_groups = self.groups.clone();
        for (g_idx, group) in next_groups.iter_mut().enumerate() {
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.lr")) {
                group.lr = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.weight_decay")) {
                group.weight_decay = v;
            }
            validate_asgd_group(group)?;
        }

        let mut next_steps = vec![Vec::new(); next_groups.len()];
        let mut next_etas = vec![Vec::new(); next_groups.len()];
        let mut next_mus = vec![Vec::new(); next_groups.len()];
        let mut next_ax = vec![Vec::new(); next_groups.len()];

        for (g_idx, group) in next_groups.iter().enumerate() {
            for (p_idx, param) in group.params.iter().enumerate() {
                let ax = load_state_tensor(
                    "ASGD",
                    &format!("g{g_idx}.p{p_idx}.ax"),
                    state,
                    param,
                    param.shape(),
                )?;
                let step = load_step_scalar(
                    "ASGD",
                    &format!("g{g_idx}.p{p_idx}.step"),
                    state,
                    ax.is_some(),
                )?;
                let eta = state
                    .scalars
                    .get(&format!("g{g_idx}.p{p_idx}.eta"))
                    .copied();
                if let Some(e) = eta {
                    validate_finite("ASGD", "eta", e)?;
                }
                let mu = state
                    .scalars
                    .get(&format!("g{g_idx}.p{p_idx}.mu"))
                    .copied()
                    .unwrap_or(1.0);
                validate_finite("ASGD", "mu", mu)?;

                next_steps[g_idx].push(step);
                next_etas[g_idx].push(eta);
                next_mus[g_idx].push(mu);
                next_ax[g_idx].push(ax);
            }
        }

        self.lambd = next_lambd;
        self.alpha = next_alpha;
        self.t0 = next_t0;
        self.maximize = next_maximize;
        self.groups = next_groups;
        self.steps = next_steps;
        self.etas = next_etas;
        self.mus = next_mus;
        self.ax = next_ax;
        Ok(())
    }
}
