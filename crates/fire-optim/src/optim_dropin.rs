//! Wave 11 Group 26B optimizers (`Adamax`, `ASGD`, `Rprop`, `SparseAdam`) matching PyTorch 2.14.1.
//!
//! All optimizers support multi-[`ParamGroup`] configuration, device-resident tensor updates
//! (zero host-CPU fallbacks on `Device::Igpu`), and checkpointable [`OptimizerStateDict`]
//! serialization.

use std::collections::BTreeMap;

use fire_tensor::{no_grad, Tensor};
use fire_types::{Device, FireError, FireResult, Shape};

use crate::param_group::{scalar_like, scale_tensor, OptimizerStateDict, ParamGroup};

// ============================================================================
// Shared Validation & State-Dict Helpers
// ============================================================================

fn validate_non_neg(opt: &str, name: &str, val: f64) -> FireResult<()> {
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

fn validate_beta(opt: &str, name: &str, val: f64) -> FireResult<()> {
    if !val.is_finite() || !(0.0..1.0).contains(&val) {
        return Err(FireError::InvalidArgument(format!(
            "{opt} invalid {name} value: {val} (expected in [0.0, 1.0))"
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

// ============================================================================
// 1. Adamax (Infinity-Norm Variant of Adam)
// ============================================================================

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

// ============================================================================
// 2. ASGD (Averaged Stochastic Gradient Descent)
// ============================================================================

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

// ============================================================================
// 3. Rprop (Resilient Backpropagation)
// ============================================================================

/// Hyperparameters for [`Rprop`] matching `torch.optim.Rprop`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RpropConfig {
    pub lr: f64,
    pub etas: (f64, f64),
    pub step_sizes: (f64, f64),
    pub maximize: bool,
}

impl Default for RpropConfig {
    fn default() -> Self {
        Self {
            lr: 1e-2,
            etas: (0.5, 1.2),
            step_sizes: (1e-6, 50.0),
            maximize: false,
        }
    }
}

fn validate_rprop_params(lr: f64, etas: (f64, f64), step_sizes: (f64, f64)) -> FireResult<()> {
    validate_non_neg("Rprop", "lr", lr)?;
    if !etas.0.is_finite() || !etas.1.is_finite() || !(0.0 < etas.0 && etas.0 < 1.0 && etas.1 > 1.0)
    {
        return Err(FireError::InvalidArgument(format!(
            "Rprop invalid etas {:?}: expected 0 < eta_minus < 1 < eta_plus",
            etas
        )));
    }
    if !step_sizes.0.is_finite()
        || !step_sizes.1.is_finite()
        || step_sizes.0 < 0.0
        || step_sizes.0 > step_sizes.1
    {
        return Err(FireError::InvalidArgument(format!(
            "Rprop invalid step_sizes {:?}: expected 0 <= step_min <= step_max",
            step_sizes
        )));
    }
    Ok(())
}

/// Device-resident Resilient Backpropagation optimizer matching `torch.optim.Rprop`.
pub struct Rprop {
    groups: Vec<ParamGroup>,
    etas: (f64, f64),
    step_sizes: (f64, f64),
    maximize: bool,
    steps: Vec<Vec<u64>>,
    prev: Vec<Vec<Option<Tensor>>>,
    step_size: Vec<Vec<Option<Tensor>>>,
}

impl Rprop {
    /// Initializes an `Rprop` optimizer over `params` with `config`.
    pub fn new(params: Vec<Tensor>, config: RpropConfig) -> FireResult<Self> {
        let group = ParamGroup::new(params, config.lr);
        Self::from_groups(vec![group], config)
    }

    /// Initializes a multi-group `Rprop` optimizer using per-group `lr` together with
    /// shared `etas`, `step_sizes`, and `maximize` from `config`.
    pub fn from_groups(groups: Vec<ParamGroup>, config: RpropConfig) -> FireResult<Self> {
        validate_rprop_params(config.lr, config.etas, config.step_sizes)?;
        for group in &groups {
            validate_rprop_params(group.lr, config.etas, config.step_sizes)?;
        }
        let steps = groups.iter().map(|g| vec![0u64; g.params.len()]).collect();
        let prev = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        let step_size = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        Ok(Self {
            groups,
            etas: config.etas,
            step_sizes: config.step_sizes,
            maximize: config.maximize,
            steps,
            prev,
            step_size,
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
        self.prev.resize_with(self.groups.len(), Vec::new);
        self.step_size.resize_with(self.groups.len(), Vec::new);
        for (g_idx, group) in self.groups.iter().enumerate() {
            let n = group.params.len();
            self.steps[g_idx].resize(n, 0);
            self.prev[g_idx].resize(n, None);
            self.step_size[g_idx].resize(n, None);
        }
    }

    /// Executes one device-resident `Rprop` step across all parameter groups.
    pub fn step(&mut self) -> FireResult<()> {
        self.sync_state_slots();
        let (etaminus, etaplus) = self.etas;
        let (step_min, step_max) = self.step_sizes;
        let maximize = self.maximize;
        for group in &self.groups {
            validate_rprop_params(group.lr, self.etas, self.step_sizes)?;
        }

        no_grad(|| -> FireResult<()> {
            for (g_idx, group) in self.groups.iter().enumerate() {
                let lr = group.lr;

                for (p_idx, param) in group.params.iter().enumerate() {
                    if param.device() == Device::Meta {
                        continue;
                    }
                    let Some(raw_grad) = param.grad() else {
                        continue;
                    };
                    let mut grad = validate_param_and_grad("Rprop", param, &raw_grad)?;
                    if param.numel() == 0 {
                        self.steps[g_idx][p_idx] += 1;
                        continue;
                    }

                    if !slot_matches(&self.prev[g_idx][p_idx], param.shape(), param)
                        || !slot_matches(&self.step_size[g_idx][p_idx], param.shape(), param)
                    {
                        self.prev[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                        self.step_size[g_idx][p_idx] = Some(Tensor::full_like(param, lr)?);
                    }

                    if maximize {
                        grad = grad.neg()?;
                    }

                    self.steps[g_idx][p_idx] += 1;

                    let prev_grad = self.prev[g_idx][p_idx]
                        .as_ref()
                        .ok_or_else(|| FireError::BackendError("Missing Rprop prev".into()))?;
                    let step_sz_prev = self.step_size[g_idx][p_idx]
                        .as_ref()
                        .ok_or_else(|| FireError::BackendError("Missing Rprop step_size".into()))?;

                    let prod = grad.mul(prev_grad)?;
                    let pos_mask = prod.gt_scalar(0.0)?;
                    let neg_mask = prod.lt_scalar(0.0)?;

                    let eta_plus_t = scalar_like(etaplus, &grad)?;
                    let eta_minus_t = scalar_like(etaminus, &grad)?;
                    let one_t = scalar_like(1.0, &grad)?;

                    let mult_pos = Tensor::where_cond(&pos_mask, &eta_plus_t, &one_t)?;
                    let mult = Tensor::where_cond(&neg_mask, &eta_minus_t, &mult_pos)?;

                    let step_sz_new = step_sz_prev
                        .mul(&mult)?
                        .clamp(Some(step_min), Some(step_max))?;

                    // PyTorch Rprop: zero gradient entries where sign changed before stepping and saving prev.
                    let zero_t = Tensor::zeros_like(&grad)?;
                    let grad_eff = Tensor::where_cond(&neg_mask, &zero_t, &grad)?;

                    let update = grad_eff.sign()?.mul(&step_sz_new)?;
                    let p_new = param.sub(&update)?;
                    param.copy_(&p_new)?;

                    self.prev[g_idx][p_idx] = Some(grad_eff);
                    self.step_size[g_idx][p_idx] = Some(step_sz_new);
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
        self.prev
            .iter()
            .chain(self.step_size.iter())
            .flat_map(|g| g.iter())
            .map(opt_tensor_bytes)
            .sum()
    }

    pub fn state_dict(&self) -> OptimizerStateDict {
        let mut tensors = BTreeMap::new();
        let mut scalars = BTreeMap::new();
        let mut max_step = 0usize;

        scalars.insert("etaminus".into(), self.etas.0);
        scalars.insert("etaplus".into(), self.etas.1);
        scalars.insert("step_size_min".into(), self.step_sizes.0);
        scalars.insert("step_size_max".into(), self.step_sizes.1);
        scalars.insert("maximize".into(), if self.maximize { 1.0 } else { 0.0 });

        for (g_idx, group) in self.groups.iter().enumerate() {
            scalars.insert(format!("g{g_idx}.lr"), group.lr);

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
                    .prev
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.prev"), t.detach());
                }
                if let Some(t) = self
                    .step_size
                    .get(g_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    tensors.insert(format!("g{g_idx}.p{p_idx}.step_size"), t.detach());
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

        let next_etas = (
            state
                .scalars
                .get("etaminus")
                .copied()
                .unwrap_or(self.etas.0),
            state.scalars.get("etaplus").copied().unwrap_or(self.etas.1),
        );
        let next_step_sizes = (
            state
                .scalars
                .get("step_size_min")
                .copied()
                .unwrap_or(self.step_sizes.0),
            state
                .scalars
                .get("step_size_max")
                .copied()
                .unwrap_or(self.step_sizes.1),
        );
        let next_maximize = state
            .scalars
            .get("maximize")
            .map_or(self.maximize, |&v| v != 0.0);

        let mut next_groups = self.groups.clone();
        for (g_idx, group) in next_groups.iter_mut().enumerate() {
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.lr")) {
                group.lr = v;
            }
            validate_rprop_params(group.lr, next_etas, next_step_sizes)?;
        }

        let mut next_steps = vec![Vec::new(); next_groups.len()];
        let mut next_prev = vec![Vec::new(); next_groups.len()];
        let mut next_ss = vec![Vec::new(); next_groups.len()];

        for (g_idx, group) in next_groups.iter().enumerate() {
            for (p_idx, param) in group.params.iter().enumerate() {
                let prev = load_state_tensor(
                    "Rprop",
                    &format!("g{g_idx}.p{p_idx}.prev"),
                    state,
                    param,
                    param.shape(),
                )?;
                let ss = load_state_tensor(
                    "Rprop",
                    &format!("g{g_idx}.p{p_idx}.step_size"),
                    state,
                    param,
                    param.shape(),
                )?;
                let step = load_step_scalar(
                    "Rprop",
                    &format!("g{g_idx}.p{p_idx}.step"),
                    state,
                    prev.is_some() || ss.is_some(),
                )?;
                next_steps[g_idx].push(step);
                next_prev[g_idx].push(prev);
                next_ss[g_idx].push(ss);
            }
        }

        self.etas = next_etas;
        self.step_sizes = next_step_sizes;
        self.maximize = next_maximize;
        self.groups = next_groups;
        self.steps = next_steps;
        self.prev = next_prev;
        self.step_size = next_ss;
        Ok(())
    }
}

// ============================================================================
// 4. SparseAdam (Row/Slice-Sparse Adam)
// ============================================================================

/// Hyperparameters for [`SparseAdam`] matching `torch.optim.SparseAdam`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SparseAdamConfig {
    pub lr: f64,
    pub betas: (f64, f64),
    pub eps: f64,
    pub maximize: bool,
}

impl Default for SparseAdamConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            betas: (0.9, 0.999),
            eps: 1e-8,
            maximize: false,
        }
    }
}

fn validate_sparse_adam_group(group: &ParamGroup) -> FireResult<()> {
    validate_non_neg("SparseAdam", "lr", group.lr)?;
    validate_beta("SparseAdam", "beta1", group.beta1)?;
    validate_beta("SparseAdam", "beta2", group.beta2)?;
    validate_non_neg("SparseAdam", "eps", group.eps)?;
    Ok(())
}

/// Device-resident SparseAdam optimizer matching `torch.optim.SparseAdam`.
///
/// Updates ONLY slices along dimension 0 (or individual elements for 0D/1D tensors) where
/// `grad` contains non-zero entries, leaving zero-gradient rows' parameters and moment
/// buffers (`exp_avg`, `exp_avg_sq`) completely untouched.
pub struct SparseAdam {
    groups: Vec<ParamGroup>,
    maximize: bool,
    steps: Vec<Vec<u64>>,
    exp_avg: Vec<Vec<Option<Tensor>>>,
    exp_avg_sq: Vec<Vec<Option<Tensor>>>,
}

impl SparseAdam {
    /// Initializes a `SparseAdam` optimizer over `params` with `config`.
    pub fn new(params: Vec<Tensor>, config: SparseAdamConfig) -> FireResult<Self> {
        let group = ParamGroup::new(params, config.lr)
            .with_betas(config.betas.0, config.betas.1)
            .with_eps(config.eps);
        Self::from_groups(vec![group], config)
    }

    /// Initializes a multi-group `SparseAdam` optimizer using per-group `lr`, `betas`, and `eps`.
    pub fn from_groups(groups: Vec<ParamGroup>, config: SparseAdamConfig) -> FireResult<Self> {
        for group in &groups {
            validate_sparse_adam_group(group)?;
        }
        let steps = groups.iter().map(|g| vec![0u64; g.params.len()]).collect();
        let exp_avg = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        let exp_avg_sq = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        Ok(Self {
            groups,
            maximize: config.maximize,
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

    /// Executes one device-resident `SparseAdam` step across all parameter groups.
    pub fn step(&mut self) -> FireResult<()> {
        self.sync_state_slots();
        for group in &self.groups {
            validate_sparse_adam_group(group)?;
        }
        let maximize = self.maximize;

        no_grad(|| -> FireResult<()> {
            for (g_idx, group) in self.groups.iter().enumerate() {
                let lr = group.lr;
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
                    let mut grad = validate_param_and_grad("SparseAdam", param, &raw_grad)?;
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

                    if maximize {
                        grad = grad.neg()?;
                    }

                    self.steps[g_idx][p_idx] += 1;
                    let step_f = self.steps[g_idx][p_idx] as f64;

                    let m_prev = self.exp_avg[g_idx][p_idx].as_ref().ok_or_else(|| {
                        FireError::BackendError("Missing SparseAdam exp_avg".into())
                    })?;
                    let v_prev = self.exp_avg_sq[g_idx][p_idx].as_ref().ok_or_else(|| {
                        FireError::BackendError("Missing SparseAdam exp_avg_sq".into())
                    })?;

                    // Device-resident active mask: for rank >= 2, active iff row i along dim 0
                    // has any non-zero gradient entry (matches PyTorch SparseAdam row semantics);
                    // for 0D/1D tensors, active per element where grad != 0.
                    let active_mask = if param.rank() >= 2 {
                        let rows = param.dims()[0];
                        let cols = param.numel() / rows;
                        let mut mask_shape = vec![1usize; param.rank()];
                        mask_shape[0] = rows;
                        grad.abs()?
                            .reshape(&[rows, cols])?
                            .sum_dim(1, true)?
                            .ne_scalar(0.0)?
                            .reshape(&mask_shape)?
                    } else {
                        grad.ne_scalar(0.0)?
                    };

                    let m_cand = m_prev.lerp_scalar(&grad, one_minus_b1)?;
                    let g_sq = grad.mul(&grad)?;
                    let v_cand =
                        scale_tensor(v_prev, b2)?.add(&scale_tensor(&g_sq, one_minus_b2)?)?;

                    let m_new = Tensor::where_cond(&active_mask, &m_cand, m_prev)?;
                    let v_new = Tensor::where_cond(&active_mask, &v_cand, v_prev)?;

                    let bc1 = 1.0 - b1.powf(step_f);
                    let bc2 = 1.0 - b2.powf(step_f);
                    let step_size = lr / bc1;
                    let bc2_sqrt_t = scalar_like(bc2.sqrt(), &v_new)?;
                    let eps_t = scalar_like(eps, &v_new)?;
                    let denom = v_new.sqrt()?.div(&bc2_sqrt_t)?.add(&eps_t)?;

                    let update = scale_tensor(&m_new.div(&denom)?, step_size)?;
                    let p_cand = param.sub(&update)?;
                    let p_new = Tensor::where_cond(&active_mask, &p_cand, param)?;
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
        validate_beta("SparseAdam", "beta1", beta1)?;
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

        scalars.insert("maximize".into(), if self.maximize { 1.0 } else { 0.0 });

        for (g_idx, group) in self.groups.iter().enumerate() {
            scalars.insert(format!("g{g_idx}.lr"), group.lr);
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

        let next_maximize = state
            .scalars
            .get("maximize")
            .map_or(self.maximize, |&v| v != 0.0);

        let mut next_groups = self.groups.clone();
        for (g_idx, group) in next_groups.iter_mut().enumerate() {
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.lr")) {
                group.lr = v;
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
            validate_sparse_adam_group(group)?;
        }

        let mut next_steps = vec![Vec::new(); next_groups.len()];
        let mut next_m = vec![Vec::new(); next_groups.len()];
        let mut next_v = vec![Vec::new(); next_groups.len()];

        for (g_idx, group) in next_groups.iter().enumerate() {
            for (p_idx, param) in group.params.iter().enumerate() {
                let m = load_state_tensor(
                    "SparseAdam",
                    &format!("g{g_idx}.p{p_idx}.exp_avg"),
                    state,
                    param,
                    param.shape(),
                )?;
                let v = load_state_tensor(
                    "SparseAdam",
                    &format!("g{g_idx}.p{p_idx}.exp_avg_sq"),
                    state,
                    param,
                    param.shape(),
                )?;
                let step = load_step_scalar(
                    "SparseAdam",
                    &format!("g{g_idx}.p{p_idx}.step"),
                    state,
                    m.is_some() || v.is_some(),
                )?;
                next_steps[g_idx].push(step);
                next_m[g_idx].push(m);
                next_v[g_idx].push(v);
            }
        }

        self.maximize = next_maximize;
        self.groups = next_groups;
        self.steps = next_steps;
        self.exp_avg = next_m;
        self.exp_avg_sq = next_v;
        Ok(())
    }
}

// ============================================================================
// Unit Tests (PyTorch 2.14.1 Numerical Parity & Checkpoint Round-Trip)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (g - e).abs() <= tol,
                "{label}[{i}]: got {g}, expected {e} (diff={}, tol={tol})",
                (g - e).abs()
            );
        }
    }

    #[test]
    fn adamax_exact_pytorch_trajectory_and_state_roundtrip() -> FireResult<()> {
        let p = Tensor::from_f64(&[1.0, -2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let cfg = AdamaxConfig {
            lr: 0.1,
            betas: (0.9, 0.99),
            eps: 1e-8,
            weight_decay: 0.05,
            maximize: false,
        };
        let mut opt = Adamax::new(vec![p.clone()], cfg)?;

        let mut p_ref = [1.0f64, -2.0];
        let mut m_ref = [0.0f64, 0.0];
        let mut u_ref = [0.0f64, 0.0];
        let grads = [[0.5f64, -0.25], [-0.4, 0.8], [0.2, 0.1]];

        for (step_idx, g_raw) in grads.iter().enumerate() {
            let g_t = Tensor::from_f64(g_raw, &[2], Device::Cpu)?;
            p.set_grad(Some(g_t));
            opt.step()?;

            let t = (step_idx + 1) as f64;
            let clr = cfg.lr / (1.0 - cfg.betas.0.powf(t));
            for i in 0..2 {
                let g = g_raw[i] + cfg.weight_decay * p_ref[i];
                m_ref[i] = cfg.betas.0 * m_ref[i] + (1.0 - cfg.betas.0) * g;
                u_ref[i] = (cfg.betas.1 * u_ref[i]).max(g.abs() + cfg.eps);
                p_ref[i] -= clr * m_ref[i] / u_ref[i];
            }
            assert_close("adamax", &p.to_f64_vec()?, &p_ref, 1e-12);
        }

        // State dict round-trip resumes identically
        let sd = opt.state_dict();
        let p2 = Tensor::from_f64(&p_ref, &[2], Device::Cpu)?.with_requires_grad(true);
        let mut opt2 = Adamax::new(vec![p2.clone()], cfg)?;
        opt2.load_state_dict(&sd)?;

        let g4 = Tensor::from_f64(&[0.3, -0.7], &[2], Device::Cpu)?;
        p.set_grad(Some(g4.clone()));
        p2.set_grad(Some(g4));
        opt.step()?;
        opt2.step()?;
        assert_close("adamax resume", &p2.to_f64_vec()?, &p.to_f64_vec()?, 1e-12);
        Ok(())
    }

    #[test]
    fn asgd_exact_pytorch_trajectory_and_averaging() -> FireResult<()> {
        let p = Tensor::from_f64(&[2.0, -1.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let cfg = ASGDConfig {
            lr: 0.1,
            lambd: 1e-3,
            alpha: 0.75,
            t0: 1.0,
            weight_decay: 0.01,
            maximize: false,
        };
        let mut opt = ASGD::new(vec![p.clone()], cfg)?;

        let mut p_ref = [2.0f64, -1.0];
        let mut ax_ref = [0.0f64, 0.0];
        let mut eta = cfg.lr;
        let mut mu = 1.0f64;

        for step in 1..=4 {
            let g_raw = [0.5 * step as f64, -0.3 * step as f64];
            p.set_grad(Some(Tensor::from_f64(&g_raw, &[2], Device::Cpu)?));
            opt.step()?;

            for i in 0..2 {
                let g = g_raw[i] + cfg.weight_decay * p_ref[i];
                p_ref[i] = p_ref[i] * (1.0 - cfg.lambd * eta) - eta * g;
                if mu != 1.0 {
                    ax_ref[i] += (p_ref[i] - ax_ref[i]) * mu;
                } else {
                    ax_ref[i] = p_ref[i];
                }
            }
            eta = cfg.lr / (1.0 + cfg.lambd * cfg.lr * step as f64).powf(cfg.alpha);
            mu = 1.0 / ((step as f64) - cfg.t0).max(1.0);

            assert_close("asgd p", &p.to_f64_vec()?, &p_ref, 1e-12);
            let ax = opt
                .averaged_param(0, 0)
                .ok_or_else(|| FireError::BackendError("missing ax".into()))?;
            assert_close("asgd ax", &ax.to_f64_vec()?, &ax_ref, 1e-12);
        }

        // State dict round-trip
        let sd = opt.state_dict();
        let p2 = Tensor::from_f64(&p_ref, &[2], Device::Cpu)?.with_requires_grad(true);
        let mut opt2 = ASGD::new(vec![p2.clone()], cfg)?;
        opt2.load_state_dict(&sd)?;
        let g5 = Tensor::from_f64(&[-0.2, 0.4], &[2], Device::Cpu)?;
        p.set_grad(Some(g5.clone()));
        p2.set_grad(Some(g5));
        opt.step()?;
        opt2.step()?;
        assert_close("asgd resume", &p2.to_f64_vec()?, &p.to_f64_vec()?, 1e-12);
        Ok(())
    }

    #[test]
    fn rprop_sign_same_flip_and_zero_parity() -> FireResult<()> {
        let p = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let cfg = RpropConfig {
            lr: 0.1,
            etas: (0.5, 1.2),
            step_sizes: (1e-6, 50.0),
            maximize: false,
        };
        let mut opt = Rprop::new(vec![p.clone()], cfg)?;

        // Step 1: prev=[0, 0] -> prod=[0, 0], step_size stays 0.1, p -= sign(g) * 0.1
        p.set_grad(Some(Tensor::from_f64(&[2.0, -3.0], &[2], Device::Cpu)?));
        opt.step()?;
        assert_close("rprop s1", &p.to_f64_vec()?, &[0.9, 2.1], 1e-12);

        // Step 2: idx 0 same sign (+ -> step_size=0.12, p0=0.9-0.12=0.78);
        //         idx 1 flipped sign (- -> step_size=0.05, grad zeroed so p1 stays 2.1, prev1=0)
        p.set_grad(Some(Tensor::from_f64(&[1.5, 4.0], &[2], Device::Cpu)?));
        opt.step()?;
        assert_close("rprop s2", &p.to_f64_vec()?, &[0.78, 2.1], 1e-12);

        // Step 3: idx 0 same sign (step_size=0.144, p0=0.636);
        //         idx 1 prev1=0 -> prod=0 -> step_size stays 0.05, p1=2.1-0.05=2.05
        p.set_grad(Some(Tensor::from_f64(&[0.5, 2.0], &[2], Device::Cpu)?));
        opt.step()?;
        assert_close("rprop s3", &p.to_f64_vec()?, &[0.636, 2.05], 1e-12);
        Ok(())
    }

    #[test]
    fn sparse_adam_leaves_zero_grad_rows_untouched() -> FireResult<()> {
        let p = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let cfg = SparseAdamConfig {
            lr: 0.1,
            betas: (0.9, 0.999),
            eps: 1e-8,
            maximize: false,
        };
        let mut opt = SparseAdam::new(vec![p.clone()], cfg)?;

        // Step 1: only row 0 has non-zero grad; rows 1 and 2 are zero.
        let g1 = Tensor::from_f64(&[0.5, -0.5, 0.0, 0.0, 0.0, 0.0], &[3, 2], Device::Cpu)?;
        p.set_grad(Some(g1));
        opt.step()?;
        let v1 = p.to_f64_vec()?;
        // Rows 1 and 2 untouched
        assert_close("sparse s1 row1-2", &v1[2..], &[3.0, 4.0, 5.0, 6.0], 1e-15);
        // Row 0 moved by exact Adam step 1 (~ +-0.1)
        assert!((v1[0] - 0.9).abs() < 1e-6 && (v1[1] - 2.1).abs() < 1e-6);

        // Step 2: row 0 now has zero grad, row 2 has non-zero grad.
        // Row 0 MUST NOT move (even though its exp_avg != 0 from step 1!) and its moments stay frozen!
        let row0_after_s1 = [v1[0], v1[1]];
        let sd1 = opt.state_dict();
        let m1_vals = sd1
            .tensors
            .get("g0.p0.exp_avg")
            .ok_or_else(|| FireError::BackendError("missing exp_avg".into()))?
            .to_f64_vec()?;

        let g2 = Tensor::from_f64(&[0.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[3, 2], Device::Cpu)?;
        p.set_grad(Some(g2));
        opt.step()?;
        let v2 = p.to_f64_vec()?;
        assert_close("sparse s2 row0 frozen", &v2[0..2], &row0_after_s1, 1e-15);
        assert_close("sparse s2 row1 frozen", &v2[2..4], &[3.0, 4.0], 1e-15);
        assert!(v2[4] < 5.0);
        // Row 0 moment buffer must also remain completely frozen
        let sd2 = opt.state_dict();
        let m2_vals = sd2
            .tensors
            .get("g0.p0.exp_avg")
            .ok_or_else(|| FireError::BackendError("missing exp_avg".into()))?
            .to_f64_vec()?;
        assert_close(
            "sparse s2 row0 moment frozen",
            &m2_vals[0..2],
            &m1_vals[0..2],
            1e-15,
        );
        Ok(())
    }
}
