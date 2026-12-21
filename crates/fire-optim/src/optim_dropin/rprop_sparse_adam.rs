//! Device-resident `Rprop` and `SparseAdam` optimizers.

use std::collections::BTreeMap;

use fire_tensor::{no_grad, Tensor};
use fire_types::{Device, FireError, FireResult};

use super::adamax_asgd::{
    load_state_tensor, load_step_scalar, opt_tensor_bytes, slot_matches, validate_beta,
    validate_non_neg, validate_param_and_grad, zero_grad_groups,
};
use crate::param_group::{scalar_like, scale_tensor, OptimizerStateDict, ParamGroup};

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
