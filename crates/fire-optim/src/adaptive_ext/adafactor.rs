//! Device-resident sublinear-memory `Adafactor` optimizer.

use std::collections::BTreeMap;

use fire_tensor::{no_grad, Tensor};
use fire_types::{Device, FireError, FireResult, Shape};

use super::adam_nadam_radam::{
    load_state_tensor, load_step_scalar, opt_tensor_bytes, slot_matches, validate_non_neg,
    validate_param_and_grad, zero_grad_groups,
};
use crate::param_group::{scale_tensor, OptimizerStateDict, ParamGroup};

fn read_scalar_f64(t: &Tensor) -> FireResult<f64> {
    t.to_f64_vec()?
        .first()
        .copied()
        .ok_or_else(|| FireError::BackendError("Empty scalar reduction result".into()))
}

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
