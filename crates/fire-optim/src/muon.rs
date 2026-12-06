//! Device-resident Muon optimizer matching PyTorch 2.14.1 `torch.optim.Muon` (`_muon.py`)
//! with quintic bfloat16 Newton-Schulz orthogonalization and decoupled weight decay.

use std::collections::BTreeMap;

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use crate::param_group::{scale_tensor, OptimizerStateDict, ParamGroup};

/// Default quintic Newton-Schulz polynomial coefficients `(a, b, c)` from PyTorch `_muon.py`.
pub const DEFAULT_NS_COEFFICIENTS: (f64, f64, f64) = (3.4445, -4.7750, 2.0315);

/// Learning-rate scaling rule applied to orthogonalized 2D matrix updates in [`Muon`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdjustLrFn {
    /// Keller Jordan's original scaling: `lr * sqrt(max(1.0, rows / cols))`.
    Original,
    /// Moonshot RMS-matching scaling: `lr * 0.2 * sqrt(max(rows, cols))`.
    MatchRmsAdamW,
    /// Bernstein's unclamped spectral scaling: `lr * sqrt(rows / cols)`.
    SpectralUnclamped,
}

impl AdjustLrFn {
    #[inline]
    fn to_code(self) -> f64 {
        match self {
            Self::Original => 0.0,
            Self::MatchRmsAdamW => 1.0,
            Self::SpectralUnclamped => 2.0,
        }
    }

    fn from_code(code: f64) -> FireResult<Self> {
        if code == 0.0 {
            Ok(Self::Original)
        } else if code == 1.0 {
            Ok(Self::MatchRmsAdamW)
        } else if code == 2.0 {
            Ok(Self::SpectralUnclamped)
        } else {
            Err(FireError::InvalidArgument(format!(
                "Muon load_state_dict invalid adjust_lr_fn code {code} (expected 0.0, 1.0, or 2.0)"
            )))
        }
    }
}

/// Hyperparameters for [`Muon`] matching PyTorch 2.14.1 `torch.optim.Muon`.
#[derive(Debug, Clone, Copy)]
pub struct MuonConfig {
    pub lr: f64,
    pub weight_decay: f64,
    pub momentum: f64,
    pub nesterov: bool,
    pub ns_coefficients: (f64, f64, f64),
    pub eps: f64,
    pub ns_steps: usize,
    pub adjust_lr_fn: AdjustLrFn,
}

impl Default for MuonConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            weight_decay: 0.1,
            momentum: 0.95,
            nesterov: true,
            ns_coefficients: DEFAULT_NS_COEFFICIENTS,
            eps: 1e-7,
            ns_steps: 5,
            adjust_lr_fn: AdjustLrFn::Original,
        }
    }
}

fn validate_muon_config(config: &MuonConfig) -> FireResult<()> {
    if !config.lr.is_finite() || config.lr < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "Muon learning rate must be finite and >= 0, got {}",
            config.lr
        )));
    }
    if !config.weight_decay.is_finite() || config.weight_decay < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "Muon weight_decay must be finite and >= 0, got {}",
            config.weight_decay
        )));
    }
    if !config.momentum.is_finite() || config.momentum < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "Muon momentum must be finite and >= 0, got {}",
            config.momentum
        )));
    }
    if !config.eps.is_finite() || config.eps < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "Muon eps must be finite and >= 0, got {}",
            config.eps
        )));
    }
    if config.ns_steps == 0 || config.ns_steps >= 100 {
        return Err(FireError::InvalidArgument(format!(
            "Muon ns_steps must be in 1..100, got {}",
            config.ns_steps
        )));
    }
    let (a, b, c) = config.ns_coefficients;
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "Muon ns_coefficients must be finite, got ({a}, {b}, {c})"
        )));
    }
    Ok(())
}

fn validate_muon_group(group: &ParamGroup) -> FireResult<()> {
    if !group.lr.is_finite() || group.lr < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "Muon learning rate must be finite and >= 0, got {}",
            group.lr
        )));
    }
    if !group.weight_decay.is_finite() || group.weight_decay < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "Muon weight_decay must be finite and >= 0, got {}",
            group.weight_decay
        )));
    }
    if !group.momentum.is_finite() || group.momentum < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "Muon momentum must be finite and >= 0, got {}",
            group.momentum
        )));
    }
    for p in &group.params {
        if p.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "Muon only supports 2D parameters, got shape {}",
                p.shape()
            )));
        }
        if !p.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Muon expects floating-point parameters, got {}",
                p.dtype()
            )));
        }
    }
    Ok(())
}

/// Computes `AdjustLR(lr, shape)` matching PyTorch `_muon.py::_adjust_lr`.
#[inline]
fn adjust_lr(lr: f64, adjust_lr_fn: AdjustLrFn, rows: usize, cols: usize) -> f64 {
    let a = rows as f64;
    let b = cols as f64;
    let ratio = match adjust_lr_fn {
        AdjustLrFn::Original => 1.0f64.max(a / b).sqrt(),
        AdjustLrFn::MatchRmsAdamW => 0.2 * (rows.max(cols) as f64).sqrt(),
        AdjustLrFn::SpectralUnclamped => (a / b).sqrt(),
    };
    lr * ratio
}

/// Quintic Newton-Schulz orthogonalization matching PyTorch `_muon.py::_zeropower_via_newtonschulz`.
fn zeropower_via_newtonschulz(
    update: &Tensor,
    ns_coefficients: (f64, f64, f64),
    ns_steps: usize,
    eps: f64,
) -> FireResult<Tensor> {
    if ns_steps == 0 || ns_steps >= 100 {
        return Err(FireError::InvalidArgument(format!(
            "Muon ns_steps must be in 1..100, got {ns_steps}"
        )));
    }
    if update.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "Muon Newton-Schulz requires a 2D matrix, got shape {}",
            update.shape()
        )));
    }

    let (a, b, c) = ns_coefficients;
    let rows = update.dims()[0];
    let cols = update.dims()[1];
    let transposed = rows > cols;

    // Exact PyTorch line 56: `ortho_grad = grad.to(dtype=torch.bfloat16, copy=True)`
    let mut ortho = if update.dtype() == DType::BF16 {
        update.clone_tensor()?
    } else {
        update.to_dtype(DType::BF16)?
    };
    if transposed {
        ortho = ortho.transpose(0, 1)?.contiguous()?;
    }

    // Ensure spectral norm is at most 1: `ortho_grad.div_(ortho_grad.norm().clamp(min=eps))`
    let norm = ortho.vector_norm(2.0, &[], false)?.clamp(Some(eps), None)?;
    ortho = ortho.div(&norm)?;

    for _ in 0..ns_steps {
        let gram = ortho.matmul(&ortho.transpose(0, 1)?)?;
        let gram_update = gram.addmm(&gram, &gram, b, c)?;
        ortho = ortho.addmm(&gram_update, &ortho, a, 1.0)?;
    }

    if transposed {
        ortho = ortho.transpose(0, 1)?.contiguous()?;
    }
    Ok(ortho)
}

/// Device-resident Muon optimizer for 2D hidden-layer weight matrices matching `torch.optim.Muon`.
pub struct Muon {
    groups: Vec<ParamGroup>,
    config: MuonConfig,
    momentum_buffers: Vec<Vec<Option<Tensor>>>,
    step_count: usize,
}

impl Muon {
    /// Creates a `Muon` optimizer over 2D `params` with hyperparameters `config`.
    pub fn new(params: Vec<Tensor>, config: MuonConfig) -> FireResult<Self> {
        validate_muon_config(&config)?;
        let group = ParamGroup::new(params, config.lr)
            .with_weight_decay(config.weight_decay)
            .with_momentum(config.momentum)
            .with_nesterov(config.nesterov)
            .with_eps(config.eps);
        Self::from_groups(vec![group], config)
    }

    /// Creates a multi-group `Muon` optimizer.
    ///
    /// Each [`ParamGroup`] supplies per-group `lr`, `weight_decay`, `momentum`, and `nesterov`,
    /// while `config` supplies shared Newton-Schulz settings (`ns_coefficients`, `eps`,
    /// `ns_steps`, and `adjust_lr_fn`).
    pub fn from_groups(groups: Vec<ParamGroup>, config: MuonConfig) -> FireResult<Self> {
        validate_muon_config(&config)?;
        for group in &groups {
            validate_muon_group(group)?;
        }
        let momentum_buffers = groups.iter().map(|g| vec![None; g.params.len()]).collect();
        Ok(Self {
            groups,
            config,
            momentum_buffers,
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
        self.momentum_buffers
            .resize_with(self.groups.len(), Vec::new);
        for (g_idx, group) in self.groups.iter().enumerate() {
            self.momentum_buffers[g_idx].resize(group.params.len(), None);
        }
    }

    /// Performs one Muon optimization step across all 2D parameters that hold a gradient.
    pub fn step(&mut self) -> FireResult<()> {
        self.sync_state_slots();
        validate_muon_config(&self.config)?;
        for group in &self.groups {
            validate_muon_group(group)?;
        }

        let ns_coefficients = self.config.ns_coefficients;
        let ns_steps = self.config.ns_steps;
        let eps = self.config.eps;
        let adjust_lr_fn = self.config.adjust_lr_fn;

        no_grad(|| -> FireResult<()> {
            for (g_idx, group) in self.groups.iter().enumerate() {
                let lr = group.lr;
                let wd = group.weight_decay;
                let momentum = group.momentum;
                let nesterov = group.nesterov;

                for (p_idx, param) in group.params.iter().enumerate() {
                    if param.device() == Device::Meta {
                        continue;
                    }
                    let Some(raw_grad) = param.grad() else {
                        continue;
                    };
                    if !raw_grad.dtype().is_floating_point() {
                        return Err(FireError::DTypeMismatch(format!(
                            "Muon expects floating-point grad, got {}",
                            raw_grad.dtype()
                        )));
                    }
                    if param.device() != raw_grad.device() {
                        return Err(FireError::DeviceMismatch(format!(
                            "Muon param device {} differs from grad device {}",
                            param.device(),
                            raw_grad.device()
                        )));
                    }
                    if raw_grad.rank() != 2 || param.shape() != raw_grad.shape() {
                        return Err(FireError::ShapeMismatch(format!(
                            "Muon requires matching 2D param {} and grad {}",
                            param.shape(),
                            raw_grad.shape()
                        )));
                    }
                    if param.numel() == 0 {
                        continue;
                    }

                    let grad = if raw_grad.dtype() == param.dtype() {
                        raw_grad.detach()
                    } else {
                        raw_grad.to_dtype(param.dtype())?.detach()
                    };

                    let need_init = match &self.momentum_buffers[g_idx][p_idx] {
                        Some(buf) => {
                            buf.shape() != param.shape()
                                || buf.dtype() != param.dtype()
                                || buf.device() != param.device()
                        }
                        None => true,
                    };
                    if need_init {
                        self.momentum_buffers[g_idx][p_idx] = Some(Tensor::zeros_like(param)?);
                    }

                    let buf_prev =
                        self.momentum_buffers[g_idx][p_idx]
                            .as_ref()
                            .ok_or_else(|| {
                                FireError::BackendError("Missing Muon momentum buffer".into())
                            })?;

                    // Exact PyTorch line 344: `buf.lerp_(grad, 1 - momentum)`
                    let buf_new =
                        buf_prev.add(&scale_tensor(&grad.sub(buf_prev)?, 1.0 - momentum)?)?;

                    // Exact PyTorch line 345: `update = grad.lerp(buf, momentum) if nesterov else buf`
                    let update = if nesterov {
                        grad.add(&scale_tensor(&buf_new.sub(&grad)?, momentum)?)?
                    } else {
                        buf_new.clone()
                    };

                    let ortho_bf16 =
                        zeropower_via_newtonschulz(&update, ns_coefficients, ns_steps, eps)?;
                    let ortho = if ortho_bf16.dtype() == param.dtype() {
                        ortho_bf16
                    } else {
                        ortho_bf16.to_dtype(param.dtype())?
                    };

                    let rows = param.dims()[0];
                    let cols = param.dims()[1];
                    let adj_lr = adjust_lr(lr, adjust_lr_fn, rows, cols);

                    let p_decayed = if wd != 0.0 {
                        scale_tensor(param, 1.0 - lr * wd)?
                    } else {
                        param.detach()
                    };
                    let p_new = p_decayed.sub(&scale_tensor(&ortho, adj_lr)?)?;
                    param.copy_(&p_new)?;

                    self.momentum_buffers[g_idx][p_idx] = Some(buf_new);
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

    /// Updates the learning rate on all parameter groups and stored config.
    #[inline]
    pub fn set_lr(&mut self, lr: f64) {
        self.config.lr = lr;
        for group in &mut self.groups {
            group.lr = lr;
        }
    }

    /// Current learning rate of the first parameter group (or `config.lr` if no groups exist).
    #[inline]
    pub fn lr(&self) -> f64 {
        self.groups.first().map_or(self.config.lr, |g| g.lr)
    }

    /// Updates the momentum factor on all parameter groups and stored config after validation.
    pub fn set_momentum(&mut self, momentum: f64) -> FireResult<()> {
        if !momentum.is_finite() || momentum < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "Muon momentum must be finite and >= 0, got {momentum}"
            )));
        }
        self.config.momentum = momentum;
        for group in &mut self.groups {
            group.momentum = momentum;
        }
        Ok(())
    }

    /// Total physical bytes consumed by allocated device-resident Muon momentum buffers.
    pub fn state_bytes(&self) -> usize {
        let mut total = 0usize;
        for group_bufs in &self.momentum_buffers {
            for buf in group_bufs.iter().flatten() {
                if buf.device() != Device::Meta {
                    total += buf.numel() * buf.dtype().byte_size();
                }
            }
        }
        total
    }

    /// Exports Muon momentum buffers and group hyperparameters as an [`OptimizerStateDict`].
    pub fn state_dict(&self) -> OptimizerStateDict {
        let mut tensors = BTreeMap::new();
        let mut scalars = BTreeMap::new();

        scalars.insert("ns_a".into(), self.config.ns_coefficients.0);
        scalars.insert("ns_b".into(), self.config.ns_coefficients.1);
        scalars.insert("ns_c".into(), self.config.ns_coefficients.2);
        scalars.insert("eps".into(), self.config.eps);
        scalars.insert("ns_steps".into(), self.config.ns_steps as f64);
        scalars.insert("adjust_lr_fn".into(), self.config.adjust_lr_fn.to_code());

        for (g_idx, group) in self.groups.iter().enumerate() {
            scalars.insert(format!("g{g_idx}.lr"), group.lr);
            scalars.insert(format!("g{g_idx}.weight_decay"), group.weight_decay);
            scalars.insert(format!("g{g_idx}.momentum"), group.momentum);
            scalars.insert(
                format!("g{g_idx}.nesterov"),
                if group.nesterov { 1.0 } else { 0.0 },
            );

            for p_idx in 0..group.params.len() {
                if let Some(buf) = self
                    .momentum_buffers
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

    /// Restores Muon momentum buffers and group hyperparameters from `state`.
    pub fn load_state_dict(&mut self, state: &OptimizerStateDict) -> FireResult<()> {
        self.sync_state_slots();

        let mut next_config = self.config;
        if let Some(&v) = state.scalars.get("ns_a") {
            next_config.ns_coefficients.0 = v;
        }
        if let Some(&v) = state.scalars.get("ns_b") {
            next_config.ns_coefficients.1 = v;
        }
        if let Some(&v) = state.scalars.get("ns_c") {
            next_config.ns_coefficients.2 = v;
        }
        if let Some(&v) = state.scalars.get("eps") {
            next_config.eps = v;
        }
        if let Some(&v) = state.scalars.get("ns_steps") {
            if !v.is_finite() || v < 1.0 || v >= 100.0 {
                return Err(FireError::InvalidArgument(format!(
                    "Muon load_state_dict invalid ns_steps {v}"
                )));
            }
            next_config.ns_steps = v.round() as usize;
        }
        if let Some(&v) = state.scalars.get("adjust_lr_fn") {
            next_config.adjust_lr_fn = AdjustLrFn::from_code(v)?;
        }
        validate_muon_config(&next_config)?;

        let mut next_groups = self.groups.clone();
        for (g_idx, group) in next_groups.iter_mut().enumerate() {
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.lr")) {
                group.lr = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.weight_decay")) {
                group.weight_decay = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.momentum")) {
                group.momentum = v;
            }
            if let Some(&v) = state.scalars.get(&format!("g{g_idx}.nesterov")) {
                group.nesterov = v != 0.0;
            }
            validate_muon_group(group)?;
        }

        let mut next_bufs = vec![Vec::new(); next_groups.len()];
        for (g_idx, group) in next_groups.iter().enumerate() {
            next_bufs[g_idx].reserve(group.params.len());
            for (p_idx, param) in group.params.iter().enumerate() {
                let key = format!("g{g_idx}.p{p_idx}.momentum_buffer");
                let loaded = match state.tensors.get(&key) {
                    Some(t) => {
                        if t.shape() != param.shape() {
                            return Err(FireError::ShapeMismatch(format!(
                                "Muon load_state_dict {key} shape {} differs from param shape {}",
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
                next_bufs[g_idx].push(loaded);
            }
        }

        self.config = next_config;
        self.groups = next_groups;
        self.momentum_buffers = next_bufs;
        self.step_count = state.step;
        Ok(())
    }
}
