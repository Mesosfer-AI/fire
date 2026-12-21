//! Unified [`Scheduler`] trait, trait adapters for built-in schedulers, and standalone
//! drop-in schedulers (`ConstantLR`, `MultiplicativeLR`, `CosineAnnealingWarmRestarts`, `CyclicLR`).

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fmt;

use fire_types::{FireError, FireResult};

use crate::scheduler::{CosineAnnealingLR, LinearLR, StepLR};
use crate::schedulers_ext::{ExponentialLR, MultiStepLR, OneCycleLR, PolynomialLR};

/// Flat checkpointable state dictionary for learning rate schedulers.
pub type SchedulerStateDict = BTreeMap<String, f64>;

pub(super) fn validate_non_neg_lr(name: &str, field: &str, val: f64) -> FireResult<()> {
    if !val.is_finite() || val < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "{name} invalid {field}: {val} (expected finite >= 0.0)"
        )));
    }
    Ok(())
}

pub(super) fn read_state_usize(
    name: &str,
    state: &SchedulerStateDict,
    key: &str,
) -> FireResult<Option<usize>> {
    match state.get(key) {
        Some(&v) => {
            if !v.is_finite() || v < 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "{name} load_state_dict invalid {key}: {v}"
                )));
            }
            Ok(Some(v.round() as usize))
        }
        None => Ok(None),
    }
}

pub(super) fn read_state_f64(
    name: &str,
    state: &SchedulerStateDict,
    key: &str,
) -> FireResult<Option<f64>> {
    match state.get(key) {
        Some(&v) => {
            if !v.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "{name} load_state_dict non-finite {key}: {v}"
                )));
            }
            Ok(Some(v))
        }
        None => Ok(None),
    }
}

/// Common interface implemented by all Fire learning rate schedulers.
pub trait Scheduler: Send + Sync {
    /// Advances the scheduler by one step/epoch and returns the updated learning rate.
    fn step(&mut self) -> f64;

    /// Returns the learning rate at the current epoch/step.
    fn get_last_lr(&self) -> f64;

    /// Returns the base learning rate used for relative multiplicative composition.
    fn base_lr(&self) -> f64;

    /// Returns the current epoch/step counter (`0` immediately after construction).
    fn last_epoch(&self) -> usize;

    /// Serializes scheduler state into a flat [`SchedulerStateDict`].
    fn state_dict(&self) -> SchedulerStateDict;

    /// Restores scheduler state from a previously saved [`SchedulerStateDict`].
    fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()>;
}

fn advance_existing_scheduler(
    name: &str,
    cur_epoch: usize,
    state: &SchedulerStateDict,
    mut step_once: impl FnMut() -> f64,
) -> FireResult<()> {
    if let Some(target) = read_state_usize(name, state, "last_epoch")? {
        if target < cur_epoch {
            return Err(FireError::InvalidArgument(format!(
                "{name} load_state_dict cannot rewind last_epoch from {cur_epoch} to {target}"
            )));
        }
        for _ in cur_epoch..target {
            let _ = step_once();
        }
    }
    Ok(())
}

impl Scheduler for StepLR {
    fn step(&mut self) -> f64 {
        StepLR::step(self)
    }

    fn get_last_lr(&self) -> f64 {
        StepLR::last_lr(self)
    }

    fn base_lr(&self) -> f64 {
        StepLR::base_lr(self)
    }

    fn last_epoch(&self) -> usize {
        StepLR::last_epoch(self)
    }

    fn state_dict(&self) -> SchedulerStateDict {
        let mut s = BTreeMap::new();
        s.insert("last_epoch".into(), self.last_epoch() as f64);
        s.insert("last_lr".into(), self.last_lr());
        s
    }

    fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        let cur = self.last_epoch();
        advance_existing_scheduler("StepLR", cur, state, || StepLR::step(self))
    }
}

impl Scheduler for CosineAnnealingLR {
    fn step(&mut self) -> f64 {
        CosineAnnealingLR::step(self)
    }

    fn get_last_lr(&self) -> f64 {
        CosineAnnealingLR::last_lr(self)
    }

    fn base_lr(&self) -> f64 {
        CosineAnnealingLR::base_lr(self)
    }

    fn last_epoch(&self) -> usize {
        CosineAnnealingLR::last_epoch(self)
    }

    fn state_dict(&self) -> SchedulerStateDict {
        let mut s = BTreeMap::new();
        s.insert("last_epoch".into(), self.last_epoch() as f64);
        s.insert("last_lr".into(), self.last_lr());
        s
    }

    fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        let cur = self.last_epoch();
        advance_existing_scheduler("CosineAnnealingLR", cur, state, || {
            CosineAnnealingLR::step(self)
        })
    }
}

impl Scheduler for LinearLR {
    fn step(&mut self) -> f64 {
        LinearLR::step(self)
    }

    fn get_last_lr(&self) -> f64 {
        LinearLR::last_lr(self)
    }

    fn base_lr(&self) -> f64 {
        LinearLR::base_lr(self)
    }

    fn last_epoch(&self) -> usize {
        LinearLR::last_epoch(self)
    }

    fn state_dict(&self) -> SchedulerStateDict {
        let mut s = BTreeMap::new();
        s.insert("last_epoch".into(), self.last_epoch() as f64);
        s.insert("last_lr".into(), self.last_lr());
        s
    }

    fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        let cur = self.last_epoch();
        advance_existing_scheduler("LinearLR", cur, state, || LinearLR::step(self))
    }
}

impl Scheduler for ExponentialLR {
    fn step(&mut self) -> f64 {
        ExponentialLR::step(self)
    }

    fn get_last_lr(&self) -> f64 {
        ExponentialLR::last_lr(self)
    }

    fn base_lr(&self) -> f64 {
        self.lr_at(0)
    }

    fn last_epoch(&self) -> usize {
        ExponentialLR::last_epoch(self)
    }

    fn state_dict(&self) -> SchedulerStateDict {
        let mut s = BTreeMap::new();
        s.insert("last_epoch".into(), self.last_epoch() as f64);
        s.insert("last_lr".into(), self.last_lr());
        s
    }

    fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        let cur = self.last_epoch();
        advance_existing_scheduler("ExponentialLR", cur, state, || ExponentialLR::step(self))
    }
}

impl Scheduler for PolynomialLR {
    fn step(&mut self) -> f64 {
        PolynomialLR::step(self)
    }

    fn get_last_lr(&self) -> f64 {
        PolynomialLR::last_lr(self)
    }

    fn base_lr(&self) -> f64 {
        self.lr_at(0)
    }

    fn last_epoch(&self) -> usize {
        PolynomialLR::last_epoch(self)
    }

    fn state_dict(&self) -> SchedulerStateDict {
        let mut s = BTreeMap::new();
        s.insert("last_epoch".into(), self.last_epoch() as f64);
        s.insert("last_lr".into(), self.last_lr());
        s
    }

    fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        let cur = self.last_epoch();
        advance_existing_scheduler("PolynomialLR", cur, state, || PolynomialLR::step(self))
    }
}

impl Scheduler for MultiStepLR {
    fn step(&mut self) -> f64 {
        MultiStepLR::step(self)
    }

    fn get_last_lr(&self) -> f64 {
        MultiStepLR::last_lr(self)
    }

    fn base_lr(&self) -> f64 {
        self.lr_at(0)
    }

    fn last_epoch(&self) -> usize {
        MultiStepLR::last_epoch(self)
    }

    fn state_dict(&self) -> SchedulerStateDict {
        let mut s = BTreeMap::new();
        s.insert("last_epoch".into(), self.last_epoch() as f64);
        s.insert("last_lr".into(), self.last_lr());
        s
    }

    fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        let cur = self.last_epoch();
        advance_existing_scheduler("MultiStepLR", cur, state, || MultiStepLR::step(self))
    }
}

impl Scheduler for OneCycleLR {
    fn step(&mut self) -> f64 {
        OneCycleLR::step(self)
    }

    fn get_last_lr(&self) -> f64 {
        OneCycleLR::last_lr(self)
    }

    fn base_lr(&self) -> f64 {
        self.initial_lr()
    }

    fn last_epoch(&self) -> usize {
        OneCycleLR::last_epoch(self)
    }

    fn state_dict(&self) -> SchedulerStateDict {
        let mut s = BTreeMap::new();
        s.insert("last_epoch".into(), self.last_epoch() as f64);
        s.insert("last_lr".into(), self.last_lr());
        s
    }

    fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        let cur = self.last_epoch();
        advance_existing_scheduler("OneCycleLR", cur, state, || OneCycleLR::step(self))
    }
}

/// Multiplies `base_lr` by constant `factor` for epochs `0..total_iters`, then restores `base_lr`
/// for epochs `>= total_iters`, matching `torch.optim.lr_scheduler.ConstantLR`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantLR {
    base_lr: f64,
    factor: f64,
    total_iters: usize,
    last_epoch: usize,
}

impl ConstantLR {
    /// Creates a `ConstantLR` scheduler (`factor` in `[0.0, 1.0]`, PyTorch defaults: `factor = 1/3`, `total_iters = 5`).
    pub fn new(base_lr: f64, factor: f64, total_iters: usize) -> FireResult<Self> {
        validate_non_neg_lr("ConstantLR", "base_lr", base_lr)?;
        if !factor.is_finite() || !(0.0..=1.0).contains(&factor) {
            return Err(FireError::InvalidArgument(format!(
                "ConstantLR factor must be in [0.0, 1.0], got {factor}"
            )));
        }
        Ok(Self {
            base_lr,
            factor,
            total_iters,
            last_epoch: 0,
        })
    }

    /// Creates a `ConstantLR` scheduler using PyTorch defaults (`factor = 1.0 / 3.0`, `total_iters = 5`).
    pub fn with_defaults(base_lr: f64) -> FireResult<Self> {
        Self::new(base_lr, 1.0 / 3.0, 5)
    }

    /// Closed-form learning rate at `step`: `base_lr * factor` for `step < total_iters`, else `base_lr`.
    #[inline]
    pub fn lr_at(&self, step: usize) -> f64 {
        if step < self.total_iters {
            self.base_lr * self.factor
        } else {
            self.base_lr
        }
    }

    /// Advances `last_epoch` by 1 and returns the updated learning rate.
    pub fn step(&mut self) -> f64 {
        self.last_epoch += 1;
        self.lr_at(self.last_epoch)
    }

    /// Returns the learning rate at the current `last_epoch`.
    #[inline]
    pub fn get_last_lr(&self) -> f64 {
        self.lr_at(self.last_epoch)
    }

    /// Alias for [`Self::get_last_lr`].
    #[inline]
    pub fn last_lr(&self) -> f64 {
        self.get_last_lr()
    }

    #[inline]
    pub fn last_epoch(&self) -> usize {
        self.last_epoch
    }

    #[inline]
    pub fn base_lr(&self) -> f64 {
        self.base_lr
    }

    #[inline]
    pub fn factor(&self) -> f64 {
        self.factor
    }

    #[inline]
    pub fn total_iters(&self) -> usize {
        self.total_iters
    }

    pub fn state_dict(&self) -> SchedulerStateDict {
        let mut s = BTreeMap::new();
        s.insert("base_lr".into(), self.base_lr);
        s.insert("factor".into(), self.factor);
        s.insert("total_iters".into(), self.total_iters as f64);
        s.insert("last_epoch".into(), self.last_epoch as f64);
        s.insert("last_lr".into(), self.get_last_lr());
        s
    }

    pub fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        let next_base = read_state_f64("ConstantLR", state, "base_lr")?.unwrap_or(self.base_lr);
        let next_factor = read_state_f64("ConstantLR", state, "factor")?.unwrap_or(self.factor);
        let next_iters =
            read_state_usize("ConstantLR", state, "total_iters")?.unwrap_or(self.total_iters);
        let next_epoch =
            read_state_usize("ConstantLR", state, "last_epoch")?.unwrap_or(self.last_epoch);
        validate_non_neg_lr("ConstantLR", "base_lr", next_base)?;
        if !(0.0..=1.0).contains(&next_factor) {
            return Err(FireError::InvalidArgument(format!(
                "ConstantLR load_state_dict invalid factor: {next_factor}"
            )));
        }
        self.base_lr = next_base;
        self.factor = next_factor;
        self.total_iters = next_iters;
        self.last_epoch = next_epoch;
        Ok(())
    }

    pub(super) fn reset(&mut self) {
        self.last_epoch = 0;
    }
}

impl Scheduler for ConstantLR {
    fn step(&mut self) -> f64 {
        ConstantLR::step(self)
    }

    fn get_last_lr(&self) -> f64 {
        ConstantLR::get_last_lr(self)
    }

    fn base_lr(&self) -> f64 {
        self.base_lr
    }

    fn last_epoch(&self) -> usize {
        self.last_epoch
    }

    fn state_dict(&self) -> SchedulerStateDict {
        ConstantLR::state_dict(self)
    }

    fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        ConstantLR::load_state_dict(self, state)
    }
}

/// Multiplies the current learning rate by `lr_lambda(step)` on every `step()`,
/// matching `torch.optim.lr_scheduler.MultiplicativeLR`.
pub struct MultiplicativeLR {
    base_lr: f64,
    current_lr: f64,
    lr_lambda: Box<dyn Fn(usize) -> f64 + Send + Sync>,
    last_epoch: usize,
}

impl fmt::Debug for MultiplicativeLR {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultiplicativeLR")
            .field("base_lr", &self.base_lr)
            .field("current_lr", &self.current_lr)
            .field("last_epoch", &self.last_epoch)
            .finish()
    }
}

impl MultiplicativeLR {
    /// Creates a `MultiplicativeLR` scheduler starting at `current_lr = base_lr` (`last_epoch = 0`).
    pub fn new<F>(base_lr: f64, lr_lambda: F) -> FireResult<Self>
    where
        F: Fn(usize) -> f64 + Send + Sync + 'static,
    {
        validate_non_neg_lr("MultiplicativeLR", "base_lr", base_lr)?;
        Ok(Self {
            base_lr,
            current_lr: base_lr,
            lr_lambda: Box::new(lr_lambda),
            last_epoch: 0,
        })
    }

    /// Advances `last_epoch` by 1 and multiplies `current_lr` by `lr_lambda(last_epoch)`.
    pub fn step(&mut self) -> f64 {
        self.last_epoch += 1;
        self.current_lr *= (self.lr_lambda)(self.last_epoch);
        self.current_lr
    }

    #[inline]
    pub fn get_last_lr(&self) -> f64 {
        self.current_lr
    }

    #[inline]
    pub fn last_lr(&self) -> f64 {
        self.current_lr
    }

    #[inline]
    pub fn last_epoch(&self) -> usize {
        self.last_epoch
    }

    #[inline]
    pub fn base_lr(&self) -> f64 {
        self.base_lr
    }

    pub fn state_dict(&self) -> SchedulerStateDict {
        let mut s = BTreeMap::new();
        s.insert("base_lr".into(), self.base_lr);
        s.insert("current_lr".into(), self.current_lr);
        s.insert("last_epoch".into(), self.last_epoch as f64);
        s.insert("last_lr".into(), self.current_lr);
        s
    }

    pub fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        let next_base =
            read_state_f64("MultiplicativeLR", state, "base_lr")?.unwrap_or(self.base_lr);
        let next_cur = match read_state_f64("MultiplicativeLR", state, "current_lr")? {
            Some(v) => v,
            None => {
                read_state_f64("MultiplicativeLR", state, "last_lr")?.unwrap_or(self.current_lr)
            }
        };
        let next_epoch =
            read_state_usize("MultiplicativeLR", state, "last_epoch")?.unwrap_or(self.last_epoch);
        validate_non_neg_lr("MultiplicativeLR", "base_lr", next_base)?;
        self.base_lr = next_base;
        self.current_lr = next_cur;
        self.last_epoch = next_epoch;
        Ok(())
    }

    pub(super) fn reset(&mut self) {
        self.last_epoch = 0;
        self.current_lr = self.base_lr;
    }
}

impl Scheduler for MultiplicativeLR {
    fn step(&mut self) -> f64 {
        MultiplicativeLR::step(self)
    }

    fn get_last_lr(&self) -> f64 {
        MultiplicativeLR::get_last_lr(self)
    }

    fn base_lr(&self) -> f64 {
        self.base_lr
    }

    fn last_epoch(&self) -> usize {
        self.last_epoch
    }

    fn state_dict(&self) -> SchedulerStateDict {
        MultiplicativeLR::state_dict(self)
    }

    fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        MultiplicativeLR::load_state_dict(self, state)
    }
}

/// SGDR cosine annealing schedule with warm restarts matching
/// `torch.optim.lr_scheduler.CosineAnnealingWarmRestarts`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CosineAnnealingWarmRestarts {
    base_lr: f64,
    t_0: usize,
    t_mult: usize,
    eta_min: f64,
    t_i: usize,
    t_cur: f64,
    last_epoch: usize,
    last_lr: f64,
}

impl CosineAnnealingWarmRestarts {
    /// Creates a `CosineAnnealingWarmRestarts` scheduler (`t_0 >= 1`, `t_mult >= 1`).
    pub fn new(base_lr: f64, t_0: usize, t_mult: usize, eta_min: f64) -> FireResult<Self> {
        validate_non_neg_lr("CosineAnnealingWarmRestarts", "base_lr", base_lr)?;
        validate_non_neg_lr("CosineAnnealingWarmRestarts", "eta_min", eta_min)?;
        if t_0 == 0 {
            return Err(FireError::InvalidArgument(
                "CosineAnnealingWarmRestarts t_0 must be >= 1, got 0".into(),
            ));
        }
        if t_mult == 0 {
            return Err(FireError::InvalidArgument(
                "CosineAnnealingWarmRestarts t_mult must be >= 1, got 0".into(),
            ));
        }
        let mut sched = Self {
            base_lr,
            t_0,
            t_mult,
            eta_min,
            t_i: t_0,
            t_cur: 0.0,
            last_epoch: 0,
            last_lr: base_lr,
        };
        sched.last_lr = sched.compute_lr();
        Ok(sched)
    }

    #[inline]
    fn compute_lr(&self) -> f64 {
        self.eta_min
            + 0.5
                * (self.base_lr - self.eta_min)
                * (1.0 + (PI * self.t_cur / self.t_i as f64).cos())
    }

    /// Advances the schedule by one integer epoch/step, restarting `t_cur` and scaling `t_i`
    /// by `t_mult` whenever `t_cur >= t_i`.
    pub fn step(&mut self) -> f64 {
        self.last_epoch += 1;
        self.t_cur += 1.0;
        if self.t_cur >= self.t_i as f64 {
            self.t_cur -= self.t_i as f64;
            self.t_i = self.t_i.saturating_mul(self.t_mult);
        }
        self.last_lr = self.compute_lr();
        self.last_lr
    }

    /// Evaluates and advances the schedule at an explicit (possibly fractional) `epoch >= 0.0`,
    /// matching PyTorch `CosineAnnealingWarmRestarts.step(epoch)`.
    pub fn step_epoch(&mut self, epoch: f64) -> FireResult<f64> {
        if !epoch.is_finite() || epoch < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "CosineAnnealingWarmRestarts epoch must be finite and >= 0, got {epoch}"
            )));
        }
        let t0_f = self.t_0 as f64;
        if epoch >= t0_f {
            if self.t_mult == 1 {
                self.t_i = self.t_0;
                self.t_cur = epoch % t0_f;
            } else {
                let tm = self.t_mult as f64;
                let n = ((epoch / t0_f) * (tm - 1.0) + 1.0).log(tm).floor().max(0.0);
                let tm_pow_n = tm.powf(n);
                let mut t_cur = epoch - t0_f * (tm_pow_n - 1.0) / (tm - 1.0);
                let mut t_i = (t0_f * tm_pow_n).round().max(1.0) as usize;
                let max_ti = usize::MAX / self.t_mult.max(1);
                while t_cur >= t_i as f64 && t_i <= max_ti {
                    t_cur -= t_i as f64;
                    t_i *= self.t_mult;
                }
                if t_cur < 0.0 {
                    t_cur = 0.0;
                }
                self.t_cur = t_cur;
                self.t_i = t_i;
            }
        } else {
            self.t_i = self.t_0;
            self.t_cur = epoch;
        }
        self.last_epoch = epoch.floor() as usize;
        self.last_lr = self.compute_lr();
        Ok(self.last_lr)
    }

    #[inline]
    pub fn get_last_lr(&self) -> f64 {
        self.last_lr
    }

    #[inline]
    pub fn last_lr(&self) -> f64 {
        self.last_lr
    }

    #[inline]
    pub fn last_epoch(&self) -> usize {
        self.last_epoch
    }

    #[inline]
    pub fn base_lr(&self) -> f64 {
        self.base_lr
    }

    #[inline]
    pub fn t_cur(&self) -> f64 {
        self.t_cur
    }

    #[inline]
    pub fn t_i(&self) -> usize {
        self.t_i
    }

    pub fn state_dict(&self) -> SchedulerStateDict {
        let mut s = BTreeMap::new();
        s.insert("base_lr".into(), self.base_lr);
        s.insert("t_0".into(), self.t_0 as f64);
        s.insert("t_mult".into(), self.t_mult as f64);
        s.insert("eta_min".into(), self.eta_min);
        s.insert("t_i".into(), self.t_i as f64);
        s.insert("t_cur".into(), self.t_cur);
        s.insert("last_epoch".into(), self.last_epoch as f64);
        s.insert("last_lr".into(), self.last_lr);
        s
    }

    pub fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        let next_base = read_state_f64("CosineAnnealingWarmRestarts", state, "base_lr")?
            .unwrap_or(self.base_lr);
        let next_eta = read_state_f64("CosineAnnealingWarmRestarts", state, "eta_min")?
            .unwrap_or(self.eta_min);
        let next_t0 =
            read_state_usize("CosineAnnealingWarmRestarts", state, "t_0")?.unwrap_or(self.t_0);
        let next_tm = read_state_usize("CosineAnnealingWarmRestarts", state, "t_mult")?
            .unwrap_or(self.t_mult);
        let next_ti =
            read_state_usize("CosineAnnealingWarmRestarts", state, "t_i")?.unwrap_or(self.t_i);
        let next_tcur =
            read_state_f64("CosineAnnealingWarmRestarts", state, "t_cur")?.unwrap_or(self.t_cur);
        let next_epoch = read_state_usize("CosineAnnealingWarmRestarts", state, "last_epoch")?
            .unwrap_or(self.last_epoch);
        validate_non_neg_lr("CosineAnnealingWarmRestarts", "base_lr", next_base)?;
        validate_non_neg_lr("CosineAnnealingWarmRestarts", "eta_min", next_eta)?;
        if next_t0 == 0 || next_tm == 0 || next_ti == 0 || next_tcur < 0.0 {
            return Err(FireError::InvalidArgument(
                "CosineAnnealingWarmRestarts load_state_dict invalid restart parameters".into(),
            ));
        }
        self.base_lr = next_base;
        self.eta_min = next_eta;
        self.t_0 = next_t0;
        self.t_mult = next_tm;
        self.t_i = next_ti;
        self.t_cur = next_tcur;
        self.last_epoch = next_epoch;
        self.last_lr = self.compute_lr();
        Ok(())
    }

    pub(super) fn reset(&mut self) {
        self.t_i = self.t_0;
        self.t_cur = 0.0;
        self.last_epoch = 0;
        self.last_lr = self.compute_lr();
    }
}

impl Scheduler for CosineAnnealingWarmRestarts {
    fn step(&mut self) -> f64 {
        CosineAnnealingWarmRestarts::step(self)
    }

    fn get_last_lr(&self) -> f64 {
        CosineAnnealingWarmRestarts::get_last_lr(self)
    }

    fn base_lr(&self) -> f64 {
        self.base_lr
    }

    fn last_epoch(&self) -> usize {
        self.last_epoch
    }

    fn state_dict(&self) -> SchedulerStateDict {
        CosineAnnealingWarmRestarts::state_dict(self)
    }

    fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        CosineAnnealingWarmRestarts::load_state_dict(self, state)
    }
}

/// Amplitude scaling policy for [`CyclicLR`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CyclicMode {
    /// Constant amplitude triangular cycle (`scale = 1.0`).
    Triangular,
    /// Halves cycle amplitude after each cycle (`scale = 1 / 2^(cycle - 1)`).
    Triangular2,
    /// Exponentially decays amplitude per iteration (`scale = gamma^iter`).
    ExpRange,
}

impl CyclicMode {
    /// Parses a PyTorch mode string (`"triangular"`, `"triangular2"`, or `"exp_range"`).
    pub fn parse(mode: &str) -> FireResult<Self> {
        match mode {
            "triangular" => Ok(Self::Triangular),
            "triangular2" => Ok(Self::Triangular2),
            "exp_range" => Ok(Self::ExpRange),
            other => Err(FireError::InvalidArgument(format!(
                "CyclicLR unsupported mode '{other}' (expected \"triangular\", \"triangular2\", or \"exp_range\")"
            ))),
        }
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Triangular => "triangular",
            Self::Triangular2 => "triangular2",
            Self::ExpRange => "exp_range",
        }
    }

    #[inline]
    fn to_code(self) -> f64 {
        match self {
            Self::Triangular => 0.0,
            Self::Triangular2 => 1.0,
            Self::ExpRange => 2.0,
        }
    }

    fn from_code(code: f64) -> FireResult<Self> {
        match code.round() as i64 {
            0 => Ok(Self::Triangular),
            1 => Ok(Self::Triangular2),
            2 => Ok(Self::ExpRange),
            _ => Err(FireError::InvalidArgument(format!(
                "CyclicLR invalid serialized mode code: {code}"
            ))),
        }
    }
}

/// Cyclical learning rate policy matching `torch.optim.lr_scheduler.CyclicLR`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CyclicLR {
    base_lr: f64,
    max_lr: f64,
    step_size_up: usize,
    step_size_down: usize,
    mode: CyclicMode,
    gamma: f64,
    last_epoch: usize,
}

impl CyclicLR {
    /// Creates a `CyclicLR` scheduler accepting mode strings `"triangular"`, `"triangular2"`,
    /// or `"exp_range"` (`step_size_down` defaults to `step_size_up` when `None`).
    pub fn new(
        base_lr: f64,
        max_lr: f64,
        step_size_up: usize,
        step_size_down: Option<usize>,
        mode: &str,
        gamma: f64,
    ) -> FireResult<Self> {
        let parsed = CyclicMode::parse(mode)?;
        Self::with_mode(base_lr, max_lr, step_size_up, step_size_down, parsed, gamma)
    }

    /// Creates a `CyclicLR` scheduler with an explicit [`CyclicMode`].
    pub fn with_mode(
        base_lr: f64,
        max_lr: f64,
        step_size_up: usize,
        step_size_down: Option<usize>,
        mode: CyclicMode,
        gamma: f64,
    ) -> FireResult<Self> {
        validate_non_neg_lr("CyclicLR", "base_lr", base_lr)?;
        validate_non_neg_lr("CyclicLR", "max_lr", max_lr)?;
        let down = step_size_down.unwrap_or(step_size_up);
        if step_size_up == 0 || down == 0 {
            return Err(FireError::InvalidArgument(format!(
                "CyclicLR requires step_size_up > 0 and step_size_down > 0, got ({step_size_up}, {down})"
            )));
        }
        if !gamma.is_finite() || gamma < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "CyclicLR gamma must be finite and >= 0, got {gamma}"
            )));
        }
        Ok(Self {
            base_lr,
            max_lr,
            step_size_up,
            step_size_down: down,
            mode,
            gamma,
            last_epoch: 0,
        })
    }

    /// Closed-form learning rate at iteration `iter` matching PyTorch `CyclicLR.get_lr`.
    pub fn lr_at(&self, iter: usize) -> f64 {
        let total_size = (self.step_size_up + self.step_size_down) as f64;
        let scale_ratio = (self.step_size_up as f64) / total_size;
        let iter_f = iter as f64;
        let cycle = (1.0 + iter_f / total_size).floor();
        let x = 1.0 + iter_f / total_size - cycle;
        let scale_factor = if x <= scale_ratio {
            x / scale_ratio
        } else {
            (x - 1.0) / (scale_ratio - 1.0)
        }
        .max(0.0);

        let mode_scale = match self.mode {
            CyclicMode::Triangular => 1.0,
            CyclicMode::Triangular2 => 1.0 / 2.0_f64.powf(cycle - 1.0),
            CyclicMode::ExpRange => {
                if iter <= i32::MAX as usize {
                    self.gamma.powi(iter as i32)
                } else {
                    self.gamma.powf(iter_f)
                }
            }
        };

        self.base_lr + (self.max_lr - self.base_lr) * scale_factor * mode_scale
    }

    /// Advances iteration counter by 1 and returns the updated learning rate.
    pub fn step(&mut self) -> f64 {
        self.last_epoch += 1;
        self.lr_at(self.last_epoch)
    }

    #[inline]
    pub fn get_last_lr(&self) -> f64 {
        self.lr_at(self.last_epoch)
    }

    #[inline]
    pub fn last_lr(&self) -> f64 {
        self.get_last_lr()
    }

    #[inline]
    pub fn last_epoch(&self) -> usize {
        self.last_epoch
    }

    #[inline]
    pub fn base_lr(&self) -> f64 {
        self.base_lr
    }

    #[inline]
    pub fn max_lr(&self) -> f64 {
        self.max_lr
    }

    #[inline]
    pub fn mode(&self) -> CyclicMode {
        self.mode
    }

    pub fn state_dict(&self) -> SchedulerStateDict {
        let mut s = BTreeMap::new();
        s.insert("base_lr".into(), self.base_lr);
        s.insert("max_lr".into(), self.max_lr);
        s.insert("step_size_up".into(), self.step_size_up as f64);
        s.insert("step_size_down".into(), self.step_size_down as f64);
        s.insert("mode".into(), self.mode.to_code());
        s.insert("gamma".into(), self.gamma);
        s.insert("last_epoch".into(), self.last_epoch as f64);
        s.insert("last_lr".into(), self.get_last_lr());
        s
    }

    pub fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        let next_base = read_state_f64("CyclicLR", state, "base_lr")?.unwrap_or(self.base_lr);
        let next_max = read_state_f64("CyclicLR", state, "max_lr")?.unwrap_or(self.max_lr);
        let next_up =
            read_state_usize("CyclicLR", state, "step_size_up")?.unwrap_or(self.step_size_up);
        let next_down =
            read_state_usize("CyclicLR", state, "step_size_down")?.unwrap_or(self.step_size_down);
        let next_mode = match read_state_f64("CyclicLR", state, "mode")? {
            Some(c) => CyclicMode::from_code(c)?,
            None => self.mode,
        };
        let next_gamma = read_state_f64("CyclicLR", state, "gamma")?.unwrap_or(self.gamma);
        let next_epoch =
            read_state_usize("CyclicLR", state, "last_epoch")?.unwrap_or(self.last_epoch);
        let validated = Self::with_mode(
            next_base,
            next_max,
            next_up,
            Some(next_down),
            next_mode,
            next_gamma,
        )?;
        *self = validated;
        self.last_epoch = next_epoch;
        Ok(())
    }

    pub(super) fn reset(&mut self) {
        self.last_epoch = 0;
    }
}

impl Scheduler for CyclicLR {
    fn step(&mut self) -> f64 {
        CyclicLR::step(self)
    }

    fn get_last_lr(&self) -> f64 {
        CyclicLR::get_last_lr(self)
    }

    fn base_lr(&self) -> f64 {
        self.base_lr
    }

    fn last_epoch(&self) -> usize {
        self.last_epoch
    }

    fn state_dict(&self) -> SchedulerStateDict {
        CyclicLR::state_dict(self)
    }

    fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        CyclicLR::load_state_dict(self, state)
    }
}
