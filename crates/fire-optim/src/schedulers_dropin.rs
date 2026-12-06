//! Wave 11 Group 26B learning rate schedulers (`ConstantLR`, `MultiplicativeLR`,
//! `CosineAnnealingWarmRestarts`, `CyclicLR`, `ChainedScheduler`, `SequentialLR`)
//! plus unified [`Scheduler`] trait and [`AnyScheduler`] wrapper matching PyTorch 2.14.1.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fmt;

use fire_types::{FireError, FireResult};

use crate::scheduler::{CosineAnnealingLR, LinearLR, StepLR};
use crate::schedulers_ext::{ExponentialLR, MultiStepLR, OneCycleLR, PolynomialLR};

/// Flat checkpointable state dictionary for learning rate schedulers.
pub type SchedulerStateDict = BTreeMap<String, f64>;

fn validate_non_neg_lr(name: &str, field: &str, val: f64) -> FireResult<()> {
    if !val.is_finite() || val < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "{name} invalid {field}: {val} (expected finite >= 0.0)"
        )));
    }
    Ok(())
}

fn read_state_usize(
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

fn read_state_f64(name: &str, state: &SchedulerStateDict, key: &str) -> FireResult<Option<f64>> {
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

// ============================================================================
// Unified Scheduler Trait
// ============================================================================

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

// ============================================================================
// 1. ConstantLR
// ============================================================================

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

    fn reset(&mut self) {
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

// ============================================================================
// 2. MultiplicativeLR
// ============================================================================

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

    fn reset(&mut self) {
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

// ============================================================================
// 3. CosineAnnealingWarmRestarts
// ============================================================================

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

    fn reset(&mut self) {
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

// ============================================================================
// 4. CyclicLR
// ============================================================================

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

    fn reset(&mut self) {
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

// ============================================================================
// 5. AnyScheduler Enum Wrapper
// ============================================================================

/// Type-erased enum wrapping all Fire LR schedulers for composition inside
/// [`ChainedScheduler`] and [`SequentialLR`].
#[derive(Debug)]
pub enum AnyScheduler {
    Step(StepLR),
    CosineAnnealing(CosineAnnealingLR),
    Linear(LinearLR),
    Exponential(ExponentialLR),
    Polynomial(PolynomialLR),
    MultiStep(MultiStepLR),
    OneCycle(OneCycleLR),
    Constant(ConstantLR),
    Multiplicative(MultiplicativeLR),
    CosineAnnealingWarmRestarts(CosineAnnealingWarmRestarts),
    Cyclic(CyclicLR),
}

impl AnyScheduler {
    /// Returns the closed-form learning rate at local `epoch` for closed-form schedulers,
    /// or `None` for stateful recurrence schedulers (`Multiplicative`, `CosineAnnealingWarmRestarts`).
    fn closed_form_lr_at(&self, epoch: usize) -> Option<f64> {
        match self {
            Self::Step(s) => Some(s.lr_at(epoch)),
            Self::CosineAnnealing(s) => Some(s.lr_at(epoch)),
            Self::Linear(s) => Some(s.lr_at(epoch)),
            Self::Exponential(s) => Some(s.lr_at(epoch)),
            Self::Polynomial(s) => Some(s.lr_at(epoch)),
            Self::MultiStep(s) => Some(s.lr_at(epoch)),
            Self::OneCycle(s) => Some(s.lr_at(epoch)),
            Self::Constant(s) => Some(s.lr_at(epoch)),
            Self::Cyclic(s) => Some(s.lr_at(epoch)),
            Self::Multiplicative(_) | Self::CosineAnnealingWarmRestarts(_) => None,
        }
    }

    /// Resets stateful schedulers to local epoch `0` and returns the local epoch `0` LR.
    fn reset_local_zero(&mut self) -> f64 {
        match self {
            Self::Constant(s) => {
                s.reset();
                s.get_last_lr()
            }
            Self::Multiplicative(s) => {
                s.reset();
                s.get_last_lr()
            }
            Self::CosineAnnealingWarmRestarts(s) => {
                s.reset();
                s.get_last_lr()
            }
            Self::Cyclic(s) => {
                s.reset();
                s.get_last_lr()
            }
            other => other
                .closed_form_lr_at(0)
                .unwrap_or_else(|| other.get_last_lr()),
        }
    }
}

impl Scheduler for AnyScheduler {
    fn step(&mut self) -> f64 {
        match self {
            Self::Step(s) => Scheduler::step(s),
            Self::CosineAnnealing(s) => Scheduler::step(s),
            Self::Linear(s) => Scheduler::step(s),
            Self::Exponential(s) => Scheduler::step(s),
            Self::Polynomial(s) => Scheduler::step(s),
            Self::MultiStep(s) => Scheduler::step(s),
            Self::OneCycle(s) => Scheduler::step(s),
            Self::Constant(s) => Scheduler::step(s),
            Self::Multiplicative(s) => Scheduler::step(s),
            Self::CosineAnnealingWarmRestarts(s) => Scheduler::step(s),
            Self::Cyclic(s) => Scheduler::step(s),
        }
    }

    fn get_last_lr(&self) -> f64 {
        match self {
            Self::Step(s) => Scheduler::get_last_lr(s),
            Self::CosineAnnealing(s) => Scheduler::get_last_lr(s),
            Self::Linear(s) => Scheduler::get_last_lr(s),
            Self::Exponential(s) => Scheduler::get_last_lr(s),
            Self::Polynomial(s) => Scheduler::get_last_lr(s),
            Self::MultiStep(s) => Scheduler::get_last_lr(s),
            Self::OneCycle(s) => Scheduler::get_last_lr(s),
            Self::Constant(s) => Scheduler::get_last_lr(s),
            Self::Multiplicative(s) => Scheduler::get_last_lr(s),
            Self::CosineAnnealingWarmRestarts(s) => Scheduler::get_last_lr(s),
            Self::Cyclic(s) => Scheduler::get_last_lr(s),
        }
    }

    fn base_lr(&self) -> f64 {
        match self {
            Self::Step(s) => Scheduler::base_lr(s),
            Self::CosineAnnealing(s) => Scheduler::base_lr(s),
            Self::Linear(s) => Scheduler::base_lr(s),
            Self::Exponential(s) => Scheduler::base_lr(s),
            Self::Polynomial(s) => Scheduler::base_lr(s),
            Self::MultiStep(s) => Scheduler::base_lr(s),
            Self::OneCycle(s) => Scheduler::base_lr(s),
            Self::Constant(s) => Scheduler::base_lr(s),
            Self::Multiplicative(s) => Scheduler::base_lr(s),
            Self::CosineAnnealingWarmRestarts(s) => Scheduler::base_lr(s),
            Self::Cyclic(s) => Scheduler::base_lr(s),
        }
    }

    fn last_epoch(&self) -> usize {
        match self {
            Self::Step(s) => Scheduler::last_epoch(s),
            Self::CosineAnnealing(s) => Scheduler::last_epoch(s),
            Self::Linear(s) => Scheduler::last_epoch(s),
            Self::Exponential(s) => Scheduler::last_epoch(s),
            Self::Polynomial(s) => Scheduler::last_epoch(s),
            Self::MultiStep(s) => Scheduler::last_epoch(s),
            Self::OneCycle(s) => Scheduler::last_epoch(s),
            Self::Constant(s) => Scheduler::last_epoch(s),
            Self::Multiplicative(s) => Scheduler::last_epoch(s),
            Self::CosineAnnealingWarmRestarts(s) => Scheduler::last_epoch(s),
            Self::Cyclic(s) => Scheduler::last_epoch(s),
        }
    }

    fn state_dict(&self) -> SchedulerStateDict {
        match self {
            Self::Step(s) => Scheduler::state_dict(s),
            Self::CosineAnnealing(s) => Scheduler::state_dict(s),
            Self::Linear(s) => Scheduler::state_dict(s),
            Self::Exponential(s) => Scheduler::state_dict(s),
            Self::Polynomial(s) => Scheduler::state_dict(s),
            Self::MultiStep(s) => Scheduler::state_dict(s),
            Self::OneCycle(s) => Scheduler::state_dict(s),
            Self::Constant(s) => Scheduler::state_dict(s),
            Self::Multiplicative(s) => Scheduler::state_dict(s),
            Self::CosineAnnealingWarmRestarts(s) => Scheduler::state_dict(s),
            Self::Cyclic(s) => Scheduler::state_dict(s),
        }
    }

    fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        match self {
            Self::Step(s) => Scheduler::load_state_dict(s, state),
            Self::CosineAnnealing(s) => Scheduler::load_state_dict(s, state),
            Self::Linear(s) => Scheduler::load_state_dict(s, state),
            Self::Exponential(s) => Scheduler::load_state_dict(s, state),
            Self::Polynomial(s) => Scheduler::load_state_dict(s, state),
            Self::MultiStep(s) => Scheduler::load_state_dict(s, state),
            Self::OneCycle(s) => Scheduler::load_state_dict(s, state),
            Self::Constant(s) => Scheduler::load_state_dict(s, state),
            Self::Multiplicative(s) => Scheduler::load_state_dict(s, state),
            Self::CosineAnnealingWarmRestarts(s) => Scheduler::load_state_dict(s, state),
            Self::Cyclic(s) => Scheduler::load_state_dict(s, state),
        }
    }
}

impl From<StepLR> for AnyScheduler {
    fn from(s: StepLR) -> Self {
        Self::Step(s)
    }
}

impl From<CosineAnnealingLR> for AnyScheduler {
    fn from(s: CosineAnnealingLR) -> Self {
        Self::CosineAnnealing(s)
    }
}

impl From<LinearLR> for AnyScheduler {
    fn from(s: LinearLR) -> Self {
        Self::Linear(s)
    }
}

impl From<ExponentialLR> for AnyScheduler {
    fn from(s: ExponentialLR) -> Self {
        Self::Exponential(s)
    }
}

impl From<PolynomialLR> for AnyScheduler {
    fn from(s: PolynomialLR) -> Self {
        Self::Polynomial(s)
    }
}

impl From<MultiStepLR> for AnyScheduler {
    fn from(s: MultiStepLR) -> Self {
        Self::MultiStep(s)
    }
}

impl From<OneCycleLR> for AnyScheduler {
    fn from(s: OneCycleLR) -> Self {
        Self::OneCycle(s)
    }
}

impl From<ConstantLR> for AnyScheduler {
    fn from(s: ConstantLR) -> Self {
        Self::Constant(s)
    }
}

impl From<MultiplicativeLR> for AnyScheduler {
    fn from(s: MultiplicativeLR) -> Self {
        Self::Multiplicative(s)
    }
}

impl From<CosineAnnealingWarmRestarts> for AnyScheduler {
    fn from(s: CosineAnnealingWarmRestarts) -> Self {
        Self::CosineAnnealingWarmRestarts(s)
    }
}

impl From<CyclicLR> for AnyScheduler {
    fn from(s: CyclicLR) -> Self {
        Self::Cyclic(s)
    }
}

fn extract_child_state(state: &SchedulerStateDict, idx: usize) -> SchedulerStateDict {
    let prefix = format!("s{idx}.");
    let mut sub = BTreeMap::new();
    for (k, &v) in state {
        if let Some(rest) = k.strip_prefix(&prefix) {
            sub.insert(rest.to_string(), v);
        }
    }
    sub
}

// ============================================================================
// 6. ChainedScheduler
// ============================================================================

/// Chains a sequence of schedulers multiplicatively, matching `torch.optim.lr_scheduler.ChainedScheduler`.
///
/// On each `step()`, every child scheduler advances by one step and the combined learning rate
/// is `base_lr * prod_i (sched_i.get_last_lr() / sched_i.base_lr())`.
#[derive(Debug)]
pub struct ChainedScheduler {
    base_lr: f64,
    schedulers: Vec<AnyScheduler>,
    last_epoch: usize,
    last_lr: f64,
}

impl ChainedScheduler {
    /// Creates a `ChainedScheduler` inferring `base_lr` from the first scheduler in `schedulers`.
    pub fn new(schedulers: Vec<AnyScheduler>) -> FireResult<Self> {
        let base_lr = schedulers
            .first()
            .ok_or_else(|| {
                FireError::InvalidArgument(
                    "ChainedScheduler requires at least one scheduler".into(),
                )
            })?
            .base_lr();
        Self::with_base_lr(base_lr, schedulers)
    }

    /// Creates a `ChainedScheduler` with an explicit `base_lr`.
    pub fn with_base_lr(base_lr: f64, schedulers: Vec<AnyScheduler>) -> FireResult<Self> {
        validate_non_neg_lr("ChainedScheduler", "base_lr", base_lr)?;
        if schedulers.is_empty() {
            return Err(FireError::InvalidArgument(
                "ChainedScheduler requires at least one scheduler".into(),
            ));
        }
        let last_lr = Self::compute_chained_lr(base_lr, &schedulers);
        Ok(Self {
            base_lr,
            schedulers,
            last_epoch: 0,
            last_lr,
        })
    }

    fn compute_chained_lr(base_lr: f64, schedulers: &[AnyScheduler]) -> f64 {
        let mut factor = 1.0f64;
        for s in schedulers {
            let b = s.base_lr();
            let cur = s.get_last_lr();
            if b > 0.0 {
                factor *= cur / b;
            } else {
                factor = 0.0;
            }
        }
        base_lr * factor
    }

    /// Steps every child scheduler and returns the multiplicatively combined learning rate.
    pub fn step(&mut self) -> f64 {
        self.last_epoch += 1;
        for s in &mut self.schedulers {
            let _ = s.step();
        }
        self.last_lr = Self::compute_chained_lr(self.base_lr, &self.schedulers);
        self.last_lr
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
    pub fn schedulers(&self) -> &[AnyScheduler] {
        &self.schedulers
    }

    pub fn state_dict(&self) -> SchedulerStateDict {
        let mut s = BTreeMap::new();
        s.insert("base_lr".into(), self.base_lr);
        s.insert("last_epoch".into(), self.last_epoch as f64);
        s.insert("last_lr".into(), self.last_lr);
        for (idx, child) in self.schedulers.iter().enumerate() {
            for (k, v) in child.state_dict() {
                s.insert(format!("s{idx}.{k}"), v);
            }
        }
        s
    }

    pub fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        let next_base =
            read_state_f64("ChainedScheduler", state, "base_lr")?.unwrap_or(self.base_lr);
        let next_epoch =
            read_state_usize("ChainedScheduler", state, "last_epoch")?.unwrap_or(self.last_epoch);
        validate_non_neg_lr("ChainedScheduler", "base_lr", next_base)?;
        for (idx, child) in self.schedulers.iter_mut().enumerate() {
            let sub = extract_child_state(state, idx);
            if !sub.is_empty() {
                child.load_state_dict(&sub)?;
            }
        }
        self.base_lr = next_base;
        self.last_epoch = next_epoch;
        self.last_lr = Self::compute_chained_lr(self.base_lr, &self.schedulers);
        Ok(())
    }
}

impl Scheduler for ChainedScheduler {
    fn step(&mut self) -> f64 {
        ChainedScheduler::step(self)
    }

    fn get_last_lr(&self) -> f64 {
        ChainedScheduler::get_last_lr(self)
    }

    fn base_lr(&self) -> f64 {
        self.base_lr
    }

    fn last_epoch(&self) -> usize {
        self.last_epoch
    }

    fn state_dict(&self) -> SchedulerStateDict {
        ChainedScheduler::state_dict(self)
    }

    fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        ChainedScheduler::load_state_dict(self, state)
    }
}

// ============================================================================
// 7. SequentialLR
// ============================================================================

/// Sequentially activates schedulers at strictly increasing `milestones`, resetting the newly
/// activated scheduler's local epoch counter to `0` at each milestone, matching
/// `torch.optim.lr_scheduler.SequentialLR`.
#[derive(Debug)]
pub struct SequentialLR {
    schedulers: Vec<AnyScheduler>,
    milestones: Vec<usize>,
    last_epoch: usize,
    last_lr: f64,
}

impl SequentialLR {
    /// Creates a `SequentialLR` over `schedulers` with strictly increasing `milestones`
    /// (`milestones.len() == schedulers.len() - 1`).
    pub fn new(mut schedulers: Vec<AnyScheduler>, milestones: Vec<usize>) -> FireResult<Self> {
        if schedulers.is_empty() {
            return Err(FireError::InvalidArgument(
                "SequentialLR requires at least one scheduler".into(),
            ));
        }
        if milestones.len() + 1 != schedulers.len() {
            return Err(FireError::InvalidArgument(format!(
                "SequentialLR expects milestones.len() == schedulers.len() - 1, got {} milestones for {} schedulers",
                milestones.len(),
                schedulers.len()
            )));
        }
        for pair in milestones.windows(2) {
            if pair[0] >= pair[1] {
                return Err(FireError::InvalidArgument(format!(
                    "SequentialLR milestones must be strictly increasing, got {:?}",
                    milestones
                )));
            }
        }

        let active_idx = milestones.partition_point(|&m| m == 0);
        let last_lr = schedulers[active_idx].reset_local_zero();
        Ok(Self {
            schedulers,
            milestones,
            last_epoch: 0,
            last_lr,
        })
    }

    /// Advances global epoch by 1, switching to the next scheduler at a milestone (at local epoch `0`)
    /// or stepping the currently active scheduler otherwise.
    pub fn step(&mut self) -> f64 {
        self.last_epoch += 1;
        let idx = self.milestones.partition_point(|&m| m <= self.last_epoch);
        let local_epoch = if idx == 0 {
            self.last_epoch
        } else {
            self.last_epoch - self.milestones[idx - 1]
        };

        let at_milestone = idx > 0 && self.milestones[idx - 1] == self.last_epoch;
        let sched = &mut self.schedulers[idx];
        self.last_lr = if at_milestone {
            sched.reset_local_zero()
        } else if let Some(lr) = sched.closed_form_lr_at(local_epoch) {
            let _ = sched.step();
            lr
        } else {
            sched.step()
        };
        self.last_lr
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
        self.schedulers.first().map_or(0.0, Scheduler::base_lr)
    }

    #[inline]
    pub fn milestones(&self) -> &[usize] {
        &self.milestones
    }

    #[inline]
    pub fn schedulers(&self) -> &[AnyScheduler] {
        &self.schedulers
    }

    pub fn state_dict(&self) -> SchedulerStateDict {
        let mut s = BTreeMap::new();
        s.insert("last_epoch".into(), self.last_epoch as f64);
        s.insert("last_lr".into(), self.last_lr);
        for (idx, child) in self.schedulers.iter().enumerate() {
            for (k, v) in child.state_dict() {
                s.insert(format!("s{idx}.{k}"), v);
            }
        }
        s
    }

    pub fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        let next_epoch =
            read_state_usize("SequentialLR", state, "last_epoch")?.unwrap_or(self.last_epoch);
        for (idx, child) in self.schedulers.iter_mut().enumerate() {
            let sub = extract_child_state(state, idx);
            if !sub.is_empty() {
                child.load_state_dict(&sub)?;
            }
        }
        self.last_epoch = next_epoch;
        let active_idx = self.milestones.partition_point(|&m| m <= self.last_epoch);
        let local_epoch = if active_idx == 0 {
            self.last_epoch
        } else {
            self.last_epoch - self.milestones[active_idx - 1]
        };
        self.last_lr = read_state_f64("SequentialLR", state, "last_lr")?.unwrap_or_else(|| {
            self.schedulers[active_idx]
                .closed_form_lr_at(local_epoch)
                .unwrap_or_else(|| self.schedulers[active_idx].get_last_lr())
        });
        Ok(())
    }
}

impl Scheduler for SequentialLR {
    fn step(&mut self) -> f64 {
        SequentialLR::step(self)
    }

    fn get_last_lr(&self) -> f64 {
        SequentialLR::get_last_lr(self)
    }

    fn base_lr(&self) -> f64 {
        SequentialLR::base_lr(self)
    }

    fn last_epoch(&self) -> usize {
        self.last_epoch
    }

    fn state_dict(&self) -> SchedulerStateDict {
        SequentialLR::state_dict(self)
    }

    fn load_state_dict(&mut self, state: &SchedulerStateDict) -> FireResult<()> {
        SequentialLR::load_state_dict(self, state)
    }
}

// ============================================================================
// Unit Tests (Exact PyTorch 2.14.1 LR Schedule Parity)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_near(label: &str, got: f64, expected: f64, tol: f64) {
        assert!(
            (got - expected).abs() <= tol,
            "{label}: got {got}, expected {expected} (diff={}, tol={tol})",
            (got - expected).abs()
        );
    }

    #[test]
    fn constant_lr_pytorch_parity() -> FireResult<()> {
        let mut s = ConstantLR::new(0.1, 0.5, 3)?;
        assert_near("e0", s.get_last_lr(), 0.05, 1e-15);
        assert_near("e1", s.step(), 0.05, 1e-15);
        assert_near("e2", s.step(), 0.05, 1e-15);
        assert_near("e3", s.step(), 0.1, 1e-15);
        assert_near("e4", s.step(), 0.1, 1e-15);

        let sd = s.state_dict();
        let mut s2 = ConstantLR::with_defaults(0.2)?;
        s2.load_state_dict(&sd)?;
        assert_eq!(s2.last_epoch(), 4);
        assert_near("restored", s2.get_last_lr(), 0.1, 1e-15);
        Ok(())
    }

    #[test]
    fn multiplicative_lr_pytorch_parity() -> FireResult<()> {
        let mut s = MultiplicativeLR::new(0.1, |epoch| if epoch % 2 == 1 { 0.5 } else { 0.8 })?;
        assert_near("e0", s.get_last_lr(), 0.1, 1e-15);
        assert_near("e1", s.step(), 0.05, 1e-15);
        assert_near("e2", s.step(), 0.04, 1e-15);
        assert_near("e3", s.step(), 0.02, 1e-15);
        assert_near("e4", s.step(), 0.016, 1e-15);
        Ok(())
    }

    #[test]
    fn cosine_annealing_warm_restarts_integer_and_fractional_parity() -> FireResult<()> {
        let mut s = CosineAnnealingWarmRestarts::new(0.1, 2, 2, 0.01)?;
        assert_near("e0", s.get_last_lr(), 0.1, 1e-15);
        // e1: t_cur=1, t_i=2 -> cos(pi/2)=0 -> 0.055
        assert_near("e1", s.step(), 0.055, 1e-15);
        // e2: restart -> t_cur=0, t_i=4 -> 0.1
        assert_near("e2", s.step(), 0.1, 1e-15);
        assert_eq!(s.t_i(), 4);
        // e3: t_cur=1, t_i=4
        let expected_e3 = 0.01 + 0.5 * 0.09 * (1.0 + (PI * 1.0 / 4.0).cos());
        assert_near("e3", s.step(), expected_e3, 1e-15);
        // Fractional epoch 2.5 -> second cycle (t_i=4), t_cur=0.5
        let lr_frac = s.step_epoch(2.5)?;
        let expected_frac = 0.01 + 0.5 * 0.09 * (1.0 + (PI * 0.5 / 4.0).cos());
        assert_near("e2.5", lr_frac, expected_frac, 1e-15);
        assert_eq!(s.t_i(), 4);
        // Fractional restart at epoch 6.0 -> third cycle (t_i=8), t_cur=0.0
        assert_near("e6.0", s.step_epoch(6.0)?, 0.1, 1e-15);
        assert_eq!(s.t_i(), 8);
        Ok(())
    }

    #[test]
    fn cyclic_lr_modes_pytorch_parity() -> FireResult<()> {
        // triangular: base=0.001, max=0.006, up=2, down=2
        let mut tri = CyclicLR::new(0.001, 0.006, 2, None, "triangular", 1.0)?;
        assert_near("tri0", tri.get_last_lr(), 0.001, 1e-15);
        assert_near("tri1", tri.step(), 0.0035, 1e-15);
        assert_near("tri2", tri.step(), 0.006, 1e-15);
        assert_near("tri3", tri.step(), 0.0035, 1e-15);
        assert_near("tri4", tri.step(), 0.001, 1e-15);
        assert_near("tri6", tri.lr_at(6), 0.006, 1e-15);

        // triangular2: cycle 2 peak halved -> 0.001 + 0.005 * 0.5 = 0.0035
        let tri2 = CyclicLR::new(0.001, 0.006, 2, Some(2), "triangular2", 1.0)?;
        assert_near("tri2 peak c1", tri2.lr_at(2), 0.006, 1e-15);
        assert_near("tri2 peak c2", tri2.lr_at(6), 0.0035, 1e-15);

        // exp_range: scaled by gamma^iter
        let expr = CyclicLR::new(0.001, 0.006, 2, Some(2), "exp_range", 0.9)?;
        assert_near(
            "exp_range iter 2",
            expr.lr_at(2),
            0.001 + 0.005 * 0.9_f64.powi(2),
            1e-15,
        );
        Ok(())
    }

    #[test]
    fn chained_and_sequential_lr_pytorch_parity() -> FireResult<()> {
        // ChainedScheduler: ConstantLR(0.1, factor=0.5, total_iters=2) * ExponentialLR(0.1, gamma=0.9)
        let s1 = ConstantLR::new(0.1, 0.5, 2)?.into();
        let s2 = ExponentialLR::new(0.1, 0.9).into();
        let mut chain = ChainedScheduler::new(vec![s1, s2])?;
        assert_near("chain e0", chain.get_last_lr(), 0.05, 1e-15);
        assert_near("chain e1", chain.step(), 0.045, 1e-15);
        assert_near("chain e2", chain.step(), 0.081, 1e-15);
        assert_near("chain e3", chain.step(), 0.0729, 1e-15);

        // SequentialLR: LinearLR(0.1, 0.5 -> 1.0, 2) for [0, 2), then CosineAnnealingLR(0.1, 4, 0.0) for [2, ...)
        let warm = LinearLR::new(0.1, 0.5, 1.0, 2).into();
        let cos = CosineAnnealingLR::new(0.1, 4, 0.0).into();
        let mut seq = SequentialLR::new(vec![warm, cos], vec![2])?;
        assert_near("seq e0", seq.get_last_lr(), 0.05, 1e-15);
        assert_near("seq e1", seq.step(), 0.075, 1e-15);
        // Milestone 2: switches to CosineAnnealingLR at local epoch 0 -> 0.1
        assert_near("seq e2", seq.step(), 0.1, 1e-15);
        // Epoch 3 -> CosineAnnealingLR local epoch 1
        let c1 = 0.05 * (1.0 + (PI * 1.0 / 4.0).cos());
        assert_near("seq e3", seq.step(), c1, 1e-15);
        // Epoch 4 -> CosineAnnealingLR local epoch 2 -> 0.05
        assert_near("seq e4", seq.step(), 0.05, 1e-15);

        // Reject unsorted milestones
        assert!(SequentialLR::new(
            vec![
                StepLR::new(0.1, 2, 0.5).into(),
                StepLR::new(0.1, 2, 0.5).into(),
                StepLR::new(0.1, 2, 0.5).into(),
            ],
            vec![5, 5],
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn chained_scheduler_with_linear_lr_non_unit_factors_pytorch_parity() -> FireResult<()> {
        // PyTorch 2.14.1: LinearLR(base_lr=0.1, start_factor=0.2, end_factor=0.5, total_iters=5)
        let lin = LinearLR::new(0.1, 0.2, 0.5, 5);
        assert_near("LinearLR::base_lr", Scheduler::base_lr(&lin), 0.1, 1e-15);

        // CosineAnnealingLR with t_max=0 still reports exact base_lr (not eta_min).
        let cos0 = CosineAnnealingLR::new(0.1, 0, 0.01);
        assert_near(
            "CosineAnnealingLR(t_max=0)::base_lr",
            Scheduler::base_lr(&cos0),
            0.1,
            1e-15,
        );
        let step0 = StepLR::new(0.1, 2, 0.5);
        assert_near("StepLR::base_lr", Scheduler::base_lr(&step0), 0.1, 1e-15);

        // ChainedScheduler([LinearLR]) matches standalone LinearLR and reports base_lr = 0.1.
        let mut solo_chain = ChainedScheduler::new(vec![lin.into()])?;
        assert_near("solo_chain base_lr", solo_chain.base_lr(), 0.1, 1e-15);
        let expected_solo = [0.02, 0.026, 0.032, 0.038, 0.044, 0.05, 0.05, 0.05];
        assert_near("solo e0", solo_chain.get_last_lr(), expected_solo[0], 1e-15);
        for (idx, &exp_lr) in expected_solo.iter().enumerate().skip(1) {
            assert_near(&format!("solo e{idx}"), solo_chain.step(), exp_lr, 1e-15);
        }

        // ChainedScheduler([LinearLR, ExponentialLR]) and reversed order both match PyTorch 2.14.1.
        let expected_pair = [
            0.020000000000000004,
            0.023400000000000004,
            0.025920000000000006,
            0.027702000000000004,
            0.028868400000000006,
            0.029524500000000002,
            0.026572050000000003,
            0.023914845000000004,
        ];
        let mut chain_fwd = ChainedScheduler::new(vec![
            LinearLR::new(0.1, 0.2, 0.5, 5).into(),
            ExponentialLR::new(0.1, 0.9).into(),
        ])?;
        let mut chain_rev = ChainedScheduler::new(vec![
            ExponentialLR::new(0.1, 0.9).into(),
            LinearLR::new(0.1, 0.2, 0.5, 5).into(),
        ])?;
        assert_near("fwd base_lr", chain_fwd.base_lr(), 0.1, 1e-15);
        assert_near("rev base_lr", chain_rev.base_lr(), 0.1, 1e-15);
        assert_near("fwd e0", chain_fwd.get_last_lr(), expected_pair[0], 1e-15);
        assert_near("rev e0", chain_rev.get_last_lr(), expected_pair[0], 1e-15);
        for (idx, &exp_lr) in expected_pair.iter().enumerate().skip(1) {
            assert_near(&format!("fwd e{idx}"), chain_fwd.step(), exp_lr, 1e-15);
            assert_near(&format!("rev e{idx}"), chain_rev.step(), exp_lr, 1e-15);
        }
        Ok(())
    }
}
