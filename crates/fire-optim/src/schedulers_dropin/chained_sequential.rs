//! Type-erased [`AnyScheduler`] wrapper and composite schedulers
//! (`ChainedScheduler`, `SequentialLR`).

use std::collections::BTreeMap;

use fire_types::{FireError, FireResult};

use super::basic_cyclic_warm::{
    read_state_f64, read_state_usize, validate_non_neg_lr, ConstantLR, CosineAnnealingWarmRestarts,
    CyclicLR, MultiplicativeLR, Scheduler, SchedulerStateDict,
};
use crate::scheduler::{CosineAnnealingLR, LinearLR, StepLR};
use crate::schedulers_ext::{ExponentialLR, MultiStepLR, OneCycleLR, PolynomialLR};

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
