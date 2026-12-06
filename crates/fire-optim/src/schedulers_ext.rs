//! Extended learning rate schedulers (`OneCycleLR`, `ReduceLROnPlateau`, `ExponentialLR`,
//! `PolynomialLR`, `MultiStepLR`, and `LambdaLR`) matching PyTorch 2.14.1 `torch.optim.lr_scheduler`.

use std::f64::consts::PI;
use std::fmt;

use fire_types::{FireError, FireResult};

// ============================================================================
// 1. OneCycleLR
// ============================================================================

/// Annealing interpolation strategy for [`OneCycleLR`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnnealStrategy {
    /// Cosine half-wave annealing (`end + (start - end) / 2 * (cos(pi * pct) + 1)`).
    Cos,
    /// Linear annealing (`start + (end - start) * pct`).
    Linear,
}

/// Configuration for [`OneCycleLR`] matching `torch.optim.lr_scheduler.OneCycleLR`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OneCycleConfig {
    pub max_lr: f64,
    pub total_steps: usize,
    pub pct_start: f64,
    pub anneal_strategy: AnnealStrategy,
    pub div_factor: f64,
    pub final_div_factor: f64,
    pub three_phase: bool,
}

impl Default for OneCycleConfig {
    fn default() -> Self {
        Self {
            max_lr: 1e-2,
            total_steps: 100,
            pct_start: 0.3,
            anneal_strategy: AnnealStrategy::Cos,
            div_factor: 25.0,
            final_div_factor: 1e4,
            three_phase: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct OneCyclePhase {
    end_step: f64,
    start_lr: f64,
    end_lr: f64,
}

/// 1-cycle learning rate schedule matching `torch.optim.lr_scheduler.OneCycleLR`
/// across both 2-phase (fastai default) and 3-phase (Smith & Topin) policies.
#[derive(Debug, Clone)]
pub struct OneCycleLR {
    config: OneCycleConfig,
    initial_lr: f64,
    min_lr: f64,
    phases: Vec<OneCyclePhase>,
    last_epoch: usize,
}

impl OneCycleLR {
    /// Creates a `OneCycleLR` scheduler starting at `last_epoch = 0` (`initial_lr = max_lr / div_factor`).
    pub fn new(config: OneCycleConfig) -> FireResult<Self> {
        if !config.max_lr.is_finite() || config.max_lr < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "OneCycleLR invalid max_lr: {}",
                config.max_lr
            )));
        }
        if config.total_steps == 0 {
            return Err(FireError::InvalidArgument(
                "OneCycleLR total_steps must be > 0".into(),
            ));
        }
        if !config.pct_start.is_finite() || !(0.0..=1.0).contains(&config.pct_start) {
            return Err(FireError::InvalidArgument(format!(
                "OneCycleLR pct_start must be in [0.0, 1.0], got {}",
                config.pct_start
            )));
        }
        if !config.div_factor.is_finite() || config.div_factor <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "OneCycleLR div_factor must be finite and > 0, got {}",
                config.div_factor
            )));
        }
        if !config.final_div_factor.is_finite() || config.final_div_factor <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "OneCycleLR final_div_factor must be finite and > 0, got {}",
                config.final_div_factor
            )));
        }

        let initial_lr = config.max_lr / config.div_factor;
        let min_lr = initial_lr / config.final_div_factor;
        let total_f = config.total_steps as f64;
        let end_step_up = config.pct_start * total_f - 1.0;

        // Exact PyTorch 2.14.1 lr_scheduler.py phase table (lines 2445-2485)
        let phases = if config.three_phase {
            vec![
                OneCyclePhase {
                    end_step: end_step_up,
                    start_lr: initial_lr,
                    end_lr: config.max_lr,
                },
                OneCyclePhase {
                    end_step: 2.0 * config.pct_start * total_f - 2.0,
                    start_lr: config.max_lr,
                    end_lr: initial_lr,
                },
                OneCyclePhase {
                    end_step: total_f - 1.0,
                    start_lr: initial_lr,
                    end_lr: min_lr,
                },
            ]
        } else {
            vec![
                OneCyclePhase {
                    end_step: end_step_up,
                    start_lr: initial_lr,
                    end_lr: config.max_lr,
                },
                OneCyclePhase {
                    end_step: total_f - 1.0,
                    start_lr: config.max_lr,
                    end_lr: min_lr,
                },
            ]
        };

        Ok(Self {
            config,
            initial_lr,
            min_lr,
            phases,
            last_epoch: 0,
        })
    }

    #[inline]
    fn anneal(&self, start: f64, end: f64, pct: f64) -> f64 {
        match self.config.anneal_strategy {
            AnnealStrategy::Cos => {
                let cos_out = (PI * pct).cos() + 1.0;
                end + (start - end) / 2.0 * cos_out
            }
            AnnealStrategy::Linear => (end - start) * pct + start,
        }
    }

    /// Closed-form learning rate at 0-based `step`, matching PyTorch `OneCycleLR.get_lr`.
    pub fn lr_at(&self, step: usize) -> f64 {
        if step >= self.config.total_steps {
            return self.min_lr;
        }
        let step_f = step as f64;
        let mut start_step = 0.0f64;
        let last_idx = self.phases.len().saturating_sub(1);

        for (i, phase) in self.phases.iter().enumerate() {
            if step_f <= phase.end_step || i == last_idx {
                let span = phase.end_step - start_step;
                let pct = if span <= 0.0 {
                    1.0
                } else {
                    ((step_f - start_step) / span).clamp(0.0, 1.0)
                };
                return self.anneal(phase.start_lr, phase.end_lr, pct);
            }
            start_step = phase.end_step;
        }

        self.min_lr
    }

    /// Advances `last_epoch` by 1 and returns the updated learning rate.
    pub fn step(&mut self) -> f64 {
        self.last_epoch += 1;
        self.lr_at(self.last_epoch)
    }

    /// Returns the learning rate at the current `last_epoch`.
    #[inline]
    pub fn last_lr(&self) -> f64 {
        self.lr_at(self.last_epoch)
    }

    /// Current step counter (`0` immediately after construction).
    #[inline]
    pub fn last_epoch(&self) -> usize {
        self.last_epoch
    }

    #[inline]
    pub fn initial_lr(&self) -> f64 {
        self.initial_lr
    }

    #[inline]
    pub fn max_lr(&self) -> f64 {
        self.config.max_lr
    }

    #[inline]
    pub fn min_lr(&self) -> f64 {
        self.min_lr
    }
}

// ============================================================================
// 2. ReduceLROnPlateau
// ============================================================================

/// Metric improvement direction for [`ReduceLROnPlateau`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlateauMode {
    /// LR is reduced when the monitored metric stops decreasing (e.g. validation loss).
    Min,
    /// LR is reduced when the monitored metric stops increasing (e.g. validation accuracy).
    Max,
}

/// Threshold comparison mode for [`ReduceLROnPlateau`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThresholdMode {
    /// Relative threshold (`best * (1 - threshold)` for `Min`, `best * (1 + threshold)` for `Max`).
    Rel,
    /// Absolute threshold (`best - threshold` for `Min`, `best + threshold` for `Max`).
    Abs,
}

/// Configuration for [`ReduceLROnPlateau`] matching `torch.optim.lr_scheduler.ReduceLROnPlateau`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlateauConfig {
    pub mode: PlateauMode,
    pub factor: f64,
    pub patience: usize,
    pub threshold: f64,
    pub threshold_mode: ThresholdMode,
    pub cooldown: usize,
    pub min_lr: f64,
    pub eps: f64,
}

impl Default for PlateauConfig {
    fn default() -> Self {
        Self {
            mode: PlateauMode::Min,
            factor: 0.1,
            patience: 10,
            threshold: 1e-4,
            threshold_mode: ThresholdMode::Rel,
            cooldown: 0,
            min_lr: 0.0,
            eps: 1e-8,
        }
    }
}

/// Metric-driven learning rate scheduler matching `torch.optim.lr_scheduler.ReduceLROnPlateau`.
#[derive(Debug, Clone, Copy)]
pub struct ReduceLROnPlateau {
    config: PlateauConfig,
    current_lr: f64,
    best: f64,
    cooldown_counter: usize,
    num_bad_epochs: usize,
    last_epoch: usize,
}

impl ReduceLROnPlateau {
    /// Creates a `ReduceLROnPlateau` scheduler starting from `initial_lr` with `config`.
    pub fn new(initial_lr: f64, config: PlateauConfig) -> FireResult<Self> {
        if !initial_lr.is_finite() || initial_lr < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "ReduceLROnPlateau invalid initial_lr: {initial_lr}"
            )));
        }
        if !config.factor.is_finite() || !(0.0..1.0).contains(&config.factor) {
            return Err(FireError::InvalidArgument(format!(
                "ReduceLROnPlateau factor must be in [0.0, 1.0), got {}",
                config.factor
            )));
        }
        if !config.threshold.is_finite() || config.threshold < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "ReduceLROnPlateau invalid threshold: {}",
                config.threshold
            )));
        }
        if !config.min_lr.is_finite() || config.min_lr < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "ReduceLROnPlateau invalid min_lr: {}",
                config.min_lr
            )));
        }
        if !config.eps.is_finite() || config.eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "ReduceLROnPlateau invalid eps: {}",
                config.eps
            )));
        }

        let best = match config.mode {
            PlateauMode::Min => f64::INFINITY,
            PlateauMode::Max => f64::NEG_INFINITY,
        };

        Ok(Self {
            config,
            current_lr: initial_lr,
            best,
            cooldown_counter: 0,
            num_bad_epochs: 0,
            last_epoch: 0,
        })
    }

    #[inline]
    fn is_better(&self, current: f64, best: f64) -> bool {
        match (self.config.mode, self.config.threshold_mode) {
            (PlateauMode::Min, ThresholdMode::Rel) => {
                let rel_epsilon = 1.0 - self.config.threshold;
                if best == f64::INFINITY && rel_epsilon <= 0.0 {
                    current.is_finite()
                } else {
                    current < best * rel_epsilon
                }
            }
            (PlateauMode::Min, ThresholdMode::Abs) => current < best - self.config.threshold,
            (PlateauMode::Max, ThresholdMode::Rel) => {
                let rel_epsilon = 1.0 + self.config.threshold;
                current > best * rel_epsilon
            }
            (PlateauMode::Max, ThresholdMode::Abs) => current > best + self.config.threshold,
        }
    }

    /// Evaluates `metric` for the current epoch, reduces LR if patience is exceeded,
    /// and returns the resulting learning rate.
    pub fn step(&mut self, metric: f64) -> f64 {
        self.last_epoch += 1;

        if self.is_better(metric, self.best) {
            self.best = metric;
            self.num_bad_epochs = 0;
        } else {
            self.num_bad_epochs += 1;
        }

        if self.cooldown_counter > 0 {
            self.cooldown_counter -= 1;
            self.num_bad_epochs = 0;
        }

        if self.num_bad_epochs > self.config.patience {
            let old_lr = self.current_lr;
            let new_lr = (old_lr * self.config.factor).max(self.config.min_lr);
            if old_lr - new_lr > self.config.eps {
                self.current_lr = new_lr;
            }
            self.cooldown_counter = self.config.cooldown;
            self.num_bad_epochs = 0;
        }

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
    pub fn best(&self) -> f64 {
        self.best
    }

    #[inline]
    pub fn num_bad_epochs(&self) -> usize {
        self.num_bad_epochs
    }

    #[inline]
    pub fn in_cooldown(&self) -> bool {
        self.cooldown_counter > 0
    }
}

// ============================================================================
// 3. ExponentialLR
// ============================================================================

/// Decays the learning rate by `gamma` every step (`base_lr * gamma^step`),
/// matching `torch.optim.lr_scheduler.ExponentialLR`.
#[derive(Debug, Clone, Copy)]
pub struct ExponentialLR {
    base_lr: f64,
    gamma: f64,
    last_epoch: usize,
}

impl ExponentialLR {
    /// Creates an `ExponentialLR` scheduler starting at `last_epoch = 0`.
    pub fn new(base_lr: f64, gamma: f64) -> Self {
        Self {
            base_lr,
            gamma,
            last_epoch: 0,
        }
    }

    /// Closed-form learning rate at `step`: `base_lr * gamma.powi(step)`.
    pub fn lr_at(&self, step: usize) -> f64 {
        let factor = if step <= i32::MAX as usize {
            self.gamma.powi(step as i32)
        } else {
            self.gamma.powf(step as f64)
        };
        self.base_lr * factor
    }

    /// Advances `last_epoch` by 1 and returns the updated learning rate.
    pub fn step(&mut self) -> f64 {
        self.last_epoch += 1;
        self.lr_at(self.last_epoch)
    }

    #[inline]
    pub fn last_lr(&self) -> f64 {
        self.lr_at(self.last_epoch)
    }

    #[inline]
    pub fn last_epoch(&self) -> usize {
        self.last_epoch
    }
}

// ============================================================================
// 4. PolynomialLR
// ============================================================================

/// Decays the learning rate via `base_lr * (1 - min(step, total_iters) / total_iters)^power`,
/// matching `torch.optim.lr_scheduler.PolynomialLR`.
#[derive(Debug, Clone, Copy)]
pub struct PolynomialLR {
    base_lr: f64,
    total_iters: usize,
    power: f64,
    last_epoch: usize,
}

impl PolynomialLR {
    /// Creates a `PolynomialLR` scheduler starting at `last_epoch = 0`.
    pub fn new(base_lr: f64, total_iters: usize, power: f64) -> Self {
        Self {
            base_lr,
            total_iters,
            power,
            last_epoch: 0,
        }
    }

    /// Closed-form learning rate at `step` matching PyTorch `PolynomialLR`.
    pub fn lr_at(&self, step: usize) -> f64 {
        if self.total_iters == 0 {
            return if self.power == 0.0 { self.base_lr } else { 0.0 };
        }
        let progress = (step.min(self.total_iters) as f64) / (self.total_iters as f64);
        self.base_lr * (1.0 - progress).powf(self.power)
    }

    /// Advances `last_epoch` by 1 and returns the updated learning rate.
    pub fn step(&mut self) -> f64 {
        self.last_epoch += 1;
        self.lr_at(self.last_epoch)
    }

    #[inline]
    pub fn last_lr(&self) -> f64 {
        self.lr_at(self.last_epoch)
    }

    #[inline]
    pub fn last_epoch(&self) -> usize {
        self.last_epoch
    }
}

// ============================================================================
// 5. MultiStepLR
// ============================================================================

/// Decays the learning rate by `gamma` each time `step` reaches one of `milestones`,
/// matching `torch.optim.lr_scheduler.MultiStepLR`.
#[derive(Debug, Clone)]
pub struct MultiStepLR {
    base_lr: f64,
    milestones: Vec<usize>,
    gamma: f64,
    last_epoch: usize,
}

impl MultiStepLR {
    /// Creates a `MultiStepLR` scheduler (sorting `milestones` so unsorted or duplicate
    /// milestone lists match PyTorch's `Counter` / `bisect_right` semantics).
    pub fn new(base_lr: f64, mut milestones: Vec<usize>, gamma: f64) -> Self {
        milestones.sort_unstable();
        Self {
            base_lr,
            milestones,
            gamma,
            last_epoch: 0,
        }
    }

    /// Closed-form learning rate at `step`: `base_lr * gamma.powi(count(m <= step))`.
    pub fn lr_at(&self, step: usize) -> f64 {
        let count = self.milestones.partition_point(|&m| m <= step);
        let factor = if count <= i32::MAX as usize {
            self.gamma.powi(count as i32)
        } else {
            self.gamma.powf(count as f64)
        };
        self.base_lr * factor
    }

    /// Advances `last_epoch` by 1 and returns the updated learning rate.
    pub fn step(&mut self) -> f64 {
        self.last_epoch += 1;
        self.lr_at(self.last_epoch)
    }

    #[inline]
    pub fn last_lr(&self) -> f64 {
        self.lr_at(self.last_epoch)
    }

    #[inline]
    pub fn last_epoch(&self) -> usize {
        self.last_epoch
    }

    #[inline]
    pub fn milestones(&self) -> &[usize] {
        &self.milestones
    }
}

// ============================================================================
// 6. LambdaLR
// ============================================================================

/// Scales `base_lr` by an arbitrary user-supplied closure `f(step)`,
/// matching `torch.optim.lr_scheduler.LambdaLR`.
pub struct LambdaLR {
    base_lr: f64,
    lr_lambda: Box<dyn Fn(usize) -> f64 + Send + Sync>,
    last_epoch: usize,
}

impl fmt::Debug for LambdaLR {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LambdaLR")
            .field("base_lr", &self.base_lr)
            .field("last_epoch", &self.last_epoch)
            .finish()
    }
}

impl LambdaLR {
    /// Creates a `LambdaLR` scheduler computing `base_lr * lr_lambda(step)` from `last_epoch = 0`.
    pub fn new<F>(base_lr: f64, lr_lambda: F) -> Self
    where
        F: Fn(usize) -> f64 + Send + Sync + 'static,
    {
        Self {
            base_lr,
            lr_lambda: Box::new(lr_lambda),
            last_epoch: 0,
        }
    }

    /// Evaluates `base_lr * f(step)`.
    pub fn lr_at(&self, step: usize) -> f64 {
        self.base_lr * (self.lr_lambda)(step)
    }

    /// Advances `last_epoch` by 1 and returns the updated learning rate.
    pub fn step(&mut self) -> f64 {
        self.last_epoch += 1;
        self.lr_at(self.last_epoch)
    }

    #[inline]
    pub fn last_lr(&self) -> f64 {
        self.lr_at(self.last_epoch)
    }

    #[inline]
    pub fn last_epoch(&self) -> usize {
        self.last_epoch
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
    fn one_cycle_two_phase_cos_and_linear_parity() -> FireResult<()> {
        // total_steps = 10, pct_start = 0.3 => phase 0: [0, 2], phase 1: (2, 9]
        let cos_cfg = OneCycleConfig {
            max_lr: 0.1,
            total_steps: 10,
            pct_start: 0.3,
            anneal_strategy: AnnealStrategy::Cos,
            div_factor: 25.0,
            final_div_factor: 1e4,
            three_phase: false,
        };
        let mut cos_sched = OneCycleLR::new(cos_cfg)?;
        let initial = 0.1 / 25.0; // 0.004
        let min_lr = initial / 1e4; // 4e-7

        assert_eq!(cos_sched.last_epoch(), 0);
        assert_near("cos step 0", cos_sched.last_lr(), initial, 1e-15);
        // Step 1: pct = 0.5 => cos midpoint = (initial + max) / 2
        assert_near("cos step 1", cos_sched.step(), 0.5 * (initial + 0.1), 1e-15);
        // Step 2: pct = 1.0 => exact max_lr
        assert_near("cos step 2", cos_sched.step(), 0.1, 1e-15);
        // Steps 3..=9: cosine decay over 7 steps from 0.1 to min_lr
        for s in 3..=9 {
            let pct = ((s - 2) as f64) / 7.0;
            let expected = min_lr + 0.5 * (0.1 - min_lr) * ((PI * pct).cos() + 1.0);
            assert_near("cos decay", cos_sched.step(), expected, 1e-15);
        }
        assert_near("cos final", cos_sched.last_lr(), min_lr, 1e-15);

        // Linear strategy check
        let lin_sched = OneCycleLR::new(OneCycleConfig {
            anneal_strategy: AnnealStrategy::Linear,
            ..cos_cfg
        })?;
        assert_near("lin step 0", lin_sched.lr_at(0), initial, 1e-15);
        assert_near(
            "lin step 1",
            lin_sched.lr_at(1),
            0.5 * (initial + 0.1),
            1e-15,
        );
        assert_near("lin step 2", lin_sched.lr_at(2), 0.1, 1e-15);
        assert_near(
            "lin step 5",
            lin_sched.lr_at(5),
            0.1 + (min_lr - 0.1) * (3.0 / 7.0),
            1e-15,
        );
        assert_near("lin step 9", lin_sched.lr_at(9), min_lr, 1e-15);

        // Fractional pct_start * total_steps = 4.5 (total_steps = 15, pct_start = 0.3)
        // Golden values directly from PyTorch 2.14.1 OneCycleLR
        let frac_sched = OneCycleLR::new(OneCycleConfig {
            total_steps: 15,
            ..cos_cfg
        })?;
        let pytorch_15 = [
            0.0040000000000000036,
            0.022072489510780793,
            0.0626810048299031,
            0.09524650565931612,
            0.09944154354509119,
            0.09504846320134738,
            0.08665264698111695,
            0.0750001,
            0.06112620219362893,
            0.046263710266697504,
            0.03173322184988512,
            0.0188258346050237,
            0.008688426531955128,
            0.002221750825254118,
            4e-07,
        ];
        for (step, &expected) in pytorch_15.iter().enumerate() {
            assert_near(
                "onecycle 15 pytorch",
                frac_sched.lr_at(step),
                expected,
                1e-14,
            );
        }
        Ok(())
    }

    #[test]
    fn one_cycle_three_phase_parity() -> FireResult<()> {
        // total_steps = 10, pct_start = 0.3:
        // phase 0: end = 2.0 (initial -> max)
        // phase 1: end = 4.0 (max -> initial)
        // phase 2: end = 9.0 (initial -> min)
        let sched = OneCycleLR::new(OneCycleConfig {
            max_lr: 0.1,
            total_steps: 10,
            pct_start: 0.3,
            anneal_strategy: AnnealStrategy::Linear,
            div_factor: 10.0,
            final_div_factor: 100.0,
            three_phase: true,
        })?;
        let initial = 0.01;
        let min_lr = 1e-4;
        assert_near("3p step 0", sched.lr_at(0), initial, 1e-15);
        assert_near("3p step 2", sched.lr_at(2), 0.1, 1e-15);
        assert_near("3p step 3", sched.lr_at(3), 0.055, 1e-15);
        assert_near("3p step 4", sched.lr_at(4), initial, 1e-15);
        assert_near("3p step 9", sched.lr_at(9), min_lr, 1e-15);
        Ok(())
    }

    #[test]
    fn reduce_lr_on_plateau_min_max_cooldown_and_eps_parity() -> FireResult<()> {
        // Min mode, rel threshold, patience = 2, cooldown = 1, factor = 0.5, min_lr = 0.02
        let mut sched = ReduceLROnPlateau::new(
            0.1,
            PlateauConfig {
                mode: PlateauMode::Min,
                factor: 0.5,
                patience: 2,
                threshold: 1e-4,
                threshold_mode: ThresholdMode::Rel,
                cooldown: 1,
                min_lr: 0.02,
                eps: 1e-8,
            },
        )?;

        // Epoch 1: sets baseline best = 1.0 (bad = 0)
        assert_near("e1", sched.step(1.0), 0.1, 1e-15);
        // Epoch 2: no improvement (bad = 1 <= patience 2)
        assert_near("e2", sched.step(1.0), 0.1, 1e-15);
        // Epoch 3: no improvement (bad = 2 <= patience 2)
        assert_near("e3", sched.step(1.0), 0.1, 1e-15);
        // Epoch 4: bad = 3 > patience 2 => reduce 0.1 -> 0.05, enter cooldown = 1
        assert_near("e4 reduce", sched.step(1.0), 0.05, 1e-15);
        assert!(sched.in_cooldown());
        // Epoch 5: in cooldown => bad reset to 0, cooldown -> 0
        assert_near("e5 cooldown", sched.step(2.0), 0.05, 1e-15);
        assert!(!sched.in_cooldown());
        assert_eq!(sched.num_bad_epochs(), 0);
        // Epochs 6, 7, 8: bad = 1, 2, 3 => reduce 0.05 -> 0.025
        assert_near("e6", sched.step(2.0), 0.05, 1e-15);
        assert_near("e7", sched.step(2.0), 0.05, 1e-15);
        assert_near("e8 reduce", sched.step(2.0), 0.025, 1e-15);
        // Cooldown (e9), then 3 bad epochs (e10..=e12) => clamped to min_lr = 0.02
        assert_near("e9 cd", sched.step(2.0), 0.025, 1e-15);
        assert_near("e10", sched.step(2.0), 0.025, 1e-15);
        assert_near("e11", sched.step(2.0), 0.025, 1e-15);
        assert_near("e12 min_lr", sched.step(2.0), 0.02, 1e-15);

        // Max mode + Abs threshold
        let mut max_sched = ReduceLROnPlateau::new(
            0.2,
            PlateauConfig {
                mode: PlateauMode::Max,
                factor: 0.5,
                patience: 0,
                threshold: 0.05,
                threshold_mode: ThresholdMode::Abs,
                cooldown: 0,
                min_lr: 0.0,
                eps: 1e-8,
            },
        )?;
        assert_near("max e1", max_sched.step(0.5), 0.2, 1e-15);
        // 0.54 <= 0.5 + 0.05 => not better => bad = 1 > patience 0 => reduce
        assert_near("max e2 reduce", max_sched.step(0.54), 0.1, 1e-15);
        // 0.60 > 0.5 + 0.05 => better => best = 0.60, lr unchanged
        assert_near("max e3 improve", max_sched.step(0.60), 0.1, 1e-15);
        assert_near("max best", max_sched.best(), 0.60, 1e-15);
        Ok(())
    }

    #[test]
    fn exponential_polynomial_multistep_and_lambda_parity() {
        // ExponentialLR
        let mut exp_s = ExponentialLR::new(0.1, 0.9);
        assert_near("exp 0", exp_s.last_lr(), 0.1, 1e-15);
        assert_near("exp 1", exp_s.step(), 0.09, 1e-15);
        assert_near("exp 2", exp_s.step(), 0.081, 1e-15);
        assert_near("exp 5", exp_s.lr_at(5), 0.1 * 0.9_f64.powi(5), 1e-15);

        // PolynomialLR
        let mut poly_s = PolynomialLR::new(0.05, 50, 0.9);
        assert_near("poly 0", poly_s.last_lr(), 0.05, 1e-15);
        assert_near(
            "poly 1",
            poly_s.step(),
            0.05 * (1.0 - 1.0 / 50.0_f64).powf(0.9),
            1e-15,
        );
        assert_near("poly 25", poly_s.lr_at(25), 0.05 * 0.5_f64.powf(0.9), 1e-15);
        assert_near("poly 50", poly_s.lr_at(50), 0.0, 1e-15);
        assert_near("poly 80 clamped", poly_s.lr_at(80), 0.0, 1e-15);

        // MultiStepLR (unsorted + duplicate milestone test)
        let mut ms_s = MultiStepLR::new(0.1, vec![8, 3, 8], 0.5);
        assert_near("ms 0", ms_s.lr_at(0), 0.1, 1e-15);
        assert_near("ms 2", ms_s.lr_at(2), 0.1, 1e-15);
        assert_near("ms 3", ms_s.lr_at(3), 0.05, 1e-15);
        assert_near("ms 7", ms_s.lr_at(7), 0.05, 1e-15);
        // Milestone 8 appears twice => gamma^3 = 0.125
        assert_near("ms 8 dup", ms_s.lr_at(8), 0.0125, 1e-15);
        assert_near("ms step 1", ms_s.step(), 0.1, 1e-15);
        assert_near("ms step 2", ms_s.step(), 0.1, 1e-15);
        assert_near("ms step 3", ms_s.step(), 0.05, 1e-15);

        // LambdaLR (both plain closure and boxed dyn Fn)
        let mut lam_s = LambdaLR::new(0.2, |step| 1.0 / (1.0 + step as f64));
        assert_near("lam 0", lam_s.last_lr(), 0.2, 1e-15);
        assert_near("lam 1", lam_s.step(), 0.1, 1e-15);
        assert_near("lam 3", lam_s.lr_at(3), 0.05, 1e-15);

        let boxed: Box<dyn Fn(usize) -> f64 + Send + Sync> =
            Box::new(|step| 0.95_f64.powi(step as i32));
        let lam_boxed = LambdaLR::new(0.1, boxed);
        assert_near(
            "lam boxed 4",
            lam_boxed.lr_at(4),
            0.1 * 0.95_f64.powi(4),
            1e-15,
        );
    }

    #[test]
    fn one_cycle_at_and_past_total_steps_clamps_to_min_lr() -> FireResult<()> {
        for strategy in [AnnealStrategy::Cos, AnnealStrategy::Linear] {
            for three_phase in [false, true] {
                let cfg = OneCycleConfig {
                    max_lr: 0.1,
                    total_steps: 10,
                    pct_start: 0.3,
                    anneal_strategy: strategy,
                    div_factor: 25.0,
                    final_div_factor: 1000.0,
                    three_phase,
                };
                let mut sched = OneCycleLR::new(cfg)?;
                let min_lr = sched.min_lr();
                assert_near("step total-1", sched.lr_at(9), min_lr, 1e-15);
                assert_near("step == total", sched.lr_at(10), min_lr, 1e-15);
                assert_near("step > total", sched.lr_at(15), min_lr, 1e-15);
                assert!(sched.lr_at(10) >= 0.0);

                // Calling step() total_steps times must end cleanly at min_lr with no rebound or negative LR.
                let mut last = 0.0;
                for _ in 0..10 {
                    last = sched.step();
                    assert!(last >= min_lr - 1e-15);
                }
                assert_near("step() x total_steps", last, min_lr, 1e-15);
            }
        }
        Ok(())
    }

    #[test]
    fn reduce_lr_on_plateau_rel_threshold_gt_one_accepts_first_finite_metric() -> FireResult<()> {
        for threshold in [1.0, 1.5, 5.0] {
            let mut sched = ReduceLROnPlateau::new(
                0.1,
                PlateauConfig {
                    mode: PlateauMode::Min,
                    factor: 0.5,
                    patience: 0,
                    threshold,
                    threshold_mode: ThresholdMode::Rel,
                    cooldown: 0,
                    min_lr: 0.0,
                    eps: 1e-8,
                },
            )?;
            let lr1 = sched.step(2.5);
            assert_near("first finite metric keeps lr", lr1, 0.1, 1e-15);
            assert_near("first finite metric sets best", sched.best(), 2.5, 1e-15);
            assert_eq!(sched.num_bad_epochs(), 0);
        }
        Ok(())
    }
}
