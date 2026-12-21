//! Device-resident Stochastic Weight Averaging (SWA) and Exponential Moving Average (EMA)
//! model parameter tracking ([`AveragedModel`] / [`EmaAverager`]).

use std::collections::BTreeMap;

use fire_tensor::{no_grad, Tensor};
use fire_types::{Device, FireError, FireResult};

use crate::param_group::{scale_tensor, OptimizerStateDict};

/// Parameter averaging mode for [`AveragedModel`] / [`EmaAverager`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AvgMode {
    /// Equal-weight Stochastic Weight Averaging (`avg + (current - avg) / (n_averaged + 1)`).
    Swa,
    /// Exponential Moving Average (`decay * avg + (1 - decay) * current`).
    Ema { decay: f64 },
}

fn validate_avg_mode(mode: AvgMode) -> FireResult<()> {
    if let AvgMode::Ema { decay } = mode {
        if !decay.is_finite() || !(0.0..=1.0).contains(&decay) {
            return Err(FireError::InvalidArgument(format!(
                "AveragedModel invalid EMA decay {decay} (expected in [0.0, 1.0])"
            )));
        }
    }
    Ok(())
}

/// Device-resident Stochastic Weight Averaging (SWA) and Exponential Moving Average (EMA)
/// model parameter tracker matching `torch.optim.swa_utils.AveragedModel`.
///
/// On the first call to [`AveragedModel::update_parameters`] (`n_averaged == 0`), the current
/// parameter values are copied verbatim. Every subsequent call blends according to [`AvgMode`].
pub struct AveragedModel {
    averaged: Vec<Tensor>,
    mode: AvgMode,
    n_averaged: usize,
}

/// Alias for [`AveragedModel`] when used for Exponential Moving Average weight tracking.
pub type EmaAverager = AveragedModel;

impl AveragedModel {
    /// Creates an `AveragedModel` cloning the initial `params` onto independent storage.
    pub fn new(params: &[Tensor], mode: AvgMode) -> FireResult<Self> {
        validate_avg_mode(mode)?;
        let averaged = no_grad(|| -> FireResult<Vec<Tensor>> {
            params.iter().map(|p| p.detach().clone_tensor()).collect()
        })?;
        Ok(Self {
            averaged,
            mode,
            n_averaged: 0,
        })
    }

    /// Convenience constructor for equal-weight Stochastic Weight Averaging ([`AvgMode::Swa`]).
    pub fn swa(params: &[Tensor]) -> FireResult<Self> {
        Self::new(params, AvgMode::Swa)
    }

    /// Convenience constructor for Exponential Moving Average ([`AvgMode::Ema`]).
    pub fn ema(params: &[Tensor], decay: f64) -> FireResult<Self> {
        Self::new(params, AvgMode::Ema { decay })
    }

    /// Updates averaged parameters from `current` on-device without autograd tracking.
    ///
    /// Matches `torch.optim.swa_utils.AveragedModel.update_parameters`:
    /// - When `n_averaged == 0`, copies `current` directly into averaged parameters.
    /// - When `n_averaged > 0`, applies `Swa` (`avg + (current - avg) / (n_averaged + 1)`)
    ///   or `Ema` (`decay * avg + (1 - decay) * current`).
    pub fn update_parameters(&mut self, current: &[Tensor]) -> FireResult<()> {
        if current.len() != self.averaged.len() {
            return Err(FireError::ShapeMismatch(format!(
                "AveragedModel::update_parameters expected {} tensors, got {}",
                self.averaged.len(),
                current.len()
            )));
        }

        let n_avg = self.n_averaged;
        let mode = self.mode;

        no_grad(|| -> FireResult<()> {
            for (avg, cur_raw) in self.averaged.iter().zip(current.iter()) {
                if avg.shape() != cur_raw.shape() {
                    return Err(FireError::ShapeMismatch(format!(
                        "AveragedModel parameter shape {} differs from current shape {}",
                        avg.shape(),
                        cur_raw.shape()
                    )));
                }
                if avg.device() == Device::Meta {
                    continue;
                }
                if cur_raw.device() == Device::Meta {
                    return Err(FireError::DeviceMismatch(
                        "Cannot update materialized AveragedModel from Meta tensor".into(),
                    ));
                }
                if avg.numel() == 0 {
                    continue;
                }

                let cur_dev = if cur_raw.device() == avg.device() {
                    cur_raw.detach()
                } else {
                    cur_raw.detach().to_device(avg.device())?
                };
                let cur = if cur_dev.dtype() == avg.dtype() {
                    cur_dev
                } else {
                    cur_dev.to_dtype(avg.dtype())?
                };

                if n_avg == 0 {
                    avg.copy_(&cur)?;
                } else {
                    let updated = match mode {
                        AvgMode::Swa => {
                            let weight = 1.0 / ((n_avg + 1) as f64);
                            avg.lerp_scalar(&cur, weight)?
                        }
                        AvgMode::Ema { decay } => {
                            scale_tensor(avg, decay)?.add(&scale_tensor(&cur, 1.0 - decay)?)?
                        }
                    };
                    avg.copy_(&updated)?;
                }
            }
            Ok(())
        })?;

        self.n_averaged += 1;
        Ok(())
    }

    /// Copies the averaged parameter tensors into `target` in place (e.g. for evaluation).
    pub fn copy_to(&self, target: &[Tensor]) -> FireResult<()> {
        if target.len() != self.averaged.len() {
            return Err(FireError::ShapeMismatch(format!(
                "AveragedModel::copy_to expected {} target tensors, got {}",
                self.averaged.len(),
                target.len()
            )));
        }
        no_grad(|| -> FireResult<()> {
            for (dst, src) in target.iter().zip(self.averaged.iter()) {
                if dst.shape() != src.shape() {
                    return Err(FireError::ShapeMismatch(format!(
                        "AveragedModel::copy_to shape {} differs from averaged shape {}",
                        dst.shape(),
                        src.shape()
                    )));
                }
                if dst.device() == Device::Meta || dst.numel() == 0 {
                    continue;
                }
                let src_aligned = if src.device() == dst.device() {
                    src.detach()
                } else {
                    src.detach().to_device(dst.device())?
                };
                let src_typed = if src_aligned.dtype() == dst.dtype() {
                    src_aligned
                } else {
                    src_aligned.to_dtype(dst.dtype())?
                };
                dst.copy_(&src_typed)?;
            }
            Ok(())
        })
    }

    /// Returns an immutable slice of the averaged parameter tensors.
    #[inline]
    pub fn averaged_parameters(&self) -> &[Tensor] {
        &self.averaged
    }

    /// Number of parameter snapshots incorporated into the running average.
    #[inline]
    pub fn n_averaged(&self) -> usize {
        self.n_averaged
    }

    /// Averaging mode (`AvgMode::Swa` or `AvgMode::Ema`).
    #[inline]
    pub fn mode(&self) -> AvgMode {
        self.mode
    }

    /// Total physical bytes held by averaged parameter tensors.
    pub fn state_bytes(&self) -> usize {
        self.averaged
            .iter()
            .filter(|t| t.device() != Device::Meta)
            .map(|t| t.numel() * t.dtype().byte_size())
            .sum()
    }

    /// Exports averaged tensors and metadata as an [`OptimizerStateDict`].
    pub fn state_dict(&self) -> OptimizerStateDict {
        let mut tensors = BTreeMap::new();
        let mut scalars = BTreeMap::new();

        scalars.insert("n_averaged".into(), self.n_averaged as f64);
        match self.mode {
            AvgMode::Swa => {
                scalars.insert("mode".into(), 0.0);
            }
            AvgMode::Ema { decay } => {
                scalars.insert("mode".into(), 1.0);
                scalars.insert("decay".into(), decay);
            }
        }
        for (i, t) in self.averaged.iter().enumerate() {
            tensors.insert(format!("p{i}.averaged"), t.detach());
        }

        OptimizerStateDict {
            step: self.n_averaged,
            tensors,
            scalars,
        }
    }

    /// Restores averaged tensors and counter from `state`.
    pub fn load_state_dict(&mut self, state: &OptimizerStateDict) -> FireResult<()> {
        let next_mode = match state.scalars.get("mode").copied() {
            Some(0.0) => AvgMode::Swa,
            Some(1.0) => {
                let decay = state.scalars.get("decay").copied().ok_or_else(|| {
                    FireError::InvalidArgument(
                        "AveragedModel load_state_dict missing decay for EMA mode".into(),
                    )
                })?;
                AvgMode::Ema { decay }
            }
            Some(other) => {
                return Err(FireError::InvalidArgument(format!(
                    "AveragedModel load_state_dict invalid mode code {other}"
                )));
            }
            None => self.mode,
        };
        validate_avg_mode(next_mode)?;

        let next_n = state
            .scalars
            .get("n_averaged")
            .copied()
            .unwrap_or(state.step as f64);
        if !next_n.is_finite() || next_n < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "AveragedModel load_state_dict invalid n_averaged {next_n}"
            )));
        }

        let mut next_avg = Vec::with_capacity(self.averaged.len());
        for (i, cur) in self.averaged.iter().enumerate() {
            let key = format!("p{i}.averaged");
            if let Some(src) = state.tensors.get(&key) {
                if src.shape() != cur.shape() {
                    return Err(FireError::ShapeMismatch(format!(
                        "AveragedModel load_state_dict {key} shape {} differs from expected {}",
                        src.shape(),
                        cur.shape()
                    )));
                }
                if cur.device() == Device::Meta {
                    next_avg.push(cur.clone());
                } else {
                    let placed = no_grad(|| -> FireResult<Tensor> {
                        src.detach()
                            .to_device(cur.device())?
                            .to_dtype(cur.dtype())?
                            .clone_tensor()
                    })?;
                    next_avg.push(placed);
                }
            } else {
                next_avg.push(cur.clone());
            }
        }

        self.mode = next_mode;
        self.n_averaged = next_n.round() as usize;
        self.averaged = next_avg;
        Ok(())
    }
}
