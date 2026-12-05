//! ZeRO-2 owner-sharded `DistributedMuonAdamW` combined optimizer built on PyTorch 2.14.1
//! `torch.optim.Muon` + `torch.optim.AdamW` semantics.
//!
//! Each rank owns parameters with `param_idx % world_size == pg.rank()` and allocates Muon
//! momentum (`momentum_buffer`) and AdamW moment (`exp_avg`, `exp_avg_sq`) buffers **only** for
//! its owned partition, saving `(1 - 1/W)` optimizer state memory while matching single-rank
//! global-batch PyTorch 2.14.1 `torch.optim.Muon` + `torch.optim.AdamW` numerically for exact
//! baseline parity.
//!
//! Note: This optimizer implements standard PyTorch 2.14.1 `torch.optim.Muon` (quintic bfloat16
//! Newton-Schulz orthogonalization + decoupled weight decay) paired with `torch.optim.AdamW`
//! under ZeRO-2 owner-sharded state partitioning (inspired by `nanochat/optim.py`'s sharded
//! Muon+AdamW workflow, while intentionally targeting exact PyTorch 2.14.1 `Muon`/`AdamW`
//! numerical parity rather than nanochat-only extensions such as NorMuon or cautious weight decay).

use std::sync::Arc;

use fire_optim::{AdamW, AdamWConfig, Muon, MuonConfig, ParamGroup};
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use crate::collectives::{all_reduce, broadcast};
use crate::group::{DistReduceOp, ProcessGroup};

/// ZeRO-2 owner-sharded combined `torch.optim.Muon` (2D weight matrices) + `torch.optim.AdamW`
/// (embeddings, biases, norms) distributed optimizer matching PyTorch 2.14.1 numerical semantics.
///
/// Optimizer state buffers are sharded across ranks by parameter owner (`param_idx % world_size`),
/// so each rank's [`Self::state_bytes`] reflects strictly its owned `Muon` momentum buffers plus
/// its owned `AdamW` first/second moment buffers.
pub struct DistributedMuonAdamW {
    pg: Arc<ProcessGroup>,
    muon_params: Vec<Tensor>,
    adam_params: Vec<Tensor>,
    muon_owner_ranks: Vec<usize>,
    adam_owner_ranks: Vec<usize>,
    owned_muon_opt: Muon,
    owned_adam_opt: AdamW,
    step_count: usize,
}

impl DistributedMuonAdamW {
    /// Creates a ZeRO-2 sharded combined optimizer over `muon_params` (2D matrices) and
    /// `adam_params`, partitioning each parameter list across ranks via
    /// `owner_rank = param_idx % world_size`.
    pub fn new(
        pg: Arc<ProcessGroup>,
        muon_params: Vec<Tensor>,
        adam_params: Vec<Tensor>,
        muon_config: MuonConfig,
        adam_config: AdamWConfig,
    ) -> FireResult<Self> {
        // Validate every Muon parameter on all ranks so invalid shapes/dtypes fail consistently.
        for p in &muon_params {
            if p.rank() != 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "DistributedMuonAdamW muon_params must be 2D, got shape {}",
                    p.shape()
                )));
            }
            if !p.dtype().is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "DistributedMuonAdamW muon_params must be floating-point, got {}",
                    p.dtype()
                )));
            }
        }
        for p in &adam_params {
            if !p.dtype().is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "DistributedMuonAdamW adam_params must be floating-point, got {}",
                    p.dtype()
                )));
            }
        }

        let ws = pg.world_size();
        let rank = pg.rank();

        let muon_owner_ranks: Vec<usize> = (0..muon_params.len()).map(|i| i % ws).collect();
        let adam_owner_ranks: Vec<usize> = (0..adam_params.len()).map(|i| i % ws).collect();

        let owned_muon_params: Vec<Tensor> = muon_params
            .iter()
            .enumerate()
            .filter(|&(i, _)| i % ws == rank)
            .map(|(_, p)| p.clone())
            .collect();
        let owned_adam_params: Vec<Tensor> = adam_params
            .iter()
            .enumerate()
            .filter(|&(i, _)| i % ws == rank)
            .map(|(_, p)| p.clone())
            .collect();

        let owned_muon_opt = Muon::new(owned_muon_params, muon_config)?;
        let adam_group = ParamGroup::new(owned_adam_params, f64::from(adam_config.lr))
            .with_weight_decay(f64::from(adam_config.weight_decay))
            .with_betas(f64::from(adam_config.beta1), f64::from(adam_config.beta2))
            .with_eps(f64::from(adam_config.eps));
        let owned_adam_opt = AdamW::from_groups(vec![adam_group])?;

        Ok(Self {
            pg,
            muon_params,
            adam_params,
            muon_owner_ranks,
            adam_owner_ranks,
            owned_muon_opt,
            owned_adam_opt,
            step_count: 0,
        })
    }

    /// Performs one ZeRO-2 sharded optimization step:
    /// 1. Averages gradients across ranks via `all_reduce(..., DistReduceOp::Avg)`.
    /// 2. Steps only this rank's owned `Muon` and `AdamW` parameters (maintaining sharded state).
    /// 3. Broadcasts each updated parameter from its owner rank to all ranks.
    pub fn step(&mut self) -> FireResult<()> {
        let ws = self.pg.world_size();
        if ws == 1 {
            self.owned_muon_opt.step()?;
            self.owned_adam_opt.step()?;
            self.step_count += 1;
            return Ok(());
        }

        let num_muon = self.muon_params.len();
        let num_adam = self.adam_params.len();
        let total = num_muon + num_adam;
        if total == 0 {
            self.step_count += 1;
            return Ok(());
        }

        // Agree across all ranks which parameters hold gradients so `None` grads never deadlock.
        let mut local_mask = Vec::with_capacity(total);
        for p in &self.muon_params {
            local_mask.push(u8::from(p.grad().is_some()));
        }
        for p in &self.adam_params {
            local_mask.push(u8::from(p.grad().is_some()));
        }
        let mask_tensor = Tensor::from_bytes(&local_mask, &[total], DType::U8, Device::Cpu)?;
        all_reduce(&self.pg, &mask_tensor, DistReduceOp::Max, false)?;
        let global_mask = mask_tensor.to_bytes()?;

        // Phase 1: Average gradients across ranks. Clone grad buffers before mutating so external
        // callers holding references to per-rank gradient tensors are never unexpectedly aliased.
        for (idx, param) in self.muon_params.iter().enumerate() {
            if global_mask[idx] == 0 {
                continue;
            }
            let avg_grad = match param.grad() {
                Some(g) => no_grad(|| g.clone_tensor())?,
                None => Tensor::zeros_like(param)?,
            };
            all_reduce(&self.pg, &avg_grad, DistReduceOp::Avg, false)?;
            param.set_grad(Some(avg_grad));
        }

        for (idx, param) in self.adam_params.iter().enumerate() {
            if global_mask[num_muon + idx] == 0 {
                continue;
            }
            let avg_grad = match param.grad() {
                Some(g) => no_grad(|| g.clone_tensor())?,
                None => Tensor::zeros_like(param)?,
            };
            all_reduce(&self.pg, &avg_grad, DistReduceOp::Avg, false)?;
            param.set_grad(Some(avg_grad));
        }

        // Phase 2: Step only parameters owned by `self.pg.rank()`.
        self.owned_muon_opt.step()?;
        self.owned_adam_opt.step()?;

        // Phase 3: Broadcast each updated parameter from its owner rank to all ranks.
        for (idx, param) in self.muon_params.iter().enumerate() {
            if global_mask[idx] == 0 {
                continue;
            }
            broadcast(&self.pg, param, self.muon_owner_ranks[idx], false)?;
        }
        for (idx, param) in self.adam_params.iter().enumerate() {
            if global_mask[num_muon + idx] == 0 {
                continue;
            }
            broadcast(&self.pg, param, self.adam_owner_ranks[idx], false)?;
        }

        self.step_count += 1;
        Ok(())
    }

    /// Clears gradients on all tracked Muon and AdamW parameters.
    pub fn zero_grad(&mut self) {
        for p in &self.muon_params {
            p.zero_grad();
        }
        for p in &self.adam_params {
            p.zero_grad();
        }
    }

    /// Total physical bytes consumed by this rank's ZeRO-2 sharded optimizer state
    /// (`owned_muon_opt.state_bytes() + owned_adam_opt.state_bytes()`), excluding unowned
    /// partitions and zero-byte `Device::Meta` tensors.
    pub fn state_bytes(&self) -> usize {
        self.owned_muon_opt.state_bytes() + self.owned_adam_opt.state_bytes()
    }

    /// Number of Muon parameters owned by this rank.
    #[inline]
    pub fn owned_muon_count(&self) -> usize {
        self.owned_muon_opt
            .param_groups()
            .iter()
            .map(|g| g.params.len())
            .sum()
    }

    /// Number of AdamW parameters owned by this rank.
    #[inline]
    pub fn owned_adam_count(&self) -> usize {
        self.owned_adam_opt
            .param_groups()
            .iter()
            .map(|g| g.params.len())
            .sum()
    }

    /// All tracked Muon parameters across all owners.
    #[inline]
    pub fn muon_params(&self) -> &[Tensor] {
        &self.muon_params
    }

    /// All tracked AdamW parameters across all owners.
    #[inline]
    pub fn adam_params(&self) -> &[Tensor] {
        &self.adam_params
    }

    /// Owner rank table (`param_idx % world_size`) for `muon_params`.
    #[inline]
    pub fn muon_owner_ranks(&self) -> &[usize] {
        &self.muon_owner_ranks
    }

    /// Owner rank table (`param_idx % world_size`) for `adam_params`.
    #[inline]
    pub fn adam_owner_ranks(&self) -> &[usize] {
        &self.adam_owner_ranks
    }

    /// Updates the learning rate of the sharded Muon sub-optimizer.
    #[inline]
    pub fn set_muon_lr(&mut self, lr: f64) {
        self.owned_muon_opt.set_lr(lr);
    }

    /// Updates the learning rate of the sharded AdamW sub-optimizer.
    #[inline]
    pub fn set_adam_lr(&mut self, lr: f32) {
        self.owned_adam_opt.set_lr(lr);
    }

    /// Current learning rate of the sharded Muon sub-optimizer.
    #[inline]
    pub fn muon_lr(&self) -> f64 {
        self.owned_muon_opt.lr()
    }

    /// Current learning rate of the sharded AdamW sub-optimizer.
    #[inline]
    pub fn adam_lr(&self) -> f32 {
        self.owned_adam_opt.lr()
    }

    /// Reference to the backing [`ProcessGroup`].
    #[inline]
    pub fn process_group(&self) -> &Arc<ProcessGroup> {
        &self.pg
    }

    /// Number of completed optimizer steps.
    #[inline]
    pub fn step_count(&self) -> usize {
        self.step_count
    }
}
