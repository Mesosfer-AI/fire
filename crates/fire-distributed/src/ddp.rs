//! Distributed Data Parallel (`DistributedDataParallel<M>`) wrapper synchronizing initial model
//! state from rank 0 and averaging parameter gradients across ranks.

use std::collections::BTreeMap;
use std::sync::Arc;

use fire_nn::{LoadStateDictReport, Module};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireResult};

use crate::collectives::{all_reduce, broadcast};
use crate::group::{DistReduceOp, ProcessGroup};

/// Replicated data-parallel wrapper matching PyTorch `torch.nn.parallel.DistributedDataParallel`.
///
/// On construction, all parameters and persistent named buffers are broadcast from rank 0 so every
/// rank starts from identical weights. After `backward()`, call [`Self::sync_gradients`] to
/// average parameter gradients across all ranks before stepping the optimizer.
#[derive(Debug)]
pub struct DistributedDataParallel<M: Module> {
    module: M,
    pg: Arc<ProcessGroup>,
}

impl<M: Module> DistributedDataParallel<M> {
    /// Wraps `module` in DDP over `pg` and broadcasts all parameters and named buffers from rank 0.
    pub fn new(module: M, pg: Arc<ProcessGroup>) -> FireResult<Self> {
        if pg.world_size() > 1 {
            for param in module.parameters() {
                broadcast(&pg, &param, 0, false)?;
            }
            for (_name, buf) in module.named_buffers() {
                broadcast(&pg, &buf, 0, false)?;
            }
        }
        Ok(Self { module, pg })
    }

    /// Runs the wrapped module's forward pass on `x`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        self.module.forward(x)
    }

    /// Averages accumulated gradients across all ranks using `all_reduce(..., DistReduceOp::Avg)`.
    ///
    /// Parameters whose gradients are `None` across every rank are skipped cleanly. If a parameter
    /// has a gradient on a subset of ranks, ranks with `None` contribute zeros so no rank deadlocks
    /// and the averaged gradient matches global-batch semantics.
    pub fn sync_gradients(&self) -> FireResult<()> {
        if self.pg.world_size() <= 1 {
            return Ok(());
        }
        let params = self.module.parameters();
        if params.is_empty() {
            return Ok(());
        }

        let local_mask: Vec<u8> = params
            .iter()
            .map(|p| u8::from(p.grad().is_some()))
            .collect();
        let mask_tensor = Tensor::from_bytes(&local_mask, &[params.len()], DType::U8, Device::Cpu)?;
        all_reduce(&self.pg, &mask_tensor, DistReduceOp::Max, false)?;
        let global_mask = mask_tensor.to_bytes()?;

        for (param, &any_has_grad) in params.iter().zip(global_mask.iter()) {
            if any_has_grad == 0 {
                continue;
            }
            if let Some(grad) = param.grad() {
                all_reduce(&self.pg, &grad, DistReduceOp::Avg, false)?;
            } else {
                let zero_grad = Tensor::zeros_like(param)?;
                all_reduce(&self.pg, &zero_grad, DistReduceOp::Avg, false)?;
                param.set_grad(Some(zero_grad));
            }
        }
        Ok(())
    }

    /// Immutable reference to the wrapped module.
    #[inline]
    pub fn module(&self) -> &M {
        &self.module
    }

    /// Mutable reference to the wrapped module.
    #[inline]
    pub fn module_mut(&mut self) -> &mut M {
        &mut self.module
    }

    /// Reference to the backing [`ProcessGroup`].
    #[inline]
    pub fn process_group(&self) -> &Arc<ProcessGroup> {
        &self.pg
    }
}

impl<M: Module> Module for DistributedDataParallel<M> {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        DistributedDataParallel::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.module.parameters()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.module.named_parameters()
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.module.named_buffers()
    }

    fn buffers(&self) -> Vec<Tensor> {
        self.module.buffers()
    }

    fn state_dict(&self) -> BTreeMap<String, Tensor> {
        self.module.state_dict()
    }

    fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        self.module.load_state_dict(state, strict)
    }

    fn train(&mut self, mode: bool) {
        self.module.train(mode);
    }

    fn eval(&mut self) {
        self.module.eval();
    }

    fn is_training(&self) -> bool {
        self.module.is_training()
    }

    fn zero_grad(&self) {
        self.module.zero_grad();
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.module.to_device_dtype(device, dtype)
    }
}
