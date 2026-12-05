//! Activation checkpointing (gradient rematerialization) trading compute for lower peak memory.

use std::sync::Arc;

use fire_types::FireResult;

use crate::autograd::{is_grad_enabled, no_grad, with_grad_enabled, GradNode, SavedTensor};
use crate::tensor::Tensor;

type CheckpointFn = dyn Fn(&[Tensor]) -> FireResult<Tensor> + Send + Sync;

struct CheckpointNode {
    func: Arc<CheckpointFn>,
    orig_inputs: Vec<Tensor>,
    saved_inputs: Vec<SavedTensor>,
}

impl GradNode for CheckpointNode {
    fn inputs(&self) -> Vec<Tensor> {
        self.orig_inputs.clone()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let mut recompute_inputs = Vec::with_capacity(self.orig_inputs.len());
        for (orig, saved) in self.orig_inputs.iter().zip(&self.saved_inputs) {
            let checked = saved.check_and_get()?;
            recompute_inputs.push(checked.with_requires_grad(orig.requires_grad()));
        }

        let recomputed_out = with_grad_enabled(true, || (self.func)(&recompute_inputs))?;
        if recomputed_out.requires_grad() {
            recomputed_out.backward_with_grad(grad_output.detach())?;
        }

        Ok(recompute_inputs.into_iter().map(|t| t.grad()).collect())
    }
}

/// Evaluates `f(inputs)` without saving internal activations during the forward pass, then
/// recomputes `f` during `backward()` to recover exact gradients for `inputs`.
pub fn checkpoint<F>(f: F, inputs: &[Tensor]) -> FireResult<Tensor>
where
    F: Fn(&[Tensor]) -> FireResult<Tensor> + Send + Sync + 'static,
{
    let detached_inputs: Vec<Tensor> = inputs.iter().map(Tensor::detach).collect();
    let out = no_grad(|| f(&detached_inputs))?;

    let any_requires_grad = inputs.iter().any(Tensor::requires_grad);
    if !is_grad_enabled() || !any_requires_grad {
        return Ok(out);
    }

    let node = CheckpointNode {
        func: Arc::new(f),
        orig_inputs: inputs.to_vec(),
        saved_inputs: inputs.iter().map(SavedTensor::save).collect(),
    };
    Ok(out.attach_grad_fn(Arc::new(node)))
}
