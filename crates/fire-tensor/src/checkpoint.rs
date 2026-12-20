//! Activation checkpointing (gradient rematerialization) trading compute for lower peak memory.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use fire_types::{DType, FireError, FireResult, Generator};

use crate::autograd::{
    grad, is_grad_enabled, is_inference_mode, no_grad, with_grad_enabled, GradNode, SavedTensor,
};
use crate::ops::amp::{autocast_dtype, is_autocast_enabled, AutocastGuard};
use crate::tensor::Tensor;

type CheckpointMultiFn = dyn Fn(&[Tensor], &mut Generator) -> FireResult<Vec<Tensor>> + Send + Sync;

struct RecomputedRun {
    recompute_inputs: Vec<Tensor>,
    grad_input_indices: Vec<usize>,
    recomputed_outs: Vec<Tensor>,
    consumed_outputs: HashSet<usize>,
}

struct CheckpointState {
    orig_inputs: Option<Vec<Tensor>>,
    saved_inputs: Option<Vec<SavedTensor>>,
    recomputed: Option<RecomputedRun>,
    live_output_indices: HashSet<usize>,
    released_outputs: HashSet<usize>,
}

struct CheckpointMultiShared {
    func: Arc<CheckpointMultiFn>,
    num_inputs: usize,
    num_outputs: usize,
    saved_rng: Option<(u64, u64)>,
    fwd_autocast_enabled: bool,
    fwd_autocast_dtype: Option<DType>,
    state: Mutex<CheckpointState>,
}

struct CheckpointMultiOutputNode {
    shared: Arc<CheckpointMultiShared>,
    out_idx: usize,
}

impl Drop for CheckpointMultiOutputNode {
    fn drop(&mut self) {
        let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.live_output_indices.remove(&self.out_idx);
        if guard
            .live_output_indices
            .iter()
            .all(|id| guard.released_outputs.contains(id))
        {
            guard.recomputed = None;
            guard.saved_inputs = None;
            guard.orig_inputs = None;
        }
    }
}

enum RecomputePlan {
    Cached {
        recompute_inputs: Vec<Tensor>,
        grad_input_indices: Vec<usize>,
        recomputed_out: Tensor,
        retain_recomputed: bool,
    },
    NeedRecompute {
        recompute_inputs: Vec<Tensor>,
        grad_input_indices: Vec<usize>,
    },
}

impl GradNode for CheckpointMultiOutputNode {
    fn inputs(&self) -> Vec<Tensor> {
        let guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.orig_inputs.clone().unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        if is_inference_mode() {
            return Err(FireError::InvalidArgument(
                "Cannot run checkpoint backward while inference_mode is active".into(),
            ));
        }

        let plan = {
            let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            let saved_inputs = guard.saved_inputs.as_ref().ok_or_else(|| {
                FireError::InvalidArgument(
                    "Saved tensors for checkpoint have already been freed; \
                     specify retain_graph=true if you need to backward a second time."
                        .into(),
                )
            })?;
            let orig_inputs = guard.orig_inputs.as_ref().ok_or_else(|| {
                FireError::InvalidArgument(
                    "Saved tensors for checkpoint have already been freed; \
                     specify retain_graph=true if you need to backward a second time."
                        .into(),
                )
            })?;

            // Always verify input storage versions (even on cache hits) to catch in-place
            // mutations between separate backward calls.
            for saved in saved_inputs {
                let _ = saved.check_and_get()?;
            }

            let cache_hit = guard
                .recomputed
                .as_ref()
                .is_some_and(|run| !run.consumed_outputs.contains(&self.out_idx));

            if cache_hit {
                let state = &mut *guard;
                let (recompute_inputs, grad_input_indices, recomputed_out, is_last) = {
                    let Some(run) = state.recomputed.as_mut() else {
                        return Err(FireError::BackendError(
                            "Checkpoint recomputation cache unexpectedly empty".into(),
                        ));
                    };
                    run.consumed_outputs.insert(self.out_idx);
                    let is_last = state
                        .live_output_indices
                        .iter()
                        .all(|id| run.consumed_outputs.contains(id));
                    (
                        run.recompute_inputs.clone(),
                        run.grad_input_indices.clone(),
                        run.recomputed_outs[self.out_idx].clone(),
                        is_last,
                    )
                };
                if is_last {
                    state.recomputed = None;
                }
                RecomputePlan::Cached {
                    recompute_inputs,
                    grad_input_indices,
                    recomputed_out,
                    retain_recomputed: !is_last,
                }
            } else {
                let mut recompute_inputs = Vec::with_capacity(orig_inputs.len());
                let mut grad_input_indices = Vec::new();
                for (idx, (orig, saved)) in orig_inputs.iter().zip(saved_inputs.iter()).enumerate()
                {
                    let checked = saved.check_and_get()?;
                    let leaf = checked.with_requires_grad(orig.requires_grad());
                    if orig.requires_grad() {
                        grad_input_indices.push(idx);
                    }
                    recompute_inputs.push(leaf);
                }
                guard.recomputed = None;
                RecomputePlan::NeedRecompute {
                    recompute_inputs,
                    grad_input_indices,
                }
            }
        };

        let (recompute_inputs, grad_input_indices, recomputed_out, retain_recomputed) = match plan {
            RecomputePlan::Cached {
                recompute_inputs,
                grad_input_indices,
                recomputed_out,
                retain_recomputed,
            } => (
                recompute_inputs,
                grad_input_indices,
                recomputed_out,
                retain_recomputed,
            ),
            RecomputePlan::NeedRecompute {
                recompute_inputs,
                grad_input_indices,
            } => {
                let recomputed_outs = with_grad_enabled(true, || {
                    let _amp_guard = AutocastGuard::restore_state(
                        self.shared.fwd_autocast_enabled,
                        self.shared.fwd_autocast_dtype,
                    );
                    match self.shared.saved_rng {
                        Some((seed, state)) => {
                            let mut replay_rng = Generator::new(seed);
                            replay_rng.set_state(state);
                            (self.shared.func)(&recompute_inputs, &mut replay_rng)
                        }
                        None => {
                            let mut dummy_rng = Generator::new(0);
                            (self.shared.func)(&recompute_inputs, &mut dummy_rng)
                        }
                    }
                })?;

                if recomputed_outs.len() != self.shared.num_outputs {
                    return Err(FireError::BackendError(format!(
                        "checkpoint recomputation returned {} outputs, expected {}",
                        recomputed_outs.len(),
                        self.shared.num_outputs
                    )));
                }

                let recomputed_out = recomputed_outs[self.out_idx].clone();
                let retain_recomputed = {
                    let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                    let mut consumed = HashSet::with_capacity(guard.live_output_indices.len());
                    consumed.insert(self.out_idx);
                    let is_last = guard
                        .live_output_indices
                        .iter()
                        .all(|id| consumed.contains(id));
                    if !is_last {
                        guard.recomputed = Some(RecomputedRun {
                            recompute_inputs: recompute_inputs.clone(),
                            grad_input_indices: grad_input_indices.clone(),
                            recomputed_outs,
                            consumed_outputs: consumed,
                        });
                    }
                    !is_last
                };
                (
                    recompute_inputs,
                    grad_input_indices,
                    recomputed_out,
                    retain_recomputed,
                )
            }
        };

        let mut full_grads = vec![None; self.shared.num_inputs];
        if !recomputed_out.requires_grad() || grad_input_indices.is_empty() {
            return Ok(full_grads);
        }

        let grad_inputs: Vec<&Tensor> = grad_input_indices
            .iter()
            .map(|&i| &recompute_inputs[i])
            .collect();
        let computed = grad(
            &[&recomputed_out],
            &grad_inputs,
            Some(&[grad_output.detach()]),
            retain_recomputed,
            true,
        )?;
        for (idx, g) in grad_input_indices.into_iter().zip(computed) {
            full_grads[idx] = g;
        }
        Ok(full_grads)
    }

    fn release_variables(&self) {
        let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.released_outputs.insert(self.out_idx);
        let all_released = guard
            .live_output_indices
            .iter()
            .all(|id| guard.released_outputs.contains(id));
        if all_released {
            guard.recomputed = None;
            guard.saved_inputs = None;
            guard.orig_inputs = None;
        }
    }
}

/// Captures `SavedTensor` snapshots BEFORE executing the forward pass so in-place mutations
/// inside `f` (or inference-mode inputs) are caught reliably.
fn save_inputs_before_forward(inputs: &[&Tensor]) -> FireResult<Option<Vec<SavedTensor>>> {
    let any_requires_grad = inputs.iter().any(|t| t.requires_grad());
    if !is_grad_enabled() || !any_requires_grad {
        return Ok(None);
    }
    inputs
        .iter()
        .copied()
        .map(SavedTensor::save)
        .collect::<FireResult<Vec<_>>>()
        .map(Some)
}

fn checkpoint_multi_impl(
    inputs: &[&Tensor],
    saved_inputs: Vec<SavedTensor>,
    outs: Vec<Tensor>,
    func: Arc<CheckpointMultiFn>,
    saved_rng: Option<(u64, u64)>,
    fwd_autocast_enabled: bool,
    fwd_autocast_dtype: Option<DType>,
) -> FireResult<Vec<Tensor>> {
    let live_output_indices: HashSet<usize> = outs
        .iter()
        .enumerate()
        .filter_map(|(idx, out)| out.dtype().is_floating_point().then_some(idx))
        .collect();
    if live_output_indices.is_empty() {
        return Ok(outs);
    }

    let shared = Arc::new(CheckpointMultiShared {
        func,
        num_inputs: inputs.len(),
        num_outputs: outs.len(),
        saved_rng,
        fwd_autocast_enabled,
        fwd_autocast_dtype,
        state: Mutex::new(CheckpointState {
            orig_inputs: Some(inputs.iter().map(|t| t.strip_edge_storage()).collect()),
            saved_inputs: Some(saved_inputs),
            recomputed: None,
            live_output_indices,
            released_outputs: HashSet::new(),
        }),
    });

    let wrapped = outs
        .into_iter()
        .enumerate()
        .map(|(out_idx, out)| {
            if out.dtype().is_floating_point() {
                let node = CheckpointMultiOutputNode {
                    shared: Arc::clone(&shared),
                    out_idx,
                };
                out.attach_grad_fn(Arc::new(node))
            } else {
                out
            }
        })
        .collect();
    Ok(wrapped)
}

/// Evaluates `f(inputs)` without saving internal activations during the forward pass, then
/// recomputes `f` during `backward()` via functional [`crate::autograd::grad`] to recover exact
/// gradients for `inputs` (preserving autocast state and checking float output / input versions).
pub fn checkpoint<F>(f: F, inputs: &[Tensor]) -> FireResult<Tensor>
where
    F: Fn(&[Tensor]) -> FireResult<Tensor> + Send + Sync + 'static,
{
    let fwd_autocast_enabled = is_autocast_enabled();
    let fwd_autocast_dtype = autocast_dtype();
    let input_refs: Vec<&Tensor> = inputs.iter().collect();
    let saved_inputs = save_inputs_before_forward(&input_refs)?;

    let detached_inputs: Vec<Tensor> = inputs.iter().map(Tensor::detach).collect();
    let out = no_grad(|| f(&detached_inputs))?;

    let Some(saved_inputs) = saved_inputs else {
        return Ok(out);
    };
    if !out.dtype().is_floating_point() {
        return Ok(out);
    }

    let wrapped_fn: Arc<CheckpointMultiFn> = Arc::new(move |ins, _rng| Ok(vec![f(ins)?]));
    let mut wrapped = checkpoint_multi_impl(
        &input_refs,
        saved_inputs,
        vec![out],
        wrapped_fn,
        None,
        fwd_autocast_enabled,
        fwd_autocast_dtype,
    )?;
    wrapped
        .pop()
        .ok_or_else(|| FireError::BackendError("checkpoint produced no output".into()))
}

/// Evaluates multi-output `f(inputs)` without saving internal activations during the forward pass,
/// then recomputes `f` once during backward via functional [`crate::autograd::grad`] to propagate
/// exact gradients across arbitrary multi-input, multi-output graphs.
pub fn checkpoint_multi<F>(inputs: &[&Tensor], f: F) -> FireResult<Vec<Tensor>>
where
    F: Fn(&[Tensor]) -> FireResult<Vec<Tensor>> + Send + Sync + 'static,
{
    let fwd_autocast_enabled = is_autocast_enabled();
    let fwd_autocast_dtype = autocast_dtype();
    let saved_inputs = save_inputs_before_forward(inputs)?;

    let detached_inputs: Vec<Tensor> = inputs.iter().map(|t| t.detach()).collect();
    let outs = no_grad(|| f(&detached_inputs))?;

    let Some(saved_inputs) = saved_inputs else {
        return Ok(outs);
    };
    let wrapped_fn: Arc<CheckpointMultiFn> = Arc::new(move |ins, _rng| f(ins));
    checkpoint_multi_impl(
        inputs,
        saved_inputs,
        outs,
        wrapped_fn,
        None,
        fwd_autocast_enabled,
        fwd_autocast_dtype,
    )
}

/// Multi-output activation checkpointing that captures `rng`'s exact state before the forward pass
/// and replays the identical PRNG sequence during backward recomputation (matching PyTorch
/// `preserve_rng_state=True`).
pub fn checkpoint_with_rng<F>(
    inputs: &[&Tensor],
    rng: &mut Generator,
    f: F,
) -> FireResult<Vec<Tensor>>
where
    F: Fn(&[Tensor], &mut Generator) -> FireResult<Vec<Tensor>> + Send + Sync + 'static,
{
    let fwd_autocast_enabled = is_autocast_enabled();
    let fwd_autocast_dtype = autocast_dtype();
    let saved_rng = Some((rng.initial_seed(), rng.get_state()));
    let saved_inputs = save_inputs_before_forward(inputs)?;

    let detached_inputs: Vec<Tensor> = inputs.iter().map(|t| t.detach()).collect();
    let outs = no_grad(|| f(&detached_inputs, rng))?;

    let Some(saved_inputs) = saved_inputs else {
        return Ok(outs);
    };
    checkpoint_multi_impl(
        inputs,
        saved_inputs,
        outs,
        Arc::new(f),
        saved_rng,
        fwd_autocast_enabled,
        fwd_autocast_dtype,
    )
}

#[cfg(test)]
mod tests {
    use fire_types::{Device, FireResult};

    use super::*;

    #[test]
    fn checkpoint_create_graph_breaks_leaf_grad_arc_cycle() -> FireResult<()> {
        let weak;
        {
            let x = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
            weak = x.debug_weak_handle();
            let y = checkpoint(|ins| ins[0].mul(&ins[0]), std::slice::from_ref(&x))?;
            let z = y.mul(&x)?;
            z.sum_dims(&[], false)?
                .backward_with_options(None, true, true)?;
            let g = x.grad().expect("missing grad on x").to_f32_vec()?;
            // d(x^3)/dx = 3 * x^2 = [12.0, 27.0]
            assert!((g[0] - 12.0).abs() < 1e-5, "got {g:?}");
            assert!((g[1] - 27.0).abs() < 1e-5, "got {g:?}");
            drop((z, y, x));
        }
        assert_eq!(
            weak.strong_count(),
            0,
            "leaf TensorInner leaked via CheckpointMultiOutputNode orig_inputs .grad cycle"
        );

        let weak_multi;
        {
            let x = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
            weak_multi = x.debug_weak_handle();
            let outs =
                checkpoint_multi(&[&x], |ins| Ok(vec![ins[0].mul(&ins[0])?, ins[0].clone()]))?;
            let z = outs[0].mul(&x)?.add(&outs[1])?;
            z.sum_dims(&[], false)?
                .backward_with_options(None, true, true)?;
            drop((z, outs, x));
        }
        assert_eq!(
            weak_multi.strong_count(),
            0,
            "leaf TensorInner leaked via checkpoint_multi orig_inputs .grad cycle"
        );
        Ok(())
    }
}
