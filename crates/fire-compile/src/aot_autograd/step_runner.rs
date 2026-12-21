//! Runtime training step execution driver, forward auxiliary buffer capture,
//! reverse-mode backward dispatch, and gradient accumulation.

use fire_backend::{BinaryOp, Pool2dParams, SdpaOpts};
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::schedule_liveness::{CompiledTrainingGraph, TrainingStepReport};
use crate::executor::{
    dim_usize_to_isize, exec_ir_op, get_env, run_binary_op, run_matmul_epilogue_parts,
    with_tensor_views,
};
use crate::ir::{infer_sdpa_shape, norm_acc_dtype, validate_sym_binding, IrOp, ValueId};
use crate::ir_wave14::{FLEX_SCORE_MOD_CAUSAL, FLEX_SCORE_MOD_NOOP, FLEX_SCORE_MOD_SLIDING_WINDOW};

impl CompiledTrainingGraph {
    /// Executes the optimized forward graph and lowered reverse-mode backward pass on the input
    /// device (`Cpu`, `Igpu`, or `Meta`) with zero hidden CPU fallbacks.
    ///
    /// Returns `(scalar_loss, grads_for_each_input, report)` where `grads_for_each_input.len()`
    /// equals `inputs.len()` (`Some(grad)` for requested differentiable inputs, `None` otherwise).
    pub fn run_step(
        &self,
        inputs: &[&Tensor],
    ) -> FireResult<(Tensor, Vec<Option<Tensor>>, TrainingStepReport)> {
        if inputs.len() != self.fwd_graph.num_inputs() {
            return Err(FireError::InvalidArgument(format!(
                "CompiledTrainingGraph expected {} inputs, got {}",
                self.fwd_graph.num_inputs(),
                inputs.len()
            )));
        }
        let device = inputs.first().map_or(Device::Cpu, |t| t.device());
        for (slot, inp) in inputs.iter().enumerate() {
            if inp.device() != device {
                return Err(FireError::DeviceMismatch(format!(
                    "Training input {slot} is on {}, expected {device}",
                    inp.device()
                )));
            }
        }

        let dynamic = self.fwd_graph.has_symbolic_inputs();
        if dynamic {
            let input_shapes: Vec<&Shape> = inputs.iter().map(|t| t.shape()).collect();
            let _ = validate_sym_binding(&self.fwd_graph, &input_shapes)?;
        }

        let fwd_n = self.fwd_graph.nodes.len();
        let mut fwd_env: Vec<Option<Tensor>> = vec![None; fwd_n];
        let mut aux_saved: Vec<Option<Tensor>> = vec![None; fwd_n];
        let mut runtime_shapes: Vec<Shape> = self
            .fwd_graph
            .nodes
            .iter()
            .map(|n| n.shape.clone())
            .collect();

        for (slot, &val_id) in self.fwd_graph.input_ids.iter().enumerate() {
            let expected = &self.fwd_graph.nodes[val_id];
            let inp = inputs[slot];
            if !dynamic && inp.shape() != &expected.shape {
                return Err(FireError::ShapeMismatch(format!(
                    "Training input {slot} expected shape {}, got {}",
                    expected.shape,
                    inp.shape()
                )));
            }
            if inp.dtype() != expected.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "Training input {slot} expected dtype {}, got {}",
                    expected.dtype,
                    inp.dtype()
                )));
            }
            runtime_shapes[val_id] = inp.shape().clone();
            fwd_env[val_id] = Some(inp.clone());
        }

        let loss_id = self.fwd_graph.output();
        let mut grad_env: Vec<Option<Tensor>> = vec![None; fwd_n];

        no_grad(|| -> FireResult<()> {
            // Forward pass (reusing fused kernels and releasing dead intermediates early).
            for (step_idx, node) in self.fwd_graph.nodes.iter().enumerate() {
                if matches!(node.op, IrOp::Input(_)) {
                    continue;
                }
                let out = match &node.op {
                    IrOp::MatmulEpilogue {
                        lhs,
                        rhs,
                        bias,
                        activation,
                    } => {
                        let tl = get_env(&fwd_env, *lhs)?;
                        let tr = get_env(&fwd_env, *rhs)?;
                        let tb = match bias {
                            Some(b_id) => Some(get_env(&fwd_env, *b_id)?),
                            None => None,
                        };
                        let (y, maybe_pre_act) = run_matmul_epilogue_parts(
                            tl,
                            tr,
                            tb,
                            *activation,
                            self.save_aux[step_idx],
                        )?;
                        aux_saved[step_idx] = maybe_pre_act;
                        y
                    }
                    IrOp::Sdpa {
                        q,
                        k,
                        v,
                        is_causal,
                        enable_gqa,
                    } if self.save_aux[step_idx] => {
                        let tq = get_env(&fwd_env, *q)?;
                        let tk = get_env(&fwd_env, *k)?;
                        let tv = get_env(&fwd_env, *v)?;
                        let out_shape =
                            infer_sdpa_shape(tq.shape(), tk.shape(), tv.shape(), *enable_gqa)?;
                        let lse_shape = Shape::new(&[tq.dims()[0], tq.dims()[1], tq.dims()[2]]);
                        let opts = SdpaOpts {
                            is_causal: *is_causal,
                            enable_gqa: *enable_gqa,
                            window_size: None,
                            scale: None,
                        };
                        let (out_buf, lse_buf) = with_tensor_views(&[tq, tk, tv], |vs| {
                            fire_backend::run_sdpa_ext(vs[0], vs[1], vs[2], opts)
                        })?;
                        aux_saved[step_idx] =
                            Some(Tensor::from_storage_buffer(lse_buf, lse_shape, DType::F32));
                        Tensor::from_storage_buffer(out_buf, out_shape, tq.dtype())
                    }
                    IrOp::MaxPool2d {
                        input,
                        kernel_size,
                        stride,
                        padding,
                    } if self.save_aux[step_idx] => {
                        let tx = get_env(&fwd_env, *input)?;
                        let params = Pool2dParams {
                            kernel_size: *kernel_size,
                            stride: *stride,
                            padding: *padding,
                            count_include_pad: false,
                        };
                        let (out_shape, val_buf, idx_buf) =
                            tx.with_view(|vx| fire_backend::run_max_pool2d(vx, params))?;
                        aux_saved[step_idx] = Some(Tensor::from_storage_buffer(
                            idx_buf,
                            out_shape.clone(),
                            DType::I32,
                        ));
                        Tensor::from_storage_buffer(val_buf, out_shape, tx.dtype())
                    }
                    other if self.save_aux[step_idx] => {
                        if let Some((val, aux)) = exec_ext_fwd_with_aux(other, &fwd_env)? {
                            aux_saved[step_idx] = Some(aux);
                            val
                        } else {
                            let target_shape = (!dynamic).then_some(&node.shape);
                            exec_ir_op(other, &fwd_env, target_shape, device)?
                        }
                    }
                    other => {
                        let target_shape = (!dynamic).then_some(&node.shape);
                        exec_ir_op(other, &fwd_env, target_shape, device)?
                    }
                };

                runtime_shapes[step_idx] = out.shape().clone();
                fwd_env[step_idx] = Some(out);
                for &dead_id in &self.fwd_release_after_step[step_idx] {
                    fwd_env[dead_id] = None;
                }
            }

            // Seed scalar loss gradient = 1.0 on target device.
            if self.val_needs_grad[loss_id] {
                let loss_ref = get_env(&fwd_env, loss_id)?;
                let seed = Tensor::ones(loss_ref.dims(), loss_ref.dtype(), device)?;
                grad_env[loss_id] = Some(seed);
            }

            // Lowered reverse-mode backward pass.
            for step in &self.bwd_steps {
                let Some(grad_out) = grad_env[step.fwd_id].take() else {
                    for &dead_id in &step.release_fwd_ids {
                        fwd_env[dead_id] = None;
                    }
                    aux_saved[step.fwd_id] = None;
                    continue;
                };

                let aux_val = aux_saved[step.fwd_id].take();
                self.execute_backward_step(
                    step.fwd_id,
                    &grad_out,
                    aux_val.as_ref(),
                    &fwd_env,
                    &runtime_shapes,
                    &mut grad_env,
                )?;
                drop(grad_out);
                drop(aux_val);

                for &dead_id in &step.release_fwd_ids {
                    fwd_env[dead_id] = None;
                }
            }

            Ok(())
        })?;

        fire_backend::synchronize(device)?;

        let loss = fwd_env
            .get_mut(loss_id)
            .and_then(Option::take)
            .ok_or_else(|| {
                FireError::BackendError(format!(
                    "Training loss ValueId {loss_id} was not materialized"
                ))
            })?;

        let mut input_grads = Vec::with_capacity(self.fwd_graph.num_inputs());
        no_grad(|| -> FireResult<()> {
            for (slot, &val_id) in self.fwd_graph.input_ids.iter().enumerate() {
                if self.needs_input_grad[slot] {
                    let expected_dtype = self.fwd_graph.nodes[val_id].dtype;
                    let grad = match grad_env[val_id].take() {
                        Some(g) if g.dtype() != expected_dtype => Some(g.to_dtype(expected_dtype)?),
                        other => other,
                    };
                    input_grads.push(grad);
                } else {
                    input_grads.push(None);
                }
            }
            Ok(())
        })?;

        Ok((loss, input_grads, self.report.clone()))
    }

    fn execute_backward_step(
        &self,
        fwd_id: ValueId,
        grad_out: &Tensor,
        aux_saved: Option<&Tensor>,
        fwd_env: &[Option<Tensor>],
        runtime_shapes: &[Shape],
        grad_env: &mut [Option<Tensor>],
    ) -> FireResult<()> {
        if self.bwd_core_math_norm(
            fwd_id,
            grad_out,
            aux_saved,
            fwd_env,
            runtime_shapes,
            grad_env,
        )? || self.bwd_spatial_conv_pool(
            fwd_id,
            grad_out,
            aux_saved,
            fwd_env,
            runtime_shapes,
            grad_env,
        )? || self.bwd_views_losses_ext(
            fwd_id,
            grad_out,
            aux_saved,
            fwd_env,
            runtime_shapes,
            grad_env,
        )? || self.bwd_attn_moe_ext(
            fwd_id,
            grad_out,
            aux_saved,
            fwd_env,
            runtime_shapes,
            grad_env,
        )? {
            Ok(())
        } else {
            Err(FireError::BackendError(format!(
                "Unsupported IrOp in AOT backward: {:?}",
                self.fwd_graph.nodes[fwd_id].op
            )))
        }
    }

    /// Accumulates `grad` into `grad_env[id]` in the exact dtype of forward node `id`,
    /// summing in-device if a gradient was already present.
    pub(super) fn accumulate_grad(
        &self,
        grad_env: &mut [Option<Tensor>],
        id: ValueId,
        grad: Tensor,
    ) -> FireResult<()> {
        let expected_dtype = self.fwd_graph.nodes[id].dtype;
        let grad = if grad.dtype() == expected_dtype {
            grad
        } else {
            grad.to_dtype(expected_dtype)?
        };
        let next = match grad_env[id].take() {
            Some(existing) => run_binary_op(BinaryOp::Add, &existing, &grad)?,
            None => grad,
        };
        grad_env[id] = Some(next);
        Ok(())
    }
}

/// Executes forward pass with auxiliary buffer materialization for Wave 14 ops that require
/// auxiliary backward state (`FlexAttention` modes `0..=2`, `AdaptiveMaxPool2d`, `Topk`).
/// Returns `Ok(None)` when `op` does not produce an auxiliary buffer here.
fn exec_ext_fwd_with_aux(
    op: &IrOp,
    fwd_env: &[Option<Tensor>],
) -> FireResult<Option<(Tensor, Tensor)>> {
    match op {
        IrOp::FlexAttention {
            q,
            k,
            v,
            score_mod_code,
            window,
            enable_gqa,
            ..
        } if matches!(
            *score_mod_code,
            FLEX_SCORE_MOD_NOOP | FLEX_SCORE_MOD_CAUSAL | FLEX_SCORE_MOD_SLIDING_WINDOW
        ) =>
        {
            let tq = get_env(fwd_env, *q)?;
            let tk = get_env(fwd_env, *k)?;
            let tv = get_env(fwd_env, *v)?;
            let out_shape = infer_sdpa_shape(tq.shape(), tk.shape(), tv.shape(), *enable_gqa)?;
            let lse_shape = Shape::new(&[tq.dims()[0], tq.dims()[1], tq.dims()[2]]);
            let opts = SdpaOpts {
                is_causal: *score_mod_code != FLEX_SCORE_MOD_NOOP,
                enable_gqa: *enable_gqa,
                window_size: (*score_mod_code == FLEX_SCORE_MOD_SLIDING_WINDOW).then_some(*window),
                scale: None,
            };
            let (out_buf, lse_buf) = with_tensor_views(&[tq, tk, tv], |vs| {
                fire_backend::run_sdpa_ext(vs[0], vs[1], vs[2], opts)
            })?;
            let out = Tensor::from_storage_buffer(out_buf, out_shape, tq.dtype());
            let lse = Tensor::from_storage_buffer(lse_buf, lse_shape, norm_acc_dtype(tq.dtype()));
            Ok(Some((out, lse)))
        }
        IrOp::AdaptiveMaxPool2d { input, output_size } => {
            let tx = get_env(fwd_env, *input)?;
            let (vals, indices) = tx.adaptive_max_pool2d(*output_size)?;
            Ok(Some((vals, indices)))
        }
        IrOp::Topk {
            input,
            k,
            dim,
            largest,
        } => {
            let tx = get_env(fwd_env, *input)?;
            let d = dim_usize_to_isize(*dim, "Topk")?;
            let (vals, indices) = tx.topk(*k, d, *largest, true)?;
            Ok(Some((vals, indices)))
        }
        _ => Ok(None),
    }
}
